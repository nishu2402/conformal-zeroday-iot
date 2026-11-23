"""Checks for the deep encoder and the embedding-space scores."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402

from cotriage.deep import ContrastiveEncoder, DeepKNN, Mahalanobis, supcon_loss  # noqa: E402

SMALL = dict(hidden=32, n_blocks=1, emb_dim=8, batch=96, samples_per_epoch=1920)


def _toy(n=600, d=8, seed=0):
    """Three Gaussian classes in d dimensions."""
    rng = np.random.default_rng(seed)
    means = np.zeros((3, d), np.float32)
    means[1, 0] = 4.0
    means[2, 1] = 4.0
    y = rng.integers(0, 3, n)
    X = means[y] + rng.normal(size=(n, d)).astype(np.float32)
    return X.astype(np.float32), np.array(["Benign", "DoS", "Recon"])[y]


def test_embeddings_have_unit_length_and_right_shape():
    X, y = _toy()
    enc = ContrastiveEncoder(seed=0, epochs=2, **SMALL).fit(X, y)
    E = enc.transform(X)
    assert E.shape == (len(X), SMALL["emb_dim"])
    assert np.allclose(np.linalg.norm(E, axis=1), 1.0, atol=1e-4)
    assert len(enc.loss_history) == 2
    assert np.isfinite(enc.loss_history).all()


def test_same_seed_gives_same_embeddings():
    X, y = _toy()
    E1 = ContrastiveEncoder(seed=3, epochs=1, **SMALL).fit(X, y).transform(X)
    E2 = ContrastiveEncoder(seed=3, epochs=1, **SMALL).fit(X, y).transform(X)
    assert np.allclose(E1, E2, atol=1e-5)


def test_training_pulls_classes_apart():
    X, y = _toy()
    enc = ContrastiveEncoder(seed=0, epochs=4, **SMALL).fit(X, y)
    E = enc.transform(X)
    S = E @ E.T
    same = y[:, None] == y[None, :]
    np.fill_diagonal(same, False)
    other = y[:, None] != y[None, :]
    assert S[same].mean() > S[other].mean() + 0.1
    assert enc.loss_history[-1] < enc.loss_history[0]
    np.fill_diagonal(S, -np.inf)                    # leave-one-out 1-NN in the embedding
    assert (y[S.argmax(axis=1)] == y).mean() > 0.8     # chance is 1/3


def test_supcon_prefers_aligned_embeddings():
    y = jnp.array([0, 0, 1, 1])
    aligned = jnp.array([[1, 0], [1, 0], [0, 1], [0, 1]], dtype=jnp.float32)
    mixed = jnp.array([[1, 0], [0, 1], [1, 0], [0, 1]], dtype=jnp.float32)
    assert float(supcon_loss(aligned, y, 0.1)) < float(supcon_loss(mixed, y, 0.1))


def test_supcon_is_zero_without_positive_pairs():
    y = jnp.array([0, 1, 2])
    assert float(supcon_loss(jnp.eye(3), y, 0.1)) == 0.0


def test_deep_knn_cosine_distance():
    rng = np.random.default_rng(0)
    ref = np.array([1.0, 0.0, 0.0]) + 0.01 * rng.normal(size=(50, 3))
    ref /= np.linalg.norm(ref, axis=1, keepdims=True)
    knn = DeepKNN(k=5).fit(ref.astype(np.float32))
    s = knn.score(np.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]], np.float32))
    assert s[0] < 0.01
    assert abs(s[1] - 2.0) < 0.01


def test_mahalanobis_zero_at_target_mean_and_grows_with_distance():
    rng = np.random.default_rng(1)
    E = np.vstack([rng.normal(0, 1, (400, 4)), rng.normal(5, 1, (400, 4))])
    y = np.array(["Benign"] * 400 + ["DoS"] * 400)
    m = Mahalanobis().fit(E, y, "Benign")
    mu = E[y == "Benign"].mean(0)
    s = m.score(np.vstack([mu, mu + 1.0, mu + 3.0]))
    assert s[0] == pytest.approx(0.0, abs=1e-9)
    assert s[0] < s[1] < s[2]


def test_score_multi_matches_single_k():
    rng = np.random.default_rng(2)
    ref = rng.normal(size=(200, 6)).astype(np.float32)
    ref /= np.linalg.norm(ref, axis=1, keepdims=True)
    q = rng.normal(size=(20, 6)).astype(np.float32)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    big = DeepKNN(k=50).fit(ref)
    multi = big.score_multi(q, [1, 10, 50])
    for k in (1, 10, 50):
        assert np.allclose(multi[k], DeepKNN(k=k).fit(ref).score(q), atol=1e-6)
