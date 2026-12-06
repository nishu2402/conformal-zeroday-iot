"""Deep flow encoder trained with cross-entropy and supervised contrastive loss.

The encoder is a residual multilayer perceptron (pre-norm residual blocks with GELU)
that maps a benign-standardised flow vector to a unit-length embedding. It is
trained on the known classes only (benign plus the known attack families), with
class-balanced batches and the loss

    L = CE(head(z), y) + lambda * SupCon(z / ||z||, y; tau),

where SupCon is the supervised contrastive loss of Khosla et al. (NeurIPS 2020).
Distances in this embedding feed the deep kNN score (Sun et al., ICML 2022) and the
Mahalanobis score (Lee et al., NeurIPS 2018). Implemented in JAX for CPU training.
"""

from __future__ import annotations

import numpy as np

import jax
import jax.numpy as jnp
import optax
from jax.scipy.special import logsumexp


def _dense(key, n_in, n_out):
    return {"w": jax.random.normal(key, (n_in, n_out)) * jnp.sqrt(2.0 / n_in),
            "b": jnp.zeros((n_out,))}


def init_params(key, d_in, hidden, n_blocks, emb_dim, n_classes):
    ks = jax.random.split(key, 3 + 2 * n_blocks)
    blocks = []
    for i in range(n_blocks):
        blocks.append({"g": jnp.ones((hidden,)), "b": jnp.zeros((hidden,)),
                       "d1": _dense(ks[3 + 2 * i], hidden, hidden),
                       "d2": _dense(ks[4 + 2 * i], hidden, hidden)})
    return {"inp": _dense(ks[0], d_in, hidden), "blocks": blocks,
            "g": jnp.ones((hidden,)), "b": jnp.zeros((hidden,)),
            "emb": _dense(ks[1], hidden, emb_dim), "head": _dense(ks[2], emb_dim, n_classes)}


def _ln(x, g, b, eps=1e-5):
    mu = x.mean(-1, keepdims=True)
    var = x.var(-1, keepdims=True)
    return (x - mu) / jnp.sqrt(var + eps) * g + b


def forward(p, x, key=None, dropout=0.0):
    h = jax.nn.gelu(x @ p["inp"]["w"] + p["inp"]["b"])
    for blk in p["blocks"]:
        u = jax.nn.gelu(_ln(h, blk["g"], blk["b"]) @ blk["d1"]["w"] + blk["d1"]["b"])
        if key is not None and dropout > 0:
            key, sub = jax.random.split(key)
            u = jnp.where(jax.random.bernoulli(sub, 1.0 - dropout, u.shape), u / (1.0 - dropout), 0.0)
        h = h + u @ blk["d2"]["w"] + blk["d2"]["b"]
    z = _ln(h, p["g"], p["b"]) @ p["emb"]["w"] + p["emb"]["b"]
    return z, z @ p["head"]["w"] + p["head"]["b"]


def supcon_loss(z, y, temp):
    """Supervised contrastive loss (the L_out form of Khosla et al., 2020)."""
    z = z / (jnp.linalg.norm(z, axis=1, keepdims=True) + 1e-8)
    n = z.shape[0]
    eye = jnp.eye(n, dtype=bool)
    sim = jnp.where(eye, -1e9, (z @ z.T) / temp)
    log_prob = sim - logsumexp(sim, axis=1, keepdims=True)
    pos = (y[:, None] == y[None, :]) & ~eye
    n_pos = pos.sum(1)
    per = -jnp.where(pos, log_prob, 0.0).sum(1) / jnp.maximum(n_pos, 1)
    has = n_pos > 0
    return jnp.where(has, per, 0.0).sum() / jnp.maximum(has.sum(), 1)


class ContrastiveEncoder:
    """Residual MLP encoder; ``transform`` returns unit-length embeddings."""

    def __init__(self, seed: int = 0, hidden: int = 256, n_blocks: int = 2, emb_dim: int = 64,
                 epochs: int = 12, batch: int = 512, lr: float = 1e-3, weight_decay: float = 1e-4,
                 temp: float = 0.1, lam: float = 1.0, dropout: float = 0.1,
                 samples_per_epoch: int = 60000):
        self.seed, self.hidden, self.n_blocks, self.emb_dim = seed, hidden, n_blocks, emb_dim
        self.epochs, self.batch, self.lr, self.wd = epochs, batch, lr, weight_decay
        self.temp, self.lam, self.dropout = temp, lam, dropout
        self.samples_per_epoch = samples_per_epoch
        self.params = None
        self.loss_history: list[float] = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> "ContrastiveEncoder":
        X = np.asarray(X, dtype=np.float32)
        self.classes_ = np.unique(y)
        yi = np.searchsorted(self.classes_, y).astype(np.int32)
        C = len(self.classes_)
        per_class = [np.flatnonzero(yi == c) for c in range(C)]
        per_batch = max(2, self.batch // C)
        bsz = per_batch * C
        rng = np.random.default_rng(self.seed)
        key = jax.random.PRNGKey(self.seed)
        key, k0 = jax.random.split(key)
        params = init_params(k0, X.shape[1], self.hidden, self.n_blocks, self.emb_dim, C)
        steps = max(1, self.samples_per_epoch // bsz)
        sched = optax.cosine_decay_schedule(self.lr, decay_steps=steps * self.epochs)
        opt = optax.adamw(sched, weight_decay=self.wd)
        state = opt.init(params)
        temp, lam, dropout = self.temp, self.lam, self.dropout

        def loss_fn(p, xb, yb, k):
            z, logits = forward(p, xb, k, dropout)
            ce = optax.softmax_cross_entropy_with_integer_labels(logits, yb).mean()
            return ce + lam * supcon_loss(z, yb, temp)

        @jax.jit
        def step(p, s, xb, yb, k):
            loss, g = jax.value_and_grad(loss_fn)(p, xb, yb, k)
            upd, s = opt.update(g, s, p)
            return optax.apply_updates(p, upd), s, loss

        yb_fixed = np.repeat(np.arange(C, dtype=np.int32), per_batch)
        for _ in range(self.epochs):
            tot = 0.0
            for _ in range(steps):
                idx = np.concatenate([rng.choice(ix, per_batch, replace=len(ix) < per_batch)
                                      for ix in per_class])
                key, sk = jax.random.split(key)
                params, state, loss = step(params, state, X[idx], yb_fixed, sk)
                tot += float(loss)
            self.loss_history.append(tot / steps)
        self.params = params
        self._apply = jax.jit(lambda p, x: forward(p, x))
        return self

    def _forward_np(self, X: np.ndarray, chunk: int = 8192):
        X = np.asarray(X, dtype=np.float32)
        zs, ls = [], []
        for i in range(0, len(X), chunk):
            xb = X[i:i + chunk]
            n = len(xb)
            if n < chunk:                       # pad to a fixed shape to avoid recompiling
                xb = np.vstack([xb, np.zeros((chunk - n, X.shape[1]), np.float32)])
            z, lg = self._apply(self.params, xb)
            zs.append(np.asarray(z)[:n])
            ls.append(np.asarray(lg)[:n])
        return np.vstack(zs), np.vstack(ls)

    def transform(self, X: np.ndarray) -> np.ndarray:
        return self.embed_and_logits(X)[0]

    def raw_embed_and_logits(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Embeddings before length normalisation (the input of the head) and logits."""
        return self._forward_np(X)

    def head_weights(self) -> tuple[np.ndarray, np.ndarray]:
        return np.asarray(self.params["head"]["w"]), np.asarray(self.params["head"]["b"])

    def odin_scores(self, X: np.ndarray, temperature: float = 1000.0, eps: float = 0.0,
                    chunk: int = 8192) -> np.ndarray:
        """ODIN (Liang et al., 2018): largest temperature-scaled softmax probability after
        a small input step that raises it. Larger = more in distribution."""
        T = float(temperature)
        key = (T, float(eps))
        if getattr(self, "_odin_key", None) != key:
            params = self.params

            def log_top(x):
                _, lg = forward(params, x)
                return jax.nn.log_softmax(lg / T).max(axis=-1).sum()

            grad = jax.grad(log_top)

            def score(x):
                xp = x + eps * jnp.sign(grad(x))
                _, lg = forward(params, xp)
                return jax.nn.softmax(lg / T).max(axis=-1)

            self._odin_fn, self._odin_key = jax.jit(score), key
        X = np.asarray(X, dtype=np.float32)
        out = []
        for i in range(0, len(X), chunk):
            xb = X[i:i + chunk]
            n = len(xb)
            if n < chunk:
                xb = np.vstack([xb, np.zeros((chunk - n, X.shape[1]), np.float32)])
            out.append(np.asarray(self._odin_fn(xb))[:n])
        return np.concatenate(out) if out else np.zeros(0)

    def odin_select_eps(self, X_tune: np.ndarray, grid=(0.0, 0.0025, 0.005, 0.01, 0.02, 0.04, 0.08),
                        temperature: float = 1000.0, max_rows: int = 5000, seed: int = 0) -> float:
        """Pick the input step with known flows only (no unseen data): the step that gives
        the largest mean score on the tuning flows, as in Generalized ODIN."""
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(X_tune), size=min(max_rows, len(X_tune)), replace=False)
        means = [float(self.odin_scores(X_tune[idx], temperature, e).mean()) for e in grid]
        return float(grid[int(np.argmax(means))])

    def embed_and_logits(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Unit-length embeddings and the class logits of the classification head."""
        z, logits = self._forward_np(X)
        return (z / (np.linalg.norm(z, axis=1, keepdims=True) + 1e-8)).astype(np.float32), logits


class DeepKNN:
    """Mean cosine distance to the k nearest reference embeddings (unit vectors)."""

    def __init__(self, k: int = 10):
        self.k = k

    def fit(self, E_ref: np.ndarray) -> "DeepKNN":
        import faiss
        self.index = faiss.IndexFlatIP(E_ref.shape[1])
        self.index.add(np.ascontiguousarray(E_ref, dtype=np.float32))
        return self

    def score(self, E: np.ndarray) -> np.ndarray:
        sims, _ = self.index.search(np.ascontiguousarray(E, dtype=np.float32), self.k)
        return (1.0 - sims.mean(axis=1)).astype(np.float64)

    def score_multi(self, E: np.ndarray, ks) -> dict:
        """Scores for several neighbourhood sizes from one search (k values <= self.k)."""
        sims, _ = self.index.search(np.ascontiguousarray(E, dtype=np.float32), max(ks))
        return {k: (1.0 - sims[:, :k].mean(axis=1)).astype(np.float64) for k in ks}


class Mahalanobis:
    """Distance to one class mean under the tied within-class covariance (Lee et al., 2018)."""

    def __init__(self, shrinkage: float = 1e-3):
        self.shrinkage = shrinkage

    def fit(self, E: np.ndarray, y: np.ndarray, target) -> "Mahalanobis":
        E = np.asarray(E, dtype=np.float64)
        centred = np.vstack([E[y == c] - E[y == c].mean(0) for c in np.unique(y)])
        cov = centred.T @ centred / len(centred)
        cov += self.shrinkage * np.trace(cov) / cov.shape[0] * np.eye(cov.shape[0])
        self.prec = np.linalg.inv(cov)
        self.mu = E[y == target].mean(0)
        return self

    def score(self, E: np.ndarray) -> np.ndarray:
        d = np.asarray(E, dtype=np.float64) - self.mu
        return np.einsum("ij,jk,ik->i", d, self.prec, d)
