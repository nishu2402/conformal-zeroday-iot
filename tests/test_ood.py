"""Tests for the post-hoc baselines (ReAct, OpenMax) and for Stage 2 calibrated on alerts."""

import numpy as np

from cotriage.conformal import conformal_pvalues
from cotriage.ood import OpenMax, react_energy


def _blobs(rng, n=300, k=3, spread=0.3):
    centres = 4.0 * np.eye(k)
    y = rng.integers(0, k, n)
    return centres[y] + spread * rng.standard_normal((n, k)), y


def test_react_clips_activations_and_returns_one_score_per_row():
    rng = np.random.default_rng(0)
    z_fit = rng.standard_normal((500, 6))
    w, b = rng.standard_normal((6, 3)), np.zeros(3)
    z = rng.standard_normal((20, 6))
    s, c = react_energy(z_fit, z, w, b, percentile=90)
    assert s.shape == (20,)
    assert np.isclose(c, np.percentile(z_fit, 90))
    # activations above the clip value cannot change the score
    z_big = z.copy()
    z_big[z_big > c] = 1e6
    s_big, _ = react_energy(z_fit, z_big, w, b, percentile=90)
    assert np.allclose(s, s_big)


def test_openmax_unknown_probability_grows_away_from_class_means():
    rng = np.random.default_rng(1)
    logits, y = _blobs(rng)
    om = OpenMax(tail=20, alpha_rank=2).fit(logits, y)
    near = om.unknown_prob(om.mav)                      # activation vectors at the class means
    far = om.unknown_prob(np.full((1, logits.shape[1]), 20.0))
    assert np.all((near >= 0) & (near <= 1)) and np.all((far >= 0) & (far <= 1))
    assert far.min() > near.max()


def test_stage_two_calibrated_on_alerts_is_valid_among_alerts():
    """A fixed selection rule (the Stage-1 alert) keeps the selected flows exchangeable, so
    p-values against selected calibration flows are valid for selected test flows."""
    rng = np.random.default_rng(2)
    beta, rejected, alerted = 0.1, 0, 0
    for _ in range(300):
        # one known attack family: a gate score g and a Stage-2 score s that are correlated
        g_cal, g_test = rng.standard_normal(200), rng.standard_normal(400)
        s_cal = 0.8 * g_cal + 0.6 * rng.standard_normal(200)
        s_test = 0.8 * g_test + 0.6 * rng.standard_normal(400)
        thr = 0.5                                          # fixed before calibration
        p = conformal_pvalues(s_cal[g_cal > thr], s_test[g_test > thr])
        rejected += int((p <= beta).sum())
        alerted += int((g_test > thr).sum())
    assert rejected / alerted <= beta + 0.01
