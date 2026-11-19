"""Sanity checks for the conformal p-values (run with: python -m pytest tests)."""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from cotriage.conformal import ECDF, conformal_pvalues  # noqa: E402
from cotriage.triage import BENIGN, KNOWN, NOVEL, gated  # noqa: E402


def test_pvalue_range_and_order():
    cal = np.array([0.1, 0.2, 0.3, 0.4])
    p = conformal_pvalues(cal, np.array([0.0, 0.25, 0.4, 1.0]))
    assert np.allclose(p, [5 / 5, 3 / 5, 2 / 5, 1 / 5])


def test_marginal_validity_on_exchangeable_data():
    rng = np.random.default_rng(0)
    hits = []
    for _ in range(400):
        cal = rng.normal(size=500)
        test = rng.normal(size=200)
        hits.append((conformal_pvalues(cal, test) <= 0.05).mean())
    # P(p <= a) <= a; allow Monte Carlo error
    assert np.mean(hits) <= 0.05 + 0.005


def test_validity_with_ties():
    rng = np.random.default_rng(1)
    hits = []
    for _ in range(400):
        cal = rng.integers(0, 3, size=300).astype(float)
        test = rng.integers(0, 3, size=100).astype(float)
        hits.append((conformal_pvalues(cal, test) <= 0.1).mean())
    assert np.mean(hits) <= 0.1 + 0.01


def test_ecdf():
    g = ECDF(np.array([1.0, 2.0, 3.0, 4.0]))
    assert np.allclose(g(np.array([0.0, 2.0, 10.0])), [0.0, 0.5, 1.0])


def test_gated_outcomes():
    p_b = np.array([0.5, 0.001, 0.001])
    p_att = np.array([[0.9, 0.9], [0.2, 0.01], [0.01, 0.02]])
    out = gated(p_b, 0.01, p_att, 0.05)
    assert out.tolist() == [BENIGN, KNOWN, NOVEL]


def test_tailrank_monotone_and_unsaturated():
    from cotriage.conformal import TailRank
    rng = np.random.default_rng(2)
    ref = rng.exponential(size=1000)
    g = TailRank(ref)
    x = np.sort(np.r_[rng.exponential(size=500), ref.max() + np.array([0.1, 1.0, 5.0])])
    y = g(x)
    assert np.all(np.diff(y) >= 0)
    assert y[-1] > y[-2] > y[-3] > 1.0   # extreme points stay ordered above 1
