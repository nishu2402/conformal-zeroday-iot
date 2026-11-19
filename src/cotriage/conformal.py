"""Split-conformal p-values (marginal and Mondrian / label-conditional).

Convention: larger nonconformity score = less like the calibration class.
For a test score s and calibration scores s_1..s_n,

    p(s) = (1 + #{i : s_i >= s}) / (n + 1).

If the test point is exchangeable with the calibration points then
P(p <= a) <= a for every a in [0, 1]. Ties are handled conservatively.
"""

from __future__ import annotations

import numpy as np


def conformal_pvalues(cal_scores: np.ndarray, test_scores: np.ndarray) -> np.ndarray:
    cal = np.sort(np.asarray(cal_scores, dtype=np.float64))
    n = cal.size
    if n == 0:
        raise ValueError("empty calibration set")
    test = np.asarray(test_scores, dtype=np.float64)
    n_ge = n - np.searchsorted(cal, test, side="left")
    return (1.0 + n_ge) / (n + 1.0)


def mondrian_pvalues(cal_scores_by_class: dict, test_scores_by_class: dict) -> dict:
    """Label-conditional p-values: one calibration set per class."""
    return {
        c: conformal_pvalues(cal_scores_by_class[c], test_scores_by_class[c])
        for c in test_scores_by_class
    }


class ECDF:
    """Empirical CDF used to put different scores on a common [0, 1] scale."""

    def __init__(self, ref: np.ndarray):
        self.ref = np.sort(np.asarray(ref, dtype=np.float64))
        self.n = self.ref.size

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return np.searchsorted(self.ref, np.asarray(x, dtype=np.float64), side="right") / self.n


class TailRank:
    """Continuous, strictly increasing rank transform fitted on reference scores.

    Inside the reference range it interpolates the empirical CDF linearly
    (no ties from the step function); above the reference maximum it keeps
    growing linearly, in units of the reference spread, so the most extreme
    flows stay ordered instead of all saturating at 1. Below the minimum it is
    clipped at 0. Any monotone map keeps the conformal guarantee; this one only
    removes ties that would otherwise waste resolution in the tail.
    """

    def __init__(self, ref: np.ndarray):
        r = np.sort(np.asarray(ref, dtype=np.float64))
        self.x, first = np.unique(r, return_index=True)
        n = r.size
        # mid-rank of each distinct value, in (0, 1)
        last = np.r_[first[1:], n] - 1
        self.y = ((first + last) / 2.0 + 0.5) / n
        self.hi = self.x[-1]
        self.y_hi = self.y[-1]
        self.scale = max(self.hi - np.median(r), 1e-12)

    def __call__(self, s: np.ndarray) -> np.ndarray:
        s = np.asarray(s, dtype=np.float64)
        out = np.interp(s, self.x, self.y, left=0.0, right=self.y_hi)
        above = s > self.hi
        out[above] = 1.0 + (s[above] - self.hi) / self.scale
        return out
