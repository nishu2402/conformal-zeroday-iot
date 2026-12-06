"""Out-of-distribution scores computed from a trained classifier's activations.

* ReAct (Sun, Guo and Li, NeurIPS 2021): clip the penultimate activations at a
  high percentile of their values on training data, then take the energy of the
  logits computed from the clipped activations.
* OpenMax (Bendale and Boult, CVPR 2016): fit a Weibull model to the largest
  distances between correctly classified training activation vectors and their
  class mean, then move activation mass from the top-ranked classes to an extra
  "unknown" class; the score is the probability of that class.

ODIN needs gradients with respect to the input, so it lives in ``deep.py``.
All scores here are "larger = more likely out of distribution".
"""

from __future__ import annotations

import numpy as np
from scipy.special import logsumexp, softmax
from scipy.stats import weibull_min


def react_energy(z_fit: np.ndarray, z: np.ndarray, w: np.ndarray, b: np.ndarray,
                 percentile: float = 90.0) -> tuple[np.ndarray, float]:
    """Negative energy of the logits from activations clipped at the given percentile.

    Returns (score, clip value); score is larger for flows that look out of distribution.
    """
    c = float(np.percentile(z_fit, percentile))
    logits = np.minimum(z, c) @ w + b
    return -logsumexp(logits, axis=1), c


class OpenMax:
    """OpenMax recalibration of classifier logits (activation vectors)."""

    def __init__(self, tail: int = 20, alpha_rank: int = 3):
        self.tail, self.alpha_rank = tail, alpha_rank

    def fit(self, logits: np.ndarray, y: np.ndarray) -> "OpenMax":
        """logits: activation vectors of training flows; y: integer class labels."""
        n_cls = logits.shape[1]
        pred = logits.argmax(axis=1)
        self.mav = np.zeros((n_cls, n_cls))
        self.weib = []
        for c in range(n_cls):
            sel = (y == c) & (pred == c)
            if sel.sum() < 2:                      # fall back to every flow of the class
                sel = y == c
            av = logits[sel]
            self.mav[c] = av.mean(axis=0)
            d = np.linalg.norm(av - self.mav[c], axis=1)
            tail = np.sort(d)[-min(self.tail, len(d)):]
            tail = np.maximum(tail, 1e-6)
            if np.ptp(tail) < 1e-9:                # degenerate tail: step at that distance
                self.weib.append(("step", float(tail[0])))
            else:
                shape, _, scale = weibull_min.fit(tail, floc=0.0)
                self.weib.append(("weibull", shape, scale))
        self.alpha_rank = min(self.alpha_rank, n_cls)
        return self

    def _cdf(self, c: int, d: np.ndarray) -> np.ndarray:
        m = self.weib[c]
        if m[0] == "step":
            return (d >= m[1]).astype(float)
        return weibull_min.cdf(d, m[1], loc=0.0, scale=m[2])

    def unknown_prob(self, logits: np.ndarray) -> np.ndarray:
        n, n_cls = logits.shape
        order = np.argsort(-logits, axis=1)
        w = np.ones_like(logits)
        for r in range(self.alpha_rank):
            cls = order[:, r]
            d = np.linalg.norm(logits - self.mav[cls], axis=1)
            cdf = np.empty(n)
            for c in np.unique(cls):
                sel = cls == c
                cdf[sel] = self._cdf(int(c), d[sel])
            w[np.arange(n), cls] = 1.0 - (self.alpha_rank - r) / self.alpha_rank * cdf
        revised = logits * w
        unknown = (logits * (1.0 - w)).sum(axis=1, keepdims=True)
        return softmax(np.hstack([unknown, revised]), axis=1)[:, 0]
