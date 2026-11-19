"""Turn scores into triage outcomes.

Every system maps a flow to one of three outcomes:
    BENIGN : no alert
    KNOWN  : alert with a known attack label
    NOVEL  : alert flagged as an unseen (zero-day) attack
"""

from __future__ import annotations

import numpy as np

BENIGN, KNOWN, NOVEL = 0, 1, 2


def closed_set(pred: np.ndarray, benign_idx: int) -> np.ndarray:
    return np.where(pred == benign_idx, BENIGN, KNOWN)


def threshold_osr(in_score: np.ndarray, tau: float, pred: np.ndarray, benign_idx: int) -> np.ndarray:
    """Classic open-set rule: reject as novel when an in-distribution score (MSP,
    negative energy) falls below a threshold, otherwise use the argmax label."""
    base = closed_set(pred, benign_idx)
    return np.where(in_score < tau, NOVEL, base)


def gated(p_benign: np.ndarray, alpha: float, p_attack: np.ndarray, beta: float) -> np.ndarray:
    """Two-stage conformal triage.

    Stage 1: alert when the benign conformal p-value is <= alpha.
    Stage 2: among alerted flows, keep every known attack class whose
    label-conditional p-value exceeds beta; an empty set means NOVEL.
    """
    alert = p_benign <= alpha
    any_known = (p_attack > beta).any(axis=1)
    return np.where(~alert, BENIGN, np.where(any_known, KNOWN, NOVEL))


def gated_labels(p_attack: np.ndarray, beta: float, prob_attack: np.ndarray) -> np.ndarray:
    """Label for KNOWN outcomes: classifier argmax restricted to the conformal set."""
    masked = np.where(p_attack > beta, prob_attack, -np.inf)
    return masked.argmax(axis=1)
