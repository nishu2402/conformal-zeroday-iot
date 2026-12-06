"""Evaluation metrics for open-set triage."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score

from .triage import BENIGN, KNOWN, NOVEL


def _rate(mask: np.ndarray) -> float:
    return float(mask.mean()) if mask.size else float("nan")


def triage_metrics(outcome: np.ndarray, is_benign: np.ndarray, is_known_attack: np.ndarray,
                   is_unknown: np.ndarray, label_ok: np.ndarray | None = None) -> dict:
    """Outcome rates on the three test populations.

    label_ok marks known-attack flows whose predicted family is correct; it is
    only read where the outcome is KNOWN.
    """
    ob, ok, ou = outcome[is_benign], outcome[is_known_attack], outcome[is_unknown]
    m = {
        "benign_fpr": _rate(ob != BENIGN),
        "known_alert": _rate(ok != BENIGN),
        "known_false_novel": _rate(ok == NOVEL),
        "known_missed": _rate(ok == BENIGN),
        # the quantity Stage 2 bounds by beta: known attacks called novel among those alerted
        "known_false_novel_given_alert": _rate(ok[ok != BENIGN] == NOVEL),
        "zd_silent": _rate(ou == BENIGN),
        "zd_misattr": _rate(ou == KNOWN),
        "zd_novel": _rate(ou == NOVEL),
    }
    m["zd_alert"] = 1.0 - m["zd_silent"]
    if label_ok is not None:
        sel = (outcome == KNOWN) & is_known_attack
        m["known_attr_acc"] = _rate(label_ok[sel])
    return m


def auroc(neg_scores: np.ndarray, pos_scores: np.ndarray) -> float:
    """AUROC with positives = unseen attacks (larger score = more anomalous)."""
    y = np.r_[np.zeros(len(neg_scores)), np.ones(len(pos_scores))]
    s = np.r_[neg_scores, pos_scores]
    return float(roc_auc_score(y, s))


def macro_f1(y_true, y_pred) -> float:
    return float(f1_score(y_true, y_pred, average="macro"))
