"""Checks for the feature-set selection (run with: python -m pytest tests)."""

import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from cotriage.data import LABEL_COL, WINDOW_SCALED_COLS, feature_columns  # noqa: E402


def _toy_table() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n = 8
    number = np.where(np.arange(n) < 4, 100.0, 10.0)
    avg = rng.uniform(40, 1500, n)
    ack = rng.uniform(0, 1, n)
    df = pd.DataFrame({"Rate": rng.uniform(1, 1e4, n), "AVG": avg, "ack_flag_number": ack,
                       "syn_flag_number": 0.0, "fin_flag_number": 0.0, "rst_flag_number": 0.0,
                       "Number": number, "Tot sum": avg * number, "ack_count": ack * number,
                       "syn_count": 0.0, "fin_count": 0.0, "rst_count": 0.0})
    df[LABEL_COL] = ["DDOS-SYN_FLOOD"] * 4 + ["BENIGN"] * 4
    df["family"] = ["DDoS"] * 4 + ["Benign"] * 4
    return df


def test_invariant_set_drops_window_scaled_columns():
    df = _toy_table()
    feats = feature_columns(df)
    assert not set(WINDOW_SCALED_COLS) & set(feats)
    assert LABEL_COL not in feats and "family" not in feats
    assert feats == ["Rate", "AVG", "ack_flag_number", "syn_flag_number", "fin_flag_number",
                     "rst_flag_number"]


def test_full_set_keeps_every_feature():
    df = _toy_table()
    assert len(feature_columns(df, "full")) == df.shape[1] - 2


def test_invariant_features_do_not_reveal_the_window():
    # Two flows that differ only in window length must look the same after selection.
    df = _toy_table()
    a = df.iloc[[0]].copy()
    b = a.copy()
    b["Number"] = 10.0
    b["Tot sum"] = b["AVG"] * 10.0
    b["ack_count"] = b["ack_flag_number"] * 10.0
    feats = feature_columns(df)
    assert np.array_equal(a[feats].to_numpy(), b[feats].to_numpy())
    assert not np.array_equal(a[feature_columns(df, "full")].to_numpy(),
                              b[feature_columns(df, "full")].to_numpy())


def test_unknown_feature_set_raises():
    with pytest.raises(ValueError):
        feature_columns(_toy_table(), "everything")
