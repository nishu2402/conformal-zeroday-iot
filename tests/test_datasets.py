"""Checks for the leakage-control rules shared by the three study tables."""

import numpy as np
import pandas as pd

from cotriage.data import LABEL_COL
from cotriage.datasets import (ARTEFACT_COLS, TON_DROP, TON_NUMERIC, build_toniot, cap, dedup,
                               learn_features, one_hot)


def _frame(rows):
    df = pd.DataFrame(rows, columns=["a", "b", LABEL_COL])
    df["family"] = df[LABEL_COL]
    return df


def test_dedup_drops_exact_copies_but_keeps_one_copy_per_label():
    df = _frame([(1, 0, "Benign"), (1, 0, "Benign"), (1, 0, "DoS"), (2, 5, "DoS"), (2, 5, "DoS")])
    out, info = dedup(df, ["a", "b"])
    rows = sorted(tuple(r) for r in out[["a", "b", LABEL_COL]].values.tolist())
    assert rows == [(1, 0, "Benign"), (1, 0, "DoS"), (2, 5, "DoS")]
    assert info["duplicate_rows_dropped"] == 2
    assert info["vectors_with_several_labels"] == 1
    assert info["vectors_labelled_both_benign_and_attack"] == 1


def test_cap_respects_limits_and_is_reproducible():
    rows = ([(i, 0, "Benign") for i in range(30)] + [(i, 1, "DoS") for i in range(20)]
            + [(i, 2, "Web") for i in range(5)])
    df = _frame(rows)
    a = cap(df, cap_attack=8, cap_benign=12, seed=1)
    b = cap(df, cap_attack=8, cap_benign=12, seed=1)
    counts = a[LABEL_COL].value_counts()
    assert (counts["Benign"], counts["DoS"], counts["Web"]) == (12, 8, 5)
    pd.testing.assert_frame_equal(a, b)


def test_one_hot_pools_rare_levels():
    df = pd.DataFrame({"proto": ["tcp"] * 60 + ["udp"] * 55 + ["sctp"] * 3})
    oh = one_hot(df, ["proto"], min_count=50)
    assert set(oh.columns) == {"proto=tcp", "proto=udp", "proto=other"}
    assert (oh.sum(axis=1) == 1).all()


def test_learn_features_excludes_artefacts_unless_full():
    cols = ["Rate", "IAT"] + ARTEFACT_COLS["ciciot2023"]
    df = pd.DataFrame(np.zeros((2, len(cols))), columns=cols)
    df[LABEL_COL] = "Benign"
    df["family"] = "Benign"
    assert learn_features(df, "ciciot2023") == ["Rate", "IAT"]
    assert set(learn_features(df, "ciciot2023", "full")) == set(cols)


def test_toniot_builder_never_learns_from_identifiers():
    n = 120
    rng = np.random.default_rng(0)
    raw = pd.DataFrame({c: rng.integers(0, 9, n) for c in TON_NUMERIC})
    raw["dns_qclass"] = "-"                       # TON_IoT writes '-' for "not present"
    for c in TON_DROP:
        raw[c] = "192.168.1.1"
    raw["proto"] = ["tcp"] * 60 + ["udp"] * 60
    raw["type"] = ["normal"] * 60 + ["ddos"] * 60
    df, info = build_toniot(raw, cap_attack=1000, cap_benign=1000, seed=0)
    assert not set(TON_DROP) & set(info["features"])
    assert {"proto=tcp", "proto=udp"} <= set(info["features"])
    assert set(df["family"]) == {"Benign", "DDoS"}
    assert (df["dns_qclass"] == 0).all()
