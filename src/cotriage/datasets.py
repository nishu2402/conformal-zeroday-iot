"""Leakage-controlled study tables for the three benchmarks used in the paper.

Every builder returns a DataFrame with numeric feature columns, the fine label
(``Label``) and the attack family (``family``; benign traffic is ``Benign``),
together with a dict that records what was removed and why. The same rules apply
to every dataset:

1. identifiers and free text (addresses, ports, timestamps, row ids, URIs, user
   agents, certificate subjects, DNS names) are dropped, because they tie a flow
   to the testbed host or capture session rather than to its behaviour;
2. rows with missing or infinite values are dropped;
3. exact copies (same feature vector used for learning and same label) are removed,
   keeping one copy; vectors that occur under several labels keep one copy per label;
4. attack labels are capped at ``cap_attack`` rows and benign traffic at
   ``cap_benign`` rows, sampled with a fixed seed.

Dataset-specific artefacts that separate classes by construction are dropped too
and listed in ``ARTEFACT_COLS`` (see the paper, Section 3).
"""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from .data import (FAMILIES as CIC_FAMILIES, LABEL_COL, REDUNDANT_COLS, WINDOW_SCALED_COLS,
                   family_of)

BENIGN = "Benign"

# Families in reporting order, per dataset.
FAMILY_ORDER = {
    "ciciot2023": CIC_FAMILIES,
    "toniot": ["DDoS", "DoS", "Scanning", "Backdoor", "Injection", "Password", "Ransomware",
               "XSS", "MITM"],
    "unswnb15": ["DoS", "Exploits", "Generic", "Fuzzers", "Reconnaissance", "Analysis",
                 "Backdoor", "Shellcode", "Worms"],
}

# Columns that separate classes because of how the data set was built (kept in the
# study table so the effect can be measured, but excluded from the main feature set).
ARTEFACT_COLS = {
    "ciciot2023": list(WINDOW_SCALED_COLS),
    "toniot": [],
    "unswnb15": [],
}

TON_DROP = ["ts", "src_ip", "src_port", "dst_ip", "dst_port", "dns_query", "ssl_subject",
            "ssl_issuer", "http_uri", "http_user_agent", "label", "type"]
TON_NUMERIC = ["duration", "src_bytes", "dst_bytes", "missed_bytes", "src_pkts", "src_ip_bytes",
               "dst_pkts", "dst_ip_bytes", "dns_qclass", "dns_qtype", "dns_rcode",
               "http_trans_depth", "http_request_body_len", "http_response_body_len",
               "http_status_code"]
TON_FAMILY = {"normal": BENIGN, "ddos": "DDoS", "dos": "DoS", "scanning": "Scanning",
              "backdoor": "Backdoor", "injection": "Injection", "password": "Password",
              "ransomware": "Ransomware", "xss": "XSS", "mitm": "MITM"}

UNSW_DROP = ["id", "label", "attack_cat"]
UNSW_CATEGORICAL = ["proto", "service", "state"]


def frame_sha256(df: pd.DataFrame) -> str:
    """Order-sensitive hash of a table, for manifests."""
    h = hashlib.sha256(pd.util.hash_pandas_object(df, index=False).to_numpy().tobytes())
    return h.hexdigest()


def one_hot(df: pd.DataFrame, cols: list[str], max_levels: int = 15, min_count: int = 50) -> pd.DataFrame:
    """One-hot encode string columns, keeping frequent levels and pooling the rest."""
    out = []
    for c in cols:
        s = df[c].astype(str).str.strip().replace({"": "-", "nan": "-"})
        vc = s.value_counts()
        keep = [v for v in vc.index[:max_levels] if vc[v] >= min_count]
        s = s.where(s.isin(keep), "other")
        d = pd.get_dummies(s, prefix=c, prefix_sep="=", dtype=np.float32)
        out.append(d)
    return pd.concat(out, axis=1)


def dedup(df: pd.DataFrame, feats: list[str]) -> tuple[pd.DataFrame, dict]:
    """Remove exact copies: rows with the same feature vector and the same label.

    One copy per (vector, label) is kept. A vector that appears under several labels
    keeps one copy per label (the classes genuinely overlap there); the count of such
    vectors is reported.
    """
    key_x = pd.util.hash_pandas_object(df[feats], index=False)
    key_xy = pd.util.hash_pandas_object(pd.DataFrame({"x": key_x.values, "y": df[LABEL_COL].values}),
                                        index=False)
    first = ~key_xy.duplicated().to_numpy()
    kept = df.loc[first].reset_index(drop=True)
    kx = key_x.to_numpy()[first]
    n_lab = pd.Series(kept[LABEL_COL].values).groupby(kx).nunique()
    multi = n_lab[n_lab > 1]
    is_ben = (kept["family"] == "Benign").to_numpy()
    ben_keys = set(kx[is_ben].tolist())
    att_keys = set(kx[~is_ben].tolist())
    info = {"rows_before": int(len(df)), "duplicate_rows_dropped": int((~first).sum()),
            "rows_after": int(first.sum()),
            "vectors_with_several_labels": int(len(multi)),
            "vectors_labelled_both_benign_and_attack": int(len(ben_keys & att_keys))}
    return kept, info


def cap(df: pd.DataFrame, cap_attack: int, cap_benign: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    keep = []
    for lab, idx in df.groupby(LABEL_COL).indices.items():
        c = cap_benign if df[["family"]].iloc[idx[0], 0] == BENIGN else cap_attack
        keep.append(idx if len(idx) <= c else rng.choice(idx, size=c, replace=False))
    keep = np.sort(np.concatenate(keep))
    return df.iloc[keep].reset_index(drop=True)


def finish(df: pd.DataFrame, name: str, feats_learn: list[str], cap_attack: int, cap_benign: int,
           seed: int, info: dict) -> tuple[pd.DataFrame, dict]:
    num = df[feats_learn + [c for c in ARTEFACT_COLS[name] if c in df.columns and c not in feats_learn]]
    finite = np.isfinite(num.to_numpy(dtype=np.float64)).all(axis=1)
    info["nonfinite_rows_dropped"] = int((~finite).sum())
    df = df.loc[finite].reset_index(drop=True)
    info["label_counts_raw"] = df[LABEL_COL].value_counts().to_dict()
    df, info["dedup"] = dedup(df, feats_learn)
    info["label_counts_dedup"] = df[LABEL_COL].value_counts().to_dict()
    df = cap(df, cap_attack, cap_benign, seed)
    info["label_counts_final"] = df[LABEL_COL].value_counts().to_dict()
    info["family_counts_final"] = df["family"].value_counts().to_dict()
    info["n_features"] = len(feats_learn)
    info["features"] = feats_learn
    info["artefact_cols_excluded"] = ARTEFACT_COLS[name]
    info["rows_final"] = int(len(df))
    info["sha256_final"] = frame_sha256(df)
    return df, info


def build_ciciot2023(raw: pd.DataFrame, cap_attack=10000, cap_benign=50000, seed=2027):
    """``raw`` is the concatenated MERGED_CSV parts (see data.find_csvs/load_raw)."""
    info = {"dataset": "CICIoT2023", "rows_raw": int(len(raw))}
    df = raw.drop(columns=[c for c in REDUNDANT_COLS if c in raw.columns]).copy()
    df["family"] = df[LABEL_COL].map(family_of)
    feats_all = [c for c in df.columns if c not in (LABEL_COL, "family")]
    df[feats_all] = df[feats_all].astype(np.float32)
    feats_learn = [c for c in feats_all if c not in ARTEFACT_COLS["ciciot2023"]]
    return finish(df[feats_all + [LABEL_COL, "family"]], "ciciot2023", feats_learn,
                  cap_attack, cap_benign, seed, info)


def build_toniot(raw: pd.DataFrame, cap_attack=10000, cap_benign=50000, seed=2027):
    """``raw`` is TON_IoT Train_Test_Network.csv."""
    info = {"dataset": "TON_IoT (network)", "rows_raw": int(len(raw)),
            "dropped_identifier_or_text_cols": TON_DROP}
    fam = raw["type"].astype(str).str.strip().str.lower().map(TON_FAMILY)
    assert fam.notna().all(), "unexpected TON_IoT type values"
    num = raw[TON_NUMERIC].replace("-", 0).apply(pd.to_numeric, errors="coerce").astype(np.float32)
    cat_cols = [c for c in raw.columns if c not in TON_DROP + TON_NUMERIC]
    cats = one_hot(raw, cat_cols)
    df = pd.concat([num, cats], axis=1)
    feats_learn = list(df.columns)
    df[LABEL_COL] = fam.values
    df["family"] = fam.values
    info["categorical_cols_one_hot"] = cat_cols
    return finish(df, "toniot", feats_learn, cap_attack, cap_benign, seed, info)


def build_unswnb15(raw: pd.DataFrame, cap_attack=10000, cap_benign=50000, seed=2027):
    """``raw`` is the UNSW-NB15 training-set partition (175,341 records)."""
    info = {"dataset": "UNSW-NB15", "rows_raw": int(len(raw)), "dropped_identifier_cols": ["id"]}
    fam = raw["attack_cat"].astype(str).str.strip().replace({"Normal": BENIGN, "Backdoors": "Backdoor"})
    num_cols = [c for c in raw.columns if c not in UNSW_DROP + UNSW_CATEGORICAL]
    num = raw[num_cols].apply(pd.to_numeric, errors="coerce").astype(np.float32)
    cats = one_hot(raw, UNSW_CATEGORICAL)
    df = pd.concat([num, cats], axis=1)
    feats_learn = [c for c in df.columns if c not in ARTEFACT_COLS["unswnb15"]]
    df[LABEL_COL] = fam.values
    df["family"] = fam.values
    return finish(df, "unswnb15", feats_learn, cap_attack, cap_benign, seed, info)


def learn_features(df: pd.DataFrame, name: str, feature_set: str = "invariant") -> list[str]:
    """Feature columns for learning: all but labels, minus artefacts unless ``full``."""
    feats = [c for c in df.columns if c not in (LABEL_COL, "family")]
    if feature_set == "full":
        return feats
    return [c for c in feats if c not in ARTEFACT_COLS[name]]
