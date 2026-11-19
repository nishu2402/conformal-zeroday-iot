"""Loading, cleaning and splitting CICIoT2023 (MERGED_CSV release).

The study uses the official MERGED_CSV files Merged01.csv, Merged02.csv and
Merged03.csv. The loader accepts either the original files or copies that were
split into several parts (for example ``Splited_Merged01_part1.csv``).
"""

from __future__ import annotations

import glob
import hashlib
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd

LABEL_COL = "Label"

# Columns that are exact copies of another column in MERGED_CSV
# (verified on Merged01-03: IPv == LLC and AVG == Tot size for every row).
REDUNDANT_COLS = ["LLC", "Tot size"]

# Seven attack categories defined by the dataset authors (Neto et al., 2023).
FAMILY_OF = {
    "BENIGN": "Benign",
    "DICTIONARYBRUTEFORCE": "BruteForce",
    "MITM-ARPSPOOFING": "Spoofing",
    "DNS_SPOOFING": "Spoofing",
    "VULNERABILITYSCAN": "Recon",
    "BROWSERHIJACKING": "Web",
    "COMMANDINJECTION": "Web",
    "SQLINJECTION": "Web",
    "XSS": "Web",
    "BACKDOOR_MALWARE": "Web",
    "UPLOADING_ATTACK": "Web",
}
PREFIX_FAMILY = [("DDOS-", "DDoS"), ("DOS-", "DoS"), ("MIRAI-", "Mirai"), ("RECON-", "Recon")]

FAMILIES = ["DDoS", "DoS", "Mirai", "Recon", "Spoofing", "Web", "BruteForce"]
SPLITS = ("fit", "tune", "cal", "test")

# Columns that scale with the number of packets in the extraction window.
# In MERGED_CSV the window holds 100 packets for DDoS, DoS and Mirai flows and
# at most 10 packets for every other flow. ``Number`` is the window length,
# ``Tot sum`` equals ``AVG * Number`` and each ``*_count`` equals
# ``*_flag_number * Number`` (checked row by row by
# scripts/check_window_features.py). They add no information beyond the window
# length, which a deployed sensor would fix, so the main protocol drops them.
WINDOW_SCALED_COLS = ["Number", "Tot sum", "ack_count", "syn_count", "fin_count", "rst_count"]
FEATURE_SETS = ("invariant", "full")


def feature_columns(df: pd.DataFrame, feature_set: str = "invariant") -> list[str]:
    """Feature columns of a study table.

    ``invariant`` (default) drops the window-scaled columns; ``full`` keeps them.
    """
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"feature_set must be one of {FEATURE_SETS}, got {feature_set!r}")
    feats = [c for c in df.columns if c not in (LABEL_COL, "family")]
    if feature_set == "invariant":
        feats = [c for c in feats if c not in WINDOW_SCALED_COLS]
    return feats


def family_of(label: str) -> str:
    label = label.strip().upper()
    if label in FAMILY_OF:
        return FAMILY_OF[label]
    for prefix, fam in PREFIX_FAMILY:
        if label.startswith(prefix):
            return fam
    raise KeyError(f"Unknown CICIoT2023 label: {label}")


def sha256_file(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def find_csvs(data_dir: str, merged_ids=(1, 2, 3)) -> list[str]:
    """Return the CSV files for the requested MERGED_CSV ids (original or split)."""
    files: list[str] = []
    for i in merged_ids:
        tag = f"Merged{i:02d}"
        original = os.path.join(data_dir, f"{tag}.csv")
        if os.path.exists(original):
            files.append(original)
            continue
        parts = sorted(glob.glob(os.path.join(data_dir, f"*{tag}_part*.csv")))
        if not parts:
            raise FileNotFoundError(f"No file for {tag} in {data_dir}")
        files.extend(parts)
    return files


def load_raw(files: list[str]) -> pd.DataFrame:
    frames = [pd.read_csv(f) for f in files]
    df = pd.concat(frames, ignore_index=True)
    df[LABEL_COL] = df[LABEL_COL].astype(str).str.strip().str.upper()
    return df


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Drop redundant columns and rows with missing or infinite values."""
    info = {"rows_in": int(len(df))}
    feats = [c for c in df.columns if c != LABEL_COL]
    x = df[feats].to_numpy(dtype=np.float64)
    finite = np.isfinite(x).all(axis=1)
    info["rows_nonfinite_dropped"] = int((~finite).sum())
    df = df.loc[finite].reset_index(drop=True)
    drop = [c for c in REDUNDANT_COLS if c in df.columns]
    df = df.drop(columns=drop)
    info["redundant_cols_dropped"] = drop
    info["rows_out"] = int(len(df))
    return df, info


def cap_per_label(df: pd.DataFrame, cap: int, seed: int) -> pd.DataFrame:
    """Keep at most ``cap`` rows of each fine-grained label (benign is never capped)."""
    rng = np.random.default_rng(seed)
    keep = []
    for label, idx in df.groupby(LABEL_COL).indices.items():
        idx = np.asarray(idx)
        if label != "BENIGN" and len(idx) > cap:
            idx = rng.choice(idx, size=cap, replace=False)
        keep.append(np.sort(idx))
    keep = np.sort(np.concatenate(keep))
    return df.iloc[keep].reset_index(drop=True)


@dataclass
class Study:
    X: np.ndarray            # float32 [n, d]
    label: np.ndarray        # fine-grained label (str)
    family: np.ndarray       # family name (str)
    feature_names: list


def to_study(df: pd.DataFrame) -> Study:
    feats = [c for c in df.columns if c != LABEL_COL]
    labels = df[LABEL_COL].to_numpy()
    fam = np.array([family_of(l) for l in labels])
    return Study(df[feats].to_numpy(dtype=np.float32), labels, fam, feats)


def assign_splits(label: np.ndarray, seed: int, fractions=(0.5, 0.1, 0.2, 0.2)) -> np.ndarray:
    """Stratified (per fine label) assignment of every row to fit/tune/cal/test.

    The assignment depends only on the seed, so benign rows fall in the same
    split for every held-out family. This makes rotations directly comparable.
    """
    assert abs(sum(fractions) - 1.0) < 1e-9
    rng = np.random.default_rng(seed)
    out = np.empty(len(label), dtype=object)
    cuts = np.cumsum(fractions)[:-1]
    for lab in np.unique(label):
        idx = np.flatnonzero(label == lab)
        idx = idx[rng.permutation(len(idx))]
        bounds = np.round(cuts * len(idx)).astype(int)
        for name, part in zip(SPLITS, np.split(idx, bounds)):
            out[part] = name
    return out
