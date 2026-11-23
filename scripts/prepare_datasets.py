"""Build the leakage-controlled study tables for CICIoT2023, TON_IoT and UNSW-NB15.

Usage:
    python scripts/prepare_datasets.py --dataset ciciot2023 --raw /path/to/MERGED_CSV
    python scripts/prepare_datasets.py --dataset toniot --raw /path/to/Train_Test_Network.csv
    python scripts/prepare_datasets.py --dataset unswnb15 --raw /path/to/UNSW_NB15_training-set.csv

Writes data/<dataset>.parquet and data/<dataset>_manifest.json (source hashes, rows
removed at each step, final label counts, and the single-feature AUROC of every
column between benign and attack flows, used to screen for construction artefacts).
"""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from cotriage.data import find_csvs, load_raw, sha256_file  # noqa: E402
from cotriage.datasets import (BENIGN, build_ciciot2023, build_toniot,  # noqa: E402
                               build_unswnb15)


def single_feature_auroc(df: pd.DataFrame) -> dict:
    y = (df["family"] != BENIGN).to_numpy()
    out = {}
    for c in df.columns:
        if c in ("Label", "family"):
            continue
        x = df[c].to_numpy(dtype=np.float64)
        if np.nanstd(x) == 0:
            continue
        a = roc_auc_score(y, x)
        out[c] = round(float(max(a, 1 - a)), 4)
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["ciciot2023", "toniot", "unswnb15"])
    ap.add_argument("--raw", required=True)
    ap.add_argument("--cap-attack", type=int, default=10000)
    ap.add_argument("--cap-benign", type=int, default=50000)
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--out-dir", default="data")
    args = ap.parse_args()

    if args.dataset == "ciciot2023":
        files = find_csvs(args.raw)
        raw = load_raw(files)
        sources = {os.path.basename(f): sha256_file(f) for f in files}
        df, info = build_ciciot2023(raw, args.cap_attack, args.cap_benign, args.seed)
    elif args.dataset == "toniot":
        raw = pd.read_csv(args.raw, low_memory=False)
        sources = {os.path.basename(args.raw): sha256_file(args.raw)}
        df, info = build_toniot(raw, args.cap_attack, args.cap_benign, args.seed)
    else:
        raw = pd.read_csv(args.raw, low_memory=False)
        sources = {os.path.basename(args.raw): sha256_file(args.raw)}
        df, info = build_unswnb15(raw, args.cap_attack, args.cap_benign, args.seed)

    info["sources_sha256"] = sources
    info["caps"] = {"attack_label": args.cap_attack, "benign": args.cap_benign, "seed": args.seed}
    info["single_feature_auroc_benign_vs_attack"] = single_feature_auroc(df)
    os.makedirs(args.out_dir, exist_ok=True)
    df.to_parquet(os.path.join(args.out_dir, f"{args.dataset}.parquet"), index=False)
    with open(os.path.join(args.out_dir, f"{args.dataset}_manifest.json"), "w") as fh:
        json.dump(info, fh, indent=2, default=str)
    top = list(info["single_feature_auroc_benign_vs_attack"].items())[:6]
    print(f"{args.dataset}: raw {info['rows_raw']:,} -> final {info['rows_final']:,} rows, "
          f"{info['n_features']} features; dedup {info['dedup']}; top single-feature AUROC {top}")


if __name__ == "__main__":
    main()
