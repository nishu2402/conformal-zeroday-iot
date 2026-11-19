"""Build the study dataset from CICIoT2023 MERGED_CSV (Merged01-03).

Usage:
    python scripts/prepare_data.py --data-dir /path/to/MERGED_CSV --out data/study.parquet

Writes the capped study table and a JSON manifest with file hashes, row
counts and class counts so that anyone can check they used the same data.
"""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from cotriage.data import (LABEL_COL, cap_per_label, clean, family_of, find_csvs,  # noqa: E402
                           load_raw, sha256_file)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--merged-ids", default="1,2,3")
    ap.add_argument("--cap", type=int, default=10000, help="max rows per fine-grained attack label")
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--out", default="data/study.parquet")
    args = ap.parse_args()

    ids = tuple(int(i) for i in args.merged_ids.split(","))
    files = find_csvs(args.data_dir, ids)
    manifest = {"files": [{"name": os.path.basename(f), "sha256": sha256_file(f)} for f in files]}

    raw = load_raw(files)
    manifest["raw_rows"] = int(len(raw))
    manifest["raw_label_counts"] = raw[LABEL_COL].value_counts().to_dict()

    df, info = clean(raw)
    manifest["cleaning"] = info

    study = cap_per_label(df, cap=args.cap, seed=args.seed)
    study["family"] = [family_of(l) for l in study[LABEL_COL]]
    manifest["cap_per_label"] = args.cap
    manifest["cap_seed"] = args.seed
    manifest["study_rows"] = int(len(study))
    manifest["study_label_counts"] = study[LABEL_COL].value_counts().to_dict()
    manifest["study_family_counts"] = study["family"].value_counts().to_dict()
    manifest["features"] = [c for c in study.columns if c not in (LABEL_COL, "family")]

    feats = manifest["features"]
    study[feats] = study[feats].astype(np.float32)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    study.to_parquet(args.out, index=False)
    with open(os.path.splitext(args.out)[0] + "_manifest.json", "w") as fh:
        json.dump(manifest, fh, indent=2)
    print(json.dumps({k: manifest[k] for k in ("raw_rows", "cleaning", "study_rows",
                                                "study_family_counts")}, indent=2))


if __name__ == "__main__":
    main()
