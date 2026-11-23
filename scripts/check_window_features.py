"""Check which CICIoT2023 columns encode the packet window used during extraction.

In the MERGED_CSV release every row summarises a window of packets. The window is
100 packets long for the DDoS, DoS and Mirai captures and at most 10 packets long
for all other captures. This script measures that split and checks, row by row,
that the six columns in cotriage.data.WINDOW_SCALED_COLS are the window length or
a window-independent column multiplied by it.

Usage:
    python scripts/check_window_features.py --study data/ciciot2023.parquet \
        --out results/ciciot2023/tables/window_check.json
"""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from cotriage.data import WINDOW_SCALED_COLS  # noqa: E402

FLOODS = ["DDoS", "DoS", "Mirai"]
PAIRS = [("ack_count", "ack_flag_number"), ("syn_count", "syn_flag_number"),
         ("fin_count", "fin_flag_number"), ("rst_count", "rst_flag_number")]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", default="data/ciciot2023.parquet")
    ap.add_argument("--out", default="results/ciciot2023/tables/window_check.json")
    args = ap.parse_args()
    df = pd.read_parquet(args.study)
    n = df["Number"].to_numpy(np.float64)
    flood = df["family"].isin(FLOODS).to_numpy()

    out = {"rows": int(len(df)), "window_scaled_cols": WINDOW_SCALED_COLS}
    out["share_number_100_by_flood_family"] = {
        f: float((df.loc[df.family == f, "Number"] == 100).mean()) for f in FLOODS}
    out["min_share_number_100_floods"] = min(out["share_number_100_by_flood_family"].values())
    out["max_number_other_families"] = float(n[~flood].max())
    out["share_number_10_other_families"] = float((n[~flood] == 10).mean())
    out["min_number_floods"] = float(n[flood].min())

    tot = df["Tot sum"].to_numpy(np.float64)
    avg = df["AVG"].to_numpy(np.float64)
    rel = np.abs(tot - avg * n) / np.maximum(np.abs(tot), 1.0)
    out["tot_sum_eq_avg_times_number_max_rel_err"] = float(rel.max())
    out["count_eq_flag_times_number_max_abs_err"] = {
        c: float(np.abs(df[c].to_numpy(np.float64) - df[f].to_numpy(np.float64) * n).max())
        for c, f in PAIRS}
    # the identities hold to float32 rounding (the CSV stores rounded values)
    out["identities_hold"] = bool(rel.max() < 1e-3 and
                                  max(out["count_eq_flag_times_number_max_abs_err"].values()) < 0.05)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
