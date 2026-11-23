"""Single-feature leakage probe for a study table.

For every candidate feature (the learning features plus any columns excluded as
artefacts) this script measures how much one column alone reveals:

  auroc_benign_vs_attack   AUROC of the raw value for benign against all attacks
                           (reported as max(A, 1 - A));
  family_macro_f1          macro-F1 over the families (benign included) of a depth-14
                           decision tree that sees only this column, trained on a
                           random half of the table and scored on the other half.

A column that identifies the class almost on its own is a candidate artefact (a
capture-session marker or a by-product of how the data set was built), and is
worth checking by hand before it is used for learning.

Usage:
    python scripts/feature_probe.py --dataset ciciot2023 --out results/ciciot2023/tables/feature_probe.csv
"""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from cotriage.datasets import ARTEFACT_COLS, BENIGN, learn_features  # noqa: E402


def probe(df: pd.DataFrame, name: str, seed: int = 0) -> pd.DataFrame:
    feats = learn_features(df, name, "full")
    y_fam = df["family"].to_numpy()
    y_att = (y_fam != BENIGN).astype(int)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(df))
    tr, te = perm[: len(df) // 2], perm[len(df) // 2:]
    rows = []
    for f in feats:
        x = df[f].to_numpy(np.float64)
        a = roc_auc_score(y_att, x) if np.ptp(x) > 0 else 0.5
        tree = DecisionTreeClassifier(max_depth=14, min_samples_leaf=20, random_state=seed)
        tree.fit(x[tr, None], y_fam[tr])
        f1 = f1_score(y_fam[te], tree.predict(x[te, None]), average="macro")
        rows.append({"feature": f, "excluded_as_artefact": f in ARTEFACT_COLS[name],
                     "auroc_benign_vs_attack": max(a, 1 - a), "family_macro_f1": f1,
                     "n_unique": int(pd.Series(x).nunique())})
    return pd.DataFrame(rows).sort_values("family_macro_f1", ascending=False).reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=sorted(ARTEFACT_COLS))
    ap.add_argument("--study", default=None, help="defaults to data/<dataset>.parquet")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    df = pd.read_parquet(args.study or os.path.join("data", f"{args.dataset}.parquet"))
    tab = probe(df, args.dataset, args.seed)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    tab.to_csv(args.out, index=False)
    kept = tab[~tab["excluded_as_artefact"]]
    summary = {
        "dataset": args.dataset,
        "n_features_probed": int(len(tab)),
        "max_family_macro_f1_kept": float(kept["family_macro_f1"].max()),
        "argmax_family_macro_f1_kept": str(kept.iloc[0]["feature"]),
        "max_auroc_kept": float(kept["auroc_benign_vs_attack"].max()),
        "argmax_auroc_kept": str(kept.sort_values("auroc_benign_vs_attack").iloc[-1]["feature"]),
        "excluded": {r.feature: {"auroc": float(r.auroc_benign_vs_attack), "family_macro_f1": float(r.family_macro_f1)}
                     for r in tab[tab["excluded_as_artefact"]].itertuples()},
    }
    with open(os.path.splitext(args.out)[0] + "_summary.json", "w") as fh:
        json.dump(summary, fh, indent=2)
    print(tab.head(8).to_string(index=False))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
