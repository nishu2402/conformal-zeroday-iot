"""Which known family does COAT assign to unseen flows that it alerts on but
does not flag as novel? (One seed, flood families held out.)

Usage:
    python scripts/unseen_attribution.py --study data/study.parquet --seed 0 \
        --out results/tables/unseen_attribution.csv
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from cotriage.conformal import TailRank, conformal_pvalues  # noqa: E402
from cotriage.data import FAMILIES, LABEL_COL, assign_splits, FEATURE_SETS, feature_columns  # noqa: E402
from cotriage.scores import BenignScaler, ClosedSetLGBM, KNNScore  # noqa: E402
from cotriage.triage import KNOWN, NOVEL, gated, gated_labels  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", default="data/study.parquet")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--held", default="DDoS,DoS,Mirai")
    ap.add_argument("--alpha", type=float, default=0.01)
    ap.add_argument("--beta", type=float, default=0.05)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--out", default="results/tables/unseen_attribution.csv")
    ap.add_argument("--feature-set", default="invariant", choices=FEATURE_SETS)
    args = ap.parse_args()

    study = pd.read_parquet(args.study)
    feats = feature_columns(study, args.feature_set)
    X = study[feats].to_numpy(np.float32)
    fam = study["family"].to_numpy()
    split = assign_splits(study[LABEL_COL].to_numpy(), args.seed)
    benign = fam == "Benign"
    scaler = BenignScaler().fit(X[benign & (split == "fit")])
    Z = scaler.transform(X)
    s_knn = KNNScore(args.k).fit(Z[benign & (split == "fit")]).score(Z)
    a_knn = {f: KNNScore(args.k).fit(Z[(fam == f) & (split == "fit")]).score(Z) for f in FAMILIES}

    rows = []
    for held in args.held.split(","):
        known = fam != held
        fit_m, tune_m = known & (split == "fit"), known & (split == "tune")
        cal_m = known & (split == "cal")
        clf = ClosedSetLGBM(args.seed).fit(X[fit_m], fam[fit_m], X[tune_m], fam[tune_m])
        classes = list(clf.classes_)
        prob = ClosedSetLGBM.softmax(clf.raw(X))
        s_sup = 1.0 - prob[:, classes.index("Benign")]
        tb = benign & (split == "tune")
        s = np.maximum(TailRank(s_sup[tb])(s_sup), TailRank(s_knn[tb])(s_knn))
        p_b = conformal_pvalues(s[benign & cal_m], s)
        attacks = [f for f in FAMILIES if f != held]
        p_att = np.column_stack([conformal_pvalues(a_knn[f][(fam == f) & cal_m], a_knn[f])
                                 for f in attacks])
        prob_att = prob[:, [classes.index(f) for f in attacks]]
        out = gated(p_b, args.alpha, p_att, args.beta)
        lab = np.array(attacks)[gated_labels(p_att, args.beta, prob_att)]
        labels = study[LABEL_COL].to_numpy()
        u = ~known
        for name in ["(all)"] + sorted(np.unique(labels[u]).tolist()):
            m = u if name == "(all)" else (u & (labels == name))
            n = int(m.sum())
            rows.append(dict(seed=args.seed, heldout=held, label=name, assigned="(novel)",
                             share=float((out[m] == NOVEL).sum() / n)))
            rows.append(dict(seed=args.seed, heldout=held, label=name, assigned="(no alert)",
                             share=float((out[m] == 0).sum() / n)))
            for f in attacks:
                rows.append(dict(seed=args.seed, heldout=held, label=name, assigned=f,
                                 share=float(((out[m] == KNOWN) & (lab[m] == f)).sum() / n)))
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    df.to_csv(args.out, index=False)
    piv = df.pivot_table(index=["heldout", "label"], columns="assigned", values="share")
    print(piv.round(3).to_string())


if __name__ == "__main__":
    main()
