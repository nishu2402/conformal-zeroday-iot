"""Inference cost of the proposed triage pipeline on a CPU.

Fits every component once (seed 0, BruteForce held out) and times scoring of
a batch of test flows: LightGBM forward pass, benign kNN search, class-wise
kNN searches and the conformal p-value look-ups.

Usage:
    python scripts/latency.py --study data/study.parquet --out results/tables/latency.json
"""

import argparse
import json
import os
import platform
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from cotriage.conformal import TailRank, conformal_pvalues  # noqa: E402
from cotriage.data import FAMILIES, LABEL_COL, assign_splits, FEATURE_SETS, feature_columns  # noqa: E402
from cotriage.scores import BenignScaler, ClosedSetLGBM, KNNScore  # noqa: E402
from cotriage.triage import gated  # noqa: E402

try:
    import faiss  # type: ignore
except ImportError:  # pragma: no cover
    faiss = None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", default="data/study.parquet")
    ap.add_argument("--held", default="BruteForce")
    ap.add_argument("--batch", type=int, default=20000)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--out", default="results/tables/latency.json")
    ap.add_argument("--feature-set", default="invariant", choices=FEATURE_SETS)
    args = ap.parse_args()

    if faiss is not None:
        faiss.omp_set_num_threads(args.threads)
    study = pd.read_parquet(args.study)
    feats = feature_columns(study, args.feature_set)
    X = study[feats].to_numpy(np.float32)
    fam = study["family"].to_numpy()
    split = assign_splits(study[LABEL_COL].to_numpy(), 0)
    known = fam != args.held
    benign = fam == "Benign"

    scaler = BenignScaler().fit(X[benign & (split == "fit")])
    knn_b = KNNScore(10).fit(scaler.transform(X[benign & (split == "fit")]))
    attacks = [f for f in FAMILIES if f != args.held]
    knn_c = {f: KNNScore(10).fit(scaler.transform(X[(fam == f) & (split == "fit")])) for f in attacks}
    clf = ClosedSetLGBM(0, n_jobs=args.threads).fit(
        X[known & (split == "fit")], fam[known & (split == "fit")],
        X[known & (split == "tune")], fam[known & (split == "tune")])
    b_idx = list(clf.classes_).index("Benign")

    def sup_score(x):
        return 1.0 - ClosedSetLGBM.softmax(clf.raw(x))[:, b_idx]

    tune_b = benign & (split == "tune")
    cal_b = benign & (split == "cal")
    g_sup = TailRank(sup_score(X[tune_b]))
    g_knn = TailRank(knn_b.score(scaler.transform(X[tune_b])))

    def comb(x):
        z = scaler.transform(x)
        return np.maximum(g_sup(sup_score(x)), g_knn(knn_b.score(z))), z

    cal_comb, _ = comb(X[cal_b])
    cal_att = {f: knn_c[f].score(scaler.transform(X[(fam == f) & (split == "cal")])) for f in attacks}

    test_idx = np.flatnonzero((split == "test") | ~known)
    rng = np.random.default_rng(0)
    xb = X[rng.choice(test_idx, size=min(args.batch, len(test_idx)), replace=False)]

    times = {"lightgbm": [], "benign_knn": [], "class_knn": [], "pvalues": [], "total": []}
    for _ in range(args.repeats):
        t0 = time.perf_counter()
        s_sup = sup_score(xb)
        t1 = time.perf_counter()
        z = scaler.transform(xb)
        s_knn = knn_b.score(z)
        t2 = time.perf_counter()
        a = {f: knn_c[f].score(z) for f in attacks}
        t3 = time.perf_counter()
        s = np.maximum(g_sup(s_sup), g_knn(s_knn))
        p_b = conformal_pvalues(cal_comb, s)
        p_att = np.column_stack([conformal_pvalues(cal_att[f], a[f]) for f in attacks])
        gated(p_b, 0.01, p_att, 0.05)
        t4 = time.perf_counter()
        for k, v in zip(times, (t1 - t0, t2 - t1, t3 - t2, t4 - t3, t4 - t0)):
            times[k].append(v)

    n = len(xb)
    res = {k: float(np.median(v)) / n * 1e6 for k, v in times.items()}  # microseconds per flow
    n_ref = None
    if faiss is not None:
        n_ref = int(knn_b.index.ntotal + sum(knn_c[f].index.ntotal for f in attacks))
    res_out = {
        "microseconds_per_flow_median": res,
        "flows_per_second": float(n / np.median(times["total"])),
        "batch": n, "repeats": args.repeats, "threads": args.threads,
        "reference_vectors": n_ref,
        "reference_memory_MB": None if n_ref is None else n_ref * X.shape[1] * 4 / 2**20,
        "lightgbm_trees_per_class": clf.best_iter,
        "cpu": platform.processor() or platform.machine(),
        "cpu_count": os.cpu_count(),
        "python": platform.python_version(),
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(res_out, fh, indent=2)
    print(json.dumps(res_out, indent=2))


if __name__ == "__main__":
    main()
