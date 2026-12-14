"""Inference cost of COAT on one CPU core.

Fits every component once (seed 0, one family held out) and times the scoring of a
batch of test flows through the full COAT path: LightGBM forward pass, benign
standardisation, encoder forward pass, deep kNN search against benign flows,
deep kNN searches against each known family and the conformal p-value look-ups.
Run it on an otherwise idle machine; the paper numbers use one thread.

Usage:
    XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1" \
        python scripts/latency.py --dataset ciciot2023 --out results/ciciot2023/tables/latency.json
"""

import argparse
import json
import os
import platform
import sys
import time

import numpy as np
import pandas as pd


def cpu_model() -> str:
    """CPU model name from /proc/cpuinfo (Linux), so the timing can be tied to its hardware."""
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from cotriage.conformal import TailRank, conformal_pvalues  # noqa: E402
from cotriage.data import LABEL_COL, assign_splits  # noqa: E402
from cotriage.datasets import FAMILY_ORDER, learn_features  # noqa: E402
from cotriage.deep import ContrastiveEncoder, DeepKNN  # noqa: E402
from cotriage.scores import BenignScaler, ClosedSetLGBM  # noqa: E402
from cotriage.triage import gated  # noqa: E402

try:
    import faiss  # type: ignore
except ImportError:  # pragma: no cover
    faiss = None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="ciciot2023", choices=sorted(FAMILY_ORDER))
    ap.add_argument("--study", default=None, help="defaults to data/<dataset>.parquet")
    ap.add_argument("--held", default=None, help="held-out family (default: the last in FAMILY_ORDER)")
    ap.add_argument("--batch", type=int, default=20000)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    if faiss is not None:
        faiss.omp_set_num_threads(args.threads)
    study = pd.read_parquet(args.study or os.path.join("data", f"{args.dataset}.parquet"))
    families = FAMILY_ORDER[args.dataset]
    held = args.held or families[-1]
    feats = learn_features(study, args.dataset)
    X = study[feats].to_numpy(np.float32)
    fam = study["family"].to_numpy()
    split = assign_splits(study[LABEL_COL].to_numpy(), 0)
    known = fam != held
    benign = fam == "Benign"
    fit_m, tune_m, cal_m = known & (split == "fit"), known & (split == "tune"), known & (split == "cal")
    attacks = [f for f in families if f != held]

    scaler = BenignScaler().fit(X[benign & (split == "fit")])
    Z = scaler.transform(X)
    clf = ClosedSetLGBM(0, n_jobs=args.threads).fit(X[fit_m], fam[fit_m], X[tune_m], fam[tune_m])
    b_idx = list(clf.classes_).index("Benign")
    enc = ContrastiveEncoder(seed=0).fit(Z[fit_m], fam[fit_m])
    E = enc.transform(Z)
    knn_b = DeepKNN(args.k).fit(E[benign & (split == "fit")])
    knn_c = {f: DeepKNN(args.k).fit(E[(fam == f) & (split == "fit")]) for f in attacks}

    def sup_score(x):
        return 1.0 - ClosedSetLGBM.softmax(clf.raw(x))[:, b_idx]

    tune_b, cal_b = benign & (split == "tune"), benign & cal_m
    g_sup = TailRank(sup_score(X[tune_b]))
    g_dknn = TailRank(knn_b.score(E[tune_b]))
    cal_gate = np.maximum(g_sup(sup_score(X[cal_b])), g_dknn(knn_b.score(E[cal_b])))
    cal_att = {f: knn_c[f].score(E[(fam == f) & cal_m]) for f in attacks}

    test_idx = np.flatnonzero((split == "test") | ~known)
    rng = np.random.default_rng(0)
    xb = X[rng.choice(test_idx, size=min(args.batch, len(test_idx)), replace=False)]
    enc.transform(scaler.transform(xb[:10]))           # compile outside the timed loop

    keys = ("lightgbm", "encoder", "benign_knn", "class_knn", "pvalues", "total")
    times = {k: [] for k in keys}
    for _ in range(args.repeats):
        t0 = time.perf_counter()
        s_sup = sup_score(xb)
        t1 = time.perf_counter()
        e = enc.transform(scaler.transform(xb))
        t2 = time.perf_counter()
        s_dknn = knn_b.score(e)
        t3 = time.perf_counter()
        a = {f: knn_c[f].score(e) for f in attacks}
        t4 = time.perf_counter()
        s = np.maximum(g_sup(s_sup), g_dknn(s_dknn))
        p_b = conformal_pvalues(cal_gate, s)
        p_att = np.column_stack([conformal_pvalues(cal_att[f], a[f]) for f in attacks])
        gated(p_b, 0.01, p_att, 0.05)
        t5 = time.perf_counter()
        for k, v in zip(keys, (t1 - t0, t2 - t1, t3 - t2, t4 - t3, t5 - t4, t5 - t0)):
            times[k].append(v)

    n = len(xb)
    n_ref = int(knn_b.index.ntotal + sum(knn_c[f].index.ntotal for f in attacks))
    n_params = int(sum(np.asarray(v).size for v in __import__("jax").tree_util.tree_leaves(enc.params)))
    res = {
        "dataset": args.dataset, "held_out": held,
        "microseconds_per_flow_median": {k: float(np.median(v)) / n * 1e6 for k, v in times.items()},
        "flows_per_second": float(n / np.median(times["total"])),
        "batch": n, "repeats": args.repeats, "threads": args.threads,
        "reference_embeddings": n_ref,
        "reference_memory_MB": n_ref * E.shape[1] * 4 / 2**20,
        "encoder_parameters": n_params,
        "lightgbm_trees_per_class": clf.best_iter,
        "cpu": platform.processor() or platform.machine(),
        "cpu_model": cpu_model(),
        "cpu_count": os.cpu_count(),
        "python": platform.python_version(),
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(res, fh, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
