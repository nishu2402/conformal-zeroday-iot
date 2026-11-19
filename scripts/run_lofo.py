"""Leave-one-family-out (LOFO) evaluation of open-set triage systems.

For every seed and every held-out attack family u:
  * known classes = Benign + the six other families (family-level labels);
  * all flows of u are unseen at training and calibration time and are only
    used as zero-day test traffic;
  * known flows are split (per fine label) into fit / tune / cal / test.

Outputs (CSV, one row per seed x held-out family x system x alpha x beta):
  results/raw/metrics_seed{S}.csv
  results/raw/auroc_seed{S}.csv
  results/raw/perlabel_seed{S}.csv   (unseen-flow outcomes per fine label)
  results/raw/validity_seed{S}.csv   (benign false-alarm rate vs alpha)
  results/raw/timing_seed{S}.csv
  results/raw/curves_seed{S}.csv     (benign false alarms vs unseen alert rate)

Usage:
    python scripts/run_lofo.py --study data/study.parquet --seeds 0 1 2 3 4
    python scripts/run_lofo.py --feature-set full --out results/raw_full

``--feature-set invariant`` (default) drops the six window-scaled columns listed in
cotriage.data.WINDOW_SCALED_COLS; ``full`` keeps them for comparison.
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from cotriage.conformal import TailRank, conformal_pvalues  # noqa: E402
from cotriage.data import (FAMILIES, FEATURE_SETS, LABEL_COL, assign_splits,  # noqa: E402
                           feature_columns)
from cotriage.metrics import auroc, macro_f1, triage_metrics  # noqa: E402
from cotriage.scores import (AEScore, BenignScaler, ClosedSetLGBM, IForestScore,  # noqa: E402
                             KNNScore)
from cotriage.triage import (BENIGN, KNOWN, NOVEL, closed_set, gated,  # noqa: E402
                             gated_labels, threshold_osr)

ALPHAS = [0.001, 0.0025, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2]
CURVE_ALPHAS = np.unique(np.r_[np.logspace(-3.3, np.log10(0.3), 40), ALPHAS])
BETAS = [0.01, 0.05, 0.1]
MAIN_ALPHA, MAIN_BETA = 0.01, 0.05
GATES = ["Sup", "IF", "AE", "kNN", "Comb"]


def row_key(fv: np.ndarray) -> np.ndarray:
    """Hashable key per row for exact-duplicate checks."""
    fv = np.ascontiguousarray(fv, dtype=np.float32)
    return fv.view(np.dtype((np.void, fv.dtype.itemsize * fv.shape[1]))).ravel()


def run_seed(study: pd.DataFrame, feats: list, seed: int, k: int, out_dir: str) -> None:
    t_seed = time.time()
    X = study[feats].to_numpy(dtype=np.float32)
    fam = study["family"].to_numpy()
    lab = study[LABEL_COL].to_numpy()
    split = assign_splits(lab, seed)
    is_benign = fam == "Benign"
    timing = []

    # ---- benign-referenced representation and benign-only novelty models ----
    t0 = time.time()
    scaler = BenignScaler().fit(X[is_benign & (split == "fit")])
    Z = scaler.transform(X)
    zb_fit = Z[is_benign & (split == "fit")]
    knn_b = KNNScore(k).fit(zb_fit)
    s_knn = knn_b.score(Z)
    timing.append(("kNN_benign_fit+score_all", time.time() - t0))

    t0 = time.time()
    s_if = IForestScore(seed).fit(zb_fit).score(Z)
    timing.append(("IF_fit+score_all", time.time() - t0))

    t0 = time.time()
    s_ae = AEScore(seed).fit(zb_fit).score(Z)
    timing.append(("AE_fit+score_all", time.time() - t0))

    # ---- class-conditional kNN scores for stage-2 attribution ----
    t0 = time.time()
    a_knn = {}
    for f in FAMILIES:
        ref = Z[(fam == f) & (split == "fit")]
        a_knn[f] = KNNScore(k).fit(ref).score(Z)
    timing.append(("kNN_class_fit+score_all", time.time() - t0))

    benign_fit_keys = set(row_key(X[is_benign & (split == "fit")]).tolist())

    rows, aur, perlab, valid, curves = [], [], [], [], []
    for held in FAMILIES:
        t_rot = time.time()
        known = fam != held
        unknown = ~known
        fit_m = known & (split == "fit")
        tune_m = known & (split == "tune")
        cal_m = known & (split == "cal")
        test_m = known & (split == "test")
        known_attacks = [f for f in FAMILIES if f != held]

        clf = ClosedSetLGBM(seed).fit(X[fit_m], fam[fit_m], X[tune_m], fam[tune_m])
        classes = list(clf.classes_)
        b_idx = classes.index("Benign")
        att_idx = [classes.index(f) for f in known_attacks]

        ev = tune_m | cal_m | test_m | unknown          # rows we need predictions for
        ev_idx = np.flatnonzero(ev)
        raw = np.full((len(X), len(classes)), np.nan)
        t0 = time.time()
        raw[ev_idx] = clf.raw(X[ev_idx])
        t_pred = time.time() - t0
        prob = np.full_like(raw, np.nan)
        prob[ev_idx] = ClosedSetLGBM.softmax(raw[ev_idx])
        pred = np.full(len(X), -1)
        pred[ev_idx] = prob[ev_idx].argmax(axis=1)
        msp = prob.max(axis=1)
        neg_e = np.full(len(X), np.nan)
        neg_e[ev_idx] = ClosedSetLGBM.energy_score(raw[ev_idx])

        # Stage-1 gate scores (larger = less benign-like)
        s_sup = 1.0 - prob[:, b_idx]
        g_sup = TailRank(s_sup[is_benign & (split == "tune")])
        g_knn = TailRank(s_knn[is_benign & (split == "tune")])
        s_comb = np.maximum(g_sup(np.nan_to_num(s_sup)), g_knn(s_knn))
        gate_scores = {"Sup": s_sup, "IF": s_if, "AE": s_ae, "kNN": s_knn, "Comb": s_comb}

        cal_b = is_benign & cal_m
        p_gate = {g: np.full(len(X), np.nan) for g in GATES}
        for g in GATES:
            p_gate[g][ev_idx] = conformal_pvalues(gate_scores[g][cal_b], gate_scores[g][ev_idx])

        # Stage-2 Mondrian p-values, one column per known attack family
        p_att_knn = np.full((len(X), len(known_attacks)), np.nan)
        p_att_sm = np.full((len(X), len(known_attacks)), np.nan)
        for j, f in enumerate(known_attacks):
            cal_f = (fam == f) & cal_m
            p_att_knn[ev_idx, j] = conformal_pvalues(a_knn[f][cal_f], a_knn[f][ev_idx])
            a_sm = 1.0 - prob[:, classes.index(f)]
            p_att_sm[ev_idx, j] = conformal_pvalues(a_sm[cal_f], a_sm[ev_idx])
        prob_att = prob[:, att_idx]

        # Populations
        tb = is_benign & test_m
        tk = (~is_benign) & test_m
        tu = unknown
        y_known = np.array([classes.index(f) if f != held else -1 for f in fam])

        def record(system, outcome, alpha, beta, labels=None):
            lab_ok = None
            if labels is not None:
                lab_ok = labels == y_known
            m = triage_metrics(outcome, tb, tk, tu, lab_ok)
            m.update(seed=seed, heldout=held, system=system, alpha=alpha, beta=beta)
            rows.append(m)
            return m

        # Closed-set baseline (class-weighted, as trained above)
        out_cs = closed_set(pred, b_idx)
        record("ClosedSet", out_cs, np.nan, np.nan, pred)
        cs_f1 = macro_f1(fam[test_m], np.array(classes)[pred[test_m]])

        # Closed-set baseline without class weights (shows the weighting trade-off)
        clf_u = ClosedSetLGBM(seed, class_weight=None).fit(X[fit_m], fam[fit_m], X[tune_m], fam[tune_m])
        pred_u = np.full(len(X), -1)
        pred_u[ev_idx] = clf_u.raw(X[ev_idx]).argmax(axis=1)
        assert list(clf_u.classes_) == classes
        out_cs_u = closed_set(pred_u, b_idx)
        record("ClosedSet-unweighted", out_cs_u, np.nan, np.nan, pred_u)
        cs_u_f1 = macro_f1(fam[test_m], np.array(classes)[pred_u[test_m]])

        # Threshold open-set baselines (MSP, energy): reject beta of known cal flows
        for beta in BETAS:
            for name, sc in (("MSP-OSR", msp), ("Energy-OSR", neg_e)):
                tau = np.quantile(sc[cal_m], beta)
                record(name, threshold_osr(sc, tau, pred, b_idx), np.nan, beta, pred)

        # Two-stage conformal triage with different stage-1 gates
        for beta in BETAS:
            lab_knn = np.full(len(X), -1)
            lab_knn[ev_idx] = np.array(att_idx)[gated_labels(p_att_knn[ev_idx], beta, prob_att[ev_idx])]
            lab_sm = np.full(len(X), -1)
            lab_sm[ev_idx] = np.array(att_idx)[gated_labels(p_att_sm[ev_idx], beta, prob_att[ev_idx])]
            for alpha in ALPHAS:
                for g in GATES:
                    out = gated(np.nan_to_num(p_gate[g], nan=1.0), alpha,
                                np.nan_to_num(p_att_knn, nan=0.0), beta)
                    record(f"Gate-{g}", out, alpha, beta, lab_knn)
                out = gated(np.nan_to_num(p_gate["Comb"], nan=1.0), alpha,
                            np.nan_to_num(p_att_sm, nan=0.0), beta)
                record("Gate-Comb/softmax-attr", out, alpha, beta, lab_sm)

        # Validity of the benign false-alarm guarantee (gate only)
        for g in GATES:
            for alpha in ALPHAS:
                valid.append(dict(seed=seed, heldout=held, gate=g, alpha=alpha,
                                  benign_test_fpr=float((p_gate[g][tb] <= alpha).mean()),
                                  n_benign_cal=int(cal_b.sum()), n_benign_test=int(tb.sum())))

        # Trade-off curves: benign false-alarm rate vs share of unseen flows alerted
        for g in GATES:
            pb_b, pb_u = p_gate[g][tb], p_gate[g][tu]
            for alpha in CURVE_ALPHAS:
                curves.append(dict(seed=seed, heldout=held, system=f"Gate-{g}", alpha=float(alpha),
                                   benign_fpr=float((pb_b <= alpha).mean()),
                                   zd_alert=float((pb_u <= alpha).mean())))
        for name, o in (("ClosedSet", out_cs), ("ClosedSet-unweighted", out_cs_u)):
            curves.append(dict(seed=seed, heldout=held, system=name, alpha=np.nan,
                               benign_fpr=float((o[tb] != BENIGN).mean()),
                               zd_alert=float((o[tu] != BENIGN).mean())))

        # Threshold-free separability
        aur_scores = {**gate_scores, "1-MSP": 1.0 - msp, "-NegEnergy": -neg_e}
        for name, sc in aur_scores.items():
            aur.append(dict(seed=seed, heldout=held, score=name,
                            auroc_benign_vs_unseen=auroc(sc[tb], sc[tu]),
                            auroc_known_vs_unseen=auroc(sc[test_m], sc[tu])))

        # Per fine-label outcomes of unseen flows at the main operating point
        main = {
            "ClosedSet": out_cs,
            "ClosedSet-unweighted": out_cs_u,
            "MSP-OSR": threshold_osr(msp, np.quantile(msp[cal_m], MAIN_BETA), pred, b_idx),
            "Energy-OSR": threshold_osr(neg_e, np.quantile(neg_e[cal_m], MAIN_BETA), pred, b_idx),
        }
        for g in GATES:
            main[f"Gate-{g}"] = gated(np.nan_to_num(p_gate[g], nan=1.0), MAIN_ALPHA,
                                      np.nan_to_num(p_att_knn, nan=0.0), MAIN_BETA)
        unk_keys = row_key(X[tu])
        dup_benign = np.array([kk in benign_fit_keys for kk in unk_keys.tolist()])
        for fl in np.unique(lab[tu]):
            sel = lab[tu] == fl
            for sysname, out in main.items():
                ou = out[tu][sel]
                perlab.append(dict(seed=seed, heldout=held, label=fl, system=sysname,
                                   n=int(sel.sum()), silent=float((ou == BENIGN).mean()),
                                   misattr=float((ou == KNOWN).mean()),
                                   novel=float((ou == NOVEL).mean()),
                                   dup_in_benign_fit=float(dup_benign[sel].mean())))

        rows.append(dict(seed=seed, heldout=held, system="_meta", closedset_macroF1=cs_f1,
                         closedset_unweighted_macroF1=cs_u_f1,
                         lgbm_best_iter=clf.best_iter, n_unseen=int(tu.sum()),
                         n_test_known=int(test_m.sum()), n_cal_benign=int(cal_b.sum()),
                         unseen_dup_in_benign_fit=float(dup_benign.mean()),
                         predict_seconds=t_pred, n_predicted=int(len(ev_idx)),
                         rotation_seconds=time.time() - t_rot))
        print(f"seed {seed} held-out {held:10s} macroF1={cs_f1:.4f} "
              f"iters={clf.best_iter} {time.time() - t_rot:.1f}s", flush=True)

    timing.append(("seed_total", time.time() - t_seed))
    os.makedirs(out_dir, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, f"metrics_seed{seed}.csv"), index=False)
    pd.DataFrame(aur).to_csv(os.path.join(out_dir, f"auroc_seed{seed}.csv"), index=False)
    pd.DataFrame(perlab).to_csv(os.path.join(out_dir, f"perlabel_seed{seed}.csv"), index=False)
    pd.DataFrame(valid).to_csv(os.path.join(out_dir, f"validity_seed{seed}.csv"), index=False)
    pd.DataFrame(curves).to_csv(os.path.join(out_dir, f"curves_seed{seed}.csv"), index=False)
    pd.DataFrame(timing, columns=["step", "seconds"]).to_csv(
        os.path.join(out_dir, f"timing_seed{seed}.csv"), index=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", default="data/study.parquet")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--out", default="results/raw")
    ap.add_argument("--feature-set", default="invariant", choices=FEATURE_SETS)
    args = ap.parse_args()
    study = pd.read_parquet(args.study)
    feats = feature_columns(study, args.feature_set)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "run_config.json"), "w") as fh:
        json.dump({"feature_set": args.feature_set, "n_features": len(feats), "features": feats,
                   "k": args.k, "seeds": args.seeds}, fh, indent=2)
    for s in args.seeds:
        run_seed(study, feats, s, args.k, args.out)


if __name__ == "__main__":
    main()
