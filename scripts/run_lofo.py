"""Leave-one-family-out (LOFO) evaluation of open-set triage systems.

For every seed and every held-out attack family u:
  * known classes = Benign + the other families of the data set (family labels);
  * all flows of u are unseen at training and calibration time and are only
    used as zero-day test traffic;
  * known flows are split (per fine label) into fit / tune / cal / test.

Outputs in --out (CSV; metrics has one row per seed x held-out family x system x alpha x beta):
  metrics_seed{S}.csv      triage outcomes, plus one "_meta" row per rotation
  auroc_seed{S}.csv        AUROC of every score (benign vs unseen, known vs unseen)
  perlabel_seed{S}.csv     unseen-flow outcomes per fine label at the main operating point
  validity_seed{S}.csv     benign false-alarm rate of every gate vs alpha
  curves_seed{S}.csv       benign false alarms vs unseen alert rate (trade-off curves)
  sensitivity_seed{S}.csv  AUROC of deep kNN and COAT for several neighbourhood sizes k
  timing_seed{S}.csv

Usage:
    python scripts/run_lofo.py --dataset ciciot2023 --seeds 0 1 2 3 4 --out results/ciciot2023/raw
    python scripts/run_lofo.py --dataset ciciot2023 --feature-set full --no-deep --out results/ciciot2023/raw_full

``--feature-set invariant`` (default) drops the columns in
cotriage.datasets.ARTEFACT_COLS (for CICIoT2023, the six window-scaled columns);
``full`` keeps them for comparison.

Stage-1 gates (each calibrated on the same benign calibration flows):
  Sup      LightGBM, 1 - p(benign | x)
  IF, AE   Isolation Forest and autoencoder fitted on benign flows
  kNN      mean distance to the k nearest benign flows in the raw feature space
  DMaha    Mahalanobis distance to the benign mean in the deep embedding
  DkNN     mean cosine distance to the k nearest benign flows in the deep embedding
  CombRaw  max of the tail ranks of Sup and kNN (raw-feature variant of COAT)
  COAT     max of the tail ranks of Sup and DkNN
Stage 2 (attribution) uses label-conditional (Mondrian) conformal p-values for each
known family. Default ("fused"): the kNN distances to the family in the raw feature
space and in the deep embedding are combined by the max of their tail ranks (fitted
on the family's tuning flows) before one Mondrian p-value is computed, so a flow of a
known family is called novel with probability at most beta. Deep-only, raw-only and
softmax attributions are ablations.
Baselines also include MSP and energy thresholds on the LightGBM logits and on the
logits of the deep encoder's classification head.
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy.special import logsumexp, softmax

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from cotriage.conformal import TailRank, conformal_pvalues  # noqa: E402
from cotriage.data import FEATURE_SETS, LABEL_COL, assign_splits  # noqa: E402
from cotriage.datasets import FAMILY_ORDER, learn_features  # noqa: E402
from cotriage.deep import ContrastiveEncoder, DeepKNN, Mahalanobis  # noqa: E402
from cotriage.metrics import auroc, macro_f1, triage_metrics  # noqa: E402
from cotriage.scores import (AEScore, BenignScaler, ClosedSetLGBM, IForestScore,  # noqa: E402
                             KNNScore)
from cotriage.triage import (BENIGN, KNOWN, NOVEL, closed_set, gated,  # noqa: E402
                             gated_labels, threshold_osr)

ALPHAS = [0.001, 0.0025, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2]
CURVE_ALPHAS = np.unique(np.r_[np.logspace(-3.3, np.log10(0.3), 40), ALPHAS])
BETAS = [0.01, 0.05, 0.1]
MAIN_ALPHA, MAIN_BETA = 0.01, 0.05
SENS_KS = [1, 5, 10, 20, 50]         # neighbourhood sizes for the deep kNN sensitivity check
GATES = ["Sup", "IF", "AE", "kNN", "DMaha", "DkNN", "CombRaw", "COAT"]
DEEP_GATES = {"DMaha", "DkNN", "COAT"}


def row_key(fv: np.ndarray) -> np.ndarray:
    """Hashable key per row for exact-duplicate checks."""
    fv = np.ascontiguousarray(fv, dtype=np.float32)
    return fv.view(np.dtype((np.void, fv.dtype.itemsize * fv.shape[1]))).ravel()


def run_seed(study: pd.DataFrame, feats: list, families: list, seed: int, k: int, out_dir: str,
             deep: bool = True, only=None) -> None:
    FAMILIES = families
    gates = [g for g in GATES if deep or g not in DEEP_GATES]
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

    rows, aur, perlab, valid, curves, sens = [], [], [], [], [], []
    for held in (only or FAMILIES):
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
        tune_b = is_benign & (split == "tune")
        s_sup = 1.0 - prob[:, b_idx]
        g_sup = TailRank(s_sup[tune_b])
        g_knn = TailRank(s_knn[tune_b])
        s_combraw = np.maximum(g_sup(np.nan_to_num(s_sup)), g_knn(s_knn))
        gate_scores = {"Sup": s_sup, "IF": s_if, "AE": s_ae, "kNN": s_knn, "CombRaw": s_combraw}

        # Deep supervised-contrastive embedding of the known classes
        enc_loss, t_deep, deep_f1 = np.nan, 0.0, np.nan
        if deep:
            t0 = time.time()
            enc = ContrastiveEncoder(seed=seed).fit(Z[fit_m], fam[fit_m])
            assert list(enc.classes_) == classes
            E, d_logits = enc.embed_and_logits(Z)
            d_prob = softmax(d_logits, axis=1)
            d_msp = d_prob.max(axis=1)                       # deep softmax confidence
            d_neg_e = logsumexp(d_logits, axis=1)            # deep negative energy
            d_pred = d_prob.argmax(axis=1)
            deep_f1 = macro_f1(fam[test_m], np.array(classes)[d_pred[test_m]])
            s_dknn = np.full(len(X), np.nan)
            ks = sorted(set(SENS_KS) | {k})
            multi = DeepKNN(max(ks)).fit(E[is_benign & (split == "fit")]).score_multi(E[ev_idx], ks)
            s_dknn[ev_idx] = multi[k]
            s_dmaha = np.full(len(X), np.nan)
            s_dmaha[ev_idx] = Mahalanobis().fit(E[fit_m], fam[fit_m], "Benign").score(E[ev_idx])
            g_dknn = TailRank(s_dknn[tune_b])
            gate_scores.update(DMaha=s_dmaha, DkNN=s_dknn,
                               COAT=np.maximum(g_sup(np.nan_to_num(s_sup)), g_dknn(np.nan_to_num(s_dknn))))
            # sensitivity of the deep kNN gate and of COAT to the neighbourhood size
            for kk in ks:
                sk = np.full(len(X), np.nan)
                sk[ev_idx] = multi[kk]
                ck = np.maximum(g_sup(np.nan_to_num(s_sup)), TailRank(sk[tune_b])(np.nan_to_num(sk)))
                tb_, tu_ = is_benign & test_m, unknown
                sens.append(dict(seed=seed, heldout=held, k=kk,
                                 auroc_dknn=auroc(sk[tb_], sk[tu_]), auroc_coat=auroc(ck[tb_], ck[tu_])))
            a_deep = {}
            for f in known_attacks:
                a_deep[f] = np.full(len(X), np.nan)
                a_deep[f][ev_idx] = DeepKNN(k).fit(E[(fam == f) & (split == "fit")]).score(E[ev_idx])
            enc_loss = enc.loss_history[-1]
            t_deep = time.time() - t0

        cal_b = is_benign & cal_m
        p_gate = {g: np.full(len(X), np.nan) for g in gates}
        for g in gates:
            p_gate[g][ev_idx] = conformal_pvalues(gate_scores[g][cal_b], gate_scores[g][ev_idx])

        # Stage-2 Mondrian p-values, one column per known attack family
        p_att_knn = np.full((len(X), len(known_attacks)), np.nan)
        p_att_sm = np.full((len(X), len(known_attacks)), np.nan)
        p_att_deep = np.full((len(X), len(known_attacks)), np.nan)
        for j, f in enumerate(known_attacks):
            cal_f = (fam == f) & cal_m
            p_att_knn[ev_idx, j] = conformal_pvalues(a_knn[f][cal_f], a_knn[f][ev_idx])
            a_sm = 1.0 - prob[:, classes.index(f)]
            p_att_sm[ev_idx, j] = conformal_pvalues(a_sm[cal_f], a_sm[ev_idx])
            if deep:
                p_att_deep[ev_idx, j] = conformal_pvalues(a_deep[f][cal_f], a_deep[f][ev_idx])
        if not deep:
            p_att_deep = p_att_knn
        # Default stage 2: for each known family, combine the raw-feature and embedding
        # distances with the max of tail ranks (fitted on the family's tuning flows),
        # then compute one Mondrian p-value, so P(true family rejected) <= beta.
        # (A Bonferroni combination of two p-values would need beta/2, which a family
        # with fewer than 2/beta - 1 calibration flows can never reach.)
        p_att_fused = p_att_knn
        if deep:
            p_att_fused = np.full((len(X), len(known_attacks)), np.nan)
            for j, f in enumerate(known_attacks):
                tune_f, cal_f = (fam == f) & tune_m, (fam == f) & cal_m
                t_raw, t_emb = TailRank(a_knn[f][tune_f]), TailRank(a_deep[f][tune_f])
                comb = np.maximum(t_raw(a_knn[f]), t_emb(np.nan_to_num(a_deep[f])))
                p_att_fused[ev_idx, j] = conformal_pvalues(comb[cal_f], comb[ev_idx])
        attrs = {"fused": p_att_fused, "deep": p_att_deep, "raw": p_att_knn, "sm": p_att_sm}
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

        # Threshold open-set baselines (MSP, energy): reject beta of known cal flows,
        # on the LightGBM logits and on the logits of the deep encoder's head
        osr = [("MSP-OSR", msp, pred), ("Energy-OSR", neg_e, pred)]
        if deep:
            osr += [("DeepMSP-OSR", d_msp, d_pred), ("DeepEnergy-OSR", d_neg_e, d_pred)]
        for beta in BETAS:
            for name, sc, pr in osr:
                tau = np.quantile(sc[cal_m], beta)
                record(name, threshold_osr(sc, tau, pr, b_idx), np.nan, beta, pr)

        # Two-stage conformal triage with different stage-1 gates
        main_gate = "COAT" if deep else "CombRaw"
        ablations = ["deep", "raw", "sm"] if deep else ["sm"]
        for beta in BETAS:
            labs = {}
            for nm, pa in attrs.items():
                labs[nm] = np.full(len(X), -1)
                labs[nm][ev_idx] = np.array(att_idx)[gated_labels(pa[ev_idx], beta, prob_att[ev_idx])]
            for alpha in ALPHAS:
                for g in gates:
                    out = gated(np.nan_to_num(p_gate[g], nan=1.0), alpha,
                                np.nan_to_num(p_att_fused, nan=0.0), beta)
                    record(f"Gate-{g}", out, alpha, beta, labs["fused"])
                for nm in ablations:
                    out = gated(np.nan_to_num(p_gate[main_gate], nan=1.0), alpha,
                                np.nan_to_num(attrs[nm], nan=0.0), beta)
                    record(f"Gate-{main_gate}/{nm}-attr", out, alpha, beta, labs[nm])
                if main_gate != "CombRaw":
                    out = gated(np.nan_to_num(p_gate["CombRaw"], nan=1.0), alpha,
                                np.nan_to_num(p_att_knn, nan=0.0), beta)
                    record("Gate-CombRaw/raw-attr", out, alpha, beta, labs["raw"])

        # Validity of the benign false-alarm guarantee (gate only)
        for g in gates:
            for alpha in ALPHAS:
                valid.append(dict(seed=seed, heldout=held, gate=g, alpha=alpha,
                                  benign_test_fpr=float((p_gate[g][tb] <= alpha).mean()),
                                  n_benign_cal=int(cal_b.sum()), n_benign_test=int(tb.sum())))

        # Trade-off curves: benign false-alarm rate vs share of unseen flows alerted
        for g in gates:
            pb_b, pb_u = p_gate[g][tb], p_gate[g][tu]
            for alpha in CURVE_ALPHAS:
                curves.append(dict(seed=seed, heldout=held, system=f"Gate-{g}", alpha=float(alpha),
                                   benign_fpr=float((pb_b <= alpha).mean()),
                                   zd_alert=float((pb_u <= alpha).mean())))
        for name, o in (("ClosedSet", out_cs), ("ClosedSet-unweighted", out_cs_u)):
            curves.append(dict(seed=seed, heldout=held, system=name, alpha=np.nan,
                               benign_fpr=float((o[tb] != BENIGN).mean()),
                               zd_alert=float((o[tu] != BENIGN).mean())))

        # Threshold-free separability. Stage-2 scores ("Attr-*") use the largest
        # family p-value: a small value means no known family explains the flow.
        aur_scores = {**gate_scores, "1-MSP": 1.0 - msp, "-NegEnergy": -neg_e}
        if deep:
            aur_scores.update({"D-MSP": 1.0 - d_msp, "D-Energy": -d_neg_e})
        for nm, pa in attrs.items():
            if deep or nm in ("raw", "sm"):
                aur_scores[f"Attr-{nm}"] = -np.nanmax(np.nan_to_num(pa, nan=-1.0), axis=1)
        for name, sc in aur_scores.items():
            stage2 = name.startswith("Attr-")
            aur.append(dict(seed=seed, heldout=held, score=name,
                            auroc_benign_vs_unseen=np.nan if stage2 else auroc(sc[tb], sc[tu]),
                            auroc_known_vs_unseen=np.nan if stage2 else auroc(sc[test_m], sc[tu]),
                            auroc_knownattack_vs_unseen=auroc(sc[tk], sc[tu])))

        # Per fine-label outcomes of unseen flows at the main operating point
        main = {
            "ClosedSet": out_cs,
            "ClosedSet-unweighted": out_cs_u,
            "MSP-OSR": threshold_osr(msp, np.quantile(msp[cal_m], MAIN_BETA), pred, b_idx),
            "Energy-OSR": threshold_osr(neg_e, np.quantile(neg_e[cal_m], MAIN_BETA), pred, b_idx),
        }
        if deep:
            main["DeepMSP-OSR"] = threshold_osr(d_msp, np.quantile(d_msp[cal_m], MAIN_BETA), d_pred, b_idx)
        for g in gates:
            main[f"Gate-{g}"] = gated(np.nan_to_num(p_gate[g], nan=1.0), MAIN_ALPHA,
                                      np.nan_to_num(p_att_fused, nan=0.0), MAIN_BETA)
        for nm in ablations:
            main[f"Gate-{main_gate}/{nm}-attr"] = gated(np.nan_to_num(p_gate[main_gate], nan=1.0),
                                                        MAIN_ALPHA, np.nan_to_num(attrs[nm], nan=0.0),
                                                        MAIN_BETA)
        main["Gate-CombRaw/raw-attr"] = gated(np.nan_to_num(p_gate["CombRaw"], nan=1.0), MAIN_ALPHA,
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
                         deep_seconds=t_deep, deep_final_loss=enc_loss, deep_macroF1=deep_f1,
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
    if sens:
        pd.DataFrame(sens).to_csv(os.path.join(out_dir, f"sensitivity_seed{seed}.csv"), index=False)
    pd.DataFrame(timing, columns=["step", "seconds"]).to_csv(
        os.path.join(out_dir, f"timing_seed{seed}.csv"), index=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="ciciot2023", choices=sorted(FAMILY_ORDER))
    ap.add_argument("--study", default=None, help="defaults to data/<dataset>.parquet")
    ap.add_argument("--no-deep", action="store_true", help="skip the deep encoder")
    ap.add_argument("--only", nargs="+", default=None, help="held-out families to run (testing)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--out", default="results/raw")
    ap.add_argument("--feature-set", default="invariant", choices=FEATURE_SETS)
    args = ap.parse_args()
    study = pd.read_parquet(args.study or os.path.join("data", f"{args.dataset}.parquet"))
    feats = learn_features(study, args.dataset, args.feature_set)
    present = set(study["family"].unique())
    families = [f for f in FAMILY_ORDER[args.dataset] if f in present]
    assert present == set(families) | {"Benign"}, f"unexpected families: {present}"
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "run_config.json"), "w") as fh:
        json.dump({"dataset": args.dataset, "feature_set": args.feature_set, "n_features": len(feats),
                   "features": feats, "families": families, "k": args.k, "seeds": args.seeds,
                   "deep": not args.no_deep}, fh, indent=2)
    for s in args.seeds:
        run_seed(study, feats, families, s, args.k, args.out, deep=not args.no_deep, only=args.only)


if __name__ == "__main__":
    main()
