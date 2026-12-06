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
  confusion_seed{S}.csv    known family given to unseen flows that COAT alerts with a known label
  perclass_seed{S}.csv     closed-set precision, recall and F1 per known class (LightGBM, encoder head)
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
on the family's tuning flows) before one Mondrian p-value is computed. The p-value of
family a is calibrated only on the calibration flows of family a that pass Stage 1 at
the same gate and alpha, so for a flow of a known family that Stage 1 alerts on,
P(called novel | alerted) <= beta. Deep-only, raw-only and softmax attributions are
ablations.
Baselines also include MSP and energy thresholds on the LightGBM logits and on the
logits of the deep encoder's classification head, and ODIN, ReAct and OpenMax scores
on the encoder. A second encoder trained with cross-entropy only (no supervised
contrastive term) measures what the contrastive loss adds.
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy.special import logsumexp, softmax
from sklearn.metrics import precision_recall_fscore_support

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from cotriage.conformal import TailRank, conformal_pvalues  # noqa: E402
from cotriage.data import FEATURE_SETS, LABEL_COL, assign_splits  # noqa: E402
from cotriage.datasets import FAMILY_ORDER, learn_features  # noqa: E402
from cotriage.deep import ContrastiveEncoder, DeepKNN, Mahalanobis  # noqa: E402
from cotriage.metrics import auroc, macro_f1, triage_metrics  # noqa: E402
from cotriage.ood import OpenMax, react_energy  # noqa: E402
from cotriage.scores import (AEScore, BenignScaler, ClosedSetLGBM, IForestScore,  # noqa: E402
                             KNNScore)
from cotriage.triage import (BENIGN, KNOWN, NOVEL, closed_set, gated,  # noqa: E402
                             gated_labels, threshold_osr)

ALPHAS = [0.001, 0.0025, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2]
CURVE_ALPHAS = np.unique(np.r_[np.logspace(-3.3, np.log10(0.3), 40), ALPHAS])
BETAS = [0.01, 0.02, 0.05, 0.1, 0.2]
MAIN_ALPHA, MAIN_BETA = 0.01, 0.05
SENS_KS = [1, 5, 10, 20, 50]         # neighbourhood sizes for the deep kNN sensitivity check
GATES = ["Sup", "IF", "AE", "kNN", "DMaha", "DkNN", "CombRaw", "COAT"]
DEEP_GATES = {"DMaha", "DkNN", "COAT"}


def row_key(fv: np.ndarray) -> np.ndarray:
    """Hashable key per row for exact-duplicate checks."""
    fv = np.ascontiguousarray(fv, dtype=np.float32)
    return fv.view(np.dtype((np.void, fv.dtype.itemsize * fv.shape[1]))).ravel()


def run_seed(study: pd.DataFrame, feats: list, families: list, seed: int, k: int, out_dir: str,
             deep: bool = True, only=None, ce: bool = True) -> None:
    """ce: also train the cross-entropy-only encoder (the supervised-contrastive ablation)."""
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

    rows, aur, perlab, valid, curves, sens, confusion, perclass = [], [], [], [], [], [], [], []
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
        t_ood, t_ce, eps = 0.0, 0.0, np.nan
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

            # Out-of-distribution baselines on the same encoder: ODIN, ReAct, OpenMax
            t0 = time.time()
            z_raw, _ = enc.raw_embed_and_logits(Z)
            w_head, b_head = enc.head_weights()
            s_react = np.full(len(X), np.nan)
            s_react[ev_idx], _ = react_energy(z_raw[fit_m], z_raw[ev_idx], w_head, b_head)
            eps = enc.odin_select_eps(Z[tune_m], seed=seed)
            d_odin = np.full(len(X), np.nan)
            d_odin[ev_idx] = enc.odin_scores(Z[ev_idx], eps=eps)
            y_fit = np.array([classes.index(c) for c in fam[fit_m]])
            om = OpenMax().fit(d_logits[fit_m], y_fit)
            s_openmax = np.full(len(X), np.nan)
            s_openmax[ev_idx] = om.unknown_prob(d_logits[ev_idx])
            t_ood = time.time() - t0

        ce_on = deep and ce
        if ce_on:
            # Ablation: the same encoder trained with cross-entropy only (lambda = 0)
            t0 = time.time()
            enc_ce = ContrastiveEncoder(seed=seed, lam=0.0).fit(Z[fit_m], fam[fit_m])
            E_ce, _ = enc_ce.embed_and_logits(Z)
            s_dknn_ce = np.full(len(X), np.nan)
            s_dknn_ce[ev_idx] = DeepKNN(k).fit(E_ce[is_benign & (split == "fit")]).score(E_ce[ev_idx])
            s_coat_ce = np.maximum(g_sup(np.nan_to_num(s_sup)),
                                   TailRank(s_dknn_ce[tune_b])(np.nan_to_num(s_dknn_ce)))
            a_deep_ce = {}
            for f in known_attacks:
                a_deep_ce[f] = np.full(len(X), np.nan)
                a_deep_ce[f][ev_idx] = DeepKNN(k).fit(E_ce[(fam == f) & (split == "fit")]).score(E_ce[ev_idx])
            t_ce = time.time() - t0

        cal_b = is_benign & cal_m
        p_gate = {g: np.full(len(X), np.nan) for g in gates}
        for g in gates:
            p_gate[g][ev_idx] = conformal_pvalues(gate_scores[g][cal_b], gate_scores[g][ev_idx])

        # Stage-2 nonconformity scores per known family (larger = less like that family).
        # "fused": raw-feature and embedding kNN distances joined by the max of their tail
        # ranks, fitted on the family's tuning flows. (A Bonferroni merge of two p-values
        # would need beta/2, which a family with fewer than 2/beta - 1 calibration flows
        # can never reach.)
        s2 = {"raw": a_knn, "sm": {f: 1.0 - prob[:, classes.index(f)] for f in known_attacks}}
        if deep:
            s2["deep"] = a_deep
            fused = {}
            for f in known_attacks:
                tune_f = (fam == f) & tune_m
                fused[f] = np.maximum(TailRank(a_knn[f][tune_f])(a_knn[f]),
                                      TailRank(a_deep[f][tune_f])(np.nan_to_num(a_deep[f])))
            s2["fused"] = fused
            if ce_on:
                s2["deep-ce"] = a_deep_ce
                s2["fused-ce"] = {f: np.maximum(TailRank(a_knn[f][(fam == f) & tune_m])(a_knn[f]),
                                                TailRank(a_deep_ce[f][(fam == f) & tune_m])(
                                                    np.nan_to_num(a_deep_ce[f]))) for f in known_attacks}
        else:
            s2["fused"] = a_knn

        def stage2_p(view: str, alert: np.ndarray) -> np.ndarray:
            """Mondrian p-values of every known family, calibrated only on the calibration
            flows of that family that pass Stage 1 (alert: boolean mask over all rows), so
            the bound on known attacks called novel holds for alerted flows."""
            P = np.ones((len(X), len(known_attacks)))
            for j, f in enumerate(known_attacks):
                cal_f = (fam == f) & cal_m & alert
                if cal_f.any():
                    P[ev_idx, j] = conformal_pvalues(s2[view][f][cal_f], s2[view][f][ev_idx])
            return P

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

        # Threshold open-set baselines: reject beta of known cal flows by an in-distribution
        # score (larger = more in distribution), labels from the matching classifier
        osr = [("MSP-OSR", msp, pred), ("Energy-OSR", neg_e, pred)]
        if deep:
            osr += [("DeepMSP-OSR", d_msp, d_pred), ("DeepEnergy-OSR", d_neg_e, d_pred),
                    ("ODIN-OSR", d_odin, d_pred), ("ReAct-OSR", -s_react, d_pred),
                    ("OpenMax-OSR", -s_openmax, d_pred)]
        for beta in BETAS:
            for name, sc, pr in osr:
                tau = np.quantile(sc[cal_m], beta)
                record(name, threshold_osr(sc, tau, pr, b_idx), np.nan, beta, pr)

        # Two-stage conformal triage with different stage-1 gates; Stage 2 is recalibrated
        # on the gated calibration flows for every gate and alpha
        main_gate = "COAT" if deep else "CombRaw"
        ablations = ["deep", "raw", "sm"] if deep else ["sm"]
        combos = [(f"Gate-{g}", g, "fused") for g in gates]
        combos += [(f"Gate-{main_gate}/{nm}-attr", main_gate, nm) for nm in ablations]
        if main_gate != "CombRaw":
            combos.append(("Gate-CombRaw/raw-attr", "CombRaw", "raw"))
        if ce_on:
            combos.append(("Gate-COAT/fused-ce-attr", "COAT", "fused-ce"))
        main_P = {}
        for alpha in ALPHAS:
            for name, g, view in combos:
                pg = np.nan_to_num(p_gate[g], nan=1.0)
                P = stage2_p(view, pg <= alpha)
                if alpha == MAIN_ALPHA:
                    main_P[name] = (pg, P)
                for beta in BETAS:
                    labs = np.full(len(X), -1)
                    labs[ev_idx] = np.array(att_idx)[gated_labels(P[ev_idx], beta, prob_att[ev_idx])]
                    record(name, gated(pg, alpha, P, beta), alpha, beta, labs)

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
        curves.append(dict(seed=seed, heldout=held, system="ClosedSet", alpha=np.nan,
                           benign_fpr=float((out_cs[tb] != BENIGN).mean()),
                           zd_alert=float((out_cs[tu] != BENIGN).mean())))
        if ce_on:     # Stage-1 alert curves of the cross-entropy-only ablation
            for nm, sc in (("DkNN-CE", s_dknn_ce), ("COAT-CE", s_coat_ce)):
                pv = np.full(len(X), np.nan)
                pv[ev_idx] = conformal_pvalues(sc[cal_b], sc[ev_idx])
                for alpha in CURVE_ALPHAS:
                    curves.append(dict(seed=seed, heldout=held, system=f"Gate-{nm}", alpha=float(alpha),
                                       benign_fpr=float((pv[tb] <= alpha).mean()),
                                       zd_alert=float((pv[tu] <= alpha).mean())))

        # Threshold-free separability of the Stage-1 scores (larger = more anomalous)
        aur_scores = {**gate_scores, "1-MSP": 1.0 - msp, "-NegEnergy": -neg_e}
        if deep:
            aur_scores.update({"D-MSP": 1.0 - d_msp, "D-Energy": -d_neg_e, "D-ODIN": 1.0 - d_odin,
                               "D-ReAct": s_react, "D-OpenMax": s_openmax})
        if ce_on:
            aur_scores.update({"DkNN-CE": s_dknn_ce, "COAT-CE": s_coat_ce})
        for name, sc in aur_scores.items():
            aur.append(dict(seed=seed, heldout=held, score=name,
                            auroc_benign_vs_unseen=auroc(sc[tb], sc[tu]),
                            auroc_known_vs_unseen=auroc(sc[test_m], sc[tu]),
                            auroc_knownattack_vs_unseen=auroc(sc[tk], sc[tu])))
        # Stage 2 alone, on the flows that Stage 1 alerts on at the main operating point:
        # known attacks against unseen flows, scored by the largest family p-value (a small
        # value means no known family explains the flow)
        alert_main = np.nan_to_num(p_gate[main_gate], nan=1.0) <= MAIN_ALPHA
        ka, ua = tk & alert_main, tu & alert_main
        views = ["fused", "deep", "raw", "sm"] if deep else ["fused", "raw", "sm"]
        if ce_on:
            views += ["fused-ce", "deep-ce"]
        for view in views:
            sc = -stage2_p(view, alert_main).max(axis=1)
            aur.append(dict(seed=seed, heldout=held, score=f"Attr-{view}",
                            auroc_benign_vs_unseen=np.nan, auroc_known_vs_unseen=np.nan,
                            auroc_knownattack_vs_unseen=auroc(sc[ka], sc[ua]) if ka.any() and ua.any()
                            else np.nan, n_known_alerted=int(ka.sum()), n_unseen_alerted=int(ua.sum())))

        # Per fine-label outcomes of unseen flows at the main operating point
        main = {"ClosedSet": out_cs}
        for name, sc, pr in osr:
            main[name] = threshold_osr(sc, np.quantile(sc[cal_m], MAIN_BETA), pr, b_idx)
        for name, (pg, P) in main_P.items():
            main[name] = gated(pg, MAIN_ALPHA, P, MAIN_BETA)

        # Which known family COAT gives to the unseen flows it alerts with a known label
        pg, P = main_P[f"Gate-{main_gate}"]
        lab_main = np.full(len(X), -1)
        lab_main[ev_idx] = np.array(att_idx)[gated_labels(P[ev_idx], MAIN_BETA, prob_att[ev_idx])]
        mis = tu & (main[f"Gate-{main_gate}"] == KNOWN)
        for ci in np.unique(lab_main[mis]):
            confusion.append(dict(seed=seed, heldout=held, assigned=classes[ci],
                                  share_of_unseen=float((lab_main[mis] == ci).sum() / tu.sum())))

        # Closed-set precision, recall and F1 per known class on the known test flows
        for model, pr in (("LightGBM", pred), ("Encoder", d_pred if deep else None)):
            if pr is None:
                continue
            P_, R_, F_, N_ = precision_recall_fscore_support(
                fam[test_m], np.array(classes)[pr[test_m]], labels=classes, zero_division=0)
            for c, a_, r_, f_, n_ in zip(classes, P_, R_, F_, N_):
                perclass.append(dict(seed=seed, heldout=held, model=model, cls=c, precision=a_,
                                     recall=r_, f1=f_, support=int(n_)))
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
                         ood_seconds=t_ood, ce_seconds=t_ce, odin_eps=eps,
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
    pd.DataFrame(confusion, columns=["seed", "heldout", "assigned", "share_of_unseen"]).to_csv(
        os.path.join(out_dir, f"confusion_seed{seed}.csv"), index=False)
    pd.DataFrame(perclass).to_csv(os.path.join(out_dir, f"perclass_seed{seed}.csv"), index=False)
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
    ap.add_argument("--ce-seeds", type=int, nargs="*", default=[0, 1],
                    help="seeds that also train the cross-entropy-only encoder (ablation)")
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
                   "deep": not args.no_deep, "ce_seeds": args.ce_seeds}, fh, indent=2)
    for s in args.seeds:
        run_seed(study, feats, families, s, args.k, args.out, deep=not args.no_deep, only=args.only,
                 ce=s in args.ce_seeds)


if __name__ == "__main__":
    main()
