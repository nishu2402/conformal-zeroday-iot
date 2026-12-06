"""Aggregate the per-seed LOFO outputs of every data set and run the significance tests.

Usage:
    python scripts/aggregate_all.py --results results

Reads results/<dataset>/raw/*.csv and writes, per data set, results/<dataset>/tables/:
  auroc_mean.csv, auroc_std.csv   AUROC (benign test vs unseen family) per family and score
  outcomes_main.csv               triage outcomes at alpha = 0.01, beta = 0.05 (mean over seeds)
  validity.csv                    benign false-alarm rate per gate and target alpha
  fpr_matched.csv                 unseen flows alerted at the closed-set model's own false-alarm rate
  budgets.csv                     unseen flows alerted at fixed benign false-alarm budgets
  perlabel_main.csv               outcomes per fine label at the main operating point
  attr_auroc_mean.csv             stage-2 AUROC (known attack test flows vs unseen flows)
  sensitivity_k.csv               AUROC of deep kNN and COAT for k = 1, 5, 10, 20, 50
  sensitivity_alpha_beta.csv      COAT outcomes for every alpha and beta
  ce_ablation.csv                 supervised contrastive vs cross-entropy-only encoder (same seeds)
  confusion_main.csv              known family given to alerted unseen flows (share of unseen flows)
  perclass_f1.csv                 closed-set precision, recall and F1 per known class
  meta.csv                        closed-set macro-F1, deep-encoder time, rotation time
and results/summary/: auroc_by_dataset.csv, attr_auroc_by_dataset.csv,
outcomes_by_dataset.csv, stats.json (Friedman and Wilcoxon-Holm tests).
"""

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

MAIN_ALPHA, MAIN_BETA = 0.01, 0.05
BUDGETS = [0.002, 0.01, 0.05, 0.10]
SCORES = ["Sup", "IF", "AE", "kNN", "DMaha", "DkNN", "CombRaw", "COAT", "1-MSP", "-NegEnergy",
          "D-MSP", "D-Energy", "D-ODIN", "D-ReAct", "D-OpenMax"]
# Scores in the Friedman and Wilcoxon tests and in Table 2 of the paper. The post-hoc detectors
# (MSP, energy, ODIN, ReAct, OpenMax) are tested on the encoder, the network they were designed
# for; the LightGBM softmax and energy scores stay in the tables of the repository.
TESTED = [s for s in SCORES if s not in ("1-MSP", "-NegEnergy")]
ATTRS = ["Attr-fused", "Attr-deep", "Attr-raw", "Attr-sm", "Attr-fused-ce", "Attr-deep-ce"]
SENS_COLS = ["benign_fpr", "zd_alert", "zd_silent", "zd_misattr", "zd_novel", "known_alert",
             "known_false_novel_given_alert"]
# Gate systems compared with COAT on triage outcomes (all use the default stage 2)
GATE_SYSTEMS = ["Gate-Sup", "Gate-IF", "Gate-AE", "Gate-kNN", "Gate-DMaha", "Gate-DkNN", "Gate-CombRaw"]
STAGE2_SYSTEMS = ["Gate-COAT/deep-attr", "Gate-COAT/raw-attr", "Gate-COAT/sm-attr", "Gate-CombRaw/raw-attr"]


def load(raw_dir: str, stem: str) -> pd.DataFrame:
    files = sorted(glob.glob(os.path.join(raw_dir, f"{stem}_seed*.csv")))
    if not files:
        raise FileNotFoundError(f"no {stem}_seed*.csv in {raw_dir}")
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def interp_alert_at_fpr(curve: pd.DataFrame, fpr: float) -> float:
    c = curve.sort_values("benign_fpr").groupby("benign_fpr", as_index=False)["zd_alert"].max()
    return float(np.interp(fpr, c["benign_fpr"], c["zd_alert"]))


def aggregate(ds_dir: str, raw_name: str = "raw", tab_name: str = "tables") -> dict:
    raw = os.path.join(ds_dir, raw_name)
    out = os.path.join(ds_dir, tab_name)
    os.makedirs(out, exist_ok=True)
    cfg = json.load(open(os.path.join(raw, "run_config.json")))
    fams = cfg["families"]
    met, aur, val, cur, pl = (load(raw, s) for s in ("metrics", "auroc", "validity", "curves", "perlabel"))

    # AUROC per family and score (mean and std over seeds) + mean over families
    g1 = aur[~aur.score.str.startswith("Attr-")]
    a = g1.groupby(["heldout", "score"]).auroc_benign_vs_unseen
    am = a.mean().unstack().reindex(fams)
    am.loc["Mean"] = am.mean()
    am.to_csv(os.path.join(out, "auroc_mean.csv"))
    a.std().unstack().reindex(fams).to_csv(os.path.join(out, "auroc_std.csv"))
    if "auroc_knownattack_vs_unseen" in aur.columns:
        st2 = aur[aur.score.isin(ATTRS)].groupby(["heldout", "score"]).auroc_knownattack_vs_unseen
        sm = st2.mean().unstack().reindex(fams)
        sm.loc["Mean"] = sm.mean()
        sm.to_csv(os.path.join(out, "attr_auroc_mean.csv"))

    # Outcomes at the main operating point
    sel = met[met.system != "_meta"]
    sel = sel[((sel.alpha == MAIN_ALPHA) | sel.alpha.isna()) & ((sel.beta == MAIN_BETA) | sel.beta.isna())]
    cols = ["benign_fpr", "known_alert", "known_false_novel", "known_false_novel_given_alert",
            "zd_silent", "zd_misattr", "zd_novel", "zd_alert", "known_attr_acc"]
    cols = [c for c in cols if c in sel.columns]
    oc = sel.groupby(["system", "heldout"])[cols].mean()
    oc.to_csv(os.path.join(out, "outcomes_main.csv"))
    ocr = sel.groupby(["system", "heldout"])[cols].agg(["min", "max"])
    ocr.to_csv(os.path.join(out, "outcomes_main_range.csv"))

    # Validity of the benign false-alarm bound
    v = val.groupby(["gate", "alpha"]).benign_test_fpr.agg(["mean", "min", "max"]).reset_index()
    v["mean_over_alpha"] = v["mean"] / v["alpha"]
    v.to_csv(os.path.join(out, "validity.csv"), index=False)

    # Equal false-alarm comparisons
    fm, bud = [], []
    gates = sorted(cur.system[cur.system.str.startswith("Gate-")].unique())
    for (seed, held), c in cur.groupby(["seed", "heldout"]):
        cs = c[c.system == "ClosedSet"]
        cs_fpr, cs_alert = float(cs.benign_fpr.iloc[0]), float(cs.zd_alert.iloc[0])
        for g in gates:
            cg = c[c.system == g]
            if cg.empty:            # ablation gates exist only for some seeds
                continue
            fm.append(dict(seed=seed, heldout=held, gate=g.replace("Gate-", ""), cs_fpr=cs_fpr,
                           cs_alert=cs_alert, gate_alert=interp_alert_at_fpr(cg, cs_fpr)))
            for b in BUDGETS:
                bud.append(dict(seed=seed, heldout=held, gate=g.replace("Gate-", ""), budget=b,
                                alert=interp_alert_at_fpr(cg, b)))
    fm = pd.DataFrame(fm)
    fm.groupby(["gate", "heldout"])[["cs_fpr", "cs_alert", "gate_alert"]].mean().to_csv(
        os.path.join(out, "fpr_matched.csv"))
    bud = pd.DataFrame(bud)
    bud.groupby(["gate", "budget", "heldout"]).alert.mean().to_csv(os.path.join(out, "budgets.csv"))

    # Per fine label at the main operating point
    pl.groupby(["system", "heldout", "label"])[["n", "silent", "misattr", "novel", "dup_in_benign_fit"]] \
        .mean().to_csv(os.path.join(out, "perlabel_main.csv"))

    # Sensitivity of the deep kNN gate and of COAT to the neighbourhood size k
    if glob.glob(os.path.join(raw, "sensitivity_seed*.csv")):
        sens = load(raw, "sensitivity")
        sens.groupby("k")[["auroc_dknn", "auroc_coat"]].agg(["mean", "min"]).to_csv(
            os.path.join(out, "sensitivity_k.csv"))

    # COAT (or the main gate) at every alpha and beta
    main_gate = "Gate-COAT" if (met.system == "Gate-COAT").any() else "Gate-CombRaw"
    g = met[met.system == main_gate]
    scols = [c for c in SENS_COLS if c in g.columns]
    sab = g.groupby(["alpha", "beta"])[scols].mean()
    if "known_false_novel_given_alert" in g.columns:
        sab["known_false_novel_given_alert_max"] = g.groupby(["alpha", "beta"]).known_false_novel_given_alert.max()
    sab.to_csv(os.path.join(out, "sensitivity_alpha_beta.csv"))

    # Supervised contrastive vs cross-entropy-only encoder, on the seeds that trained both
    if (aur.score == "COAT-CE").any():
        ce_seeds = sorted(aur[aur.score == "COAT-CE"].seed.unique())
        a2 = aur[aur.seed.isin(ce_seeds)]
        rows = {}
        for sc in ("DkNN", "DkNN-CE", "COAT", "COAT-CE"):
            rows[f"auroc_{sc}"] = a2[a2.score == sc].groupby("heldout").auroc_benign_vs_unseen.mean().mean()
        for sc in ("Attr-fused", "Attr-fused-ce", "Attr-deep", "Attr-deep-ce"):
            rows[f"stage2_auroc_{sc}"] = a2[a2.score == sc].groupby("heldout") \
                .auroc_knownattack_vs_unseen.mean().mean()
        m2 = sel[sel.seed.isin(ce_seeds)]
        for sysname, tag in (("Gate-COAT", "supcon"), ("Gate-COAT/fused-ce-attr", "ce")):
            mm = m2[m2.system == sysname].groupby("heldout")[["zd_novel", "known_false_novel_given_alert"]].mean().mean()
            rows[f"novel_{tag}"], rows[f"known_novel_{tag}"] = mm["zd_novel"], mm["known_false_novel_given_alert"]
        rows["seeds"] = ",".join(str(x) for x in ce_seeds)
        pd.Series(rows).to_csv(os.path.join(out, "ce_ablation.csv"), header=["value"])

    # Known family given to the unseen flows that COAT alerts with a known label
    if glob.glob(os.path.join(raw, "confusion_seed*.csv")):
        conf = load(raw, "confusion")
        if len(conf):
            piv = conf.pivot_table(index=["seed", "heldout"], columns="assigned", values="share_of_unseen",
                                   aggfunc="sum", fill_value=0.0)
            piv.groupby(level="heldout").mean().reindex(fams).to_csv(os.path.join(out, "confusion_main.csv"))
    # Closed-set quality per known class (LightGBM and the encoder head)
    if glob.glob(os.path.join(raw, "perclass_seed*.csv")):
        pc = load(raw, "perclass")
        pc.groupby(["model", "cls"])[["precision", "recall", "f1", "support"]].mean() \
            .to_csv(os.path.join(out, "perclass_f1.csv"))

    meta = met[met.system == "_meta"]
    keep = [c for c in ["closedset_macroF1", "deep_macroF1", "n_unseen", "n_cal_benign",
                        "unseen_dup_in_benign_fit", "deep_seconds", "deep_final_loss", "ood_seconds",
                        "ce_seconds", "odin_eps", "rotation_seconds"] if c in meta.columns]
    meta[["seed", "heldout"] + keep].to_csv(os.path.join(out, "meta.csv"), index=False)
    return {"auroc": aur, "outcomes": oc, "families": fams, "main_rows": sel, "metrics": met}


def holm(pvals: dict) -> dict:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, out, running = len(items), {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--datasets", nargs="+", default=["ciciot2023", "toniot", "unswnb15"])
    args = ap.parse_args()
    summ_dir = os.path.join(args.results, "summary")
    os.makedirs(summ_dir, exist_ok=True)

    auroc_rows, attr_rows, out_rows, blocks, oblocks = [], [], [], [], []
    for ds in args.datasets:
        res = aggregate(os.path.join(args.results, ds))
        aur = res["auroc"]
        g1 = aur[~aur.score.str.startswith("Attr-")]
        for sc, v in g1.groupby("score").auroc_benign_vs_unseen.mean().items():
            auroc_rows.append(dict(dataset=ds, score=sc, auroc=v))
        st2 = aur[aur.score.isin(ATTRS)]
        for sc, v in st2.groupby("score").auroc_knownattack_vs_unseen.mean().items():
            attr_rows.append(dict(dataset=ds, score=sc, auroc=v))
        mr = res["main_rows"]
        ob = mr.pivot_table(index=["seed", "heldout"], columns="system",
                            values=["zd_silent", "zd_novel", "zd_misattr", "benign_fpr"])
        ob["dataset"] = ds
        oblocks.append(ob)
        o = res["outcomes"].groupby(level="system").mean()
        o["dataset"] = ds
        out_rows.append(o.reset_index())
        piv = aur.pivot_table(index=["seed", "heldout"], columns="score", values="auroc_benign_vs_unseen")
        piv["dataset"] = ds
        blocks.append(piv.reset_index())
    # comparison run of CICIoT2023 with the window-scaled columns kept (if present)
    full_dir = os.path.join(args.results, "ciciot2023")
    if glob.glob(os.path.join(full_dir, "raw_full", "metrics_seed*.csv")):
        aggregate(full_dir, "raw_full", "tables_full")
    pd.DataFrame(auroc_rows).pivot(index="score", columns="dataset", values="auroc") \
        .reindex(SCORES).to_csv(os.path.join(summ_dir, "auroc_by_dataset.csv"))
    if attr_rows:
        pd.DataFrame(attr_rows).pivot(index="score", columns="dataset", values="auroc") \
            .reindex(ATTRS).to_csv(os.path.join(summ_dir, "attr_auroc_by_dataset.csv"))
    pd.concat(out_rows).to_csv(os.path.join(summ_dir, "outcomes_by_dataset.csv"), index=False)

    # Friedman test over all (dataset, held-out family, seed) blocks, then COAT against each score
    B = pd.concat(blocks, ignore_index=True)
    scores = [s for s in TESTED if s in B.columns]
    M = B[scores].dropna()
    fr = stats.friedmanchisquare(*[M[s].to_numpy() for s in scores])
    ranks = M.rank(axis=1, ascending=False).mean()
    wil = {}
    for s in scores:
        if s == "COAT":
            continue
        d = M["COAT"] - M[s]
        w = stats.wilcoxon(M["COAT"], M[s], zero_method="wilcox", alternative="two-sided")
        wil[s] = dict(p=float(w.pvalue), coat_better=int((d > 0).sum()), ties=int((d == 0).sum()),
                      coat_worse=int((d < 0).sum()), mean_diff=float(d.mean()))
    adj = holm({s: v["p"] for s, v in wil.items()})
    for s in wil:
        wil[s]["p_holm"] = adj[s]
    # COAT with the supervised contrastive encoder against COAT with a cross-entropy-only encoder
    ce_tests = {}
    for a_sc, b_sc in (("COAT", "COAT-CE"), ("DkNN", "DkNN-CE")):
        if b_sc in B.columns:
            pair = B[[a_sc, b_sc]].dropna()
            if len(pair) > 5:
                d = pair[a_sc] - pair[b_sc]
                ce_tests[f"{a_sc}_vs_{b_sc}"] = dict(
                    n=int(len(pair)), mean_diff=float(d.mean()), better=int((d > 0).sum()),
                    worse=int((d < 0).sum()), p=float(stats.wilcoxon(pair[a_sc], pair[b_sc]).pvalue))
    out = {"n_blocks": int(len(M)), "scores": scores, "ce_tests": ce_tests,
           "friedman_chi2": float(fr.statistic), "friedman_p": float(fr.pvalue),
           "mean_rank": {s: float(r) for s, r in ranks.items()}, "wilcoxon_coat_vs": wil}

    # Triage outcomes at the main operating point: COAT against every other gate
    # (silent misses, lower is better) and against stage-2 variants (novelty flags)
    O = pd.concat(oblocks)
    out["outcome_tests"] = {}
    for metric, others in (("zd_silent", GATE_SYSTEMS), ("zd_novel", STAGE2_SYSTEMS + GATE_SYSTEMS)):
        res_m = {}
        for sysname in others:
            if (metric, sysname) not in O.columns:
                continue
            pair = O[[(metric, "Gate-COAT"), (metric, sysname)]].dropna()
            a_, b_ = pair.iloc[:, 0].to_numpy(), pair.iloc[:, 1].to_numpy()
            d = a_ - b_
            if np.allclose(d, 0):
                pv = 1.0
            else:
                pv = float(stats.wilcoxon(a_, b_, zero_method="wilcox").pvalue)
            res_m[sysname] = dict(p=pv, n=int(len(d)), coat_lower=int((d < 0).sum()),
                                  coat_higher=int((d > 0).sum()), ties=int((d == 0).sum()),
                                  mean_coat=float(a_.mean()), mean_other=float(b_.mean()))
        adj_m = holm({k: v["p"] for k, v in res_m.items()})
        for k in res_m:
            res_m[k]["p_holm"] = adj_m[k]
        out["outcome_tests"][metric] = res_m
    json.dump(out, open(os.path.join(summ_dir, "stats.json"), "w"), indent=2)
    print(json.dumps({k: out[k] for k in ("n_blocks", "friedman_chi2", "friedman_p")}),
          {s: round(r, 2) for s, r in sorted(out["mean_rank"].items(), key=lambda kv: kv[1])})


if __name__ == "__main__":
    main()
