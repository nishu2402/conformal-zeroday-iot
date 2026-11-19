"""Aggregate per-seed CSVs into the tables used in the paper.

Usage:
    python scripts/aggregate.py --raw results/raw --out results/tables
"""

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

FAM_ORDER = ["DDoS", "DoS", "Mirai", "Recon", "Spoofing", "Web", "BruteForce"]
GATE_SCORES = ["Sup", "IF", "AE", "kNN", "Comb"]
OSR_SCORES = ["1-MSP", "-NegEnergy"]
MAIN_ALPHA, MAIN_BETA = 0.01, 0.05


def load(raw: str, stem: str) -> pd.DataFrame:
    files = sorted(glob.glob(os.path.join(raw, f"{stem}_seed*.csv")))
    if not files:
        raise FileNotFoundError(f"no {stem} files in {raw}")
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def interp_alert_at_fpr(curve: pd.DataFrame, fpr: float) -> float:
    """Unseen alert rate of a gate at a given benign false-alarm rate (linear
    interpolation along the alpha sweep, which is monotone in both axes)."""
    c = curve.sort_values("alpha")
    x = c["benign_fpr"].to_numpy()
    y = c["zd_alert"].to_numpy()
    # both axes are non-decreasing in alpha; for tied false-alarm rates keep the
    # smallest alpha (the conservative choice)
    x, idx = np.unique(x, return_index=True)
    return float(np.interp(fpr, x, y[idx]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="results/raw")
    ap.add_argument("--out", default="results/tables")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    met = load(args.raw, "metrics")
    aur = load(args.raw, "auroc")
    val = load(args.raw, "validity")
    cur = load(args.raw, "curves")
    per = load(args.raw, "perlabel")
    tim = load(args.raw, "timing")
    seeds = sorted(met["seed"].unique().tolist())
    summary = {"seeds": seeds, "n_runs": int(len(seeds) * len(FAM_ORDER))}

    # ---- meta ----
    meta = met[met.system == "_meta"]
    m = meta.groupby("heldout")[["closedset_macroF1", "n_unseen", "n_test_known",
                                 "n_cal_benign", "unseen_dup_in_benign_fit"]].agg(["mean", "std"])
    m = m.reindex(FAM_ORDER)
    m.to_csv(os.path.join(args.out, "meta_by_family.csv"))
    summary["closedset_macroF1_mean"] = float(meta["closedset_macroF1"].mean())
    summary["closedset_macroF1_min"] = float(meta["closedset_macroF1"].min())
    summary["closedset_macroF1_max"] = float(meta["closedset_macroF1"].max())
    summary["unseen_dup_in_benign_fit_max"] = float(meta["unseen_dup_in_benign_fit"].max())
    summary["n_cal_benign"] = int(meta["n_cal_benign"].iloc[0])

    # ---- AUROC (benign test vs unseen; known test vs unseen) ----
    for col, name in (("auroc_benign_vs_unseen", "auroc_benign"), ("auroc_known_vs_unseen", "auroc_known")):
        g = aur.groupby(["heldout", "score"])[col].agg(["mean", "std"]).reset_index()
        piv_m = g.pivot(index="heldout", columns="score", values="mean").reindex(FAM_ORDER)
        piv_s = g.pivot(index="heldout", columns="score", values="std").reindex(FAM_ORDER)
        piv_m.loc["Mean"] = piv_m.mean(axis=0)
        piv_m.to_csv(os.path.join(args.out, f"{name}_mean.csv"))
        piv_s.to_csv(os.path.join(args.out, f"{name}_std.csv"))

    # ---- outcomes at the main operating point ----
    systems = ["ClosedSet", "ClosedSet-unweighted", "MSP-OSR", "Energy-OSR", "Gate-Sup", "Gate-IF",
               "Gate-AE", "Gate-kNN", "Gate-Comb", "Gate-Comb/softmax-attr"]
    rows = met[met.system.isin(systems)].copy()
    keep = rows.system.isin(["ClosedSet", "ClosedSet-unweighted"]) | \
           (rows.system.isin(["MSP-OSR", "Energy-OSR"]) & (rows.beta == MAIN_BETA)) | \
           ((rows.alpha == MAIN_ALPHA) & (rows.beta == MAIN_BETA))
    rows = rows[keep]
    cols = ["benign_fpr", "known_alert", "known_false_novel", "known_attr_acc",
            "zd_silent", "zd_misattr", "zd_novel", "zd_alert"]
    out = rows.groupby(["system", "heldout"])[cols].agg(["mean", "std"])
    out.to_csv(os.path.join(args.out, "outcomes_main.csv"))
    overall = rows.groupby("system")[cols].mean().reindex(systems)
    overall.to_csv(os.path.join(args.out, "outcomes_main_overall.csv"))

    # ---- beta sensitivity of the proposed system (alpha fixed) ----
    bs = met[(met.system == "Gate-Comb") & (met.alpha == MAIN_ALPHA)]
    bs.groupby(["beta", "heldout"])[["known_false_novel", "zd_novel", "zd_misattr"]].mean() \
      .to_csv(os.path.join(args.out, "beta_sensitivity.csv"))

    # ---- validity of the benign false-alarm guarantee ----
    v = val.groupby(["gate", "alpha"])["benign_test_fpr"].agg(["mean", "std", "min", "max", "count"])
    v.to_csv(os.path.join(args.out, "validity.csv"))
    summary["validity_comb"] = {str(a): dict(mean=float(r["mean"]), max=float(r["max"]))
                                for a, r in v.loc["Comb"].iterrows()}
    summary["validity_mean_le_alpha_all"] = bool(
        all(r["mean"] <= a + 1e-12 for (g, a), r in v.iterrows()))
    summary["validity_worst_mean_minus_alpha"] = float(max(r["mean"] - a for (g, a), r in v.iterrows()))

    # ---- FPR-matched comparison against the closed-set classifier ----
    cs = cur[cur.system == "ClosedSet"][["seed", "heldout", "benign_fpr", "zd_alert"]]
    fm = []
    for _, r in cs.iterrows():
        for g in GATE_SCORES:
            c = cur[(cur.system == f"Gate-{g}") & (cur.seed == r.seed) & (cur.heldout == r.heldout)]
            fm.append(dict(seed=r.seed, heldout=r.heldout, gate=g, cs_fpr=r.benign_fpr,
                           cs_zd_alert=r.zd_alert, gate_zd_alert=interp_alert_at_fpr(c, r.benign_fpr)))
    fm = pd.DataFrame(fm)
    fm.to_csv(os.path.join(args.out, "fpr_matched_raw.csv"), index=False)
    fmg = fm.groupby(["heldout", "gate"])[["cs_fpr", "cs_zd_alert", "gate_zd_alert"]].mean() \
            .reset_index()
    fmg.to_csv(os.path.join(args.out, "fpr_matched.csv"), index=False)

    # ---- unseen alert rate at fixed false-alarm budgets ----
    fb = []
    for (seed, held, sysn), c in cur[cur.system.str.startswith("Gate-")].groupby(["seed", "heldout", "system"]):
        for budget in (0.002, 0.01, 0.05, 0.10):
            fb.append(dict(seed=seed, heldout=held, gate=sysn.replace("Gate-", ""), budget=budget,
                           zd_alert=interp_alert_at_fpr(c, budget)))
    fb = pd.DataFrame(fb)
    fbg = fb.groupby(["budget", "heldout", "gate"])["zd_alert"].agg(["mean", "std"]).reset_index()
    fbg.to_csv(os.path.join(args.out, "alert_at_budget.csv"), index=False)

    # ---- per fine label outcomes (main operating point) ----
    pl = per.groupby(["heldout", "label", "system"])[["n", "silent", "misattr", "novel",
                                                     "dup_in_benign_fit"]].mean().reset_index()
    pl.to_csv(os.path.join(args.out, "perlabel_main.csv"), index=False)

    # ---- timing ----
    tim.groupby("step")["seconds"].agg(["mean", "std"]).to_csv(os.path.join(args.out, "timing.csv"))

    with open(os.path.join(args.out, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
