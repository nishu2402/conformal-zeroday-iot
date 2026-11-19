"""Write the numbers and tables quoted in the paper from the aggregated results.

Every number that appears in the paper comes from this script, so the text
cannot drift from the CSV files.

Usage:
    python scripts/export_latex.py --tables results/tables --raw results/raw \
        --latency results/tables/latency.json --out paper_numbers

The main run uses the window-invariant features. If the run with all features
(results/tables_full, results/raw_full) and the window check exist, the script
also writes the macros that compare the two feature sets.
"""

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

FAMS = ["DDoS", "DoS", "Mirai", "Recon", "Spoofing", "Web", "BruteForce"]
FLOODS = ["DDoS", "DoS", "Mirai"]
LOWRATE = ["Recon", "Spoofing", "Web", "BruteForce"]
FAM_TEX = {"DDoS": "DDoS", "DoS": "DoS", "Mirai": "Mirai", "Recon": "Recon",
           "Spoofing": "Spoofing", "Web": "Web", "BruteForce": "Brute force"}


def pct(x, nd=1):
    return f"{100 * x:.{nd}f}"


def load(raw, stem):
    return pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(raw, f"{stem}_seed*.csv")))],
                     ignore_index=True)


GATE_SCORES = ["Sup", "AE", "kNN", "Comb"]  # Isolation Forest is reported separately


def floor_pct(x, nd=1):
    """Percentage floored (not rounded) to nd decimals, for 'at least' statements."""
    return f"{np.floor(100 * 10 ** nd * x) / 10 ** nd:.{nd}f}"


def ceil_pct(x, nd=1):
    """Percentage rounded up, for 'at most' statements."""
    return f"{np.ceil(100 * 10 ** nd * x - 1e-9) / 10 ** nd:.{nd}f}"


def floor_num(x, nd=3):
    return f"{np.floor(10 ** nd * x + 1e-12) / 10 ** nd:.{nd}f}"


def ceil_num(x, nd=3):
    return f"{np.ceil(10 ** nd * x - 1e-12) / 10 ** nd:.{nd}f}"


def key_stats(tables, raw):
    """Headline numbers of one run, used to compare feature sets."""
    out = {}
    am = pd.read_csv(os.path.join(tables, "auroc_benign_mean.csv"), index_col=0)
    out["aurMeanComb"] = f"{am.loc['Mean', 'Comb']:.3f}"
    out["aurMeanSup"] = f"{am.loc['Mean', 'Sup']:.3f}"
    out["aurMeanKnn"] = f"{am.loc['Mean', 'kNN']:.3f}"
    out["aurFloodMinGate"] = f"{am.loc[FLOODS, GATE_SCORES].min().min():.3f}"
    out["aurFloodMaxGate"] = f"{am.loc[FLOODS, GATE_SCORES].max().max():.3f}"
    out["aurOprFloodMax"] = f"{am.loc[FLOODS, ['1-MSP', '-NegEnergy']].max().max():.3f}"
    oc = pd.read_csv(os.path.join(tables, "outcomes_main.csv"), header=[0, 1], index_col=[0, 1])
    comb = oc.xs("mean", axis=1, level=1).xs("Gate-Comb", level=0)
    out["novFloodMinPct"] = pct(comb.loc[FLOODS, "zd_novel"].min(), 0)
    out["novFloodMaxPct"] = pct(comb.loc[FLOODS, "zd_novel"].max(), 0)
    out["silLowCombMinPct"] = pct(comb.loc[LOWRATE, "zd_silent"].min(), 0)
    out["silLowCombMaxPct"] = pct(comb.loc[LOWRATE, "zd_silent"].max(), 0)
    met = load(raw, "metrics")
    runs = met[(met.system == "Gate-Comb") & (met.alpha == 0.01) & (met.beta == 0.05)
               & met.heldout.isin(FLOODS)]
    out["alertFloodMinPct"] = f"{np.floor(10000 * (1 - runs['zd_silent'].max())) / 100:.2f}"
    meta = met[met.system == "_meta"]
    out["csFOneMin"] = f"{meta['closedset_macroF1'].min():.2f}"
    out["csFOneMax"] = f"{meta['closedset_macroF1'].max():.2f}"
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables", default="results/tables")
    ap.add_argument("--raw", default="results/raw")
    ap.add_argument("--latency", default="results/tables/latency.json")
    ap.add_argument("--manifest", default="data/study_manifest.json")
    ap.add_argument("--out", default="paper_numbers")
    ap.add_argument("--window-check", default="results/tables/window_check.json")
    ap.add_argument("--compare-tables", default="results/tables_full")
    ap.add_argument("--compare-raw", default="results/raw_full")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    T = args.tables
    macros = {}

    man = json.load(open(args.manifest))
    met = load(args.raw, "metrics")
    val = load(args.raw, "validity")
    meta = met[met.system == "_meta"]
    macros["nRaw"] = f"{man['raw_rows']:,}"
    macros["nBenign"] = f"{man['study_label_counts']['BENIGN']:,}"
    macros["nStudy"] = f"{man['study_rows']:,}"
    macros["nCalBenign"] = f"{int(meta['n_cal_benign'].iloc[0]):,}"
    macros["nRuns"] = str(len(meta))
    macros["nSeeds"] = str(meta["seed"].nunique())
    macros["csFOneMin"] = f"{meta['closedset_macroF1'].min():.2f}"
    macros["csFOneMax"] = f"{meta['closedset_macroF1'].max():.2f}"
    macros["dupMaxPct"] = ceil_pct(meta["unseen_dup_in_benign_fit"].max())
    cfg_path = os.path.join(args.raw, "run_config.json")
    if os.path.exists(cfg_path):
        cfg = json.load(open(cfg_path))
        macros["nFeat"] = str(cfg["n_features"])
        macros["featureSet"] = cfg["feature_set"]

    # ---- validity ----
    v = val[(val.gate == "Comb") & (val.alpha == 0.01)]["benign_test_fpr"]
    macros["valCombPct"] = pct(v.mean(), 2)
    macros["valCombMinPct"] = pct(v.min(), 2)
    macros["valCombMaxPct"] = pct(v.max(), 2)
    vg = val.groupby(["gate", "alpha"])["benign_test_fpr"].mean().reset_index()
    vg["rel"] = vg["benign_test_fpr"] / vg["alpha"]
    macros["valRelMax"] = f"{vg['rel'].max():.2f}"
    macros["valRelMin"] = f"{vg['rel'].min():.2f}"
    # binomial standard error of a single run's test false-alarm rate at alpha=0.01
    n_test_b = int(val["n_benign_test"].iloc[0])
    macros["nBenignTest"] = f"{n_test_b:,}"

    # ---- AUROC table ----
    am = pd.read_csv(os.path.join(T, "auroc_benign_mean.csv"), index_col=0)
    asd = pd.read_csv(os.path.join(T, "auroc_benign_std.csv"), index_col=0)
    cols = [("1-MSP", "MSP"), ("-NegEnergy", "Energy"), ("Sup", "Sup."), ("IF", "IF"),
            ("AE", "AE"), ("kNN", "$k$NN"), ("Comb", "COAT")]
    lines = [r"\begin{table}[t]", r"\centering",
             r"\caption{AUROC between benign test flows and flows of the unseen family (mean of "
             + macros["nSeeds"] + r" seeds; the largest standard deviation in the table is "
             + f"{asd[[c for c, _ in cols]].max().max():.3f}" + r")}",
             r"\label{tab:auroc}", r"\setlength{\tabcolsep}{2.4pt}",
             r"\begin{tabular}{@{}l" + "c" * len(cols) + r"@{}}", r"\toprule",
             "Family & " + " & ".join(n for _, n in cols) + r" \\", r"\midrule"]
    for fam in FAMS + ["Mean"]:
        if fam == "Mean":
            lines.append(r"\midrule")
        vals = [am.loc[fam, c] for c, _ in cols]
        best = max(round(x, 3) for x in vals)
        cells = []
        for x in vals:
            s = f"{x:.3f}"
            cells.append(r"\textbf{" + s + "}" if round(x, 3) == best else s)
        lines.append(FAM_TEX.get(fam, fam) + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(os.path.join(args.out, "tab_auroc.tex"), "w").write("\n".join(lines) + "\n")
    for c, n in cols:
        macros["aurMean" + {"1-MSP": "Msp", "-NegEnergy": "Energy", "Sup": "Sup", "IF": "If",
                            "AE": "Ae", "kNN": "Knn", "Comb": "Comb"}[c]] = f"{am.loc['Mean', c]:.3f}"
    macros["aurOprFloodMax"] = ceil_num(am.loc[FLOODS, ['1-MSP', '-NegEnergy']].max().max())
    low = am.loc[LOWRATE]
    assert low["Sup"].idxmin() == "Recon" and set(low["Sup"].nlargest(2).index) == {"Spoofing", "Web"}, \
        "supervised score is no longer weakest on Recon and strongest on Spoofing and Web: edit the text"
    assert low["kNN"].idxmax() == "Recon" and set(low["kNN"].nsmallest(2).index) == {"Spoofing", "Web"}, \
        "kNN score no longer shows the opposite pattern: edit the text"
    macros["aurCombLowMin"] = f"{am.loc[LOWRATE, 'Comb'].min():.3f}"
    macros["aurCombLowMax"] = f"{am.loc[LOWRATE, 'Comb'].max():.3f}"
    # per-seed check: is COAT's mean AUROC (over families) the highest in every seed?
    aur = load(args.raw, "auroc")
    per_seed = aur.groupby(["seed", "score"])["auroc_benign_vs_unseen"].mean().unstack()
    gate_cols = ["Sup", "IF", "AE", "kNN", "Comb", "1-MSP", "-NegEnergy"]
    macros["aurCombBestSeeds"] = str(int((per_seed[gate_cols].idxmax(axis=1) == "Comb").sum()))
    # per run (seed x held-out family): how often COAT matches or beats each single score
    per_run = aur.pivot_table(index=["seed", "heldout"], columns="score",
                              values="auroc_benign_vs_unseen")
    best_single = per_run[["Sup", "kNN"]].max(axis=1)
    macros["combGeSupRuns"] = str(int((per_run["Comb"] >= per_run["Sup"] - 1e-12).sum()))
    macros["combGeKnnRuns"] = str(int((per_run["Comb"] >= per_run["kNN"] - 1e-12).sum()))
    macros["combGapBestMax"] = ceil_num((best_single - per_run['Comb']).max())
    macros["nRunsAuroc"] = str(len(per_run))
    ak = pd.read_csv(os.path.join(T, "auroc_known_mean.csv"), index_col=0)
    macros["aurKnownOprFloodMax"] = f"{ak.loc[FLOODS, ['1-MSP', '-NegEnergy']].max().max():.3f}"

    # ---- outcome table ----
    oc = pd.read_csv(os.path.join(T, "outcomes_main.csv"), header=[0, 1], index_col=[0, 1])
    mean = oc.xs("mean", axis=1, level=1)
    systems = [("ClosedSet", "Closed-set"), ("Energy-OSR", "Energy OSR"),
               ("Gate-Sup", "Supervised gate"), ("Gate-Comb", "COAT")]
    lines = [r"\begin{table*}[t]", r"\centering",
             r"\caption{Outcomes for flows of the unseen family, in \% of flows (mean of " + macros["nSeeds"]
             + r" seeds): S silent miss, M alert with the wrong family, N novelty flag. The gated "
             r"systems run at $\alpha=0.01$ and $\beta=0.05$; the closed-set and energy baselines "
             r"cannot set their false-alarm rate}",
             r"\label{tab:outcomes}", r"\setlength{\tabcolsep}{4.2pt}",
             r"\begin{tabular}{@{}l" + "rrr" * len(systems) + r"@{}}", r"\toprule",
             " & " + " & ".join(r"\multicolumn{3}{c}{" + n + "}" for _, n in systems) + r" \\",
             "".join(rf"\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(len(systems))),
             "Unseen family & " + " & ".join(["S", "M", "N"] * len(systems)) + r" \\", r"\midrule"]
    for fam in FAMS:
        cells = []
        for s, _ in systems:
            r = mean.loc[(s, fam)]
            cells += [pct(r["zd_silent"]), pct(r["zd_misattr"]), pct(r["zd_novel"])]
        lines.append(FAM_TEX[fam] + " & " + " & ".join(cells) + r" \\")
    lines.append(r"\midrule")
    row_fpr, row_kn = [], []
    for s, _ in systems:
        d = mean.xs(s, level=0)
        row_fpr.append(r"\multicolumn{3}{c}{" + pct(d["benign_fpr"].mean()) + "}")
        row_kn.append(r"\multicolumn{3}{c}{" + pct(d["known_false_novel"].mean()) + "}")
    lines.append("Benign flows alerted & " + " & ".join(row_fpr) + r" \\")
    lines.append("Known attacks called novel & " + " & ".join(row_kn) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    open(os.path.join(args.out, "tab_outcomes.tex"), "w").write("\n".join(lines) + "\n")

    comb = mean.xs("Gate-Comb", level=0)
    macros["novFloodMinPct"] = pct(comb.loc[FLOODS, "zd_novel"].min(), 0)
    macros["novFloodMaxPct"] = pct(comb.loc[FLOODS, "zd_novel"].max(), 0)
    macros["silFloodCombMaxPct"] = pct(comb.loc[FLOODS, "zd_silent"].max())
    macros["silCombDDoSPct"] = pct(comb.loc["DDoS", "zd_silent"])
    macros["silSupDDoSPct"] = pct(mean.xs("Gate-Sup", level=0).loc["DDoS", "zd_silent"])
    macros["alertFloodMeanMinPct"] = f"{np.floor(1000 * (1 - comb.loc[FLOODS, 'zd_silent'].max())) / 10:.1f}"
    opr = pd.concat([mean.xs("MSP-OSR", level=0).loc[FLOODS, "zd_novel"],
                     mean.xs("Energy-OSR", level=0).loc[FLOODS, "zd_novel"]])
    macros["oprNovFloodMaxPct"] = ceil_pct(opr.max())
    macros["kfnCombMaxPct"] = ceil_pct(comb["known_false_novel"].max())
    macros["kfnCombMeanPct"] = pct(comb["known_false_novel"].mean())
    macros["silLowCombMinPct"] = pct(comb.loc[LOWRATE, "zd_silent"].min(), 0)
    macros["silLowCombMaxPct"] = pct(comb.loc[LOWRATE, "zd_silent"].max(), 0)
    gates = ["Gate-Sup", "Gate-IF", "Gate-AE", "Gate-kNN", "Gate-Comb"]
    sil_low = pd.concat([mean.xs(g, level=0).loc[LOWRATE, "zd_silent"] for g in gates])
    macros["silLowAllGatesMinPct"] = f"{np.floor(1000 * sil_low.min()) / 10:.1f}"  # floored
    cs = mean.xs("ClosedSet", level=0)
    macros["csAlertFloodMinPct"] = f"{np.floor(1000 * (1 - cs.loc[FLOODS, 'zd_silent'].max())) / 10:.1f}"
    # orderings stated in words in the paper (Section 5.3): fail loudly if they change
    sup = mean.xs("Gate-Sup", level=0)
    assert all(comb.loc[f, "zd_silent"] < sup.loc[f, "zd_silent"] for f in ["Recon", "BruteForce"]), \
        "COAT no longer misses fewer Recon and brute-force flows than the supervised gate: edit the text"
    assert all(0 <= comb.loc[f, "zd_silent"] - sup.loc[f, "zd_silent"] < 0.03 for f in ["Spoofing", "Web"]), \
        "COAT no longer misses slightly more Spoofing and Web flows than the supervised gate: edit the text"
    macros["csFprMeanPct"] = pct(cs["benign_fpr"].mean())
    macros["csFprMinPct"] = pct(cs["benign_fpr"].min())
    macros["csFprMaxPct"] = pct(cs["benign_fpr"].max())
    macros["csSilLowMinPct"] = pct(cs.loc[LOWRATE, "zd_silent"].min(), 0)
    macros["csSilLowMaxPct"] = pct(cs.loc[LOWRATE, "zd_silent"].max(), 0)
    csu = mean.xs("ClosedSet-unweighted", level=0) if "ClosedSet-unweighted" in mean.index.get_level_values(0) else None
    if csu is not None:
        macros["csuFprMeanPct"] = pct(csu["benign_fpr"].mean())
        macros["csuSilLowMinPct"] = pct(csu.loc[LOWRATE, "zd_silent"].min(), 0)
        macros["csuSilLowMaxPct"] = pct(csu.loc[LOWRATE, "zd_silent"].max(), 0)
    en = mean.xs("Energy-OSR", level=0)
    macros["enFprMeanPct"] = pct(en["benign_fpr"].mean())
    macros["combKnownAlertPct"] = pct(comb["known_alert"].mean())
    macros["csKnownAlertPct"] = pct(cs["known_alert"].mean())
    macros["knnKnownAlertPct"] = pct(mean.xs("Gate-kNN", level=0)["known_alert"].mean())
    macros["supKnownAlertPct"] = pct(mean.xs("Gate-Sup", level=0)["known_alert"].mean())
    sm = mean.xs("Gate-Comb/softmax-attr", level=0)
    macros["smattrNovFloodMaxPct"] = pct(sm.loc[FLOODS, "zd_novel"].max())
    for fam in FAMS:
        macros["novComb" + fam] = pct(comb.loc[fam, "zd_novel"], 0)
    for fam in FLOODS:
        macros["novSm" + fam] = pct(sm.loc[fam, "zd_novel"], 0)

    # ---- per-label view of unseen floods (COAT at the main operating point) ----
    pl = pd.read_csv(os.path.join(T, "perlabel_main.csv"))
    plc = pl[pl.system == "Gate-Comb"].set_index("label")
    # SYN, TCP and UDP floods exist in both DDoS and DoS
    twins = ["DDOS-SYN_FLOOD", "DDOS-SYNONYMOUSIP_FLOOD", "DDOS-TCP_FLOOD", "DDOS-UDP_FLOOD",
             "DOS-SYN_FLOOD", "DOS-TCP_FLOOD", "DOS-UDP_FLOOD"]
    # flood types with no counterpart in any other family
    no_twin = ["DDOS-ICMP_FLOOD", "DDOS-ICMP_FRAGMENTATION", "DDOS-RSTFINFLOOD",
               "MIRAI-GREETH_FLOOD", "MIRAI-GREIP_FLOOD"]
    # flood types that end up mostly under a wrong family once the window columns are gone
    other = ["DDOS-ACK_FRAGMENTATION", "DDOS-UDP_FRAGMENTATION", "DDOS-HTTP_FLOOD", "DOS-HTTP_FLOOD",
             "DDOS-SLOWLORIS", "MIRAI-UDPPLAIN"]
    macros["misOtherMinPct"] = pct(plc.loc[other, "misattr"].min(), 0)
    macros["misOtherMaxPct"] = pct(plc.loc[other, "misattr"].max(), 0)
    macros["silSlowlorisPct"] = pct(plc.loc["DDOS-SLOWLORIS", "silent"], 0)
    artefact_types = ["DDOS-ACK_FRAGMENTATION", "DDOS-UDP_FRAGMENTATION", "DDOS-PSHACK_FLOOD",
                      "DDOS-SLOWLORIS"]
    macros["novArtTypesMaxPct"] = ceil_pct(plc.loc[artefact_types, "novel"].max(), 0)
    full_pl = os.path.join(args.compare_tables, "perlabel_main.csv")
    if os.path.exists(full_pl):
        fpl = pd.read_csv(full_pl)
        fplc = fpl[fpl.system == "Gate-Comb"].set_index("label")
        macros["fullNovArtTypesMinPct"] = floor_pct(fplc.loc[artefact_types, "novel"].min(), 1)
        macros["fullSilSlowlorisPct"] = pct(fplc.loc["DDOS-SLOWLORIS", "silent"], 0)
        assert fplc.loc["DDOS-SLOWLORIS", "silent"] == 0.0, "Slowloris flows were missed with all features: edit the text"
    # seed-0 attribution: which family the alerts name
    attr_path = os.path.join(T, "unseen_attribution.csv")
    if os.path.exists(attr_path):
        at = pd.read_csv(attr_path).pivot_table(index=["heldout", "label"], columns="assigned",
                                                values="share").fillna(0.0)
        fams_at = [c for c in at.columns if not c.startswith("(")]
        to_twin = [(("DDoS", t), "DoS") for t in twins if t.startswith("DDOS")] + \
                  [(("DoS", t), "DDoS") for t in twins if t.startswith("DOS")]
        macros["twinToTwinMinPct"] = floor_pct(min(at.loc[k, f] for k, f in to_twin), 0)
        held_of = {t: ("DoS" if t.startswith("DOS") else "Mirai" if t.startswith("MIRAI") else "DDoS")
                   for t in other}
        low_share = []
        for t in other:
            row = at.loc[(held_of[t], t), fams_at]
            low_share.append(row[[f for f in LOWRATE if f in row.index]].sum() / row.sum())
        macros["lowDestMinPct"] = floor_pct(min(low_share), 0)
    macros["misTwinMinPct"] = floor_pct(plc.loc[twins, "misattr"].min(), 0)
    rc = plc[plc.heldout == "Recon"]
    assert rc["silent"].idxmin() == "RECON-HOSTDISCOVERY" and rc["silent"].idxmax() == "VULNERABILITYSCAN", \
        "host discovery / vulnerability scan are no longer the easiest / hardest Recon types: edit the text"
    macros["silHostDiscPct"] = pct(rc.loc["RECON-HOSTDISCOVERY", "silent"], 0)
    macros["silVulnScanPct"] = pct(rc.loc["VULNERABILITYSCAN", "silent"], 0)
    # smallest per-run alert rate of COAT on unseen flood flows (floored, not rounded)
    runs = met[(met.system == "Gate-Comb") & (met.alpha == 0.01) & (met.beta == 0.05)
               & met.heldout.isin(FLOODS)]
    macros["alertFloodMinPct"] = f"{np.floor(10000 * (1 - runs['zd_silent'].max())) / 100:.2f}"
    assert macros.get("aurCombBestSeeds") == macros["nSeeds"], "COAT is not best in every seed: edit the text"
    macros["novNoTwinMinPct"] = floor_pct(plc.loc[no_twin, "novel"].min(), 1)

    # ---- matched false-alarm comparison with the closed-set model ----
    fm = pd.read_csv(os.path.join(T, "fpr_matched.csv"))
    f = fm[fm.gate == "Comb"].set_index("heldout")
    wins = int(((f["gate_zd_alert"] - f["cs_zd_alert"]) >= -1e-9).sum())
    macros["fmWins"] = str(wins)
    for fam in LOWRATE:
        macros["fmComb" + fam] = pct(f.loc[fam, "gate_zd_alert"], 0)
        macros["fmCs" + fam] = pct(f.loc[fam, "cs_zd_alert"], 0)

    # ---- alert rate at fixed budgets (low-rate families) ----
    ab = pd.read_csv(os.path.join(T, "alert_at_budget.csv"))
    for bud, tag in ((0.002, "Pt"), (0.01, "One"), (0.05, "Five"), (0.10, "Ten")):
        t = ab[(ab.budget == bud) & ab.heldout.isin(LOWRATE)].groupby("gate")["mean"].mean()
        macros["bud" + tag + "Comb"] = pct(t["Comb"], 0)
        others = t.drop("Comb")
        macros["bud" + tag + "BestOther"] = pct(others.max(), 0)
        macros["bud" + tag + "BestOtherName"] = {"Sup": "the supervised score", "kNN": "the $k$NN score",
                                                 "AE": "the autoencoder", "IF": "Isolation Forest"}[others.idxmax()]

    macros["aurFloodMinGate"] = f"{am.loc[FLOODS, GATE_SCORES].min().min():.3f}"
    macros["aurFloodMaxGate"] = f"{am.loc[FLOODS, GATE_SCORES].max().max():.3f}"
    macros["aurFloodIf"] = f"{am.loc[FLOODS, 'IF'].min():.3f}"
    macros["aurFloodAllMin"] = floor_num(am.loc[FLOODS, GATE_SCORES + ['IF']].min().min())

    # ---- window-scaled features (check and comparison run) ----
    if os.path.exists(args.window_check):
        wc = json.load(open(args.window_check))
        assert wc["identities_hold"], "window identities do not hold: edit the text"
        macros["winFloodMinPct"] = floor_pct(wc["min_share_number_100_floods"])
        macros["winOtherMax"] = f"{wc['max_number_other_families']:.0f}"
        macros["nWinCols"] = str(len(wc["window_scaled_cols"]))
    if os.path.exists(os.path.join(args.compare_tables, "auroc_benign_mean.csv")):
        for k, v in key_stats(args.compare_tables, args.compare_raw).items():
            macros["full" + k[0].upper() + k[1:]] = v
        cfg_full = os.path.join(args.compare_raw, "run_config.json")
        if os.path.exists(cfg_full):
            macros["nFeatFull"] = str(json.load(open(cfg_full))["n_features"])

    # ---- latency ----
    if os.path.exists(args.latency):
        lat = json.load(open(args.latency))
        macros["latUs"] = f"{lat['microseconds_per_flow_median']['total']:.0f}"
        macros["latFlowsPerSec"] = f"{lat['flows_per_second']:,.0f}"
        macros["latRefMB"] = f"{lat['reference_memory_MB']:.0f}"
        macros["latThreads"] = str(lat["threads"])

    with open(os.path.join(args.out, "numbers.tex"), "w") as fh:
        fh.write("% Generated by scripts/export_latex.py from the experiment outputs. Do not edit by hand.\n")
        for k, v in macros.items():
            fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
    json.dump(macros, open(os.path.join(args.out, "numbers.json"), "w"), indent=2)
    print(json.dumps(macros, indent=2))


if __name__ == "__main__":
    main()
