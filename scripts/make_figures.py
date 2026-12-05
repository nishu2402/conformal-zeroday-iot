"""Figures for the paper and the repository (vector PDF plus PNG, print friendly).

fig_results       Fig. 2 of the paper. (a) benign false-alarm rate of COAT in every run at
                  alpha = 1% on the three data sets, with the mean and the target; (b)-(d) what
                  COAT does with the flows of each unseen family at alpha = 1%, beta = 5%
                  (novel, wrong known family, silent), with a tick for the share the LightGBM
                  gate alone alerts on.
fig_tradeoff      share of unseen flows alerted against the benign false-alarm rate.
fig_validity      false-alarm rate against alpha for every calibrated gate.
fig_auroc         AUROC of every score on every data set.
fig_stage2        Stage-2 view: AUROC (known attacks vs unseen) and share flagged novel.
fig_sensitivity   AUROC of deep kNN and COAT against the neighbourhood size k.

Usage:
    python scripts/make_figures.py --results results --out results/figures
"""

import argparse
import glob
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from cotriage.datasets import FAMILY_ORDER  # noqa: E402

# A TrueType Times clone (Liberation Serif) keeps the figure text close to the paper's Times
# and embeds as a plain subset TrueType font.
for path in glob.glob("/usr/share/fonts/truetype/liberation/LiberationSerif-*.ttf"):
    font_manager.fontManager.addfont(path)
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Liberation Serif", "Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5, "legend.fontsize": 7.5,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.edgecolor": "#52514e", "axes.labelcolor": "#0b0b0b",
    "xtick.color": "#52514e", "ytick.color": "#52514e",
    "grid.color": "#e4e3df", "grid.linewidth": 0.5,
    "hatch.linewidth": 0.5, "hatch.color": "white",
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})

FULL_W = 18.0 / 2.54
DATASETS = [("ciciot2023", "CICIoT2023"), ("toniot", "TON_IoT"), ("unswnb15", "UNSW-NB15")]
# Validated categorical order (slots 1-5); marker and dash pattern give a second encoding.
CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
DS_STYLE = {"ciciot2023": dict(color=CAT[0], marker="o", ls="-"),
            "toniot": dict(color=CAT[1], marker="s", ls="--"),
            "unswnb15": dict(color=CAT[2], marker="^", ls="-.")}
GATE_STYLE = {
    "COAT": dict(color=CAT[0], marker="o", ls="-", lw=1.5, label="COAT (ours)"),
    "Sup": dict(color=CAT[1], marker="s", ls="--", lw=1.0, label="LightGBM"),
    "DkNN": dict(color=CAT[2], marker="^", ls="-.", lw=1.0, label="Deep kNN"),
    "kNN": dict(color=CAT[3], marker="D", ls=":", lw=1.0, label="kNN, raw"),
    "AE": dict(color=CAT[4], marker="v", ls=(0, (5, 1, 1, 1)), lw=1.0, label="Autoencoder"),
    "CombRaw": dict(color="#52514e", marker="P", ls=(0, (1, 1)), lw=1.0, label="LightGBM + raw kNN"),
}
OUTCOME = [("zd_novel", CAT[0], "Novel", None), ("zd_misattr", CAT[1], "Wrong family", "////"),
           ("zd_silent", "#d6d5d0", "Silent", None)]
NICE = {"BruteForce": "Brute force", "Reconnaissance": "Recon."}


def load(raw: str, stem: str) -> pd.DataFrame:
    files = sorted(glob.glob(os.path.join(raw, f"{stem}_seed*.csv")))
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def tidy(ax, keep=("left", "bottom")) -> None:
    for sp in ("top", "right", "left", "bottom"):
        if sp not in keep:
            ax.spines[sp].set_visible(False)


def save(fig, out: str, name: str) -> None:
    path = os.path.join(out, f"{name}.pdf")
    fig.savefig(path)
    fig.savefig(path.replace(".pdf", ".png"), dpi=200)
    plt.close(fig)
    print("wrote", path)


# ------------------------------------------------------------------ panels
GREY = "#8a8984"


def panel_false_alarms(ax, results: str, sets, alpha: float = 0.01) -> None:
    """Benign false-alarm rate of COAT in every run at one target level."""
    rng = np.random.default_rng(7)
    ys = np.arange(len(sets))[::-1]
    for y, (ds, _) in zip(ys, sets):
        c = load(os.path.join(results, ds, "raw"), "curves")
        c = c[(c.system == "Gate-COAT") & (np.abs(c.alpha - alpha) < 1e-9)]
        v = 100 * c.benign_fpr.to_numpy()
        ax.plot(v, y + rng.uniform(-0.2, 0.2, len(v)), ls="none", marker="o", ms=2.6, mew=0,
                color=GREY, alpha=0.75, zorder=2)
        ax.plot([v.mean()], [y], ls="none", marker="D", ms=4.6, color="#0b0b0b", mec="white",
                mew=0.6, zorder=4)
    ax.axvline(100 * alpha, color="#0b0b0b", lw=0.9, ls=(0, (3, 2)), zorder=3)
    ax.set_yticks(ys)
    ax.set_yticklabels([t for _, t in sets])
    ax.set_ylim(-0.55, len(sets) - 0.45)
    ax.set_xlim(0.5, 1.5)
    ax.set_xticks([0.6, 0.8, 1.0, 1.2, 1.4])
    ax.set_xlabel("Benign flows alerted (%)")
    ax.set_title(r"(a) False alarms, $\alpha$ = 1%", pad=3)
    ax.grid(True, axis="x")
    ax.tick_params(axis="y", length=0)
    tidy(ax, keep=("bottom",))


def panel_validity(ax, results: str, sets) -> None:
    lims = (8e-4, 0.25)
    ax.plot(lims, lims, color="#8a8984", lw=0.8, ls=(0, (3, 2)), zorder=1)
    for ds, title in sets:
        v = pd.read_csv(os.path.join(results, ds, "tables", "validity.csv"))
        v = v[v.gate == "COAT"].sort_values("alpha")
        st = DS_STYLE[ds]
        ax.fill_between(v.alpha, v["min"], v["max"], color=st["color"], alpha=0.15, lw=0)
        ax.plot(v.alpha, v["mean"], color=st["color"], ls=st["ls"], marker=st["marker"], ms=2.8,
                lw=1.0, label=title, zorder=3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(*lims)
    ax.set_ylim(*lims)
    ax.set_xlabel(r"Target $\alpha$")
    ax.set_ylabel("Benign false-alarm rate")
    ax.set_title("(a) False alarms of COAT", pad=3)
    ax.grid(True, which="major")
    ax.legend(loc="upper left", frameon=False, handlelength=2.0, borderaxespad=0.1)
    tidy(ax)


def panel_outcomes(ax, out: pd.DataFrame, fams: list, title: str) -> None:
    o = out[out.system == "Gate-COAT"].set_index("heldout").reindex(fams)
    y = np.arange(len(fams))[::-1]
    left = np.zeros(len(fams))
    for key, col, lab, hatch in OUTCOME:
        v = 100 * o[key].to_numpy()
        ax.barh(y, v, left=left, height=0.72, color=col, edgecolor="white", linewidth=0.6,
                hatch=hatch, label=lab)
        left += v
    sup = out[out.system == "Gate-Sup"].set_index("heldout").reindex(fams)
    ax.plot(100 * sup["zd_alert"].to_numpy(), y, ls="none", marker="|", ms=9, mew=1.5,
            color="#0b0b0b", label="LightGBM gate alone")
    ax.set_title(title, pad=3)
    ax.set_yticks(y)
    ax.set_yticklabels([NICE.get(f, f) for f in fams])
    ax.set_xlim(0, 100)
    ax.set_xlabel("Unseen flows (%)")
    ax.tick_params(axis="y", length=0)
    tidy(ax, keep=("bottom",))


def panel_tradeoff(ax, cur: pd.DataFrame, title: str, first: bool) -> None:
    for g, st in GATE_STYLE.items():
        c = cur[cur.system == f"Gate-{g}"].groupby("alpha")[["benign_fpr", "zd_alert"]].mean().sort_index()
        c = c[c.benign_fpr > 0]
        ax.plot(c.benign_fpr, 100 * c.zd_alert, color=st["color"], ls=st["ls"], lw=st["lw"],
                label=st["label"], zorder=3 if g == "COAT" else 2)
        k = np.argmin(np.abs(np.log(c.index.to_numpy() / 0.01)))
        ax.plot(c.benign_fpr.iloc[k], 100 * c.zd_alert.iloc[k], marker=st["marker"], ms=3.4,
                color=st["color"], ls="none", zorder=4)
    cs = cur[cur.system == "ClosedSet"][["benign_fpr", "zd_alert"]].mean()
    ax.plot(cs.benign_fpr, 100 * cs.zd_alert, marker="x", ms=4.5, mew=1.0, color="#0b0b0b",
            ls="none", label="Closed-set LightGBM", zorder=5)
    ax.set_xscale("log")
    ax.set_xlim(8e-4, 0.3)
    ax.set_ylim(0, 100)
    ax.grid(True, which="major")
    ax.set_title(title, pad=3)
    ax.set_xlabel("Benign false-alarm rate")
    if first:
        ax.set_ylabel("Unseen flows alerted (%)")
    tidy(ax)


# ------------------------------------------------------------------ figures
def fig_results(results: str, out: str, sets) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(FULL_W, 1.95), layout="constrained",
                             gridspec_kw=dict(width_ratios=[0.95, 1, 1, 1]))
    panel_false_alarms(axes[0], results, sets)
    for j, (ds, title) in enumerate(sets, start=1):
        o = pd.read_csv(os.path.join(results, ds, "tables", "outcomes_main.csv"))
        panel_outcomes(axes[j], o, FAMILY_ORDER[ds], f"({'bcd'[j - 1]}) {title}")
    h_a = [Line2D([], [], ls="none", marker="o", ms=3.5, mew=0, color=GREY),
           Line2D([], [], ls="none", marker="D", ms=4.2, color="#0b0b0b"),
           Line2D([], [], color="#0b0b0b", lw=0.9, ls=(0, (3, 2)))]
    l_a = ["One run", "Mean", r"Target $\alpha$"]
    h, lab = axes[1].get_legend_handles_labels()
    order = [lab.index(k) for k in ("Novel", "Wrong family", "Silent", "LightGBM gate alone")]
    h, lab = [h[i] for i in order], [lab[i] for i in order]
    fig.legend(h_a + h, l_a + lab, loc="outside lower center", ncol=7, frameon=False,
               handlelength=1.8, columnspacing=1.6, handletextpad=0.5)
    fig.get_layout_engine().set(w_pad=0.04, wspace=0.06)
    save(fig, out, "fig_results")


def fig_tradeoff(results: str, out: str, sets) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(FULL_W, 2.2), sharey=True)
    for j, (ds, title) in enumerate(sets):
        panel_tradeoff(axes[j], load(os.path.join(results, ds, "raw"), "curves"), title, j == 0)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", bbox_to_anchor=(0.5, -0.17), ncol=7, frameon=False,
               handlelength=2.4, columnspacing=1.1)
    fig.subplots_adjust(wspace=0.12)
    save(fig, out, "fig_tradeoff")


def fig_validity(results: str, out: str, sets) -> None:
    gates = [("COAT", CAT[0], "o", "-"), ("Sup", CAT[1], "s", "--"), ("DkNN", CAT[2], "^", "-."),
             ("kNN", CAT[3], "D", ":"), ("AE", CAT[4], "v", (0, (5, 1, 1, 1))),
             ("IF", "#52514e", "x", (0, (1, 1)))]
    names = {"COAT": "COAT (ours)", "Sup": "LightGBM", "DkNN": "Deep kNN", "kNN": "kNN, raw",
             "AE": "Autoencoder", "IF": "Isolation Forest"}
    fig, axes = plt.subplots(1, 3, figsize=(FULL_W, 2.2), sharey=True)
    for j, (ds, title) in enumerate(sets):
        ax = axes[j]
        v = pd.read_csv(os.path.join(results, ds, "tables", "validity.csv"))
        ax.axhline(1.0, color="#8a8984", lw=0.8, ls=(0, (3, 2)))
        for g, col, mk, ls in gates:
            gv = v[v.gate == g].sort_values("alpha")
            ax.plot(gv.alpha, gv["mean"] / gv.alpha, color=col, marker=mk, ms=3, ls=ls, lw=1.0,
                    label=names[g])
        ax.set_xscale("log")
        ax.set_ylim(0.5, 1.5)
        ax.set_title(title, pad=3)
        ax.set_xlabel(r"Target $\alpha$")
        ax.grid(True, which="major")
        if j == 0:
            ax.set_ylabel(r"False-alarm rate / $\alpha$")
        tidy(ax)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", bbox_to_anchor=(0.5, -0.17), ncol=6, frameon=False,
               handlelength=2.4, columnspacing=1.4)
    fig.subplots_adjust(wspace=0.12)
    save(fig, out, "fig_validity")


def fig_auroc(results: str, out: str, sets) -> None:
    scores = [("COAT", "COAT (ours)"), ("CombRaw", "LightGBM + raw kNN"), ("Sup", "LightGBM"),
              ("DkNN", "Deep kNN"), ("DMaha", "Mahalanobis, emb."), ("kNN", "kNN, raw"),
              ("AE", "Autoencoder"), ("IF", "Isolation Forest"), ("-NegEnergy", "Energy, LightGBM"),
              ("D-Energy", "Energy, encoder"), ("1-MSP", "MSP, LightGBM"), ("D-MSP", "MSP, encoder")]
    fig, ax = plt.subplots(figsize=(FULL_W * 0.62, 2.6))
    y = np.arange(len(scores))[::-1]
    for ds, title in sets:
        a = pd.read_csv(os.path.join(results, ds, "tables", "auroc_mean.csv"), index_col=0).loc["Mean"]
        st = DS_STYLE[ds]
        ax.plot([a[s] for s, _ in scores], y, ls="none", marker=st["marker"], ms=4, color=st["color"],
                label=title)
    ax.axvline(0.5, color="#8a8984", lw=0.8, ls=(0, (3, 2)))
    ax.set_yticks(y)
    ax.set_yticklabels([lab for _, lab in scores])
    ax.set_xlim(0.35, 1.0)
    ax.set_xlabel("AUROC, benign test flows against unseen flows")
    ax.grid(True, axis="x")
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.17), ncol=3, frameon=False)
    tidy(ax, keep=("bottom",))
    save(fig, out, "fig_auroc")


def fig_stage2(results: str, out: str, sets) -> None:
    views = [("Attr-fused", "Gate-COAT", "Joined (COAT)", CAT[0], None),
             ("Attr-deep", "Gate-COAT/deep-attr", "Embedding only", CAT[2], None),
             ("Attr-raw", "Gate-COAT/raw-attr", "Raw features only", CAT[1], "////"),
             ("Attr-sm", "Gate-COAT/sm-attr", "Softmax", "#8a8984", None)]
    fig, axes = plt.subplots(1, 2, figsize=(FULL_W * 0.8, 2.0))
    x = np.arange(len(sets))
    w = 0.2
    for i, (sc, sysn, lab, col, hatch) in enumerate(views):
        auc, nov = [], []
        for ds, _ in sets:
            auc.append(pd.read_csv(os.path.join(results, ds, "tables", "attr_auroc_mean.csv"),
                                   index_col=0).loc["Mean", sc])
            o = pd.read_csv(os.path.join(results, ds, "tables", "outcomes_main.csv"))
            nov.append(100 * o[o.system == sysn]["zd_novel"].mean())
        for ax, vals in ((axes[0], auc), (axes[1], nov)):
            ax.bar(x + (i - 1.5) * w, vals, width=w * 0.92, color=col, hatch=hatch, edgecolor="white",
                   linewidth=0.5, label=lab)
    axes[0].set_ylim(0.4, 1.0)
    axes[0].axhline(0.5, color="#8a8984", lw=0.8, ls=(0, (3, 2)))
    axes[0].set_ylabel("AUROC, known attacks vs unseen")
    axes[1].set_ylabel("Unseen flows flagged novel (%)")
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels([t for _, t in sets])
        ax.grid(True, axis="y")
        ax.tick_params(axis="x", length=0)
        tidy(ax)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", bbox_to_anchor=(0.5, -0.12), ncol=4, frameon=False)
    fig.subplots_adjust(wspace=0.35)
    save(fig, out, "fig_stage2")


def fig_sensitivity(results: str, out: str, sets) -> None:
    fig, ax = plt.subplots(figsize=(FULL_W * 0.45, 2.0))
    for ds, title in sets:
        sk = pd.read_csv(os.path.join(results, ds, "tables", "sensitivity_k.csv"), header=[0, 1], index_col=0)
        k = sk.index.astype(int)
        st = DS_STYLE[ds]
        ax.plot(k, sk[("auroc_coat", "mean")], color=st["color"], marker=st["marker"], ms=3, lw=1.2,
                ls="-", label=f"{title}, COAT")
        ax.plot(k, sk[("auroc_dknn", "mean")], color=st["color"], marker=st["marker"], ms=3, lw=0.9,
                ls=":", mfc="white", label=f"{title}, deep kNN")
    ax.set_xscale("log")
    ax.set_xticks([1, 5, 10, 20, 50])
    ax.set_xticklabels(["1", "5", "10", "20", "50"])
    ax.set_xlabel("Neighbours $k$")
    ax.set_ylabel("AUROC")
    ax.grid(True, which="major")
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False, fontsize=6.4, ncol=1)
    tidy(ax)
    save(fig, out, "fig_sensitivity")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="results/figures")
    ap.add_argument("--datasets", nargs="+", default=[d for d, _ in DATASETS])
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    sets = [(d, t) for d, t in DATASETS if d in args.datasets]
    fig_results(args.results, args.out, sets)
    fig_tradeoff(args.results, args.out, sets)
    fig_validity(args.results, args.out, sets)
    fig_auroc(args.results, args.out, sets)
    fig_stage2(args.results, args.out, sets)
    fig_sensitivity(args.results, args.out, sets)


if __name__ == "__main__":
    main()
