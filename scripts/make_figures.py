"""Figures for the paper (vector PDF, print friendly).

Usage:
    python scripts/make_figures.py --raw results/raw --tables results/tables --out results/figures
"""

import argparse
import glob
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import font_manager  # noqa: E402

# Times-like font to match the IET template (TeX Gyre Termes if available)
for path in glob.glob("/usr/share/texmf/fonts/opentype/public/tex-gyre/texgyretermes-*.otf"):
    font_manager.fontManager.addfont(path)
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["TeX Gyre Termes", "Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8.5,
    "legend.fontsize": 7,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "axes.edgecolor": "#52514e",
    "axes.labelcolor": "#0b0b0b",
    "xtick.color": "#52514e",
    "ytick.color": "#52514e",
    "grid.color": "#e4e3df",
    "grid.linewidth": 0.5,
    "pdf.fonttype": 42,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})

COL_W = 8.8 / 2.54            # one IET column, inches
FULL_W = 18.0 / 2.54          # both columns
# validated categorical order (slots 1-5); secondary encoding by marker + dash
STYLE = {
    "Comb": dict(color="#2a78d6", marker="o", ls="-", lw=1.6, label="Combined (ours)"),
    "Sup": dict(color="#eb6834", marker="s", ls="--", lw=1.0, label="Supervised"),
    "kNN": dict(color="#1baf7a", marker="^", ls="-.", lw=1.0, label="kNN"),
    "AE": dict(color="#eda100", marker="D", ls=":", lw=1.0, label="Autoencoder"),
    "IF": dict(color="#e87ba4", marker="v", ls=(0, (5, 1, 1, 1)), lw=1.0, label="Isolation Forest"),
}
GATES = ["Comb", "Sup", "kNN", "AE", "IF"]
NICE = {"BruteForce": "Brute force"}


def load(raw, stem):
    return pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(raw, f"{stem}_seed*.csv")))],
                     ignore_index=True)


def panel_validity(ax, val):
    alphas = np.sort(val["alpha"].unique())
    ax.plot(alphas, alphas, color="#8a8984", lw=0.8, ls="--", zorder=1)
    for i, g in enumerate(GATES):
        d = val[val.gate == g].groupby("alpha")["benign_test_fpr"]
        mean, lo, hi = d.mean(), d.min(), d.max()
        x = mean.index.to_numpy() * (1 + 0.06 * (i - 2))   # small dodge so bars do not overlap
        st = STYLE[g]
        yerr = np.clip(np.vstack([mean - lo, hi - mean]), 0, None)
        ax.errorbar(x, mean.to_numpy(), yerr=yerr, color=st["color"],
                    marker=st["marker"], ms=3.2, lw=0, elinewidth=0.7, capsize=0, zorder=3,
                    label=st["label"])
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"Target false-alarm rate $\alpha$")
    ax.set_ylabel("Benign false-alarm rate (test)")
    ax.grid(True, which="major")


def panel_tradeoff(ax, cur, family, show_ylabel):
    c = cur[cur.heldout == family]
    for g in GATES:
        d = c[c.system == f"Gate-{g}"].groupby("alpha")[["benign_fpr", "zd_alert"]].mean()
        st = STYLE[g]
        ax.plot(d["benign_fpr"], d["zd_alert"], color=st["color"], ls=st["ls"], lw=st["lw"],
                marker=st["marker"], ms=2.6, markevery=6, label=st["label"],
                zorder=3 if g == "Comb" else 2)
    cs = c[c.system == "ClosedSet"][["benign_fpr", "zd_alert"]].mean()
    ax.plot([cs["benign_fpr"]], [cs["zd_alert"]], marker="X", ms=6, color="#0b0b0b", lw=0,
            label="Closed-set LightGBM", zorder=4)
    ax.axvline(0.01, color="#8a8984", lw=0.6, ls=":", zorder=1)
    ax.set_xscale("log")
    ax.set_xlim(8e-4, 0.32)
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("Benign false-alarm rate")
    if show_ylabel:
        ax.set_ylabel("Unseen flows alerted")
    ax.grid(True, which="major")


def fig_results(val, cur, out, families=("Recon", "Web", "BruteForce")):
    fig, axes = plt.subplots(1, 4, figsize=(FULL_W, 2.05), gridspec_kw=dict(wspace=0.42))
    fig.subplots_adjust(bottom=0.35, top=0.89)
    panel_validity(axes[0], val)
    axes[0].set_title("(a) Validity", loc="left")
    for k, fam in enumerate(families):
        panel_tradeoff(axes[k + 1], cur, fam, show_ylabel=(k == 0))
        axes[k + 1].set_title(f"({'bcd'[k]}) Unseen family: {NICE.get(fam, fam)}", loc="left")
    h, l = axes[1].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, 0.0),
               handlelength=2.6, columnspacing=1.4)
    fig.savefig(os.path.join(out, "fig_results.pdf"))
    fig.savefig(os.path.join(out, "fig_results.png"), dpi=200)
    plt.close(fig)


def fig_outcomes(met, out, alpha=0.01, beta=0.05):
    fams = ["DDoS", "DoS", "Mirai", "Recon", "Spoofing", "Web", "BruteForce"]
    systems = [("ClosedSet", "Closed-set"), ("Energy-OSR", "Energy OSR"), ("Gate-Comb", "Ours")]
    rows = []
    for s, name in systems:
        d = met[met.system == s]
        if s == "Energy-OSR":
            d = d[d.beta == beta]
        elif s != "ClosedSet":
            d = d[(d.alpha == alpha) & (d.beta == beta)]
        g = d.groupby("heldout")[["zd_silent", "zd_misattr", "zd_novel"]].mean().reindex(fams)
        g["system"] = name
        rows.append(g)
    tab = pd.concat(rows).reset_index()
    colors = {"zd_silent": "#2a78d6", "zd_misattr": "#eb6834", "zd_novel": "#1baf7a"}
    hatches = {"zd_silent": "////", "zd_misattr": "....", "zd_novel": ""}
    labels = {"zd_silent": "Silent miss", "zd_misattr": "Alert, wrong family", "zd_novel": "Flagged novel"}
    fig, ax = plt.subplots(figsize=(COL_W, 2.6))
    ypos, yt, yl = 0.0, [], []
    for fam in fams:
        for _, name in systems:
            r = tab[(tab.heldout == fam) & (tab.system == name)].iloc[0]
            left = 0.0
            for k in ("zd_silent", "zd_misattr", "zd_novel"):
                ax.barh(ypos, r[k], left=left, height=0.8, color=colors[k], hatch=hatches[k],
                        edgecolor="#fcfcfb", linewidth=0.6)
                left += r[k]
            yt.append(ypos)
            yl.append(f"{fam}: {name}")
            ypos += 1
        ypos += 0.6
    ax.set_yticks(yt)
    ax.set_yticklabels(yl, fontsize=6)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("Share of unseen-family flows")
    handles = [plt.Rectangle((0, 0), 1, 1, color=colors[k], hatch=hatches[k], ec="#fcfcfb")
               for k in labels]
    ax.legend(handles, labels.values(), loc="lower center", bbox_to_anchor=(0.4, 1.0), ncol=3,
              frameon=False)
    fig.savefig(os.path.join(out, "fig_outcomes.pdf"))
    fig.savefig(os.path.join(out, "fig_outcomes.png"), dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="results/raw")
    ap.add_argument("--out", default="results/figures")
    ap.add_argument("--families", default="Recon,Web,BruteForce")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    val = load(args.raw, "validity")
    cur = load(args.raw, "curves")
    met = load(args.raw, "metrics")
    fig_results(val, cur, args.out, tuple(args.families.split(",")))
    fig_outcomes(met, args.out)
    print("figures written to", args.out)


if __name__ == "__main__":
    main()
