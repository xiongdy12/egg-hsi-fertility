#!/usr/bin/env python3
"""
Figures 1, 2, S1, S3 and S4 of the revised paper, drawn from the output of paper_statistics.py.
(Figure S2, Grad-CAM, is drawn by gradcam_spatial.py.)

  python paper_figures.py --stats results_paper --data . --egg egg_example.npz --out figures

--data   folder with runs/ (selected bands) and rev1_data/spectra_reference.csv, needed for Figure S1
--egg    mean image of one public egg after each perturbation, needed for Figure 2a
"""
import argparse
import glob
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

MM = 1 / 25.4
BLUE, ORANGE, GREY, INK, GREEN = "#1f63b5", "#d95f1e", "#6B6B6B", "#111111", "#2f8f6b"
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8.5, "axes.titlesize": 8.5, "axes.titlelocation": "left", "axes.labelsize": 8.5,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "legend.frameon": False,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .6, "patch.linewidth": .6,
    "xtick.major.width": .6, "ytick.major.width": .6, "xtick.major.size": 3, "ytick.major.size": 3,
    "mathtext.default": "regular", "savefig.bbox": "tight", "pdf.fonttype": 42, "ps.fonttype": 42})
BOLD = dict(fontweight="bold", fontsize=9)


def day(d):
    return f"{d[:2]} {d[2:]}"


def errbar(ax, x, r, color, marker, **kw):
    ax.errorbar(x, r.dAUC, yerr=[r.dAUC - r.AUC_lo, r.AUC_hi - r.dAUC], color=color, marker=marker, ms=4.6, lw=1.1,
                elinewidth=.9, capsize=2, **kw)


def fig1(R):
    """balanced accuracy: (a) pooled, with 95 % intervals from resampled dates; (b) by acquisition date"""
    main, bench = R("lodo_main").set_index("model"), R("benchmark").set_index("pipeline")
    rs = pd.read_csv(R.dir / "random_split.csv").groupby("preprocessing").BA.agg(["mean", "std"])
    rows = [("SG2 + PLS-DA", bench.loc["B|SG2|PLS-DA"]), ("SNV + PLS-DA", main.loc["pls"]),
            ("C1, mean pooling", main.loc["ctrl"]), ("C2, Deep Sets", main.loc["sets"]),
            ("C2-L, large Deep Sets", main.loc["setsL"]), ("C3, permuted YOLO11s", main.loc["perm"]), ("YOLO11s", main.loc["yolo"]),
            ("PLS-DA + YOLO11s", main.loc["fus_yolo"]), ("Anchored C1", main.loc["a_ctrl"]),
            ("YOLO11s, 8 LED channels", bench.loc["yolo11s_led_k8"]), ("YOLO11s, simulated RGB", bench.loc["yolo11s_rgb"])]
    fig = plt.figure(figsize=(72.5 * MM, 97 * MM))
    ax = fig.add_axes([.425, .575, .555, .405])
    for i, (_, r) in enumerate(rows):
        ax.errorbar(r.BA, i, xerr=[[r.BA - r.BA_lo], [r.BA_hi - r.BA]], fmt="o", color=BLUE, ms=4.2, lw=1.1, capsize=2,
                    label="Leave-one-date-out, 95% CI" if i == 0 else None)
    pos = {n: i for i, (n, _) in enumerate(rows)}
    for i, k in ((0, "SG2"), (1, "SNV"), (pos["C1, mean pooling"], "C1"), (pos["YOLO11s"], "YOLO11s"), (pos["PLS-DA + YOLO11s"], "SNV + YOLO11s")):
        ax.errorbar(rs.loc[k, "mean"], i + .3, xerr=rs.loc[k, "std"], fmt="s", color=ORANGE, mfc="white", ms=3.6, lw=1.1,
                    label="Random split, mean ± SD (not a CI)" if i == 0 else None)
    ax.set_yticks(range(len(rows)), [n for n, _ in rows])
    ax.set_ylim(len(rows) - .5, -.6)
    ax.set_xlim(.66, .975)
    ax.set_xticks([.7, .8, .9])
    ax.set_xticks([.75, .85, .95], minor=True)
    ax.set_xlabel("Balanced accuracy", labelpad=2)
    ax.grid(axis="x", which="both", color="#e6e6e6", lw=.5)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    fig.legend(*ax.get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(.02, .486), handlelength=1.8,
               labelspacing=.25, borderaxespad=0)
    fig.text(0, .99, "(a)", va="top", **BOLD)
    fig.text(0, .398, "(b)", va="top", **BOLD)
    ax, d = fig.add_axes([.145, .115, .845, .235]), R("per_date")
    x, two = np.arange(len(d)), (d.IF > 0).to_numpy()
    for m, c, mk, nm, z in (("pls", GREY, "s", "PLS-DA", 1), ("yolo", BLUE, "o", "YOLO11s", 2), ("fus_yolo", INK, "D", "Fusion", 3)):
        ax.plot(x[two], d.loc[two, f"BA_{m}"], "-", color=c, lw=.8, marker=mk, ms=3, label=nm, zorder=z, clip_on=False)
        ax.plot(x[~two], d.loc[~two, f"Se_{m}"], marker=mk, ms=3.4, mfc="white", color=c, ls="none", zorder=z)
    ax.axvline(15.5, color=ORANGE, lw=.9, ls=(0, (3, 2)))
    ax.text(15.1, .475, "one-month gap", color="#a94413", fontsize=7.5, ha="right", va="center")
    ax.set_xticks(x, [day(v) for v in d.date], rotation=90, fontsize=7)
    ax.set_xlim(-.7, 24.7)
    ax.set_ylim(.44, 1.02)
    ax.set_yticks([.5, .6, .7, .8, .9, 1.])
    ax.set_ylabel("Bal. accuracy")
    ax.tick_params(axis="x", pad=1.5)
    ax.legend(loc="lower center", bbox_to_anchor=(.55, 1.0), ncols=3, handlelength=1.6, columnspacing=1.2, borderaxespad=.1)
    return fig


def fig2(R, egg):
    """spatial tests: (a) perturbations, (b) block size, (c) region removed, (d) projection width"""
    s, w = R("spatial").set_index(["design", "kind"]), R("width")
    img = np.load(egg)
    names = [("intact", "Intact"), ("1", "Pixels permuted"), ("4", "4-px blocks"), ("8", "8-px blocks"),
             ("16", "16-px blocks"), ("nocentre", "Centre removed"), ("norim", "Rim removed")]
    fig, yl = plt.figure(figsize=(157 * MM, 77 * MM)), (-.225, .03)

    def panel(rect, letter, x):
        a = fig.add_axes(rect)
        a.text(x, 1.05, f"({letter})", transform=a.transAxes, ha="right", va="bottom", **BOLD)
        a.axhline(0, color=GREY, lw=.7, zorder=0)
        return a
    for i, (k, nm) in enumerate(names):
        a = fig.add_axes([i / 7 + .006, .672, 1 / 7 - .012, .272])
        a.imshow(img[k], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        a.set_axis_off()
        a.text(.5, 1.01, nm, transform=a.transAxes, ha="center", va="bottom", fontsize=7.5)
    fig.text(-.012, .995, "(a)", va="top", **BOLD)
    te, re_ = s.loc["test time"], s.loc["retrained"]
    a, bt, br = panel([.085, .125, .325, .43], "b", -.19), [1, 2, 4, 8, 16, 32], [1, 2, 4, 8, 16, 32]
    errbar(a, np.log2(bt) + .06, te.loc[[f"block{b}" for b in bt]], ORANGE, "s", mfc="white", ls="--", label="Perturbed at test time only")
    errbar(a, np.log2(br) - .06, re_.loc[["permtrain", "block2", "block4", "block8", "block16", "block32"]], BLUE, "o", label="Retrained on perturbed cubes")
    a.set_xticks(np.log2(bt), [str(b) for b in bt])
    a.set_xlabel("Block size (pixels)")
    a.set_ylabel("Change in AUC")
    a.set_ylim(*yl)
    a.set_yticks([0, -.05, -.1, -.15, -.2])
    a.set_xlim(-.3, 5.35)
    a.legend(loc="lower right", bbox_to_anchor=(1.03, -.035), handlelength=2.2, borderaxespad=.2, labelspacing=.3)
    a = panel([.507, .125, .165, .43], "c", -.25)
    x = np.arange(3)
    errbar(a, x + .12, te.loc[["nocentre0.707m", "norim0.707m", "flat"]], ORANGE, "s", mfc="white", ls="none")
    errbar(a, x - .12, re_.loc[["nocentre0707", "norim0707", "flat"]], BLUE, "o", ls="none")
    a.set_xticks(x, ["No\ncentre", "No\nrim", "Flat"])
    a.set_ylabel("Change in AUC")
    a.set_ylim(*yl)
    a.set_yticks([0, -.05, -.1, -.15, -.2])
    a.set_xlim(-.5, 2.5)
    a = panel([.78, .125, .212, .43], "d", -.3)
    errbar(a, np.log2(w.k), w, INK, "D", ls="-")
    a.set_xticks(np.log2(w.k), [str(int(k)) for k in w.k])
    a.set_xlabel("Projection width k")
    a.set_ylabel("AUC gain over C1")
    a.set_ylim(-.012, .1)
    a.set_xlim(1.7, 6.3)
    return fig


def fig_s1(data):
    """spectral evidence: (a) mean spectra, (b) Fisher score, (c) selected bands, (d) learned LED centres"""
    df = pd.read_csv(Path(data) / "rev1_data/spectra_reference.csv")
    cols = [c for c in df.columns if re.fullmatch(r"\s*\d+(\.\d+)?\s*", str(c))]
    wl, X = np.array([float(c) for c in cols]), df[cols].to_numpy(float)
    Z = (X - X.mean(1, keepdims=True)) / X.std(1, keepdims=True)
    y = df["Sample ID"].astype(str).str.contains("Egg-F-", case=False).to_numpy()
    fisher = (Z[y].mean(0) - Z[~y].mean(0)) ** 2 / (Z[y].var(0) + Z[~y].var(0))

    def chosen(tags):
        return [json.load(open(f))["selected_nm"] for t in tags for f in sorted(glob.glob(f"{data}/runs/{t}/fold_*.json"))]
    seeds = ("", "_s1", "_s2", "_s3", "_s4")
    conc = chosen([f"{m}_concrete_k{k}{i}" for m in ("yolo11s", "specpool") for k in (3, 5, 8) for i in seeds])
    led = chosen([f"yolo11s_led_k{k}{i}" for k in (3, 5, 8) for i in seeds])
    assert (len(conc), len(led)) == (750, 375)
    bins = np.arange(370, 1021, 10.)

    def share(sets):
        return [100 * np.mean([any(a <= v < b for v in s) for s in sets]) for a, b in zip(bins[:-1], bins[1:])]
    fig, axs = plt.subplots(2, 2, figsize=(156 * MM, 96 * MM), sharex=True)
    fig.subplots_adjust(left=.095, right=.99, bottom=.105, top=.90, wspace=.26, hspace=.28)
    ax = axs[0, 0]
    for m, c, ls, nm in ((y, BLUE, "-", "Fertile (612 eggs)"), (~y, ORANGE, "--", "Infertile (616 eggs)")):
        mu, sd = Z[m].mean(0), Z[m].std(0)
        ax.fill_between(wl, mu - sd, mu + sd, color=c, alpha=.16, lw=0)
        ax.plot(wl, mu, color=c, ls=ls, lw=1.1, label=nm)
    ax.set_ylabel("SNV transmittance")
    fig.legend(*ax.get_legend_handles_labels(), loc="upper center", ncols=2, handlelength=2.2, columnspacing=2)
    ax = axs[0, 1]
    ax.plot(wl, fisher, color="black", lw=1.1)
    ax.set_ylabel("Fisher score")
    ax.set_ylim(-.02, .74)
    for lo, hi in ((480, 560), (640, 700)):
        k = np.where((wl >= lo) & (wl <= hi))[0]
        j = k[np.argmax(fisher[k])]
        ax.text(wl[j] + 14, fisher[j], f"{wl[j]:.0f} nm", fontsize=7.5, va="center", color=GREY)
    for ax, sets, lab in ((axs[1, 0], conc, "Networks with a selected\nband in the bin (%)"), (axs[1, 1], led, "Networks with an LED\ncentre in the bin (%)")):
        ax.bar((bins[:-1] + bins[1:]) / 2, share(sets), width=8.5, color="#5f5f5f", lw=0)
        ax.set_ylabel(lab)
        ax.set_xlabel("Wavelength (nm)")
        ax.set_ylim(0, 105)
    for ax, t in zip(axs.ravel(), "abcd"):
        ax.set_xlim(365, 1025)
        ax.set_xticks(range(400, 1001, 100))
        for lo, hi in ((510, 530), (665, 685)):
            ax.axvspan(lo, hi, color="#dcdcdc", lw=0, zorder=0)
        ax.text(-.155, 1.10, f"({t})", transform=ax.transAxes, va="top", **BOLD)
    return fig


def fig_s3(R):
    """balanced accuracy and AUC of late fusion against the weight of the cube model"""
    c = R("fusion_weight_curve")
    fig, axs = plt.subplots(1, 2, figsize=(150 * MM, 62 * MM))
    fig.subplots_adjust(left=.09, right=.985, bottom=.16, top=.83, wspace=.3)
    for ax, q, yl in ((axs[0], "BA", "Balanced accuracy"), (axs[1], "AUC", "AUC")):
        for m, col, mk, nm in (("yolo", BLUE, "o", "YOLO11s"), ("perm", "#7a7a7a", "v", "Permuted YOLO11s"),
                               ("sets", GREEN, "^", "Deep Sets"), ("setsL", "#8a5fb0", "D", "Large Deep Sets"),
                               ("ctrl", ORANGE, "s", "Mean pooling")):
            ax.plot(c.w, c[f"{q}_{m}"], color=col, marker=mk, ms=3, lw=1, label=nm)
        ax.axhline(c.loc[0, f"{q}_yolo"], color=GREY, lw=.8, ls="--")
        ax.axvline(.5, color="#cccccc", lw=.8, zorder=0)
        ax.set_xlabel("Weight w of the cube model")
        ax.set_ylabel(yl)
        ax.set_xlim(-.03, 1.03)
    axs[0].text(0, c.loc[0, "BA_yolo"] - .002, "PLS-DA alone", color=GREY, fontsize=7.5, va="top")
    fig.legend(*axs[0].get_legend_handles_labels(), loc="upper center", ncols=5, handlelength=1.8, columnspacing=1.4)
    fig.text(0, .9, "(a)", va="top", **BOLD)
    fig.text(.515, .9, "(b)", va="top", **BOLD)
    return fig


def fig_s4(R):
    """score drift in the forward split: medians and quartiles per test date and class"""
    te, tr = R("scores_forward"), R("scores_forward_inner")
    for q in (te, tr):
        q["fusion"] = (q.pls + q.yolo) / 2
    dates = list(dict.fromkeys(te.date))
    x = np.arange(len(dates))
    fig, axs = plt.subplots(1, 3, figsize=(172 * MM, 70 * MM), sharey=True)
    fig.subplots_adjust(left=.07, right=.995, bottom=.225, top=.79, wspace=.07)
    for ax, (m, nm) in zip(axs, (("pls", "PLS-DA"), ("yolo", "YOLO11s"), ("fusion", "Fusion"))):
        for j, (c, col, mk, lab) in enumerate(((1, BLUE, "o", "Fertile"), (0, ORANGE, "s", "Infertile"))):
            v = np.array([np.percentile(te[(te.date == d) & (te.fertile == c)][m], [50, 25, 75]) for d in dates])
            ax.errorbar(x + (.12 if j else -.12), v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], color=col, marker=mk, ms=4, lw=0,
                        elinewidth=.9, mfc="white" if j else col, label=f"{lab}, test dates (median, quartiles)", clip_on=False)
            ax.axhline(tr[tr.fertile == c][m].median(), color=col, lw=.9, ls="--" if j else "-", label=f"{lab}, training dates (median)")
        ax.axhline(.5, color=GREY, lw=.6, zorder=0)
        ax.axvline(.5, color="#cccccc", lw=.8, zorder=0)
        ax.set_xticks(x, [day(d) for d in dates], rotation=90)
        ax.set_title(nm)
        ax.set_ylim(-.03, 1.04)
        ax.set_xlim(-.6, 9.6)
    axs[0].set_ylabel("Predicted probability of fertility")
    fig.legend(*axs[0].get_legend_handles_labels(), loc="upper center", ncols=2, handlelength=1.8, columnspacing=2, labelspacing=.25)
    return fig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stats", default="results_paper")
    ap.add_argument("--data", default=".")
    ap.add_argument("--egg", default="egg_example.npz")
    ap.add_argument("--out", default="figures")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    def R(name):
        return pd.read_csv(Path(a.stats) / f"{name}.csv")
    R.dir = Path(a.stats)
    for nm, f in (("Fig1", lambda: fig1(R)), ("Fig2", lambda: fig2(R, a.egg)), ("FigS1", lambda: fig_s1(a.data)),
                  ("FigS3", lambda: fig_s3(R)), ("FigS4", lambda: fig_s4(R))):
        fig = f()
        fig.savefig(out / f"{nm}.pdf")
        fig.savefig(out / f"{nm}.png", dpi=200)
        plt.close(fig)
        print(out / f"{nm}.pdf")


if __name__ == "__main__":
    main()
