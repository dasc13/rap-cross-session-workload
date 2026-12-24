"""Paper 1, figures v14 (23 Dec 2026): final print size (Figs. 2 and 3: 7.16 in, IEEE two-column width), 9-pt lettering, embedded TrueType fonts.
Usage: python make_figs_v14.py   (run from src/). Reads the v13 CSV files in doc/figures and writes three PDFs there.
Values are plotted from the v13 summary CSVs; nothing is recomputed. Arial is used if installed, otherwise Liberation Sans (same widths)."""
import sys
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch, Patch, Polygon
OUT = Path(__file__).resolve().parent.parent / "doc" / "figures"; IN = Path(sys.argv[1]) if len(sys.argv) > 1 else OUT
have = {f.name for f in font_manager.fontManager.ttflist}; F = "Arial" if "Arial" in have else "Liberation Sans"
plt.rcParams.update({"font.family": F, "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9,
    "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "hatch.linewidth": .9,
    "mathtext.fontset": "custom", "mathtext.rm": F, "mathtext.it": F + ":italic", "mathtext.bf": F + ":bold", "mathtext.fallback": "stixsans"})
g = pd.read_csv(IN / "fig_gains_bal_v4all_xfit_v13.csv"); s = pd.read_csv(IN / "fig_effects_bal_v4all_v13.csv")

# Figure 1: architecture (top-to-bottom layout, 5.9 in wide)
W, H = 5.9, 5.72
fig = plt.figure(figsize=(W, H)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
G, B, P = ("#fbf0d6", "#c08a1e"), ("#e8ecf2", "#1f4e79"), ("#cfe4f5", "#4a90c2")
def box(xc, w, y0, y1, t, c):
    ax.add_patch(FancyBboxPatch((xc - w / 2, y0), w, y1 - y0, boxstyle="round,pad=0,rounding_size=.08", fc=c[0], ec=c[1], lw=1))
    ax.text(xc, (y0 + y1) / 2, t, ha="center", va="center", linespacing=1.35)
def arr(pts, c="k"):
    if len(pts) > 2: ax.plot(*zip(*pts[:-1]), color=c, lw=1.1, solid_capstyle="butt", solid_joinstyle="miter")
    ax.annotate("", pts[-1], pts[-2], arrowprops=dict(arrowstyle="-|>", color=c, lw=1.1, shrinkA=0, shrinkB=0, mutation_scale=9))
def frame(x0, x1, y0, y1, t):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=.1", fc="none", ec="#7a7a7a", lw=.9, ls=(0, (5, 3))))
    ax.text((x0 + x1) / 2, y1 - .14, t, weight="bold", ha="center", va="center")
frame(.05, 2.75, 2.36, 5.67, "Population path"); frame(3.35, 5.6, 2.36, 4.6, "Personal retrieval path")
l, q, c = 1.4, 4.475, 2.9
box(l, 1.75, 4.95, 5.38, "New EEG epoch $x$\n4 s, $C$ channels, 200 Hz", G)
box(l, 2.0, 4.15, 4.75, "Representation $f$\n(frozen LaBraM or REVE\nencoder, or band power)", G)
box(l, 1.75, 3.65, 3.95, "Embedding $e = f(x) \\in \\mathbb{R}^{D}$", G)
box(l, 2.5, 3.01, 3.45, "Population classifier $h$\n(linear, trained on other participants)", B)
box(l, 1.2, 2.48, 2.81, "$p_{\\mathrm{model}} = h(e)$", B)
for a, b in ((4.95, 4.75), (4.15, 3.95), (3.65, 3.45), (3.01, 2.81)): arr([(l, a), (l, b)])
box(q, 1.75, 3.88, 4.32, "Personal store $S_{s}$\n$\\{(e_{i},\\, \\tilde{y}_{i},\\, \\mathrm{session}_{i},\\, t_{i})\\}$", P)
box(q, 2.06, 3.25, 3.68, "Cosine similarity to $e$\ntop $k$ = 5 neighbours $N_{k}(e, S_{s})$", P)
box(q, 2.06, 2.45, 3.05, "$p_{\\mathrm{prior}}(y) = (n_{y} + 1)\\,/\\,(k + K)$\nunweighted count; cosine-\nweighted variant also tested", P)
arr([(q, 3.88), (q, 3.68)]); arr([(q, 3.25), (q, 3.05)])
arr([(l + .875, 3.8), (3.05, 3.8), (3.05, 3.465), (q - 1.03, 3.465)]); ax.text(3.05, 3.9, "query $e$", ha="center", va="center")
box(c, 3.3, 1.72, 2.16, "Reweighting\n$p_{\\mathrm{final}}(y) \\propto p_{\\mathrm{model}}(y)\\, \\cdot\\, p_{\\mathrm{prior}}(y)\\,/\\,p_{\\mathrm{pop}}(y)$", B)
arr([(1.6, 2.48), (1.6, 2.16)]); arr([(4.2, 2.45), (4.2, 2.16)])
box(c, 2.35, 1.21, 1.52, "Prediction $\\hat{y} = \\mathrm{argmax}_{y}\\; p_{\\mathrm{final}}(y)$", B); arr([(c, 1.72), (c, 1.52)])
ax.add_patch(Polygon([(c - 1.35, .74), (c, 1.02), (c + 1.35, .74), (c, .46)], fc=B[0], ec=B[1], lw=1))
ax.text(c, .74, "$\\mathrm{max}_{y}\\; p_{\\mathrm{final}}(y) \\geq \\tau$ ?", ha="center", va="center"); arr([(c, 1.21), (c, 1.02)])
box(c, .8, .03, .27, "Discard", ("#eeeeee", "#7f7f7f")); arr([(c, .46), (c, .27)]); ax.text(c - .08, .375, "no", ha="right", va="center")
arr([(c + 1.35, .74), (5.78, .74), (5.78, 4.1), (q + .875, 4.1)], "#4a90c2")
ax.text(4.32, .84, "yes: write back $(e, \\hat{y})$", color="#2c6a9a", va="bottom")
fig.savefig(OUT / "fig1_architecture_v14.pdf"); plt.close(fig)

# Figure 2: accuracy gains
C = {"labram": "#1f4e79", "reve": "#4a90c2", "bandpower": "#dfa02c"}; N = {"labram": "LaBraM", "reve": "REVE", "bandpower": "Band power"}
fig, axs = plt.subplots(1, 2, figsize=(7.16, 3.0), sharey=True, gridspec_kw=dict(width_ratios=[2, 3], wspace=.05))
fig.subplots_adjust(left=.085, right=.995, top=.82, bottom=.2); w = .27
lab = (["STEW\n(n = 47)", "COG-BCI\n(n = 27)"], ["True labels,\nall participants\n(n = 27)", "Independent test\nC1b (n = 7),\ninconclusive", "Self-labelled,\nnested τ\n(n = 27)"])
for j, (ax, pn) in enumerate(zip(axs, "ab")):
    d = g[g.panel == pn]; st = list(dict.fromkeys(d.setting))
    if j: ax.axhline(5, color="#444", lw=.9, ls=(0, (4, 3)), zorder=1); ax.text(2.48, 5.5, "+5 points", ha="right", va="bottom")
    for i, q in enumerate(st):
        for k, e in enumerate(C):
            r = d[(d.setting == q) & (d.encoder == e)].iloc[0]; x = i + (k - 1) * w; h = "C1b" in q
            ax.bar(x, r["mean"], w * .94, color="white" if h else C[e], edgecolor=C[e], hatch="/////" if h else None, lw=1.1 if h else 0, zorder=2)
            ax.errorbar(x, r["mean"], yerr=[[r["mean"] - r.ci_lo], [r.ci_hi - r["mean"]]], color="#222", lw=1, capsize=2.5, zorder=3)
            up = r["mean"] >= 0; y = r.ci_hi + .5 if up else r.ci_lo - .5
            if j and up and 2 < y < 5.6: y = 5.6
            ax.text(x, y, f"{r['mean']:+.1f}".replace("-", "−"), ha="center", va="bottom" if up else "top")
    ax.set_xticks(range(len(st)), lab[j]); ax.tick_params(axis="x", length=0); ax.axhline(0, color="k", lw=.8, zorder=1); ax.set_xlim(-.5, len(st) - .5)
    ax.set_ylim(-7.5, 29); ax.set_yticks(range(-5, 26, 5)); ax.grid(axis="y", color="#e3e3e3", lw=.6); ax.set_axisbelow(True)
    ax.set_title(("(a) Within one session, true-label store", "(b) Across sessions, COG-BCI N-back")[j], loc="left")
axs[0].set_ylabel("Accuracy gain over\npopulation head (points)")
fig.legend(handles=[Patch(color=C[e], label=N[e]) for e in C] + [Patch(fc="white", ec="#555", hatch="/////", label="Registered independent test (C1b)")],
           loc="upper center", ncols=4, bbox_to_anchor=(.53, 1.0), columnspacing=1.6, handlelength=1.6)
fig.savefig(OUT / "fig_gains_v14.pdf"); plt.close(fig)

# Figure 3: session effect versus workload-label effect
fig, axs = plt.subplots(1, 2, figsize=(7.16, 2.55), sharey=True, sharex=True, gridspec_kw=dict(wspace=.07)); fig.subplots_adjust(left=.115, right=.985, top=.74, bottom=.2)
reps = ["LaBraM", "REVE", "Band power"]
K = {"session": ("#c0504d", "o", -.13, "Session effect (same label: same − different session)"), "label": ("#3b4a5a", "s", .13, "Workload-label effect (different sessions: same − different label)")}
for ax, t in zip(axs, ("N-back", "MATB")):
    for ef, (c, m, o, l) in K.items():
        d = s[(s.task == t) & (s.effect == ef)].set_index("rep").loc[reps]
        ax.errorbar(d["mean"], np.arange(3) + o, xerr=[d["mean"] - d.lo, d.hi - d["mean"]], fmt=m, color=c, ms=5, lw=1.2, capsize=3, label=l)
    ax.axvline(0, color="#444", lw=.9, ls=(0, (4, 3)), zorder=1); ax.set_title(t, loc="left"); ax.grid(axis="x", color="#e3e3e3", lw=.6); ax.set_axisbelow(True)
    ax.set_xlabel("Difference in mean cosine similarity")
axs[0].set_yticks(range(3), reps); axs[0].set_ylim(2.5, -.5); axs[0].set_xlim(-.012, .212); axs[0].set_xticks([0, .05, .1, .15, .2])
h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc="upper center", ncols=1, bbox_to_anchor=(.55, 1.01))
fig.savefig(OUT / "fig_effects_v14.pdf"); plt.close(fig)
