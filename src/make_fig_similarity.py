# make_fig_similarity.py -- Paper 1 Figure 3: COG-BCI similarity structure for standardised LaBraM
# (mean cosine by pair type, mean ± SEM over participants), N-back and MATB.
#   python make_fig_similarity.py --tag bal_v4all
import os, argparse, pandas as pd, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
_HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(_HERE, "..", "results")
PAIRS = [("same_label_same_session", "same label\nsame session"), ("diff_label_same_session", "diff. label\nsame session"),
         ("same_label_diff_session", "same label\ndiff. session"), ("diff_label_diff_session", "diff. label\ndiff. session"),
         ("rest_same_session", "rest, same\nsession"), ("rest_session1_vs_3", "rest, session\n1 vs 3"), ("between_subjects", "between\nsubjects")]
ap = argparse.ArgumentParser(); ap.add_argument("--tag", default="bal_v4all"); ap.add_argument("--encoder", default="labram"); a = ap.parse_args()
fig, ax = plt.subplots(figsize=(7.9, 3.4)); w = 0.38
for i, (fam, lab, col) in enumerate((("nback", "N-back", "#2c7bb6"), ("matb", "MATB", "#d4622b"))):
    s = pd.read_csv(os.path.join(R, f"cogbci_{a.encoder}_{fam}_std_{a.tag}", "similarity.csv")); g = s.groupby("pair")["cos"]
    m = [g.mean()[p] for p, _ in PAIRS]; e = [g.sem()[p] for p, _ in PAIRS]; x = np.arange(len(PAIRS)) + (i - 0.5) * w
    ax.bar(x, m, w, color=col, label=lab); ax.errorbar(x, m, yerr=e, fmt="none", ecolor="0.4", capsize=2, lw=0.8)
    for xi, mi, ei in zip(x, m, e): ax.text(xi, mi + ei + 0.002 if mi >= 0 else ei + 0.002, f"{mi:.2f}", ha="center", va="bottom", fontsize=7)
ax.set_xticks(range(len(PAIRS))); ax.set_xticklabels([l for _, l in PAIRS], fontsize=8)
ax.set_ylabel(f"mean cosine (standardised {'LaBraM' if a.encoder == 'labram' else a.encoder})"); ax.axhline(0, color="0.85", lw=0.8)
ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", color="0.92"); ax.set_axisbelow(True); ax.legend(frameon=False)
fig.tight_layout(); od = os.path.join(_HERE, "..", "doc", "figures"); os.makedirs(od, exist_ok=True)
for ext in ("png", "pdf"): fig.savefig(os.path.join(od, f"fig_similarity_{a.tag}.{ext}"), dpi=300, bbox_inches="tight")
print("written", od)
