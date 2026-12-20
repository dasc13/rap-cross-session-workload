# make_fig_effects.py -- Paper 1 Figure 3 (v0.10.5; v13, 20 Dec 2026: in-panel labels removed, the legend alone names the two effects): session effect vs cross-session workload-label effect in the
# similarity space, per representation and task, participant-level mean with 95 % bootstrap CI (10,000, seed 0).
#   session effect      = cos(same label, same session) - cos(same label, different session)
#   label effect        = cos(same label, different session) - cos(different label, different session)
#   python make_fig_effects.py --tag bal_v4all
import os, argparse, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
_HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(_HERE, "..", "results")
ENCS = [("labram", "LaBraM"), ("reve", "REVE"), ("bandpower", "Band power")]
def boot(x, n=10000, seed=0):
    x = np.asarray(x, float); m = x[np.random.RandomState(seed).randint(0, len(x), (n, len(x)))].mean(1)
    return x.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)
ap = argparse.ArgumentParser(); ap.add_argument("--tag", default="bal_v4all"); ap.add_argument("--out_suffix", default=""); a = ap.parse_args()
rows = []
for fam, fl in (("nback", "N-back"), ("matb", "MATB")):
    for e, el in ENCS:
        s = pd.read_csv(os.path.join(R, f"cogbci_{e}_{fam}_std_{a.tag}", "similarity.csv")).pivot_table(index="subject", columns="pair", values="cos")
        for name, d in (("session", s.same_label_same_session - s.same_label_diff_session),
                        ("label", s.same_label_diff_session - s.diff_label_diff_session)):
            m, lo, hi = boot(d.values); rows.append(dict(task=fl, rep=el, effect=name, mean=m, lo=lo, hi=hi, n=len(d)))
df = pd.DataFrame(rows)
plt.rcParams.update({"font.family": "serif", "font.size": 9})
fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.6), sharex=True)
for ax, fl in zip(axes, ("N-back", "MATB")):
    for i, (_, el) in enumerate(ENCS):
        y = len(ENCS) - 1 - i
        for eff, col, dy, lab in (("session", "#c0504d", 0.14, "Session effect (same label: same − different session)"),
                                  ("label", "#3f4a55", -0.14, "Workload-label effect (different sessions: same − different label)")):
            r = df[(df.task == fl) & (df.rep == el) & (df.effect == eff)].iloc[0]
            ax.errorbar(r["mean"], y + dy, xerr=[[r["mean"] - r["lo"]], [r["hi"] - r["mean"]]], fmt="o", color=col, ms=4.5, capsize=2.5, lw=1.1,
                        label=lab if (fl == "N-back" and i == 0) else None)
    ax.axvline(0, color="0.2", lw=0.9, ls="--"); ax.set_yticks(range(len(ENCS))); ax.set_yticklabels([el for _, el in ENCS][::-1])
    ax.set_title(fl, fontsize=9.5); ax.set_xlabel("Difference in mean cosine similarity"); ax.grid(axis="x", color="0.9", lw=0.6)
    ax.spines[["top", "right"]].set_visible(False); ax.set_ylim(-0.6, len(ENCS) - 0.4)
fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=8.5, loc="upper center", ncol=1, bbox_to_anchor=(0.5, 1.13))
fig.tight_layout(); od = os.path.join(_HERE, "..", "doc", "figures"); os.makedirs(od, exist_ok=True)
for ext in ("png", "pdf"): fig.savefig(os.path.join(od, f"fig_effects_{a.tag}{a.out_suffix}.{ext}"), dpi=300, bbox_inches="tight")
df.to_csv(os.path.join(od, f"fig_effects_{a.tag}{a.out_suffix}.csv"), index=False); print(df.round(3).to_string(index=False))
