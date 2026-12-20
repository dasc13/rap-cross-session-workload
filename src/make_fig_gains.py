# make_fig_gains.py -- Paper 1 summary figure (v13, 20 Dec 2026: panel-(b) labels on three lines, 'nested τ' as in Table IV; legend key for hatched C1b bars): gain over the population head by setting, with 95% CIs.
# (a) within one session, true-label store: STEW and COG-BCI; (b) across sessions on COG-BCI N-back:
# true-label store (development set), true-label store on the C1b unseen participants, self-labelled store (nested tau*).
# Bars = participant-level mean difference (percentage points); whiskers = two-sided 95% bootstrap CI over
# participants (summary_subject.csv from subject_level_stats.py; C1b: 10,000 resamples, seed 0). Dashed line = +5 points.
#   python make_fig_gains.py --cogbci_tag v4dev        (now)    |    --cogbci_tag bal_v4all   (after run_v4all.bat)
import os, argparse, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
_HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(_HERE, "..", "results")
ENCS = [("labram", "LaBraM", "#1f4e79"), ("reve", "REVE", "#4a90c2"), ("bandpower", "Band power", "#e0a030")]   # v13 palette shared with Figs 1 and 3 (red reserved for the session effect)
STEW = {"labram": "labram_std", "reve": "reve_std", "bandpower": "bandpower"}


def row(path, cond):
    t = pd.read_csv(path).set_index("condition").loc[cond]
    return 100 * t.delta, 100 * t.ci95_lo, 100 * t.ci95_hi, int(t.n_subjects)


def boot(d, n=10000, seed=0):
    m = d[np.random.RandomState(seed).randint(0, len(d), (n, len(d)))].mean(1)
    return 100 * d.mean(), 100 * np.percentile(m, 2.5), 100 * np.percentile(m, 97.5), len(d)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--cogbci_tag", default="v4dev"); ap.add_argument("--no_c1b", action="store_true"); ap.add_argument("--nested_tag", default=None, help="results tag for the self-labelled (nested tau) row, e.g. bal_xfit_v4all"); ap.add_argument("--out_suffix", default="", help="appended to the output file names (v0.12/v1.1: _v12)")
    a = ap.parse_args()
    cog = lambda e: os.path.join(R, f"cogbci_{e}_nback_std_{a.cogbci_tag}", "summary_subject.csv")
    c1b = pd.read_csv(os.path.join(R, "c1b_v4_unseen", "per_subject.csv"))
    ncog = row(cog("labram"), "within_oracle")[3]
    nst = row(os.path.join(R, "labram_std", "summary_subject.csv"), "a1_oracle")[3]
    A = {f"STEW\n(n = {nst})": {e: row(os.path.join(R, STEW[e], "summary_subject.csv"), "a1_oracle") for e, _, _ in ENCS},
         f"COG-BCI\n(n = {ncog})": {e: row(cog(e), "within_oracle") for e, _, _ in ENCS}}
    B = {(f"True labels,\ndevelopment\n(n = {ncog})" if "dev" in a.cogbci_tag else f"True labels,\nall participants\n(n = {ncog})"): {e: row(cog(e), "cross_oracle") for e, _, _ in ENCS}}
    if not a.no_c1b:
        B["Independent test\nC1b (n = 7),\ninconclusive"] = {e: boot(c1b[c1b.encoder == e].d.values) for e, _, _ in ENCS}
    cogn = (lambda e: os.path.join(R, f"cogbci_{e}_nback_std_{a.nested_tag}", "summary_subject.csv")) if a.nested_tag else cog
    B[f"Self-labelled,\nnested τ\n(n = {row(cogn('labram'), 'cross_predicted_nested')[3]})" if a.nested_tag else f"Self-labelled,\nnested τ* (n = {row(cog('labram'), 'cross_predicted_nested')[3]})"] = {e: row(cogn(e), "cross_predicted_nested") for e, _, _ in ENCS}

    plt.rcParams.update({"font.family": "serif", "font.size": 8.5})
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.9), gridspec_kw={"width_ratios": [2, len(B)]}, sharey=True)
    w = 0.26
    for ax, groups, title in zip(axes, (A, B), ("(a) Within one session, true-label store", "(b) Across sessions, COG-BCI N-back")):
        for gi, (g, vals) in enumerate(groups.items()):
            for ei, (e, lab, col) in enumerate(ENCS):
                m, lo, hi, _ = vals[e]; x = gi + (ei - 1) * w
                c1b_bar = ax is axes[1] and g.startswith("Independent test")      # registered independent test: hatched, inconclusive
                ax.bar(x, m, w, color=col, label=lab if gi == 0 else None, hatch="////" if c1b_bar else None, edgecolor="white" if c1b_bar else None, linewidth=0)
                ax.errorbar(x, m, yerr=[[m - lo], [hi - m]], fmt="none", ecolor="0.25", elinewidth=0.8, capsize=2)
                ax.text(x, (hi if m >= 0 else lo) + (0.8 if m >= 0 else -0.8), f"{m:+.1f}", ha="center",
                        va="bottom" if m >= 0 else "top", fontsize=6.5,
                        bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none"))
        ax.set_xticks(range(len(groups))); ax.set_xticklabels(list(groups), fontsize=7.5)
        ax.axhline(0, color="0.3", lw=0.6); ax.set_title(title, fontsize=8.5, loc="left")
        ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", color="0.9", lw=0.5); ax.set_axisbelow(True)
    axes[1].axhline(5, color="0.4", lw=0.8, ls="--"); axes[1].text(len(B) - 0.5, 5.3, "+5 points", ha="right", va="bottom", fontsize=6.5, color="0.3")
    axes[0].set_ylabel("Accuracy gain over\npopulation head (points)")
    allv = [v for G in (A, B) for d in G.values() for v in d.values()]
    axes[0].set_ylim(min(v[2 - 1] for v in allv) - 3.0, max(v[2] for v in allv) + 3.0)
    h, l = axes[0].get_legend_handles_labels()
    if not a.no_c1b:                                                    # legend key for the hatched C1b bars
        from matplotlib.patches import Patch
        h.append(Patch(facecolor="0.55", edgecolor="white", hatch="////", linewidth=0)); l.append("Registered independent test (C1b)")
    fig.legend(h, l, frameon=False, fontsize=7.5, loc="upper center", ncol=len(h), bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout()
    od = os.path.join(_HERE, "..", "doc", "figures"); os.makedirs(od, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(od, f"fig_gains_{a.cogbci_tag}{'_xfit' if a.nested_tag else ''}{a.out_suffix}.{ext}"), dpi=300, bbox_inches="tight")
    rows = [dict(panel=p, setting=g.replace("\n", " "), encoder=e, mean=v[0], ci_lo=v[1], ci_hi=v[2], n=v[3])
            for p, G in (("a", A), ("b", B)) for g, d in G.items() for e, v in d.items()]
    pd.DataFrame(rows).to_csv(os.path.join(od, f"fig_gains_{a.cogbci_tag}{'_xfit' if a.nested_tag else ''}{a.out_suffix}.csv"), index=False)
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:+.1f}"), f"\nwritten to {od}")


if __name__ == "__main__":
    main()
