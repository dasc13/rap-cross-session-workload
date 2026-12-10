# subject_level_stats.py — participant-level inference for every results directory.
#
# Problem it fixes: the summaries written by run_a1_diagnostics.py, run_cross_session.py,
# run_decay.py and head_strength.py test over "subject-runs" (seed × test subject). A subject
# drawn as a test subject in several seeds appears several times, so those rows are not
# independent (pseudoreplication). Here every subject's accuracy is first averaged over the
# seeds in which it was a test subject, and all inference is over UNIQUE subjects:
#   Δ vs the matched reference, 95 % bootstrap CI of Δ (resampling subjects), Wilcoxon
#   signed-rank p over subjects, fraction of subjects improved, and the number of subjects
#   and their appearances per split.
# Nothing is re-run; it reads per_subject.csv in each results folder and writes
# summary_subject.csv / summary_subject.txt next to it.
#
#   python subject_level_stats.py                 # all results/* folders found
#   python subject_level_stats.py --dirs cogbci_reve_nback_std labram_std

import os, sys, argparse, glob
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

_HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(_HERE, "..", "results")
RNG = np.random.RandomState(0)


def boot_ci(x, n=5000):
    x = np.asarray(x, float)
    if len(x) < 3:
        return (np.nan, np.nan)
    idx = RNG.randint(0, len(x), size=(n, len(x)))
    m = x[idx].mean(1)
    return (float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5)))


def wil(x):
    x = np.asarray(x, float)
    if len(x) < 6 or np.abs(x).sum() == 0:
        return np.nan
    try:
        return float(wilcoxon(x).pvalue)
    except ValueError:
        return np.nan


def perm_p(x, n=20000):
    """Sign-flip permutation test for a mean difference of zero (matches the bootstrap CI's estimand)."""
    x = np.asarray(x, float)
    if len(x) < 6 or np.abs(x).sum() == 0:
        return np.nan
    obs = abs(x.mean())
    signs = RNG.choice([-1.0, 1.0], size=(n, len(x)))
    null = np.abs((signs * x).mean(1))
    return float((np.sum(null >= obs) + 1) / (n + 1))


def hodges_lehmann(x):
    """Median of Walsh averages — the location estimate paired with the Wilcoxon signed-rank test."""
    x = np.asarray(x, float)
    if len(x) == 0:
        return np.nan
    i, j = np.triu_indices(len(x))
    return float(np.median((x[i] + x[j]) / 2.0))


def paired_row(label, a, b, extra=None):
    """a, b: Series indexed by subject. Returns dict with subject-level stats of a - b.
    delta / ci95 / perm_p share one estimand (the mean difference); hl_delta / wilcoxon_p share another."""
    j = pd.concat([a, b], axis=1, join="inner").dropna()
    d = j.iloc[:, 0] - j.iloc[:, 1]
    lo, hi = boot_ci(d.values)
    r = dict(condition=label, mean_acc=float(j.iloc[:, 0].mean()), sd_subjects=float(j.iloc[:, 0].std()),
             n_subjects=int(len(d)), delta=float(d.mean()), ci95_lo=lo, ci95_hi=hi, perm_p=perm_p(d.values),
             hl_delta=hodges_lehmann(d.values), frac_improved=float((d > 0).mean()), wilcoxon_p=wil(d.values))
    if extra: r.update(extra)
    return r


# ------------------------------------------------------------------ format A: seed,subject,condition,acc
def format_conditions(df, kind):
    per = df.groupby(["condition", "subject"])["acc"].mean().unstack(0)      # subject × condition
    appear = df[df.condition == df.condition.iloc[0]].groupby("subject").size()
    rows = []
    base = per.get("baseline")
    for cond in per.columns:
        col = per[cond]
        if kind == "stew":
            ref = (per.get("baseline_block") if cond.endswith("_block") else
                   per.get("baseline_nested_subset") if cond.endswith("nested_tau") else base)
            if cond == "pseudo_half_retrieval":
                ref = pd.Series(0.5, index=col.index)
        elif "@" in cond:                                   # run_review_arms alignment arms: <cond>@<mode>
            c, mode = cond.split("@")
            if mode.startswith("causal_centre") and mode.endswith("_postwarm") and c == "baseline":
                ref = per.get("baseline@none_postwarm_" + mode.split("_")[2])   # matched unaligned baseline, same epochs
            else:
                ref = per.get(("baseline_within" if c in ("within_oracle",) else "baseline") + "@" + mode)
        elif cond.startswith("seq_"):                        # sequential write-back: seq_<mode>_t<tau>_s<session>
            ref = per.get("seq_baseline_s" + cond.split("_s")[-1])
        else:  # cogbci cross-session
            ref = (per.get("baseline_within") if (cond.endswith("_within") or cond == "within_oracle") else
                   per.get("baseline_nested_subset") if cond.endswith("nested") else base)
        if (cond.startswith("baseline") and not (cond.startswith("baseline@causal_centre") and cond.endswith("_postwarm"))) or cond.startswith("seq_baseline") or ref is None:
            rows.append(dict(condition=cond, mean_acc=float(col.mean()), sd_subjects=float(col.std()),
                             n_subjects=int(col.notna().sum()), delta=np.nan, ci95_lo=np.nan, ci95_hi=np.nan, perm_p=np.nan,
                             hl_delta=np.nan, frac_improved=np.nan, wilcoxon_p=np.nan))
        else:
            rows.append(paired_row(cond, col, ref))
    out = pd.DataFrame(rows)
    note = (f"unique subjects {per.shape[0]}; appearances per subject as test subject: "
            f"min {appear.min()}, median {appear.median():.0f}, max {appear.max()}")
    return out, note


# ------------------------------------------------------------------ format B: decay
def format_decay(df):
    w = df.groupby(["subject", "test"])[["calibrated", "population"]].mean().unstack(1)
    c, p = w["calibrated"], w["population"]
    rows = [paired_row("decay: calibrated within → week1", c["within"], c["week1"]),
            paired_row("decay: calibrated within → week2", c["within"], c["week2"]),
            paired_row("calibrated week1 → week2", c["week1"], c["week2"]),
            paired_row("calibrated − population, within", c["within"], p["within"]),
            paired_row("calibrated − population, week1", c["week1"], p["week1"]),
            paired_row("calibrated − population, week2", c["week2"], p["week2"])]
    means = (f"calibrated within {c['within'].mean():.3f} week1 {c['week1'].mean():.3f} week2 {c['week2'].mean():.3f} | "
             f"population {p['within'].mean():.3f} / {p['week1'].mean():.3f} / {p['week2'].mean():.3f}")
    return pd.DataFrame(rows), f"unique subjects {w.shape[0]}; {means}"


# ------------------------------------------------------------------ format C: head strength
def format_heads(df):
    per = df.groupby(["encoder", "head", "subject"])["acc"].mean()
    rows = []
    for enc in per.index.get_level_values(0).unique():
        for head in per.loc[enc].index.get_level_values(0).unique():
            col = per.loc[(enc, head)]
            lo, hi = boot_ci(col.values)
            rows.append(dict(condition=f"{enc} / {head}", mean_acc=float(col.mean()), sd_subjects=float(col.std()),
                             n_subjects=int(len(col)), delta=np.nan, ci95_lo=lo, ci95_hi=hi, perm_p=np.nan, hl_delta=np.nan, frac_improved=np.nan, wilcoxon_p=np.nan))
        heads = per.loc[enc].index.get_level_values(0).unique()
        if "logreg_C" in heads and "torch_linear" in heads:
            rows.append(paired_row(f"{enc}: logreg_C − torch_linear", per.loc[(enc, "logreg_C")], per.loc[(enc, "torch_linear")]))
        if "svm_rbf" in heads and "logreg_C" in heads:
            rows.append(paired_row(f"{enc}: svm_rbf − logreg_C", per.loc[(enc, "svm_rbf")], per.loc[(enc, "logreg_C")]))
    encs = list(per.index.get_level_values(0).unique())
    for i in range(len(encs)):
        for j in range(i + 1, len(encs)):
            a, b = encs[i], encs[j]
            if "logreg_C" in per.loc[a].index.get_level_values(0) and "logreg_C" in per.loc[b].index.get_level_values(0):
                rows.append(paired_row(f"{a} − {b} (logreg_C)", per.loc[(a, "logreg_C")], per.loc[(b, "logreg_C")]))
    return pd.DataFrame(rows), f"unique subjects {per.index.get_level_values(2).nunique()}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="*", default=None)
    args = ap.parse_args()
    dirs = args.dirs or [os.path.basename(d) for d in sorted(glob.glob(os.path.join(RES, "*"))) if os.path.isdir(d)]
    for name in dirs:
        path = os.path.join(RES, name, "per_subject.csv")
        if not os.path.exists(path):
            continue
        df = pd.read_csv(path)
        try:
            if {"calibrated", "population"} <= set(df.columns):
                out, note = format_decay(df)
            elif "head" in df.columns:
                out, note = format_heads(df)
            elif "condition" in df.columns:
                kind = "cogbci" if name.startswith("cogbci") else "stew"
                out, note = format_conditions(df, kind)
            else:
                print(f"[skip] {name}: unknown format"); continue
        except Exception as e:
            print(f"[fail] {name}: {e}"); continue
        out.to_csv(os.path.join(RES, name, "summary_subject.csv"), index=False)
        txt = (f"# {name} — participant-level inference (one value per subject = mean over seeds)\n# {note}\n"
               + out.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
        with open(os.path.join(RES, name, "summary_subject.txt"), "w", encoding="utf-8") as fh:
            fh.write(txt)
        print("\n" + txt)

    # ---- primary analysis (defined before the 29-subject re-run; SESOI fixed after the 20-subject results were seen):
    #      per representation, H0: mean Δ ≥ +0.05 vs H1: mean Δ < +0.05, where Δ = cross-session oracle − baseline on N-back,
    #      one value per participant. One-sided sign-flip permutation test on d_i − 0.05; Holm over the three representations;
    #      one-sided 95 % upper bootstrap bound on mean Δ. Conventional null-effect p-values stay in summary_subject.csv.
    SESOI = 0.05
    fam = []
    for enc in ["labram", "reve", "bandpower"]:
        path = os.path.join(RES, f"cogbci_{enc}_nback_std", "per_subject.csv")
        if not os.path.exists(path):
            continue
        ps = pd.read_csv(path); per = ps.groupby(["condition", "subject"])["acc"].mean().unstack(0)
        if "cross_oracle" not in per or "baseline" not in per:
            continue
        d = (per["cross_oracle"] - per["baseline"]).dropna().values
        e = d - SESOI
        obs = e.mean()
        signs = RNG.choice([-1.0, 1.0], size=(50000, len(e)))
        null = (signs * np.abs(e)).mean(1)                      # null distribution of the mean under H0 boundary (symmetric)
        p_one = float((np.sum(null <= obs) + 1) / (50000 + 1))
        idx = RNG.randint(0, len(d), size=(10000, len(d))); ub = float(np.percentile(d[idx].mean(1), 95))
        lo, hi = boot_ci(d)
        fam.append(dict(representation=enc, n=len(d), mean_delta=float(d.mean()), upper95_one_sided=ub,
                        ci95_lo_two_sided=lo, ci95_hi_two_sided=hi, p_one_sided_vs_sesoi=p_one))
    if fam:
        f = pd.DataFrame(fam)
        p = f["p_one_sided_vs_sesoi"].values; order = np.argsort(p); adj = np.empty_like(p); m = len(p); running = 0.0
        for rank, i in enumerate(order):
            running = max(running, (m - rank) * p[i]); adj[i] = min(1.0, running)
        f["p_holm"] = adj; f["sesoi"] = SESOI; f["upper_bound_below_sesoi"] = f["upper95_one_sided"] < SESOI
        out = os.path.join(RES, "primary_nback.csv"); f.to_csv(out, index=False)
        print("\n# Primary analysis: H0 mean Δ ≥ +0.05 vs H1 < +0.05 (cross-session oracle − baseline, N-back), one-sided sign-flip, Holm over 3\n"
              + f.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
