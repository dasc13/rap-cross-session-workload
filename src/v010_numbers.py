# v010_numbers.py -- collect every COG-BCI number used in Paper 1 v0.10 from the *_bal_v4all results
# (27 unique v4 recordings) into doc/v010_numbers.json. Conditions that subject_level_stats.py already
# summarised are read from summary_subject.csv; derived contrasts are computed here with the same
# estimators (participant means over splits, 95 % bootstrap CI over participants, sign-flip permutation p).
import os, sys, json, numpy as np, pandas as pd
_HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _HERE)
R = os.path.join(_HERE, "..", "results"); TAG = "bal_v4all"
ENCS = ["labram", "reve", "bandpower"]; FAMS = ["nback", "matb"]

def boot(x, n=5000, seed=0):
    x = np.asarray(x, float); r = np.random.RandomState(seed)
    m = x[r.randint(0, len(x), (n, len(x)))].mean(1); return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))
def perm(x, n=20000, seed=0):
    x = np.asarray(x, float)
    if np.abs(x).sum() == 0: return 1.0
    s = np.random.RandomState(seed).choice([-1.0, 1.0], (n, len(x)))
    return float((np.sum(np.abs((s * x).mean(1)) >= abs(x.mean())) + 1) / (n + 1))
def stat(d):
    d = np.asarray(d, float); lo, hi = boot(d); return dict(delta=float(d.mean()), lo=lo, hi=hi, p=perm(d), n=len(d))
def ss(dirname):
    t = pd.read_csv(os.path.join(R, dirname, "summary_subject.csv")); t["condition"] = t["condition"].astype(str)
    return {r.condition: dict(mean=r.mean_acc, delta=r.delta, lo=r.ci95_lo, hi=r.ci95_hi, p=r.perm_p, n=int(r.n_subjects)) for r in t.itertuples()}
def subj_means(df, cond):
    return df[df.condition == cond].groupby("subject")["acc"].mean()

out = {}
for e in ENCS:
    for f in FAMS:
        k = f"{e}_{f}"; o = out[k] = {}
        cs = f"cogbci_{e}_{f}_std_{TAG}"; o["cs"] = ss(cs)
        ps = pd.read_csv(os.path.join(R, cs, "per_subject.csv"))
        # fusion vs prior alone (A6)
        for a, b, name in (("cross_oracle", "retrieval_only_cross", "fusion_minus_prior_cross"),
                           ("within_oracle", "retrieval_only_within", "fusion_minus_prior_within")):
            j = pd.concat([subj_means(ps, a), subj_means(ps, b)], axis=1).dropna(); o[name] = stat(j.iloc[:, 0] - j.iloc[:, 1])
        for c in ("baseline", "baseline_within", "retrieval_only_cross", "retrieval_only_within", "cross_oracle", "within_oracle"):
            o.setdefault("means", {})[c] = float(subj_means(ps, c).mean())
        # similarity (A3)
        sim = pd.read_csv(os.path.join(R, cs, "similarity.csv"))
        g = sim.groupby("pair")["cos"]; o["sim"] = {p: dict(mean=float(m), sem=float(s)) for p, m, s in zip(g.mean().index, g.mean().values, g.sem().values)}
        sd = sim.pivot_table(index="subject", columns="pair", values="cos")
        o["sim_contrast"] = {"session_effect": stat(sd.same_label_same_session - sd.same_label_diff_session),
                             "label_effect_cross": stat(sd.same_label_diff_session - sd.diff_label_diff_session),
                             "frac_label_cross_pos": float((sd.same_label_diff_session > sd.diff_label_diff_session).mean())}
        # decay
        dd = f"cogbci_decay_{e}_{f}_std_{TAG}"; dp = pd.read_csv(os.path.join(R, dd, "per_subject.csv"))
        w = dp.groupby(["subject", "test"])[["calibrated", "population"]].mean().unstack("test")
        o["decay"] = {"cal": {t: float(w["calibrated"][t].mean()) for t in ("within", "week1", "week2")},
                      "pop": {t: float(w["population"][t].mean()) for t in ("within", "week1", "week2")},
                      "change_w1": stat(w["calibrated"]["week1"] - w["calibrated"]["within"]),
                      "change_w2": stat(w["calibrated"]["week2"] - w["calibrated"]["within"]),
                      "calpop": {t: stat(w["calibrated"][t] - w["population"][t]) for t in ("within", "week1", "week2")}}
        # review arms
        rv = f"cogbci_{e}_{f}_std_review_{TAG}"; o["rv"] = ss(rv)
        rp = pd.read_csv(os.path.join(R, rv, "per_subject.csv"))
        base_none = subj_means(rp, "baseline@none")
        o["head_vs_unaligned"] = {}
        for m in ("session_centre", "session_std", "rest_centre"):
            o["head_vs_unaligned"][m] = stat(subj_means(rp, f"baseline@{m}") - base_none)
        o["head_vs_unaligned"]["causal_w60_matched"] = stat(subj_means(rp, "baseline@causal_centre_w60_postwarm") - subj_means(rp, "baseline@none_postwarm_w60"))
        # nn diagnostics (A13, A14)
        nn = pd.read_csv(os.path.join(R, rv, "nn_diag.csv")); nm = nn.groupby(["mode", "subject"]).mean(numeric_only=True)
        o["nn"] = {}
        for m in ("none", "session_centre", "session_std", "rest_centre"):
            t = nm.loc[m]; o["nn"][m] = {c: float(t[c].mean()) for c in ("mixed_share_session3", "mixed_frac_from_session3", "mixed_null_from_session3",
                                                                         "same_label_topk_cross", "same_label_top1_cross", "same_label_topk_within")}
            o["nn"][m]["frac_ci"] = boot(t["mixed_frac_from_session3"].values); o["nn"][m]["lab_ci"] = boot(t["same_label_topk_cross"].values)
        # k sweep (A7)
        ks = pd.read_csv(os.path.join(R, rv, "k_sweep.csv"))
        for c in ("cross_oracle", "cross_oracle_no_smoothing", "cross_oracle_no_prior_correction"): ks[c + "_d"] = ks[c] - ks["baseline"]
        km = ks.groupby(["k", "weighted", "subject"]).mean(numeric_only=True).groupby(["k", "weighted"]).mean()
        o["ksweep"] = {f"{int(k_)}_{bool(wt)}": {c: float(km.loc[(k_, wt)][c + "_d"]) for c in ("cross_oracle", "cross_oracle_no_smoothing", "cross_oracle_no_prior_correction")}
                       for k_, wt in km.index}
        # metrics (balanced acc / macro-F1, recall, prediction shares)
        me = pd.read_csv(os.path.join(R, rv, "metrics.csv")); mm = me.groupby(["condition", "subject"]).mean(numeric_only=True)
        o["metrics"] = {c: {x: float(mm.loc[c][x].mean()) for x in ("acc", "balanced_acc", "macro_f1", "recall_0", "recall_1", "recall_2")} for c in mm.index.get_level_values(0).unique()}
        b = mm.loc["baseline"]; o["single_class_share_gt06"] = int((b[["pred_share_0", "pred_share_1", "pred_share_2"]].max(1) > 0.6).sum())
        o["recall_range"] = [float(b[["recall_0", "recall_1", "recall_2"]].mean().min()), float(b[["recall_0", "recall_1", "recall_2"]].mean().max())]
        # sequential (A5)
        sq = pd.read_csv(os.path.join(R, rv, "sequential.csv")); s0 = sq[sq.order == 0]
        o["seq"] = {"pop": {int(s): float(s0[(s0["mode"] == "oracle") & (s0.session == s)].groupby("subject")["baseline_session"].mean().mean()) for s in (1, 2, 3)}}
        for mode, tau in (("predicted", 0.5), ("predicted", 0.8), ("oracle", 0.0)):
            z = s0[(s0["mode"] == mode) & np.isclose(s0.tau, tau) & (s0.session == 3)].groupby("subject").mean(numeric_only=True)
            o["seq"][f"{mode}_{tau}"] = {"purity": float(z.store_purity.mean()), "size": float(z.store_size.mean())}
        o["n_subjects"] = int(ps.subject.nunique())
f1 = pd.read_csv(os.path.join(R, "f1_" + TAG, "f1_results.csv")); out["f1"] = f1.to_dict(orient="records")
c1b = pd.read_csv(os.path.join(R, "c1b_v4_unseen", "c1_results.csv")); out["c1b"] = c1b.to_dict(orient="records")
json.dump(out, open(os.path.join(_HERE, "..", "doc", "v010_numbers.json"), "w"), indent=1, default=float)
print("ok", len(json.dumps(out)))
