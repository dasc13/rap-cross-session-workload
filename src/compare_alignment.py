# compare_alignment.py -- D51 comparison set: retrieval versus cross-session alignment baselines on COG-BCI
# (27 recordings, balanced 21 splits, session-3 queries). Reads the per_subject.csv files written by
# run_review_arms.py / run_cross_session.py and reports participant-level means with paired differences,
# 95 % bootstrap CIs over participants and two-sided sign-flip p-values. Exploratory (Table S15).
#   python compare_alignment.py      -> results/alignment_comparison.csv and .txt
import os, numpy as np, pandas as pd
_HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(_HERE, "..", "results")
RNG = np.random.RandomState(0)


def per(d):
    p = os.path.join(RES, d, "per_subject.csv")
    return pd.read_csv(p).groupby(["condition", "subject"])["acc"].mean().unstack(0)


def stats(a, b=None):
    d = (a - b).dropna() if b is not None else a.dropna()
    v = d.values; n = len(v)
    idx = RNG.randint(0, n, size=(10000, n)); bs = v[idx].mean(1)
    out = dict(n=n, mean=v.mean(), lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5))
    if b is not None:
        signs = RNG.choice([-1.0, 1.0], size=(20000, n)); null = (signs * v).mean(1)
        out["p"] = (np.sum(np.abs(null) >= abs(v.mean())) + 1) / (20000 + 1)
    return out


rows = []
def add(fam, rep, method, labels, target, causal, kind, s):
    rows.append(dict(family=fam, representation=rep, method=method, labels=labels, target_data=target, causal=causal, quantity=kind, **s))


for fam in ("nback", "matb"):
    for rep in ("labram", "reve", "bandpower"):
        C = per(f"cogbci_{rep}_{fam}_std_review_bal_v4all_coral")
        V = per(f"cogbci_{rep}_{fam}_std_review_bal_v4all")
        M = per(f"cogbci_{rep}_{fam}_std_bal_v4all")
        X = per(f"cogbci_{rep}_{fam}_std_bal_xfit_v4all")
        base = C["baseline@none"]
        add(fam, rep, "Population head", "none", "none", "yes", "accuracy", stats(base))
        add(fam, rep, "Self-labelled store (nested tau)", "none", "earlier sessions", "yes", "delta vs population head",
            stats(X["cross_predicted_nested"], X["baseline"]))
        add(fam, rep, "Oracle store (sessions 1+2)", "earlier sessions", "earlier sessions", "yes", "delta vs population head",
            stats(C["cross_oracle@none"], base))
        add(fam, rep, "Subject-specific head (sessions 1+2)", "earlier sessions", "earlier sessions", "yes", "delta vs population head",
            stats(M["subject_head_s12_to_s3"], M["baseline"]))
        add(fam, rep, "Causal running-mean centring (W=60)", "none", "causal stream", "yes", "delta vs population head (post-warm-up epochs)",
            stats(V["baseline@causal_centre_w60_postwarm"], V["baseline@none_postwarm_w60"]))
        add(fam, rep, "Per-session centring", "none", "whole session", "no", "delta vs population head", stats(C["baseline@session_centre"], base))
        add(fam, rep, "CORAL (per session)", "none", "whole session", "no", "delta vs population head", stats(C["baseline@session_coral"], base))
        add(fam, rep, "Oracle store after centring", "earlier sessions", "whole session", "no", "delta vs centred head",
            stats(C["cross_oracle@session_centre"], C["baseline@session_centre"]))
        add(fam, rep, "Oracle store after CORAL", "earlier sessions", "whole session", "no", "delta vs CORAL head",
            stats(C["cross_oracle@session_coral"], C["baseline@session_coral"]))
        add(fam, rep, "Within-session oracle store (upper reference)", "target session", "target session", "yes", "delta vs population head (within-session queries)",
            stats(C["within_oracle@none"], C["baseline_within@none"]))
    BP = per(f"cogbci_bandpower_{fam}_std_review_bal_v4all_coral")["baseline@none"]
    EA = per(f"cogbci_bandpowerea_{fam}_std_review_bal_v4all")
    add(fam, "bandpower", "Euclidean alignment (raw signal)", "none", "whole session", "no", "delta vs population head", stats(EA["baseline@none"], BP))
    add(fam, "bandpower", "Oracle store after Euclidean alignment", "earlier sessions", "whole session", "no", "delta vs EA head",
        stats(EA["cross_oracle@none"], EA["baseline@none"]))
    TS = per(f"cogbci_riemannts_{fam}_std_review_bal_v4all"); RC = per(f"cogbci_riemannrc_{fam}_std_review_bal_v4all")
    add(fam, "riemann", "Riemannian tangent space, no alignment", "none", "none", "yes", "accuracy", stats(TS["baseline@none"]))
    add(fam, "riemann", "Riemannian tangent space vs band power head", "none", "none", "yes", "delta vs band-power population head", stats(TS["baseline@none"], BP))
    add(fam, "riemann", "Riemannian re-centring", "none", "whole session", "no", "delta vs unaligned tangent space", stats(RC["baseline@none"], TS["baseline@none"]))
    add(fam, "riemann", "Riemannian re-centring, accuracy", "none", "whole session", "no", "accuracy", stats(RC["baseline@none"]))
    add(fam, "riemann", "Oracle store, tangent space", "earlier sessions", "earlier sessions", "yes", "delta vs tangent-space head", stats(TS["cross_oracle@none"], TS["baseline@none"]))
    add(fam, "riemann", "Oracle store after re-centring", "earlier sessions", "whole session", "no", "delta vs re-centred head", stats(RC["cross_oracle@none"], RC["baseline@none"]))

df = pd.DataFrame(rows)
df.to_csv(os.path.join(RES, "alignment_comparison.csv"), index=False)
with pd.option_context("display.width", 250, "display.max_rows", 500, "display.max_colwidth", 60):
    txt = df.to_string(index=False, float_format=lambda v: f"{v:.3f}")
open(os.path.join(RES, "alignment_comparison.txt"), "w", encoding="utf-8").write(txt)
print(txt)
