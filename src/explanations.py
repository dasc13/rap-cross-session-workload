# explanations.py -- is retrieval limited by session dominance or by missing workload information? (post hoc, added 23 Dec 2026)
# Uses per_subject.csv and nn_diag.csv of run_review_arms.py (27 participants, session-3 queries). No new model runs.
# Values are accuracy or label match minus chance, participant means, 95 % bootstrap CI (10,000, seed 0), two-sided sign-flip p (100,000, seed 1).
#   python explanations.py            (run from src/)
import os, numpy as np, pandas as pd
from scipy.stats import spearmanr
SRC = os.environ.get("RAP_SRC", os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(SRC, "..", "results"); OUT = os.environ.get("RAP_OUT", os.path.join(R, "explanations")); os.makedirs(OUT, exist_ok=True)
def stat(v):
    v = np.asarray(v, float); b = v[np.random.RandomState(0).randint(0, len(v), (10000, len(v)))].mean(1)
    s = np.random.RandomState(1).choice([-1.0, 1.0], (100000, len(v)))
    p = ((np.abs((s * v).mean(1)) >= abs(v.mean()) - 1e-12).sum() + 1) / 100001
    return v.mean(), *np.percentile(b, [2.5, 97.5]), p
rows, cor = [], []
for t in ("nback", "matb"):
    for e in ("labram", "reve", "bandpower"):
        d = os.path.join(R, f"cogbci_{e}_{t}_std_review_bal_v4all")
        P = pd.read_csv(os.path.join(d, "per_subject.csv")).groupby(["subject", "condition"]).acc.mean().unstack()
        N = pd.read_csv(os.path.join(d, "nn_diag.csv")).groupby(["mode", "subject"]).mean(numeric_only=True)
        q = {}
        for m in ("none", "session_centre"):
            n = N.loc[m]; c = n.chance_same_label
            q["head above chance", m] = P[f"baseline@{m}"] - c; q["neighbours alone above chance", m] = P[f"retrieval_only_cross@{m}"] - c
            q["label match above chance", m] = n.same_label_topk_cross - c; q["same-session share", m] = n.mixed_frac_from_session3
            q["store gain over head", m] = P[f"cross_oracle@{m}"] - P[f"baseline@{m}"]
            q["head minus neighbours alone", m] = P[f"baseline@{m}"] - P[f"retrieval_only_cross@{m}"]
        for k in dict.fromkeys(a for a, _ in q):
            q[k, "change with centring"] = q[k, "session_centre"] - q[k, "none"]
        for (k, m), v in q.items():
            a = stat(v); rows.append(dict(task=t, encoder=e, quantity=k, space=m, mean=a[0], lo=a[1], hi=a[2], p=a[3]))
        for k in ("label match above chance", "same-session share"):
            r = spearmanr(q["store gain over head", "none"], q[k, "none"]); cor.append(dict(task=t, encoder=e, store_gain_vs=k, spearman=r[0], p=r[1]))
T = pd.DataFrame(rows); C = pd.DataFrame(cor); T.to_csv(os.path.join(OUT, "explanations.csv"), index=False); C.to_csv(os.path.join(OUT, "store_gain_correlations.csv"), index=False)
print(T[T.task == "nback"].round(4).to_string(index=False)); print(C.round(3).to_string(index=False))
