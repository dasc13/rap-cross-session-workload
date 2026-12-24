# neighbours_unseen.py -- neighbour and similarity diagnostics in the seven C1b participants alone (post hoc, added 23 Dec 2026).
# Uses nn_diag.csv (unaligned space, mean over splits per participant) and similarity.csv of the full-sample runs. No new model runs.
# p: exact one-sided sign-flip test over participants (smallest attainable with n = 7: 1/128 = .0078).
#   python neighbours_unseen.py            (run from src/)
import os, itertools, numpy as np, pandas as pd
SRC = os.environ.get("RAP_SRC", os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(SRC, "..", "results"); OUT = os.environ.get("RAP_OUT", os.path.join(R, "neighbours_unseen"))
UNSEEN = list(range(18, 25)); ENCS = ("labram", "reve", "bandpower")
def p_greater(d):
    d = np.asarray(d, float); s = np.array(list(itertools.product((1.0, -1.0), repeat=len(d))))
    return float(((s * d).mean(1) >= d.mean() - 1e-12).mean())
rows = []
for task in ("nback", "matb"):
    for e in ENCS:
        n = pd.read_csv(os.path.join(R, f"cogbci_{e}_{task}_std_review_bal_v4all", "nn_diag.csv"))
        n = n[n["mode"] == "none"].groupby("subject").mean(numeric_only=True)
        m = pd.read_csv(os.path.join(R, f"cogbci_{e}_{task}_std_bal_v4all", "similarity.csv")).pivot_table(index="subject", columns="pair", values="cos")
        sess = m.same_label_same_session - m.same_label_diff_session; lab = m.same_label_diff_session - m.diff_label_diff_session
        for g, idx in (("C1b (7 unseen)", UNSEEN), ("development (20)", [i for i in n.index if i not in UNSEEN])):
            x = n.loc[idx]; ex = x.mixed_frac_from_session3 - x.mixed_null_from_session3; dl = (sess - lab).loc[idx]
            rows.append(dict(task=task, encoder=e, group=g, n=len(idx), same_session_share=x.mixed_frac_from_session3.mean(), expected_share=x.mixed_null_from_session3.mean(),
                n_above_expected=int((ex > 0).sum()), p_share=p_greater(ex), cross_session_label_match=x.same_label_topk_cross.mean(), chance=x.chance_same_label.mean(),
                session_effect=sess.loc[idx].mean(), label_effect=lab.loc[idx].mean(), n_session_gt_label=int((dl > 0).sum()), p_session_gt_label=p_greater(dl)))
os.makedirs(OUT, exist_ok=True); t = pd.DataFrame(rows); t.to_csv(os.path.join(OUT, "neighbours_unseen.csv"), index=False)
print(t.round(4).to_string(index=False))
