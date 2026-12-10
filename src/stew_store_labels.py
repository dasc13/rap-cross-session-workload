# stew_store_labels.py — what the self-labelled store actually contains, against ground truth.
# Same seeds, splits, standardisation, head and temperature as run_a1_diagnostics.py analyse.
# For each test subject's store half: head accuracy on all store epochs; at each tau, the fraction kept
# (coverage), the accuracy of the kept labels (purity), and how many of the head's mistakes were kept.
# For the query half: how often the retrieved prior's majority label agrees with the head's own
# prediction, for the self-labelled store and for the true-labelled store, and how often each prior
# corrects a query the head got wrong.
# v0.10.8: also counts corrections / new errors of the FUSED posterior (p_final), per 100 queries,
# which add up exactly to the accuracy change of the retrieval arm.
import sys, os, argparse
import numpy as np, pandas as pd
_HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _HERE)
from run_a1_diagnostics import load_cache, train_head, fit_temperature, head_probs, random_half_split, unit, retrieved_prior_matrix, bayes

ap = argparse.ArgumentParser(); ap.add_argument("--encoder"); ap.add_argument("--standardise", action="store_true")
ap.add_argument("--seeds", type=int, default=20); ap.add_argument("--test_frac", type=float, default=0.3)
ap.add_argument("--val_frac", type=float, default=0.15); ap.add_argument("--k", type=int, default=5)
a = ap.parse_args()
import torch
device = "cpu"
subjects, D = load_cache(a.encoder)
rows = []
for seed in range(a.seeds):
    rng = np.random.RandomState(seed); torch.manual_seed(seed)
    subs = list(subjects); rng.shuffle(subs)
    n_test = max(1, int(round(len(subs) * a.test_frac)))
    test_s, train_s = sorted(subs[:n_test]), sorted(subs[n_test:])
    if a.encoder == "bandpower" or a.standardise:
        Xall = np.concatenate([D[s]["emb"] for s in train_s]); mu, sd = Xall.mean(0), Xall.std(0) + 1e-8
        E = {s: (D[s]["emb"] - mu) / sd for s in subjects}
    else:
        E = {s: D[s]["emb"] for s in subjects}
    Xtr, ytr, Xv, yv = [], [], [], []
    for s in train_s:
        e, y = E[s], D[s]["y"]; n_val = max(1, int(round(len(e) * a.val_frac)))
        idx = np.arange(len(e)); rng.shuffle(idx)
        Xv.append(e[idx[:n_val]]); yv.append(y[idx[:n_val]]); Xtr.append(e[idx[n_val:]]); ytr.append(y[idx[n_val:]])
    Xtr, ytr, Xv, yv = map(np.concatenate, (Xtr, ytr, Xv, yv))
    head = train_head(Xtr, ytr, device); T = fit_temperature(head, Xv, yv, device)
    p_pop = np.bincount(ytr, minlength=2) / len(ytr)
    for s in test_s:
        e, y = E[s], D[s]["y"]
        st, q = random_half_split(len(e), np.random.RandomState(seed * 1000 + s))
        ps = head_probs(head, e[st], T, device); pred_s = ps.argmax(1); conf = ps.max(1); right_s = pred_s == y[st]
        pq = head_probs(head, e[q], T, device); pred_q = pq.argmax(1); right_q = pred_q == y[q]
        sims = unit(e[q]) @ unit(e[st]).T
        prior_true_m = retrieved_prior_matrix(sims, y[st], a.k)[0]; prior_true = prior_true_m.argmax(1)
        fused_true = bayes(pq, prior_true_m, p_pop).argmax(1)
        def fused_counts(fused, tag):
            ok = fused == y[q]
            return {f'fused_{tag}_corrections_per100': 100 * (ok & ~right_q).mean(), f'fused_{tag}_new_errors_per100': 100 * (~ok & right_q).mean(),
                    f'fused_{tag}_net_per100': 100 * (ok.mean() - right_q.mean()), f'fused_{tag}_changed_per100': 100 * (fused != pred_q).mean()}
        for tau in (0.5, 0.6, 0.7, 0.8, 0.9):
            keep = conf >= tau
            r = dict(seed=seed, subject=s, tau=tau, head_acc_store=right_s.mean(), head_acc_query=right_q.mean(),
                     coverage=keep.mean(), purity=right_s[keep].mean() if keep.any() else np.nan,
                     wrong_kept=(~right_s & keep).sum() / max((~right_s).sum(), 1) if (~right_s).any() else np.nan,
                     right_kept=(right_s & keep).sum() / max(right_s.sum(), 1))
            if keep.sum() >= a.k:
                prior_self_m = retrieved_prior_matrix(sims[:, keep], pred_s[keep], a.k)[0]; prior_self = prior_self_m.argmax(1)
                r.update(fused_counts(bayes(pq, prior_self_m, p_pop).argmax(1), 'self'))
                r.update(self_prior_agrees_head=(prior_self == pred_q).mean(),
                         self_prior_fixes_head_error=((prior_self == y[q]) & ~right_q).sum() / max((~right_q).sum(), 1) if (~right_q).any() else np.nan,
                         self_prior_contradicts_head_correct=((prior_self != y[q]) & right_q).sum() / max(right_q.sum(), 1))
            r.update(fused_counts(fused_true, 'true'))
            r.update(true_prior_agrees_head=(prior_true == pred_q).mean(),
                     true_prior_fixes_head_error=((prior_true == y[q]) & ~right_q).sum() / max((~right_q).sum(), 1) if (~right_q).any() else np.nan,
                     true_prior_contradicts_head_correct=((prior_true != y[q]) & right_q).sum() / max(right_q.sum(), 1))
            rows.append(r)
df = pd.DataFrame(rows)
g = df.groupby(["subject", "tau"]).mean(numeric_only=True).groupby("tau").mean().drop(columns=["seed"])
print(f"\n## {a.encoder}{' std' if a.standardise else ''} — per-subject means over 20 splits")
print(g.round(3).to_string())
od = os.path.join(_HERE, "..", "results", "stew_store_labels"); os.makedirs(od, exist_ok=True)
df.to_csv(os.path.join(od, f"{a.encoder}{'_std' if a.standardise else ''}_store_labels.csv"), index=False)
print("written to", od)
