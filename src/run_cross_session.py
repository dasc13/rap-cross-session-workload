# run_cross_session.py
# Cross-session retrieval-personalisation study on COG-BCI, from the cache written by
# prep_cogbci.py (results/cogbci_<encoder>/embeddings.npz).
#
#   python run_cross_session.py --encoder labram --family nback --seeds 5 --standardise
#   python run_cross_session.py --encoder labram --family matb  --seeds 5 --standardise
#   python run_cross_session.py --encoder labram --family nback --seeds 5 --standardise --exclude_interrupted
#
# Design. Subjects are split train/test by seed. A 3-class population head is trained on
# ALL sessions of the train subjects. Every arm is scored on the SAME query set: the test
# subjects' session-3 epochs. Arms differ only in what the personal store holds:
#
#   baseline              no store
#   within_oracle         session 3, random half, true labels      (STEW ceiling, reproduced)
#   cross_oracle          sessions 1+2, true labels                (THE thesis condition)
#   cross_s1_oracle       session 1 only, true labels              (does the store improve as it grows?)
#   cross_predicted_t<τ>  sessions 1+2, head predictions gated at τ (the deployable method)
#   cross_predicted_nested  τ chosen on half the test subjects, scored on the other half
#   cross_permuted        sessions 1+2, labels shuffled within each session
#   cross_other_subject   another test subject's sessions 1+2
#   cross_population      labelled epochs from train subjects, same store size
#   retrieval_only_*      prior argmax, no head, for the oracle stores
#
# Decay curve: a subject-specific head trained on that subject's sessions 1+2 and tested on
# session 3 (how much a subject's own labels are worth with gradients), against the
# leave-subjects-out head (no personal data) — the gap is the non-stationarity to recover.
#
# Similarity structure (all subjects, standardised): the rows STEW could not give:
#   same label / different session  vs  different label / same session
#   resting state, same subject, session 1 vs 3 (task-free drift)
#
# Unit of inference is the subject. Wilcoxon on per-subject paired differences.

import os, sys, argparse
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
import numpy as np

from run_a1_diagnostics import train_head, fit_temperature, unit, retrieved_prior_matrix

TAUS = [0.4, 0.5, 0.6, 0.7, 0.8]


def load(encoder, cache_tag=None):
    z = np.load(os.path.join(_HERE, "..", "results", f"cogbci_{encoder}" + (f"_{cache_tag}" if cache_tag else ""), "embeddings.npz"), allow_pickle=False)
    return {k: z[k] for k in z.files}


def interrupted_sessions():
    """(subject, session) pairs flagged in notebook.mat; empty set if the file is unreadable."""
    try:
        import scipy.io as sio
        nb = sio.loadmat(os.path.join(_HERE, "..", "data", "COG-BCI", "notebook.mat"),
                         squeeze_me=True, struct_as_record=False)["notebook"]
        out = set()
        for s in range(1, 30):
            for k in (1, 2, 3):
                ss = getattr(getattr(nb, f"SBJ_{s}"), f"SESS_{k}")
                if int(np.atleast_1d(ss.interrupted)[0]):
                    out.add((s, k))
        return out
    except Exception as e:
        print(f"[warn] could not read notebook.mat ({e}); no sessions excluded")
        return set()


def head_probs_np(head, X, T, device):
    import torch, torch.nn.functional as F
    with torch.no_grad():
        return F.softmax(head(torch.from_numpy(X).float().to(device)) / T, dim=-1).cpu().numpy()


def train_head_k(X, y, k, device, epochs=200, lr=1e-2, wd=1e-3):
    import torch, torch.nn as nn, torch.nn.functional as F
    head = nn.Linear(X.shape[1], k).to(device)
    opt = torch.optim.Adam(head.parameters(), lr=lr, weight_decay=wd)
    Xt = torch.from_numpy(X).float().to(device); yt = torch.from_numpy(y).long().to(device)
    for _ in range(epochs):
        opt.zero_grad(); F.cross_entropy(head(Xt), yt).backward(); opt.step()
    return head


def prior_k(sims, store_lab, k, n_classes, smoothing=1.0):
    kk = min(k, sims.shape[1])
    idx = np.argsort(-sims, axis=1)[:, :kk]
    lab = store_lab[idx]
    counts = np.stack([(lab == c).sum(1) for c in range(n_classes)], 1).astype(np.float64) + smoothing
    return counts / counts.sum(1, keepdims=True), idx


def score(p_model, q_lab, store_emb, store_lab, q_emb, p_pop, k, n_classes):
    sims = unit(q_emb) @ unit(store_emb).T
    prior, _ = prior_k(sims, store_lab, k, n_classes)
    c = (p_model + 1e-8) * (prior + 1e-8) / (p_pop + 1e-8)
    p_final = c / c.sum(1, keepdims=True)
    return (p_final.argmax(1) == q_lab).mean(), (prior.argmax(1) == q_lab).mean()


def main():
    import torch, pandas as pd
    from scipy.stats import wilcoxon
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", default="labram")
    ap.add_argument("--family", default="nback", choices=["nback", "matb"])
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--test_frac", type=float, default=0.3)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--standardise", action="store_true")
    ap.add_argument("--exclude_interrupted", action="store_true")
    ap.add_argument("--cache_tag", default=None, help="read results/cogbci_<encoder>_<tag>/ and suffix output folders with _<tag>")
    import splits; splits.add_args(ap)
    ap.add_argument("--nested", default="sorted", choices=["sorted", "crossfit"])
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    D = load(args.encoder, args.cache_tag)
    fam, lvl, sub, ses = D["family"], D["level"], D["subject"], D["session"]
    bad = interrupted_sessions() if args.exclude_interrupted else set()
    keep = np.array([(s, k) not in bad for s, k in zip(sub, ses)])
    m = (fam == args.family) & keep
    E, y, S, K = D["emb"][m], lvl[m].astype(int), sub[m], ses[m]
    n_classes = int(y.max()) + 1
    subjects = sorted(s for s in set(S) if set(K[S == s]) >= {1, 2, 3})
    print(f"encoder={args.encoder} family={args.family} | {len(subjects)} subjects with 3 sessions | "
          f"{len(y)} epochs | classes {n_classes} | excluded sessions {len(bad) if args.exclude_interrupted else 0}")
    tag = f"cogbci_{args.encoder}_{args.family}" + ("_std" if args.standardise else "") + ("_xint" if args.exclude_interrupted else "") + splits.tag_suffix(args) + ("_xfit" if args.nested == "crossfit" else "") + (f"_{args.cache_tag}" if args.cache_tag else "")
    out_dir = os.path.join(_HERE, "..", "results", tag); os.makedirs(out_dir, exist_ok=True)
    SPLITS = splits.schedule(args, subjects, out_dir)

    rows, tau_rows, decay_rows = [], [], []
    for seed in range(len(SPLITS) if SPLITS else args.seeds):
        rng = np.random.RandomState(seed); torch.manual_seed(seed)
        subs = list(subjects); rng.shuffle(subs)
        n_test = max(2, int(round(len(subs) * args.test_frac)))
        test_s, train_s = sorted(subs[:n_test]), sorted(subs[n_test:])
        if SPLITS: test_s, train_s = SPLITS[seed]

        tr = np.isin(S, train_s)
        if args.standardise:
            mu, sd = E[tr].mean(0), E[tr].std(0) + 1e-8
            X = (E - mu) / sd
        else:
            X = E
        # head on train subjects, all sessions; temperature on a 15% slice
        idx = np.where(tr)[0]; rng.shuffle(idx)
        n_val = max(1, int(round(len(idx) * 0.15)))
        va, trn = idx[:n_val], idx[n_val:]
        head = train_head_k(X[trn], y[trn], n_classes, device)
        T = fit_temperature(head, X[va], y[va], device)
        p_pop = np.bincount(y[trn], minlength=n_classes) / len(trn)
        pop_emb, pop_lab = X[trn], y[trn]
        print(f"seed {seed}: train {len(train_s)} / test {len(test_s)} | T={T:.3f}")

        def arms_for(s, tau_eval=None):
            q = np.where((S == s) & (K == 3))[0]
            st12 = np.where((S == s) & (K < 3))[0]
            st1 = np.where((S == s) & (K == 1))[0]
            srng = np.random.RandomState(seed * 1000 + s)
            pm = head_probs_np(head, X[q], T, device)
            base = (pm.argmax(1) == y[q]).mean()
            r = {"baseline": base}
            # within-session oracle: random half of session 3
            perm = srng.permutation(len(q)); h = len(q) // 2
            ws, wq = q[perm[:h]], q[perm[h:]]
            pm_w = head_probs_np(head, X[wq], T, device)
            r["baseline_within"] = (pm_w.argmax(1) == y[wq]).mean()
            r["within_oracle"], r["retrieval_only_within"] = score(pm_w, y[wq], X[ws], y[ws], X[wq], p_pop, args.k, n_classes)
            # cross-session arms
            r["cross_oracle"], r["retrieval_only_cross"] = score(pm, y[q], X[st12], y[st12], X[q], p_pop, args.k, n_classes)
            r["cross_s1_oracle"], _ = score(pm, y[q], X[st1], y[st1], X[q], p_pop, args.k, n_classes)
            pl = y[st12].copy()
            for k_ in (1, 2):                                   # permute within each session
                mm = K[st12] == k_; pl[mm] = srng.permutation(pl[mm])
            r["cross_permuted"], _ = score(pm, y[q], X[st12], pl, X[q], p_pop, args.k, n_classes)
            o = [t for t in test_s if t != s][srng.randint(len(test_s) - 1)]
            ost = np.where((S == o) & (K < 3))[0]
            r["cross_other_subject"], _ = score(pm, y[q], X[ost], y[ost], X[q], p_pop, args.k, n_classes)
            pidx = srng.choice(len(pop_emb), size=min(len(st12), len(pop_emb)), replace=False)
            r["cross_population"], _ = score(pm, y[q], pop_emb[pidx], pop_lab[pidx], X[q], p_pop, args.k, n_classes)
            # predicted-label store
            ps = head_probs_np(head, X[st12], T, device)
            for tau in TAUS:
                kp = ps.max(1) >= tau
                if kp.sum() == 0:
                    a = base; cov = 0.0
                else:
                    a, _ = score(pm, y[q], X[st12][kp], ps.argmax(1)[kp], X[q], p_pop, args.k, n_classes); cov = kp.mean()
                r[f"cross_predicted_t{tau}"] = a
                tau_rows.append(dict(seed=seed, subject=s, tau=tau, acc=a, coverage=cov, baseline=base))
            # subject-specific head (decay curve): trained on own sessions 1+2 with gradients
            hs = train_head_k(X[st12], y[st12], n_classes, device, epochs=200)
            r["subject_head_s12_to_s3"] = (head_probs_np(hs, X[q], 1.0, device).argmax(1) == y[q]).mean()
            return r, len(q)

        # nested tau: choose on half the test subjects
        half = len(test_s) // 2
        res = {s: arms_for(s) for s in test_s}
        pick = lambda grp: max(TAUS, key=lambda t: np.mean([res[s][0][f"cross_predicted_t{t}"] for s in grp]))
        if args.nested == "crossfit":   # random halves A/B, tau from A applied to B and vice versa
            perm = list(np.random.RandomState(10000 + seed).permutation(test_s))
            grp_a, grp_b = sorted(perm[:half]), sorted(perm[half:])
            t_a, t_b = pick(grp_a), pick(grp_b)
            tau_for = {**{s_: t_a for s_ in grp_b}, **{s_: t_b for s_ in grp_a}}
        else:
            sel, ev = test_s[:half], test_s[half:]
            best_tau = pick(sel); tau_for = {s_: best_tau for s_ in ev}
        for s in test_s:
            r, n = res[s]
            for cond, acc in r.items():
                rows.append(dict(seed=seed, subject=s, condition=cond, acc=acc, n=n))
            if s in tau_for:
                rows.append(dict(seed=seed, subject=s, condition="cross_predicted_nested", acc=r[f"cross_predicted_t{tau_for[s]}"], n=n, tau_star=tau_for[s]))
                rows.append(dict(seed=seed, subject=s, condition="baseline_nested_subset", acc=r["baseline"], n=n))

    df = pd.DataFrame(rows); df.to_csv(os.path.join(out_dir, "per_subject.csv"), index=False)
    pd.DataFrame(tau_rows).to_csv(os.path.join(out_dir, "tau_sweep.csv"), index=False)

    # ---- summary, subject as unit ----
    base = df[df.condition == "baseline"].set_index(["seed", "subject"])["acc"]
    base_w = df[df.condition == "baseline_within"].set_index(["seed", "subject"])["acc"]
    base_n = df[df.condition == "baseline_nested_subset"].set_index(["seed", "subject"])["acc"]
    summ = []
    for cond, g in df.groupby("condition", sort=False):
        gi = g.set_index(["seed", "subject"])
        ref = base_w if cond.endswith("_within") or cond == "within_oracle" else base_n if cond.endswith("nested") else base
        diff = (gi["acc"] - ref.reindex(gi.index)).dropna()
        p = np.nan
        if not cond.startswith("baseline") and len(diff) >= 6 and diff.abs().sum() > 0:
            try: p = wilcoxon(diff.values).pvalue
            except ValueError: pass
        summ.append(dict(condition=cond, mean_acc=gi["acc"].mean(), sd=gi["acc"].std(), n_subject_runs=len(gi),
                         delta_vs_baseline=diff.mean() if len(diff) else np.nan,
                         frac_improved=(diff > 0).mean() if len(diff) else np.nan, wilcoxon_p=p))
    summ = pd.DataFrame(summ); summ.to_csv(os.path.join(out_dir, "summary.csv"), index=False)

    # ---- similarity structure (all subjects with 3 sessions; standardised on everything) ----
    Xs = (E - E.mean(0)) / (E.std(0) + 1e-8)
    sim_rows = []
    rng = np.random.RandomState(0)
    for s in subjects:
        ms = np.where(S == s)[0]
        U = unit(Xs[ms]); ys, ks = y[ms], K[ms]
        Sm = U @ U.T; np.fill_diagonal(Sm, np.nan)
        same_l = ys[:, None] == ys[None, :]; same_s = ks[:, None] == ks[None, :]
        sim_rows += [dict(subject=s, pair="same_label_same_session", cos=np.nanmean(Sm[same_l & same_s])),
                     dict(subject=s, pair="same_label_diff_session", cos=np.nanmean(Sm[same_l & ~same_s])),
                     dict(subject=s, pair="diff_label_same_session", cos=np.nanmean(Sm[~same_l & same_s])),
                     dict(subject=s, pair="diff_label_diff_session", cos=np.nanmean(Sm[~same_l & ~same_s]))]
        t = subjects[(subjects.index(s) + 1) % len(subjects)]
        mt = np.where(S == t)[0]; Ut = unit(Xs[mt])
        sim_rows.append(dict(subject=s, pair="between_subjects", cos=float((U[rng.choice(len(U), 40)] @ Ut[rng.choice(len(Ut), 40)].T).mean())))
    # resting-state drift, task-free
    rm = (fam == "rest") & keep
    Er = D["emb"][rm]; Er = (Er - Er.mean(0)) / (Er.std(0) + 1e-8); Sr, Kr = sub[rm], ses[rm]
    for s in subjects:
        a, b, c = [unit(Er[(Sr == s) & (Kr == k)]) for k in (1, 2, 3)]
        if len(a) and len(c):
            sim_rows.append(dict(subject=s, pair="rest_same_session", cos=float(np.nanmean(np.where(np.eye(len(a)), np.nan, a @ a.T)))))
            sim_rows.append(dict(subject=s, pair="rest_session1_vs_3", cos=float((a @ c.T).mean())))
    simdf = pd.DataFrame(sim_rows); simdf.to_csv(os.path.join(out_dir, "similarity.csv"), index=False)

    # ---- report ----
    lines = [f"# Cross-session: {tag} | seeds={args.seeds} k={args.k} | {len(subjects)} subjects\n",
             "## Accuracy on test subjects' session 3 (mean ± SD over subjects, all seeds)\n",
             summ.to_string(index=False, float_format=lambda v: f"{v:.3f}"),
             "\n\n## Predicted-label store: tau sweep\n"]
    t = pd.DataFrame(tau_rows).groupby("tau")[["acc", "coverage", "baseline"]].mean(); t["advantage"] = t.acc - t.baseline
    lines.append(t.to_string(float_format=lambda v: f"{v:.3f}"))
    nested = df[df.condition == "cross_predicted_nested"]
    if len(nested): lines.append(f"\nnested tau* per seed: {sorted(set(nested.tau_star))}")
    lines.append("\n\n## Similarity structure (mean cosine, mean ± SD over subjects)\n")
    lines.append(simdf.groupby("pair")["cos"].agg(["mean", "std"]).to_string(float_format=lambda v: f"{v:.4f}"))
    text = "\n".join(lines)
    open(os.path.join(out_dir, "summary.txt"), "w", encoding="utf-8").write(text)
    print("\n" + text + f"\n\nwritten to {out_dir}")


if __name__ == "__main__":
    main()
