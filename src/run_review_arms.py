# run_review_arms.py — the COG-BCI analyses requested in the 29 Oct review, on the cached embeddings.
#
# Same cache, subject splits, standardisation, head and k as run_cross_session.py. Adds:
#
#  1. Nearest-neighbour diagnostics (what retrieval actually returns):
#       for each session-3 query, fraction of its top-k neighbours with the same label and
#       top-1 same-label rate, against stores from (a) sessions 1+2, (b) a session-3 half;
#       and with a MIXED store (session-3 half ∪ sessions 1+2) the fraction of neighbours that
#       come from session 3 against session 3's share of the store — the direct test of
#       "same-session before same-label".
#  2. k sweep (1,3,5,10,20,50) and a distance-weighted prior, cross- and within-session oracle.
#  3. Alignment / session-centring baselines, in embedding space, applied to store AND query
#     AND the head's training data (the head is retrained in the aligned space):
#       session_centre : subtract each (subject, session)'s mean over its task epochs (transductive, label-free)
#       session_std    : centre + per-dimension scale per (subject, session)
#       rest_centre    : subtract the mean of the session's START-of-session resting epochs
#                        (causal: one minute of eyes-open/closed rest recorded before the tasks)
#     Arms per mode: baseline, cross_oracle, cross_permuted, cross_population, retrieval_only_cross.
#  4. Balanced accuracy, macro-F1 and per-class recall for baseline and cross_oracle (unaligned, k=5).
#  5. Sequential write-back simulation of the architecture as drawn: a subject's epochs are
#     processed in time order (sessions 1→2→3; block order within a session randomised per
#     seed because task order was pseudo-randomised and is not in the cache; epochs in order
#     within a block). Store starts empty; retrieval is used once the store holds ≥ k epochs;
#     an epoch is written back with its POSTERIOR label when max P_final ≥ τ ('predicted'),
#     or with its true label ('oracle'). Accuracy per session, store size and store label
#     purity at the end of each session.
#
#   python run_review_arms.py --encoder reve --family nback --seeds 5 --standardise
#
#  6. (added 10 Dec 2026, D51) --modes selects alignment modes; "session_coral" = CORAL-style second-order
#     alignment per (subject, session): centre, whiten with that session's shrinkage covariance, recolour with
#     the pooled covariance of the (centred) training-participant epochs. Transductive, label-free.
#     --out_suffix appends a tag to the output folder so earlier results are never overwritten.
#
# Output: results/cogbci_<encoder>_<family>[_std]_review/
#   per_subject.csv  (seed, subject, condition, acc, n)    -> subject_level_stats.py handles it
#   nn_diag.csv · k_sweep.csv · metrics.csv · sequential.csv · summary.txt

import os, sys, argparse
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
try:
    import torch
    from run_a1_diagnostics import fit_temperature, unit
    from run_cross_session import load, interrupted_sessions, head_probs_np, train_head_k, prior_k
    BACKEND = "torch"
except ImportError:                                   # torch-free fallback (see np_head.py)
    torch = None
    from np_head import train_head_np, fit_temperature_np, head_probs_np_np
    BACKEND = "numpy"

    def unit(X):
        X = np.asarray(X, np.float32)
        return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)

    def load(encoder, cache_tag=None):
        z = np.load(os.path.join(_HERE, "..", "results", f"cogbci_{encoder}" + (f"_{cache_tag}" if cache_tag else ""), "embeddings.npz"), allow_pickle=False)
        return {k: z[k] for k in z.files}

    def interrupted_sessions():
        try:
            import scipy.io as sio
            nb = sio.loadmat(os.path.join(_HERE, "..", "data", "COG-BCI", "notebook.mat"), squeeze_me=True, struct_as_record=False)["notebook"]
            out = set()
            for s in range(1, 30):
                for k in (1, 2, 3):
                    ss = getattr(getattr(nb, f"SBJ_{s}"), f"SESS_{k}")
                    if int(np.atleast_1d(ss.interrupted)[0]):
                        out.add((s, k))
            return out
        except Exception as e:
            print(f"[warn] could not read notebook.mat ({e}); no sessions excluded"); return set()

    def prior_k(sims, store_lab, k, n_classes, smoothing=1.0):
        kk = min(k, sims.shape[1])
        idx = np.argsort(-sims, axis=1)[:, :kk]
        lab = store_lab[idx]
        counts = np.stack([(lab == c).sum(1) for c in range(n_classes)], 1).astype(np.float64) + smoothing
        return counts / counts.sum(1, keepdims=True), idx

    _seed_counter = [0]

    def train_head_k(X, y, k, device, epochs=200, lr=1e-2, wd=1e-3):
        _seed_counter[0] += 1
        return train_head_np(X, y, k, steps=epochs, lr=lr, wd=wd, seed=_seed_counter[0])

    def fit_temperature(head, Xv, yv, device, iters=200, lr=0.01):
        return fit_temperature_np(head, Xv, yv)

    def head_probs_np(head, X, T, device):
        return head_probs_np_np(head, X, T)

TAUS = [0.4, 0.5, 0.6, 0.7, 0.8]
KS = [1, 3, 5, 10, 20, 50]
MODES = ["none", "session_centre", "session_std", "rest_centre"]          # default set (unchanged)


def _sqrtm_psd(C, inv=False):
    w, V = np.linalg.eigh(C); w = np.clip(w, 1e-10, None)
    return (V * (w ** (-0.5 if inv else 0.5))) @ V.T


def coral_align(Xc, S, K, ref_idx):
    """Xc: per-session-centred embeddings. Whiten each (subject, session) with its Ledoit-Wolf covariance and
    recolour with the pooled covariance of Xc[ref_idx] (training participants only)."""
    from sklearn.covariance import LedoitWolf
    Cref_half = _sqrtm_psd(LedoitWolf().fit(Xc[ref_idx]).covariance_)
    out = Xc.copy()
    for s in np.unique(S):
        for k in (1, 2, 3):
            m = (S == s) & (K == k)
            if m.sum() < 3:
                continue
            Cs_inv_half = _sqrtm_psd(LedoitWolf().fit(Xc[m]).covariance_, inv=True)
            out[m] = Xc[m] @ Cs_inv_half @ Cref_half
    return out


def combine(pm, prior, p_pop):
    c = (pm + 1e-8) * (prior + 1e-8) / (p_pop + 1e-8)
    return c / c.sum(1, keepdims=True)


def weighted_prior(sims, store_lab, k, n_classes, smoothing=1.0):
    kk = min(k, sims.shape[1])
    idx = np.argsort(-sims, axis=1)[:, :kk]
    w = np.clip(np.take_along_axis(sims, idx, 1), 0, None) + 1e-6        # cosine ≥ 0 as weight
    lab = store_lab[idx]
    counts = np.stack([(w * (lab == c)).sum(1) for c in range(n_classes)], 1) + smoothing * w.mean(1, keepdims=True)
    return counts / counts.sum(1, keepdims=True), idx


def align(Xtask, Xrest, S, K, Krest, Srest, Btask_is_beg_rest, mode):
    """Return aligned copy of task embeddings. Statistics per (subject, session), label-free."""
    if mode == "none":
        return Xtask
    out = Xtask.copy()
    for s in np.unique(S):
        for k in (1, 2, 3):
            m = (S == s) & (K == k)
            if not m.any():
                continue
            if mode == "rest_centre":
                r = (Srest == s) & (Krest == k) & Btask_is_beg_rest
                if r.sum() < 3:                                           # fall back to all rest of that session
                    r = (Srest == s) & (Krest == k)
                if r.sum() < 3:
                    continue
                out[m] = Xtask[m] - Xrest[r].mean(0)
            else:
                mu = Xtask[m].mean(0)
                out[m] = Xtask[m] - mu
                if mode == "session_std":
                    out[m] = out[m] / (Xtask[m].std(0) + 1e-6)
    return out


def main():
    import pandas as pd
    from sklearn.metrics import balanced_accuracy_score, f1_score, recall_score
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", default="labram")
    ap.add_argument("--family", default="nback", choices=["nback", "matb"])
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--test_frac", type=float, default=0.3)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--standardise", action="store_true")
    ap.add_argument("--exclude_interrupted", action="store_true")
    ap.add_argument("--cache_tag", default=None, help="read results/cogbci_<encoder>_<tag>/ and suffix output folders with _<tag>")
    ap.add_argument("--no_sequential", action="store_true")
    ap.add_argument("--n_orders", type=int, default=3, help="block orders per subject for the sequential loop (order 0 is canonical)")
    ap.add_argument("--warmups", type=str, default="15,30,60", help="warm-up epochs for causal centring")
    ap.add_argument("--modes", default=",".join(MODES), help="comma list; must include none and session_centre. Extra: session_coral")
    ap.add_argument("--out_suffix", default="", help="appended to the output folder name, e.g. _coral")
    import splits; splits.add_args(ap)
    args = ap.parse_args()
    device = "cuda" if (torch is not None and torch.cuda.is_available()) else "cpu"
    print(f"head backend: {BACKEND}")

    D = load(args.encoder, args.cache_tag)
    fam, lvl, sub, ses, blk, pos = D["family"], D["level"], D["subject"], D["session"], D["block"], D["pos"]
    bad = interrupted_sessions() if args.exclude_interrupted else set()
    keep = np.array([(s, k) not in bad for s, k in zip(sub, ses)])
    m = (fam == args.family) & keep
    E, y, S, K, B, P = D["emb"][m], lvl[m].astype(int), sub[m], ses[m], blk[m], pos[m]
    mr = (fam == "rest") & keep
    Er, Sr, Kr, Br = D["emb"][mr], sub[mr], ses[mr], blk[mr]
    rest_beg = np.array(["Beg" in str(b) for b in Br])
    n_classes = int(y.max()) + 1
    subjects = sorted(s for s in set(S) if set(K[S == s]) >= {1, 2, 3})
    print(f"encoder={args.encoder} family={args.family} | {len(subjects)} subjects | {len(y)} task epochs | "
          f"{len(Er)} rest epochs ({rest_beg.sum()} start-of-session) | classes {n_classes}")
    tag = f"cogbci_{args.encoder}_{args.family}" + ("_std" if args.standardise else "") + ("_xint" if args.exclude_interrupted else "") + "_review" + ("" if BACKEND == "torch" else "_np") + splits.tag_suffix(args) + (f"_{args.cache_tag}" if args.cache_tag else "") + args.out_suffix
    modes = [m_.strip() for m_ in args.modes.split(",") if m_.strip()]
    assert "none" in modes and "session_centre" in modes, "--modes must include none and session_centre"
    assert set(modes) <= set(MODES) | {"session_coral"}, modes
    out_dir = os.path.join(_HERE, "..", "results", tag); os.makedirs(out_dir, exist_ok=True)
    SPLITS = splits.schedule(args, subjects, out_dir)

    rows, nn_rows, k_rows, met_rows, seq_rows = [], [], [], [], []
    for seed in range(len(SPLITS) if SPLITS else args.seeds):
        rng = np.random.RandomState(seed)
        if torch is not None: torch.manual_seed(seed)
        else: _seed_counter[0] = seed * 100
        subs = list(subjects); rng.shuffle(subs)
        n_test = max(2, int(round(len(subs) * args.test_frac)))
        test_s, train_s = sorted(subs[:n_test]), sorted(subs[n_test:])
        if SPLITS: test_s, train_s = SPLITS[seed]
        tr = np.isin(S, train_s)
        if args.standardise:
            mu, sd = E[tr].mean(0), E[tr].std(0) + 1e-8
            X0, Xr0 = (E - mu) / sd, (Er - mu) / sd
        else:
            X0, Xr0 = E, Er
        idx = np.where(tr)[0]; rng.shuffle(idx)
        n_val = max(1, int(round(len(idx) * 0.15)))
        va, trn = idx[:n_val], idx[n_val:]
        p_pop = np.bincount(y[trn], minlength=n_classes) / len(trn)
        print(f"seed {seed}: train {len(train_s)} / test {len(test_s)}")

        # ---------- heads per alignment mode (retrained in the aligned space) ----------
        heads = {}
        Xm = {}
        for mode in modes:
            Xa = coral_align(align(X0, Xr0, S, K, Kr, Sr, rest_beg, "session_centre"), S, K, trn) if mode == "session_coral" \
                else align(X0, Xr0, S, K, Kr, Sr, rest_beg, mode)
            h = train_head_k(Xa[trn], y[trn], n_classes, device)
            T = fit_temperature(h, Xa[va], y[va], device)
            heads[mode] = (h, T); Xm[mode] = Xa

        for s in test_s:
            srng = np.random.RandomState(seed * 1000 + s)
            q = np.where((S == s) & (K == 3))[0]
            st12 = np.where((S == s) & (K < 3))[0]
            perm = srng.permutation(len(q)); hlf = len(q) // 2
            ws, wq = q[perm[:hlf]], q[perm[hlf:]]
            pidx = srng.choice(len(trn), size=min(len(st12), len(trn)), replace=False)

            # ---------- 3. alignment arms ----------
            for mode in modes:
                X = Xm[mode]; h, T = heads[mode]
                pm = head_probs_np(h, X[q], T, device)
                base = (pm.argmax(1) == y[q]).mean()
                sims = unit(X[q]) @ unit(X[st12]).T
                pr, _ = prior_k(sims, y[st12], args.k, n_classes)
                pf = combine(pm, pr, p_pop)
                pl = y[st12].copy()
                for k_ in (1, 2):
                    mm = K[st12] == k_; pl[mm] = srng.permutation(pl[mm])
                prp, _ = prior_k(sims, pl, args.k, n_classes)
                simp = unit(X[q]) @ unit(X[trn][pidx]).T
                prpop, _ = prior_k(simp, y[trn][pidx], args.k, n_classes)
                res = {"baseline": base,
                       "cross_oracle": (pf.argmax(1) == y[q]).mean(),
                       "retrieval_only_cross": (pr.argmax(1) == y[q]).mean(),
                       "cross_permuted": (combine(pm, prp, p_pop).argmax(1) == y[q]).mean(),
                       "cross_population": (combine(pm, prpop, p_pop).argmax(1) == y[q]).mean()}
                # within-session oracle in the same space (store = session-3 half, query = other half)
                pmw = head_probs_np(h, X[wq], T, device)
                simw = unit(X[wq]) @ unit(X[ws]).T
                prw, _ = prior_k(simw, y[ws], args.k, n_classes)
                res["baseline_within"] = (pmw.argmax(1) == y[wq]).mean()
                res["within_oracle"] = (combine(pmw, prw, p_pop).argmax(1) == y[wq]).mean()
                for cond, acc in res.items():
                    rows.append(dict(seed=seed, subject=s, condition=f"{cond}@{mode}", acc=acc, n=len(q)))
                if mode == "none":
                    pm0, sims0, simw0, pf0 = pm, sims, simw, pf

            # ---------- 1. nearest-neighbour diagnostics (unaligned and each mode) ----------
            for mode in modes:
                X = Xm[mode]
                sims = unit(X[q]) @ unit(X[st12]).T
                _, idxk = prior_k(sims, y[st12], args.k, n_classes)
                same_lab_k = (y[st12][idxk] == y[q][:, None]).mean()
                same_lab_1 = (y[st12][idxk[:, 0]] == y[q]).mean()
                simw = unit(X[wq]) @ unit(X[ws]).T
                _, idxw = prior_k(simw, y[ws], args.k, n_classes)
                same_lab_k_within = (y[ws][idxw] == y[wq][:, None]).mean()
                # mixed store: session-3 half ∪ sessions 1+2, queried by the other session-3 half
                mix = np.concatenate([ws, st12])
                simm = unit(X[wq]) @ unit(X[mix]).T
                _, idxm = prior_k(simm, y[mix], args.k, n_classes)
                from_s3 = (K[mix][idxm] == 3).mean()
                share_s3 = (K[mix] == 3).mean()
                same_lab_mixed = (y[mix][idxm] == y[wq][:, None]).mean()
                # and the label rate restricted to neighbours that came from sessions 1+2
                lab_m = y[mix][idxm]; ses_m = K[mix][idxm]
                old = ses_m < 3
                same_lab_old = (lab_m == y[wq][:, None])[old].mean() if old.any() else np.nan
                # class-matched null: expected same-session share if session were independent of
                # nearness given label — for each neighbour of label c, P(session 3 | label c) in the store
                share_s3_by_label = np.array([((K[mix] == 3) & (y[mix] == c)).sum() / max((y[mix] == c).sum(), 1) for c in range(n_classes)])
                null_from_s3 = share_s3_by_label[y[mix][idxm]].mean()
                nn_rows.append(dict(seed=seed, subject=s, mode=mode, k=args.k, mixed_null_from_session3=null_from_s3,
                                    same_label_topk_cross=same_lab_k, same_label_top1_cross=same_lab_1,
                                    same_label_topk_within=same_lab_k_within, chance_same_label=(np.bincount(y[q], minlength=n_classes) / len(q) @ np.bincount(y[st12], minlength=n_classes) / len(st12)),
                                    mixed_frac_from_session3=from_s3, mixed_share_session3=share_s3,
                                    mixed_same_label=same_lab_mixed, mixed_same_label_old_neighbours=same_lab_old))

            # ---------- 2. k sweep and weighted prior (unaligned) ----------
            X = Xm["none"]; h, T = heads["none"]
            pmw = head_probs_np(h, X[wq], T, device)
            for kk in KS:
                for weighted in (False, True):
                    fn = weighted_prior if weighted else prior_k
                    pr, _ = fn(sims0, y[st12], kk, n_classes)
                    prw, _ = fn(simw0, y[ws], kk, n_classes)
                    pr_ns, _ = fn(sims0, y[st12], kk, n_classes, smoothing=0.0)
                    k_rows.append(dict(seed=seed, subject=s, k=kk, weighted=weighted,
                                       cross_oracle=(combine(pm0, pr, p_pop).argmax(1) == y[q]).mean(),
                                       cross_oracle_no_smoothing=(combine(pm0, pr_ns, p_pop).argmax(1) == y[q]).mean(),
                                       cross_oracle_no_prior_correction=(combine(pm0, pr, np.ones(n_classes) / n_classes).argmax(1) == y[q]).mean(),
                                       retrieval_only_cross=(pr.argmax(1) == y[q]).mean(),
                                       within_oracle=(combine(pmw, prw, p_pop).argmax(1) == y[wq]).mean(),
                                       baseline=(pm0.argmax(1) == y[q]).mean(), baseline_within=(pmw.argmax(1) == y[wq]).mean()))

            # ---------- 3b. causal centring: sessions 1+2 centred on their own (complete) means; session 3
            #            centred on the running mean of its epochs seen so far, after a warm-up of W epochs
            #            (rest-mean before warm-up when available). Head = the one trained in centred space.
            hC, TC = heads["session_centre"]; XC = Xm["session_centre"]          # store side: already per-session centred
            order3 = []
            blocks = list(np.unique(B[q])); srng.shuffle(blocks)
            for b in blocks:
                ii = q[B[q] == b]; order3.extend(ii[np.argsort(P[ii])])
            order3 = np.array(order3)
            raw3 = X0[order3]
            r = (Sr == s) & (Kr == 3) & rest_beg
            rest_mu = Xr0[r].mean(0) if r.sum() >= 3 else None
            csum = np.cumsum(raw3, 0); cnt = np.arange(1, len(order3) + 1)[:, None]
            run_mu = csum / cnt                                                   # includes the current epoch (label-free)
            for W in [int(w) for w in args.warmups.split(",")]:
                mu = run_mu.copy()
                if rest_mu is not None: mu[:W] = rest_mu
                else: mu[:W] = 0.0
                Xq = raw3 - mu
                pmc = head_probs_np(hC, Xq, TC, device)
                simc = unit(Xq) @ unit(XC[st12]).T
                prc, _ = prior_k(simc, y[st12], args.k, n_classes)
                yq = y[order3]
                rows.append(dict(seed=seed, subject=s, condition=f"baseline@causal_centre_w{W}", acc=(pmc.argmax(1) == yq).mean(), n=len(q)))
                rows.append(dict(seed=seed, subject=s, condition=f"cross_oracle@causal_centre_w{W}", acc=(combine(pmc, prc, p_pop).argmax(1) == yq).mean(), n=len(q)))
                # same, scored only after warm-up (what a deployed system would see once running)
                m = np.arange(len(order3)) >= W
                rows.append(dict(seed=seed, subject=s, condition=f"baseline@causal_centre_w{W}_postwarm", acc=(pmc.argmax(1) == yq)[m].mean(), n=int(m.sum())))
                rows.append(dict(seed=seed, subject=s, condition=f"cross_oracle@causal_centre_w{W}_postwarm", acc=(combine(pmc, prc, p_pop).argmax(1) == yq)[m].mean(), n=int(m.sum())))
            # matched unaligned baseline on exactly the post-warm-up epochs of the same order
            pm_ord = head_probs_np(heads["none"][0], Xm["none"][order3], heads["none"][1], device)
            for W in [int(w) for w in args.warmups.split(",")]:
                m = np.arange(len(order3)) >= W
                rows.append(dict(seed=seed, subject=s, condition=f"baseline@none_postwarm_w{W}", acc=(pm_ord.argmax(1) == y[order3])[m].mean(), n=int(m.sum())))

            # ---------- 4. balanced metrics (unaligned, k=5) ----------
            for cond, pred in (("baseline", pm0.argmax(1)), ("cross_oracle", pf0.argmax(1))):
                rec = recall_score(y[q], pred, labels=list(range(n_classes)), average=None, zero_division=0)
                met_rows.append(dict(seed=seed, subject=s, condition=cond, acc=(pred == y[q]).mean(),
                                     balanced_acc=balanced_accuracy_score(y[q], pred),
                                     macro_f1=f1_score(y[q], pred, average="macro", zero_division=0),
                                     **{f"recall_{c}": rec[c] for c in range(n_classes)},
                                     **{f"pred_share_{c}": (pred == c).mean() for c in range(n_classes)}))

            # ---------- 5. sequential write-back (unaligned) ----------
            if args.no_sequential:
                continue
            for oi in range(args.n_orders):
              order = []
              orng = np.random.RandomState(seed * 1000 + s + 7919 * oi)
              for k_ in (1, 2, 3):
                blocks = list(np.unique(B[(S == s) & (K == k_)])); orng.shuffle(blocks)
                for b in blocks:
                    ii = np.where((S == s) & (K == k_) & (B == b))[0]
                    order.extend(ii[np.argsort(P[ii])])
              order = np.array(order)
              pm_all = head_probs_np(h, X[order], T, device)
              Uall = unit(X[order])
              for mode_w in ("predicted", "oracle"):
                for tau in ((TAUS if oi == 0 else [0.5, 0.8]) if mode_w == "predicted" else [0.0]):
                      st_emb, st_lab, st_true = [], [], []
                      correct = {1: [], 2: [], 3: []}
                      purity = {}
                      for j, i in enumerate(order):
                          pm = pm_all[j:j + 1]
                          if len(st_lab) >= args.k:
                              sims = Uall[j:j + 1] @ np.stack(st_emb).T
                              pr, _ = prior_k(sims, np.array(st_lab), args.k, n_classes)
                              pf = combine(pm, pr, p_pop)
                          else:
                              pf = pm
                          pred = int(pf.argmax(1)[0]); conf = float(pf.max())
                          correct[K[i]].append(pred == y[i])
                          if mode_w == "oracle":
                              st_emb.append(Uall[j]); st_lab.append(int(y[i])); st_true.append(True)
                          elif conf >= tau:
                              st_emb.append(Uall[j]); st_lab.append(pred); st_true.append(pred == y[i])
                          # end-of-session bookkeeping
                          if j + 1 == len(order) or K[order[j + 1]] != K[i]:
                              purity[K[i]] = (np.mean(st_true) if st_true else np.nan, len(st_lab))
                      for k_ in (1, 2, 3):
                          seq_rows.append(dict(seed=seed, subject=s, order=oi, mode=mode_w, tau=tau, session=k_,
                                               acc=np.mean(correct[k_]), n=len(correct[k_]),
                                               baseline_session=(pm_all[K[order] == k_].argmax(1) == y[order][K[order] == k_]).mean(),
                                               store_size=purity[k_][1], store_purity=purity[k_][0]))
                          if oi == 0:
                              rows.append(dict(seed=seed, subject=s, condition=f"seq_{mode_w}_t{tau}_s{k_}", acc=np.mean(correct[k_]), n=len(correct[k_])))
                          if mode_w == "oracle" and oi == 0:
                              rows.append(dict(seed=seed, subject=s, condition=f"seq_baseline_s{k_}",
                                               acc=(pm_all[K[order] == k_].argmax(1) == y[order][K[order] == k_]).mean(), n=len(correct[k_])))

    df = pd.DataFrame(rows); df.to_csv(os.path.join(out_dir, "per_subject.csv"), index=False)
    nn = pd.DataFrame(nn_rows); nn.to_csv(os.path.join(out_dir, "nn_diag.csv"), index=False)
    ks = pd.DataFrame(k_rows); ks.to_csv(os.path.join(out_dir, "k_sweep.csv"), index=False)
    me = pd.DataFrame(met_rows); me.to_csv(os.path.join(out_dir, "metrics.csv"), index=False)
    sq = pd.DataFrame(seq_rows); sq.to_csv(os.path.join(out_dir, "sequential.csv"), index=False)

    # ---------- summary (subject means over seeds; inference left to subject_level_stats.py) ----------
    L = [f"# review arms: {tag} | {len(subjects)} subjects | k={args.k} | head backend {BACKEND} | per-subject means over seeds"]
    sub_mean = lambda d, cols, by: d.groupby(["subject"] + by)[cols].mean().groupby(level=list(range(1, 1 + len(by))) if by else None)
    L.append("\n## Alignment arms (accuracy on session-3 queries; head retrained per mode)")
    piv = df[df.condition.str.contains("@")].copy()
    piv["cond"], piv["mode"] = zip(*piv.condition.str.split("@"))
    t = piv.groupby(["subject", "cond", "mode"])["acc"].mean().groupby(["cond", "mode"]).mean().unstack("mode")
    L.append(t.to_string(float_format=lambda v: f"{v:.3f}"))
    L.append("\n## Nearest-neighbour diagnostics (mean over subjects)")
    t = nn.groupby(["subject", "mode"]).mean(numeric_only=True).groupby("mode").mean().drop(columns=["seed", "k"])
    L.append(t.T.to_string(float_format=lambda v: f"{v:.3f}"))
    L.append("\n## Causal centring (session 3 in time order; warm-up W epochs)")
    cc = df[df.condition.str.contains("causal_centre")]
    t = cc.groupby(["subject", "condition"])["acc"].mean().groupby("condition").mean()
    L.append(t.to_string(float_format=lambda v: f"{v:.3f}"))
    L.append("\n## Mixed-store null (class-matched expected same-session share)")
    t = nn.groupby(["subject", "mode"])[["mixed_frac_from_session3", "mixed_null_from_session3", "mixed_share_session3"]].mean().groupby("mode").mean()
    L.append(t.to_string(float_format=lambda v: f"{v:.3f}"))
    L.append("\n## k sweep (unaligned)")
    t = ks.groupby(["subject", "k", "weighted"]).mean(numeric_only=True).groupby(["k", "weighted"]).mean().drop(columns=["seed"])
    L.append(t.to_string(float_format=lambda v: f"{v:.3f}"))
    L.append("\n## Balanced metrics (unaligned, k=5)")
    t = me.groupby(["subject", "condition"]).mean(numeric_only=True).groupby("condition").mean().drop(columns=["seed"])
    L.append(t.T.to_string(float_format=lambda v: f"{v:.3f}"))
    if len(sq):
        L.append("\n## Sequential write-back (accuracy per session; baseline = population head on the same epochs)")
        t = sq[sq.order == 0].groupby(["subject", "mode", "tau", "session"]).mean(numeric_only=True).groupby(["mode", "tau", "session"]).mean().drop(columns=["seed", "order"])
        L.append(t.to_string(float_format=lambda v: f"{v:.3f}"))
        L.append("\n## Sequential loop: block-order sensitivity (session-3 accuracy, mean over subjects, per order)")
        t = sq[(sq.session == 3)].groupby(["mode", "tau", "order"])["acc"].mean().unstack("order")
        L.append(t.to_string(float_format=lambda v: f"{v:.3f}"))
    txt = "\n".join(L); print("\n" + txt)
    with open(os.path.join(out_dir, "summary.txt"), "w", encoding="utf-8") as fh:
        fh.write(txt)
    print(f"\nwritten to {out_dir}\nnow run: python subject_level_stats.py --dirs {tag}")


if __name__ == "__main__":
    main()
