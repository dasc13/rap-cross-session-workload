# run_projection.py — Experiment 1: a session-invariant projection learned offline on other subjects.
#
# Question: can a small map z = f(e), trained once on the TRAIN subjects' multi-session data and then
# frozen, make nearest neighbours in a frozen embedding space retrieve by workload rather than by session?
#
# Training signal (supervised contrastive, within subject): for an anchor epoch, positives are epochs of
# the same subject with the SAME label from a DIFFERENT session; negatives are epochs of the same subject
# with a DIFFERENT label (either session). Same-label/same-session pairs are excluded from both sets so
# the loss neither pulls nor pushes them. Optionally cross-subject same-label positives (--cross_subject).
# Batches are built per subject: n_per cell × 3 sessions × K labels, so every batch contains the pairs the
# loss needs. Epoch selection uses VALIDATION subjects (held out of the train subjects), by the readout we
# care about — the cross-session same-label neighbour rate — never the test subjects.
#
# Evaluation on TEST subjects, same 20 splits as run_cross_session.py, in the projected space:
#   neighbour composition (mixed store: session-3 share of top-k vs store share; cross-session same-label
#   rate; within-session same-label rate), the similarity contrasts, and the retrieval arms with the linear
#   head trained on the unprojected features (the projection changes only where neighbours are found): baseline, within_oracle, cross_oracle (sessions 1+2, true
#   labels), cross_permuted, cross_population. The identical arms are computed in the UNPROJECTED space
#   on the same splits so every comparison is paired.
#
#   python run_projection.py --encoder reve --family nback --seeds 20 --standardise --arch linear
#   python run_projection.py --encoder reve --family nback --seeds 20 --standardise --arch mlp --input session_centre
#
# Output: results/cogbci_<enc>_<family>[_std]_proj_<arch>[_sc]/{per_subject.csv, nn_diag.csv, summary.txt}
#   per_subject conditions are <arm>@none and <arm>@proj  → subject_level_stats.py pairs <arm>@proj with baseline@proj.

import os, sys, argparse
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
from run_a1_diagnostics import fit_temperature, unit
from run_cross_session import load, interrupted_sessions, head_probs_np, train_head_k, prior_k
from run_review_arms import align, combine


def build_projector(d_in, d_out, arch):
    import torch.nn as nn
    if arch == "linear":
        return nn.Linear(d_in, d_out, bias=False)
    return nn.Sequential(nn.Linear(d_in, 256), nn.GELU(), nn.Linear(256, d_out))


def supcon_cross_session(z, lab, ses, temperature=0.1):
    """Supervised contrastive loss where positives = same label & different session.
    Pairs with same label & same session are masked out of the denominator (neither pulled nor pushed)."""
    import torch
    z = torch.nn.functional.normalize(z, dim=1)
    sim = z @ z.T / temperature
    n = z.shape[0]
    eye = torch.eye(n, dtype=torch.bool, device=z.device)
    same_lab = lab[:, None] == lab[None, :]
    same_ses = ses[:, None] == ses[None, :]
    pos = same_lab & ~same_ses & ~eye
    neutral = same_lab & same_ses & ~eye
    valid = ~eye & ~neutral
    sim = sim.masked_fill(~valid, -1e9)
    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    npos = pos.sum(1)
    keep = npos > 0
    loss = -(log_prob * pos).sum(1)[keep] / npos[keep]
    return loss.mean()


def sample_batch(rng, idx_by_cell, n_per):
    out = []
    for cell, ii in idx_by_cell.items():
        if len(ii) == 0:
            continue
        out.extend(rng.choice(ii, size=min(n_per, len(ii)), replace=False))
    return np.array(out)


def nn_readout(Z, y, S, K, subjects, k, rng):
    """Cross-session same-label top-k rate, mixed-store same-session share, within-session rate — mean over subjects."""
    rows = []
    for s in subjects:
        q = np.where((S == s) & (K == 3))[0]; st12 = np.where((S == s) & (K < 3))[0]
        if len(q) < 10 or len(st12) < k:
            continue
        perm = rng.permutation(len(q)); h = len(q) // 2; ws, wq = q[perm[:h]], q[perm[h:]]
        sims = unit(Z[q]) @ unit(Z[st12]).T; _, idx = prior_k(sims, y[st12], k, 3)
        cross = (y[st12][idx] == y[q][:, None]).mean()
        simw = unit(Z[wq]) @ unit(Z[ws]).T; _, idw = prior_k(simw, y[ws], k, 3)
        within = (y[ws][idw] == y[wq][:, None]).mean()
        mix = np.concatenate([ws, st12]); simm = unit(Z[wq]) @ unit(Z[mix]).T; _, idm = prior_k(simm, y[mix], k, 3)
        rows.append(dict(subject=s, same_label_topk_cross=cross, same_label_topk_within=within,
                         mixed_frac_from_session3=(K[mix][idm] == 3).mean(), mixed_share_session3=(K[mix] == 3).mean()))
    return rows


def sim_contrasts(Z, y, S, K, subjects):
    """Per-subject mean cosine: same-label-diff-session, diff-label-diff-session, same-label-same-session, diff-label-same-session."""
    rows = []
    for s in subjects:
        m = S == s; U = unit(Z[m]); yy = y[m]; kk = K[m]
        C = U @ U.T; n = len(yy)
        sl = yy[:, None] == yy[None, :]; ss = kk[:, None] == kk[None, :]; off = ~np.eye(n, dtype=bool)
        rows.append(dict(subject=s, same_label_diff_session=C[sl & ~ss].mean(), diff_label_diff_session=C[~sl & ~ss].mean(),
                         same_label_same_session=C[sl & ss & off].mean(), diff_label_same_session=C[~sl & ss].mean()))
    return rows


def main():
    import torch, pandas as pd
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", default="reve")
    ap.add_argument("--family", default="nback", choices=["nback", "matb"])
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--test_frac", type=float, default=0.3)
    ap.add_argument("--val_frac", type=float, default=0.2, help="fraction of TRAIN subjects held out for epoch selection")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--standardise", action="store_true")
    ap.add_argument("--input", default="none", choices=["none", "session_centre"], help="align embeddings per session before projecting")
    ap.add_argument("--arch", default="linear", choices=["linear", "mlp"])
    ap.add_argument("--d_out", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--n_per", type=int, default=12, help="epochs per (session,label) cell per subject-batch")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--temperature", type=float, default=0.1)
    ap.add_argument("--cross_subject", action="store_true", help="also use same-label pairs from other subjects as positives")
    ap.add_argument("--exclude_interrupted", action="store_true")
    ap.add_argument("--tag", default="", help="suffix appended to the results folder so variant runs do not overwrite each other")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    D = load(args.encoder)
    fam, lvl, sub, ses, blk = D["family"], D["level"], D["subject"], D["session"], D["block"]
    bad = interrupted_sessions() if args.exclude_interrupted else set()
    keep = np.array([(s, k) not in bad for s, k in zip(sub, ses)])
    m = (fam == args.family) & keep
    E, y, S, K = D["emb"][m], lvl[m].astype(int), sub[m], ses[m]
    mr = (fam == "rest") & keep
    Er, Sr, Kr, Br = D["emb"][mr], sub[mr], ses[mr], blk[mr]
    rest_beg = np.array(["Beg" in str(b) for b in Br])
    n_classes = int(y.max()) + 1
    subjects = sorted(s for s in set(S) if set(K[S == s]) >= {1, 2, 3})
    tag = (f"cogbci_{args.encoder}_{args.family}" + ("_std" if args.standardise else "") + f"_proj_{args.arch}"
           + ("_sc" if args.input == "session_centre" else "") + ("_xs" if args.cross_subject else "") + (f"_{args.tag}" if args.tag else ""))
    out_dir = os.path.join(_HERE, "..", "results", tag); os.makedirs(out_dir, exist_ok=True)
    print(f"encoder={args.encoder} family={args.family} | {len(subjects)} subjects | {len(y)} epochs | arch={args.arch} d_out={args.d_out} input={args.input} | device={device}")

    rows, nn_rows, sim_rows, sel_rows = [], [], [], []
    for seed in range(args.seeds):
        rng = np.random.RandomState(seed); torch.manual_seed(seed)
        subs = list(subjects); rng.shuffle(subs)
        n_test = max(2, int(round(len(subs) * args.test_frac)))
        test_s, train_all = sorted(subs[:n_test]), subs[n_test:]
        n_val = max(2, int(round(len(train_all) * args.val_frac)))
        val_s, train_s = sorted(train_all[:n_val]), sorted(train_all[n_val:])
        tr = np.isin(S, train_s); va = np.isin(S, val_s)
        if args.standardise:
            mu, sd = E[tr | va].mean(0), E[tr | va].std(0) + 1e-8
            X0 = (E - mu) / sd; Xr0 = (Er - mu) / sd
        else:
            X0, Xr0 = E, Er
        X = align(X0, Xr0, S, K, Kr, Sr, rest_beg, args.input)        # label-free, per (subject, session)

        # ---------------- train the projector on train subjects, select epoch on val subjects ----------------
        proj = build_projector(X.shape[1], args.d_out, args.arch).to(device)
        opt = torch.optim.Adam(proj.parameters(), lr=args.lr, weight_decay=args.wd)
        cells = {s: {(k_, c): np.where((S == s) & (K == k_) & (y == c))[0] for k_ in (1, 2, 3) for c in range(n_classes)} for s in train_s}
        Xt = torch.from_numpy(X).float().to(device); yt = torch.from_numpy(y).long().to(device); kt = torch.from_numpy(K).long().to(device); st_ = torch.from_numpy(S).long().to(device)
        best = (-1.0, None, -1)
        for ep in range(args.epochs):
            proj.train(); order = list(train_s); rng.shuffle(order); losses = []
            for s in order:
                idx = sample_batch(rng, cells[s], args.n_per)
                if args.cross_subject:
                    others = [o for o in train_s if o != s]; o = others[rng.randint(len(others))]
                    idx = np.concatenate([idx, sample_batch(rng, cells[o], max(2, args.n_per // 3))])
                it = torch.from_numpy(idx).long().to(device)
                z = proj(Xt[it])
                lab, sess = yt[it], kt[it]
                if args.cross_subject:        # cross-subject same-label pairs count as different "session"
                    sess = sess + 10 * (st_[it] != s)
                loss = supcon_cross_session(z, lab, sess, args.temperature)
                opt.zero_grad(); loss.backward(); opt.step(); losses.append(float(loss))
            proj.eval()
            with torch.no_grad():
                Zv = proj(Xt).cpu().numpy()
            r = pd.DataFrame(nn_readout(Zv, y, S, K, val_s, args.k, np.random.RandomState(0)))
            score = r.same_label_topk_cross.mean() - r.mixed_frac_from_session3.mean()   # want: label up, same-session share down
            sel_rows.append(dict(seed=seed, epoch=ep, loss=np.mean(losses), val_cross_label=r.same_label_topk_cross.mean(), val_same_session=r.mixed_frac_from_session3.mean(), score=score))
            if score > best[0]:
                best = (score, {k_: v.detach().clone() for k_, v in proj.state_dict().items()}, ep)
        proj.load_state_dict(best[1]); proj.eval()
        with torch.no_grad():
            Z = proj(Xt).cpu().numpy()
        print(f"seed {seed}: train {len(train_s)} / val {len(val_s)} / test {len(test_s)} | best epoch {best[2]} val score {best[0]:+.3f}")

        # ---------------- evaluation on test subjects, both spaces ----------------
        # one head, trained on the UNPROJECTED (aligned) features; the projection changes only where neighbours are found
        trn = np.where(tr)[0]; rng2 = np.random.RandomState(seed + 100); rng2.shuffle(trn)
        n_v = max(1, int(round(len(trn) * 0.15))); v_idx, t_idx = trn[:n_v], trn[n_v:]
        head = train_head_k(X[t_idx], y[t_idx], n_classes, device)
        T = fit_temperature(head, X[v_idx], y[v_idx], device)
        p_pop = np.bincount(y[t_idx], minlength=n_classes) / len(t_idx)
        for space, F in (("none", X), ("proj", Z)):
            for s in test_s:
                srng = np.random.RandomState(seed * 1000 + s)
                q = np.where((S == s) & (K == 3))[0]; st12 = np.where((S == s) & (K < 3))[0]
                perm = srng.permutation(len(q)); h = len(q) // 2; ws, wq = q[perm[:h]], q[perm[h:]]
                pm = head_probs_np(head, X[q], T, device)
                sims = unit(F[q]) @ unit(F[st12]).T; pr, _ = prior_k(sims, y[st12], args.k, n_classes)
                pl = y[st12].copy()
                for k_ in (1, 2):
                    mm = K[st12] == k_; pl[mm] = srng.permutation(pl[mm])
                prp, _ = prior_k(sims, pl, args.k, n_classes)
                pidx = srng.choice(len(t_idx), size=min(len(st12), len(t_idx)), replace=False)
                simp = unit(F[q]) @ unit(F[t_idx][pidx]).T; prpop, _ = prior_k(simp, y[t_idx][pidx], args.k, n_classes)
                pmw = head_probs_np(head, X[wq], T, device)
                simw = unit(F[wq]) @ unit(F[ws]).T; prw, _ = prior_k(simw, y[ws], args.k, n_classes)
                res = {"baseline": (pm.argmax(1) == y[q]).mean(),
                       "cross_oracle": (combine(pm, pr, p_pop).argmax(1) == y[q]).mean(),
                       "retrieval_only_cross": (pr.argmax(1) == y[q]).mean(),
                       "cross_permuted": (combine(pm, prp, p_pop).argmax(1) == y[q]).mean(),
                       "cross_population": (combine(pm, prpop, p_pop).argmax(1) == y[q]).mean(),
                       "baseline_within": (pmw.argmax(1) == y[wq]).mean(),
                       "within_oracle": (combine(pmw, prw, p_pop).argmax(1) == y[wq]).mean()}
                for cond, acc in res.items():
                    rows.append(dict(seed=seed, subject=s, condition=f"{cond}@{space}", acc=acc, n=len(q)))
            for r in nn_readout(F, y, S, K, test_s, args.k, np.random.RandomState(seed)):
                nn_rows.append(dict(seed=seed, space=space, **r))
            for r in sim_contrasts(F, y, S, K, test_s):
                sim_rows.append(dict(seed=seed, space=space, **r))

    df = pd.DataFrame(rows); df.to_csv(os.path.join(out_dir, "per_subject.csv"), index=False)
    nn = pd.DataFrame(nn_rows); nn.to_csv(os.path.join(out_dir, "nn_diag.csv"), index=False)
    sm = pd.DataFrame(sim_rows); sm.to_csv(os.path.join(out_dir, "similarity.csv"), index=False)
    pd.DataFrame(sel_rows).to_csv(os.path.join(out_dir, "epoch_selection.csv"), index=False)

    L = [f"# projection experiment: {tag} | {len(subjects)} subjects | k={args.k} | per-subject means over seeds"]
    piv = df.copy(); piv["cond"], piv["space"] = zip(*piv.condition.str.split("@"))
    t = piv.groupby(["subject", "cond", "space"])["acc"].mean().groupby(["cond", "space"]).mean().unstack("space")
    L.append("\n## Accuracy arms (session-3 queries), unprojected vs projected"); L.append(t.to_string(float_format=lambda v: f"{v:.3f}"))
    t = nn.groupby(["subject", "space"]).mean(numeric_only=True).groupby("space").mean().drop(columns=["seed"])
    L.append("\n## Neighbour composition (the readout): chance same-label 0.33; store share ≈ 0.19"); L.append(t.T.to_string(float_format=lambda v: f"{v:.3f}"))
    t = sm.groupby(["subject", "space"]).mean(numeric_only=True).groupby("space").mean().drop(columns=["seed"])
    t["label_gap_cross"] = t.same_label_diff_session - t.diff_label_diff_session
    t["session_effect_same_label"] = t.same_label_same_session - t.same_label_diff_session
    L.append("\n## Similarity contrasts"); L.append(t.T.to_string(float_format=lambda v: f"{v:.3f}"))
    # paired projected-minus-unprojected deltas (mean over subjects; CI and p from subject_level_stats.py)
    per = piv.groupby(["condition", "subject"])["acc"].mean().unstack(0)
    L.append("\n## Projected − unprojected, per-subject paired means")
    for c in ["baseline", "cross_oracle", "within_oracle", "retrieval_only_cross"]:
        d_ = per[f"{c}@proj"] - per[f"{c}@none"]
        L.append(f"{c:22s} {d_.mean():+.3f}  (frac>0 {(d_ > 0).mean():.2f})")
    d_ = (per["cross_oracle@proj"] - per["baseline@proj"]); L.append(f"cross_oracle@proj − baseline@proj {d_.mean():+.3f} (frac>0 {(d_ > 0).mean():.2f})")
    txt = "\n".join(L); print("\n" + txt)
    with open(os.path.join(out_dir, "summary.txt"), "w", encoding="utf-8") as fh:
        fh.write(txt)
    print(f"\nwritten to {out_dir}\nnow run: python subject_level_stats.py --dirs {tag}")


if __name__ == "__main__":
    main()
