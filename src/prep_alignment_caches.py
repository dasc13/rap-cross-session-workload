# prep_alignment_caches.py -- raw-signal alignment baselines for Paper 1 (D51, exploratory, added 10 Dec 2026).
#
# Reads the same COG-BCI v4 recordings, channels, filtering and 4-s epochs as prep_cogbci.py (load_block), for the
# 27 unique recordings (IDs 1-26, 29), and writes three caches in the embeddings.npz format that
# run_review_arms.py / run_cross_session.py read, so every arm, split and diagnostic is computed identically:
#
#   results/cogbci_bandpowerea_v4all : log band power AFTER Euclidean alignment (He & Wu, 2020). Each
#        (subject, session, family) is whitened with the inverse square root of the arithmetic mean of its epoch
#        covariances, X' = R^{-1/2} X, then the usual 5-band log Welch power per channel is computed.
#   results/cogbci_riemannts_v4all  : Riemannian tangent-space features WITHOUT re-centring: upper triangle of
#        log(C) per epoch (log-Euclidean tangent space at the identity; off-diagonals x sqrt(2)).
#   results/cogbci_riemannrc_v4all  : the same AFTER Riemannian re-centring (Zanini et al., 2018): each
#        (subject, session, family) is moved to the identity, C' = M^{-1/2} C M^{-1/2}, with M the log-Euclidean
#        mean of its epoch covariances, then log(C') is vectorised.
#
# All three alignments use the whole session (transductive) and no labels. Families: nback, matb, rest
# (rest blocks are aligned with their own session reference). Covariances are shrunk slightly towards
# trace(C)/C * I (lambda = 1e-3) to guarantee positive definiteness.
#
#   python prep_alignment_caches.py --data_dir <COG-BCI_v4 folder>      (about 1-2 h on CPU)
#
# --data_dir is REQUIRED and must be the COG-BCI version-4 release (prep_cogbci.py defaults to data/COG-BCI,
# which may hold version 1 with duplicated recordings; see D51/D53). As a guard, every block is re-embedded with
# the plain band-power function and must match results/cogbci_bandpower_v4all exactly before anything is written.
import os, sys, time, argparse, numpy as np
_HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _HERE)
import prep_cogbci as P
import run_manifest

R = os.path.join(_HERE, "..", "results")
EXPECT = list(range(1, 27)) + [29]
LAM = 1e-3


def covs(eps):
    """eps [N,C,4,200] -> covariances [N,C,C] (float64), lightly shrunk."""
    N, C = eps.shape[:2]
    X = eps.reshape(N, C, -1).astype(np.float64)
    X = X - X.mean(-1, keepdims=True)
    Cv = np.einsum("nct,ndt->ncd", X, X) / X.shape[-1]
    tr = np.trace(Cv, axis1=1, axis2=2) / C
    return (1 - LAM) * Cv + LAM * tr[:, None, None] * np.eye(C)


def _fun(C, f, spd=True):
    w, V = np.linalg.eigh(C)
    if spd:                                              # clip only for SPD inputs (log, power), never for exp
        w = np.clip(w, 1e-12, None)
    return (V * f(w)[..., None, :]) @ np.swapaxes(V, -1, -2)


def logm(C): return _fun(C, np.log)
def expm_sym(L): return _fun(L, np.exp, spd=False)
def powm(C, p): return _fun(C, lambda w: w ** p)


def vec_upper(L):
    C = L.shape[-1]; iu = np.triu_indices(C)
    w = np.where(iu[0] == iu[1], 1.0, np.sqrt(2.0))
    return (L[..., iu[0], iu[1]] * w).astype(np.float32)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data_dir", required=True, help="COG-BCI version-4 folder")
    a = ap.parse_args()
    P.DATA = os.path.abspath(a.data_dir)
    print(f"data: {P.DATA}")
    ref = np.load(os.path.join(R, "cogbci_bandpower_v4all", "embeddings.npz"), allow_pickle=False)
    ch = [str(c) for c in ref["channels"]]
    print(f"{len(ch)} channels (from cogbci_bandpower_v4all)")
    refkey = {}
    for i, key in enumerate(zip(ref["subject"].tolist(), ref["session"].tolist(), ref["block"].tolist())):
        refkey.setdefault(key, []).append(i)
    refemb = ref["emb"]; checked = 0
    outs = {name: dict(emb=[], subject=[], session=[], family=[], level=[], block=[], pos=[])
            for name in ("bandpowerea", "riemannts", "riemannrc")}
    t0 = time.time()
    for sid in EXPECT:
        sub = f"sub-{sid:02d}"
        for ses in (1, 2, 3):
            eeg_dir = os.path.join(P.subject_root(sub), f"ses-S{ses}", "eeg")
            blocks = []                                          # (stem, fam, lvl, eps)
            for stem, (fam, lvl) in P.BLOCKS.items():
                p = os.path.join(eeg_dir, stem + ".set")
                if not os.path.exists(p):
                    continue
                try:
                    eps = P.load_block(p, ch)
                except Exception as ex:
                    print(f"  {sub} S{ses} {stem}: EXCLUDED ({ex})"); continue
                if eps is not None:
                    idx = refkey.get((sid, ses, stem))                      # guard: same data and preprocessing as v4all
                    bp = P.bandpower(eps)
                    if idx is None or len(idx) != len(bp) or not np.allclose(bp, refemb[idx], atol=1e-4):
                        sys.exit(f"MISMATCH {sub} S{ses} {stem}: this block does not reproduce results/cogbci_bandpower_v4all "
                                 f"({'absent' if idx is None else f'{len(bp)} vs {len(idx)} epochs'}). Wrong --data_dir (version 1?). Nothing written.")
                    checked += 1
                    blocks.append((stem, fam, lvl, eps))
            for fam in sorted(set(b[1] for b in blocks)):
                fb = [b for b in blocks if b[1] == fam]
                Cs = [covs(b[3]) for b in fb]
                allC = np.concatenate(Cs)
                R_ea = allC.mean(0); W = powm(R_ea, -0.5)                     # Euclidean alignment reference
                M = expm_sym(logm(allC).mean(0)); Mi = powm(M, -0.5)            # log-Euclidean mean for re-centring
                for (stem, _, lvl, eps), Cb in zip(fb, Cs):
                    n = len(eps); N_, C_ = eps.shape[:2]
                    Xa = np.einsum("cd,ndt->nct", W, eps.reshape(N_, C_, -1).astype(np.float64)).reshape(eps.shape).astype(np.float32)
                    feats = {"bandpowerea": P.bandpower(Xa),
                             "riemannts": vec_upper(logm(Cb)),
                             "riemannrc": vec_upper(logm(Mi @ Cb @ Mi))}
                    for name, e in feats.items():
                        o = outs[name]
                        o["emb"].append(e); o["subject"].append(np.full(n, sid)); o["session"].append(np.full(n, ses))
                        o["family"].append(np.full(n, fam)); o["level"].append(np.full(n, lvl))
                        o["block"].append(np.full(n, stem)); o["pos"].append(np.arange(n))
            print(f"  {sub} S{ses}: {len(blocks)} blocks ({time.time() - t0:.0f}s)")
    n_ref = len({k for k in refkey if k[0] in EXPECT})
    print(f"guard: {checked} blocks reproduced cogbci_bandpower_v4all exactly (reference has {n_ref})")
    if checked != n_ref:
        sys.exit("guard: block count differs from the v4all reference. Nothing written.")
    for name, o in outs.items():
        out = {k: np.concatenate(v) for k, v in o.items()}
        out["channels"] = np.array(ch)
        d = os.path.join(R, f"cogbci_{name}_v4all"); os.makedirs(d, exist_ok=True)
        path = os.path.join(d, "embeddings.npz")
        if os.path.exists(path):
            sys.exit(f"{path} exists; refusing to overwrite")
        np.savez_compressed(path, **out)
        subs = sorted(set(int(s) for s in out["subject"]))
        assert subs == EXPECT, (name, subs)
        run_manifest.write(d, "prep_alignment_caches.py", {"lambda": LAM},
                           extra=dict(subjects=subs, n_epochs=int(len(out["emb"])), dim=int(out["emb"].shape[1]),
                                      output_sha256=run_manifest.sha256(path)))
        print(f"saved {path}: {len(out['emb'])} epochs, dim {out['emb'].shape[1]}")


if __name__ == "__main__":
    main()
