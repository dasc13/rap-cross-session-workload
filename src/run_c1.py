# run_c1.py
# Confirmatory test C1 of the locked analysis plan (v1.3, section 4).
#
#   Head trained on sub-01..20 (all sessions, N-back), tested on sub-21..29 session 3.
#   Estimand per representation: mean over test subjects of
#       accuracy(cross-session oracle: store = own sessions 1+2, true labels) - accuracy(population head)
#   Test: H0 Delta >= +0.05 vs H1 Delta < +0.05, exact one-sided sign-flip test on d_i - 0.05,
#         Holm over the three representations at alpha = 0.05; one-sided 95 % bootstrap upper
#         bound (10,000 resamples, seed 0).
#   Twenty seeds vary only head initialisation and the 15 % temperature hold-out; each test
#   subject's accuracy is averaged over the 20 seeds before testing.
#
# The head, temperature, fusion and retrieval are imported unchanged from run_cross_session.py
# and run_a1_diagnostics.py, so C1 runs exactly the pipeline reported in Paper 1.
#
# C1b (plan v1.4, Amendment 1): COG-BCI version 4; head trained on the 20 unique development recordings
# (IDs 1-17, 25, 26, 29; cache tag v4dev), tested on the 7 unseen version-4 recordings (IDs 18-24; tag v4unseen):
#   python run_c1.py --mode c1b --registration https://osf.io/XXXXX
#   python run_c1.py --mode c1b --dry_run --train 1-11 --test 12-17     (development data only)
#
# Dry run (code check on SEEN subjects only; never reported):
#   python run_c1.py --dry_run --train 1-11 --test 12-20
# The real run (only after the plan is registered and the unseen caches exist):
#   python run_c1.py --registration https://osf.io/XXXXX
#
# Outputs (results/c1_unseen/ or results/c1_DRYRUN_seen/):
#   per_seed.csv, per_subject.csv, c1_results.csv, exclusions.csv, run_manifest.json, SHA256SUMS.txt

import os, sys, argparse, json
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
import numpy as np

from run_cross_session import train_head_k, head_probs_np, score, interrupted_sessions
from run_a1_diagnostics import fit_temperature
from c1_stats import exact_signflip_lower, holm, boot_upper, decision_text, SESOI, ALPHA
import run_manifest

ENCODERS = ["labram", "reve", "bandpower"]
MODES = {  # locked settings per registered test
    "c1":  dict(train="1-20", test="21-29", seen_tag=None, unseen_tag="unseen", out="c1_unseen",
                plan="doc/Paper1_Locked_Analysis_Plan.md v1.3 (registered 26 Nov 2026)"),
    "c1b": dict(train="1-17,25,26,29", test="18-24", seen_tag="v4dev", unseen_tag="v4unseen", out="c1b_v4_unseen",
                plan="doc/Paper1_Locked_Analysis_Plan.md v1.4, Amendment 1"),
}
MIN_EPOCHS = 30          # plan section 1: a session with < 30 epochs for the task is excluded
RESULTS = os.path.join(_HERE, "..", "results")


def parse_range(s):
    out = []
    for part in s.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def cache_path(encoder, tag=None):
    return os.path.join(RESULTS, f"cogbci_{encoder}" + (f"_{tag}" if tag else ""), "embeddings.npz")


def load_cache(path):
    z = np.load(path, allow_pickle=False)
    return {k: z[k] for k in z.files}


def load_data(encoder, train, test, dry_run, seen_tag=None, unseen_tag="unseen"):
    """Seen (development) subjects from the seen cache; unseen subjects from the separate unseen cache."""
    seen_p = cache_path(encoder, seen_tag)
    seen = load_cache(seen_p)
    files = [seen_p]
    if dry_run:
        have = set(np.unique(seen["subject"]).tolist())
        assert set(train + test) <= have, f"dry run is restricted to the seen (development) subjects {sorted(have)}"
        return seen, files
    unseen_p = cache_path(encoder, unseen_tag)
    if not os.path.exists(unseen_p):
        sys.exit(f"missing {unseen_p}; embed the unseen subjects with prep_cogbci.py --tag {unseen_tag} first")
    un = load_cache(unseen_p)
    files.append(unseen_p)
    if not np.array_equal(seen["channels"], un["channels"]):
        sys.exit(f"{encoder}: channel lists differ between the seen and unseen caches")
    if set(np.unique(un["subject"]).tolist()) & set(np.unique(seen["subject"]).tolist()):
        sys.exit(f"{encoder}: the unseen cache overlaps the seen subjects")
    keys = ["emb", "subject", "session", "family", "level", "block", "pos"]
    out = {k: np.concatenate([seen[k], un[k]]) for k in keys}
    out["channels"] = seen["channels"]
    return out, files


def select(D, family, subjects, excl_rows, encoder, drop_interrupted):
    m = (D["family"] == family) & np.isin(D["subject"], subjects)
    bad_int = interrupted_sessions() if drop_interrupted else set()
    keep_subj = []
    for s in subjects:
        ok = True
        for k in (1, 2, 3):
            mk = (D["subject"] == s) & (D["session"] == k) & m
            n = int(mk.sum())
            lv = set(np.unique(D["level"][mk]).tolist())
            reason = None
            if n == 0:
                reason = "session absent or unreadable"
            elif lv != {0, 1, 2}:
                reason = f"{family} levels present {sorted(lv)}; a block is missing or unreadable"
            elif n < MIN_EPOCHS:
                reason = f"{n} {family} epochs (< {MIN_EPOCHS})"
            elif (s, k) in bad_int:
                reason = "interrupted session (sensitivity analysis only)"
            if reason:
                ok = False
                excl_rows.append(dict(encoder=encoder, subject=s, session=k, reason=reason))
        if ok:
            keep_subj.append(s)
    m &= np.isin(D["subject"], keep_subj)
    return m, keep_subj


def run_encoder(encoder, args, device, excl_rows):
    import torch
    train, test = parse_range(args.train), parse_range(args.test)
    D, files = load_data(encoder, train, test, args.dry_run, args.seen_tag, args.unseen_tag)
    m, tr_s = select(D, "nback", train, excl_rows, encoder, args.exclude_interrupted)
    m_te, te_s = select(D, "nback", test, excl_rows, encoder, args.exclude_interrupted)
    m = m | m_te
    E, y, S, K = D["emb"][m], D["level"][m].astype(int), D["subject"][m], D["session"][m]
    n_classes = int(y.max()) + 1
    tr = np.isin(S, tr_s)
    mu, sd = E[tr].mean(0), E[tr].std(0) + 1e-8      # standardised on training-subject statistics
    X = (E - mu) / sd
    print(f"{encoder}: train {len(tr_s)} subjects, test {len(te_s)} subjects, {len(y)} N-back epochs, dim {X.shape[1]}")
    rows = []
    for seed in range(args.seeds):
        rng = np.random.RandomState(seed); torch.manual_seed(seed)
        idx = np.where(tr)[0]; rng.shuffle(idx)
        n_val = max(1, int(round(len(idx) * 0.15)))
        va, trn = idx[:n_val], idx[n_val:]
        head = train_head_k(X[trn], y[trn], n_classes, device)
        T = fit_temperature(head, X[va], y[va], device)
        p_pop = np.bincount(y[trn], minlength=n_classes) / len(trn)
        for s in te_s:
            q = np.where((S == s) & (K == 3))[0]
            st12 = np.where((S == s) & (K < 3))[0]
            pm = head_probs_np(head, X[q], T, device)
            base = float((pm.argmax(1) == y[q]).mean())
            cross, _ = score(pm, y[q], X[st12], y[st12], X[q], p_pop, args.k, n_classes)
            rows.append(dict(encoder=encoder, seed=seed, subject=s, T=T, n_query=len(q), n_store=len(st12),
                             baseline=base, cross_oracle=float(cross)))
        print(f"  seed {seed:2d}: T={T:.3f}")
    return rows, files, tr_s, te_s


def main():
    import torch, pandas as pd
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="c1", choices=sorted(MODES))
    ap.add_argument("--train", default=None)
    ap.add_argument("--test", default=None)
    ap.add_argument("--encoders", nargs="*", default=ENCODERS)
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--exclude_interrupted", action="store_true", help="F9 sensitivity analysis, not C1")
    ap.add_argument("--dry_run", action="store_true", help="code check on seen subjects 1-20 only")
    ap.add_argument("--registration", default=None, help="OSF registration URL (required for the real run)")
    args = ap.parse_args()
    M = MODES[args.mode]
    args.train = args.train or M["train"]; args.test = args.test or M["test"]
    args.seen_tag, args.unseen_tag = M["seen_tag"], M["unseen_tag"]

    locked = dict(train=M["train"], test=M["test"], encoders=ENCODERS, seeds=20, k=5)
    if not args.dry_run:
        if not args.registration:
            sys.exit("the real C1 run requires --registration <OSF URL> (plan section 8, step 1)")
        g = run_manifest.git_state()
        if not g["clean"]:
            sys.exit("commit src/*.py and the plan before the real C1 run; uncommitted or untracked:\n" + g["uncommitted_or_untracked"])
        dev = {key: (getattr(args, key), v) for key, v in locked.items() if getattr(args, key) != v}
        if dev and not args.exclude_interrupted:
            sys.exit(f"arguments differ from the locked plan: {dev}")
    name = f"{args.mode}_DRYRUN_seen" if args.dry_run else (M["out"] + ("_F9_xint" if args.exclude_interrupted else ""))
    out_dir = os.path.join(RESULTS, name)
    if not args.dry_run and os.path.exists(os.path.join(out_dir, "c1_results.csv")):
        sys.exit(f"{out_dir} already holds a C1 result; it is never overwritten")
    os.makedirs(out_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    all_rows, excl, files, subj_info = [], [], [], {}
    for enc in args.encoders:
        rows, f, tr_s, te_s = run_encoder(enc, args, device, excl)
        all_rows += rows; files += f; subj_info[enc] = dict(train=tr_s, test=te_s)
    per_seed = pd.DataFrame(all_rows)
    per_subj = per_seed.groupby(["encoder", "subject"])[["baseline", "cross_oracle"]].mean().reset_index()
    per_subj["d"] = per_subj["cross_oracle"] - per_subj["baseline"]

    res = []
    for enc in args.encoders:
        d = per_subj.loc[per_subj.encoder == enc, "d"].to_numpy()
        p, n_pat = exact_signflip_lower(d)
        res.append(dict(encoder=enc, n_subjects=len(d), baseline=per_subj.loc[per_subj.encoder == enc, "baseline"].mean(),
                        cross_oracle=per_subj.loc[per_subj.encoder == enc, "cross_oracle"].mean(),
                        delta=d.mean(), upper95_onesided=boot_upper(d), n_improved=int((d > 0).sum()),
                        p_exact=p, n_sign_patterns=n_pat))
    res = pd.DataFrame(res)
    res["p_holm"], rej = holm(res["p_exact"].to_numpy(), ALPHA)
    res["reject_H0"] = rej
    res["decision"] = [decision_text(r) for r in rej]

    per_seed.to_csv(os.path.join(out_dir, "per_seed.csv"), index=False)
    per_subj.to_csv(os.path.join(out_dir, "per_subject.csv"), index=False)
    res.to_csv(os.path.join(out_dir, "c1_results.csv"), index=False)
    pd.DataFrame(excl, columns=["encoder", "subject", "session", "reason"]).to_csv(os.path.join(out_dir, "exclusions.csv"), index=False)
    run_manifest.write(out_dir, "run_c1.py", args,
                       extra=dict(plan=M["plan"], mode=args.mode, sesoi=SESOI, alpha=ALPHA,
                                  dry_run=args.dry_run, registration=args.registration, subjects=subj_info, device=device),
                       hash_files=files + [os.path.join(run_manifest.ROOT, "doc", "Paper1_Locked_Analysis_Plan.md")])
    with open(os.path.join(out_dir, "SHA256SUMS.txt"), "w") as f:
        for fn in ("per_seed.csv", "per_subject.csv", "c1_results.csv", "exclusions.csv", "run_manifest.json"):
            f.write(f"{run_manifest.sha256(os.path.join(out_dir, fn))}  {fn}\n")

    pd.set_option("display.width", 200)
    print("\n" + (f"DRY RUN on seen subjects -- not a {args.mode.upper()} result\n" if args.dry_run else f"{args.mode.upper()} RESULT\n"))
    print(res[["encoder", "n_subjects", "baseline", "cross_oracle", "delta", "upper95_onesided", "n_improved", "p_exact", "p_holm", "reject_H0"]].round(4).to_string(index=False))
    print(f"\nwritten to {os.path.abspath(out_dir)}; record SHA256SUMS.txt in the decision log before running anything else")


if __name__ == "__main__":
    main()
