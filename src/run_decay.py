# run_decay.py — cross-session decay of a calibrated workload classifier, measured on COG-BCI.
#
# The calibration scenario, per subject: train a linear head on the FIRST temporal half of each
# block in session 1, then test it on
#   within   : the second half of the same session-1 blocks (later in the same recording)
#   week1    : all of session 2 (one week later)
#   week2    : all of session 3 (two weeks later)
# The within→week1 drop is the cross-session decay. The population head (trained on other
# subjects, all sessions, as in run_cross_session.py) is scored on the same epochs so the
# figure reads "calibrated head beats population on day 1 by X; by day 8 it does not".
#
# Same cache, standardisation, head and statistics as run_cross_session.py.
#
#   python run_decay.py --encoder labram --family nback --seeds 5 --standardise
#   python run_decay.py --encoder reve   --family nback --seeds 5 --standardise
#   python run_decay.py --encoder bandpower --family nback --seeds 5 --standardise
#   (and --family matb)
#
# Output: results/cogbci_decay_<encoder>_<family>[_std]/{per_subject.csv, summary.csv, summary.txt}

import os, sys, argparse
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
from run_a1_diagnostics import fit_temperature
from run_cross_session import load, interrupted_sessions, head_probs_np, train_head_k


def first_half_mask(block, pos):
    """True for epochs in the first temporal half of their block."""
    out = np.zeros(len(pos), bool)
    for b in np.unique(block):
        m = block == b
        out[m] = pos[m] < (pos[m].max() + 1) / 2.0
    return out


def main():
    import torch, pandas as pd
    from scipy.stats import wilcoxon
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", default="labram")
    ap.add_argument("--family", default="nback", choices=["nback", "matb"])
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--test_frac", type=float, default=0.3)
    ap.add_argument("--standardise", action="store_true")
    ap.add_argument("--exclude_interrupted", action="store_true")
    ap.add_argument("--cache_tag", default=None, help="read results/cogbci_<encoder>_<tag>/ and suffix output folders with _<tag>")
    import splits; splits.add_args(ap)
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    D = load(args.encoder, args.cache_tag)
    fam, lvl, sub, ses, blk, pos = D["family"], D["level"], D["subject"], D["session"], D["block"], D["pos"]
    bad = interrupted_sessions() if args.exclude_interrupted else set()
    keep = np.array([(s, k) not in bad for s, k in zip(sub, ses)])
    m = (fam == args.family) & keep
    E, y, S, K, B, P = D["emb"][m], lvl[m].astype(int), sub[m], ses[m], blk[m], pos[m]
    n_classes = int(y.max()) + 1
    subjects = sorted(s for s in set(S) if set(K[S == s]) >= {1, 2, 3})
    first = first_half_mask(B, P)
    print(f"encoder={args.encoder} family={args.family} | {len(subjects)} subjects | {len(y)} epochs | classes {n_classes}")
    tag = f"cogbci_decay_{args.encoder}_{args.family}" + ("_std" if args.standardise else "") + ("_xint" if args.exclude_interrupted else "") + splits.tag_suffix(args) + (f"_{args.cache_tag}" if args.cache_tag else "")
    out_dir = os.path.join(_HERE, "..", "results", tag); os.makedirs(out_dir, exist_ok=True)
    SPLITS = splits.schedule(args, subjects, out_dir)

    rows = []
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
        idx = np.where(tr)[0]; rng.shuffle(idx)
        n_val = max(1, int(round(len(idx) * 0.15)))
        va, trn = idx[:n_val], idx[n_val:]
        pop = train_head_k(X[trn], y[trn], n_classes, device)
        T = fit_temperature(pop, X[va], y[va], device)
        print(f"seed {seed}: train {len(train_s)} / test {len(test_s)} | T={T:.3f}")

        for s in test_s:
            cal = np.where((S == s) & (K == 1) & first)[0]            # calibration: first half of session-1 blocks
            tests = {"within": np.where((S == s) & (K == 1) & ~first)[0],
                     "week1": np.where((S == s) & (K == 2))[0],
                     "week2": np.where((S == s) & (K == 3))[0]}
            hs = train_head_k(X[cal], y[cal], n_classes, device)
            for name, q in tests.items():
                acc_cal = (head_probs_np(hs, X[q], 1.0, device).argmax(1) == y[q]).mean()
                acc_pop = (head_probs_np(pop, X[q], T, device).argmax(1) == y[q]).mean()
                rows.append(dict(seed=seed, subject=s, test=name, n_cal=len(cal), n=len(q),
                                 calibrated=acc_cal, population=acc_pop))

    df = pd.DataFrame(rows); df.to_csv(os.path.join(out_dir, "per_subject.csv"), index=False)
    w = df.pivot_table(index=["seed", "subject"], columns="test", values=["calibrated", "population"])
    lines = []
    def stat(a, b, label):
        d = (a - b).dropna()
        p = wilcoxon(d.values).pvalue if len(d) >= 6 and d.abs().sum() > 0 else np.nan
        lines.append(f"{label:<48s} mean {a.mean():.3f} vs {b.mean():.3f}  Δ {d.mean():+.3f}  frac>0 {(d > 0).mean():.2f}  p {p:.3g}  n {len(d)}")
        return dict(comparison=label, mean_a=a.mean(), mean_b=b.mean(), delta=d.mean(), frac_improved=(d > 0).mean(), wilcoxon_p=p, n=len(d))
    summ = []
    c, p_ = w["calibrated"], w["population"]
    lines.append(f"## Cross-session decay, {args.encoder} {args.family}, {len(subjects)} subjects, {args.seeds} seeds (chance {1/n_classes:.2f})")
    lines.append(f"calibrated head : within {c['within'].mean():.3f}  week1 {c['week1'].mean():.3f}  week2 {c['week2'].mean():.3f}")
    lines.append(f"population head : within {p_['within'].mean():.3f}  week1 {p_['week1'].mean():.3f}  week2 {p_['week2'].mean():.3f}")
    summ.append(stat(c["within"], c["week1"], "decay: calibrated within → week 1"))
    summ.append(stat(c["within"], c["week2"], "decay: calibrated within → week 2"))
    summ.append(stat(c["week1"], c["week2"], "calibrated week 1 → week 2"))
    summ.append(stat(c["within"], p_["within"], "calibrated vs population, same session"))
    summ.append(stat(c["week1"], p_["week1"], "calibrated vs population, one week later"))
    summ.append(stat(c["week2"], p_["week2"], "calibrated vs population, two weeks later"))
    pd.DataFrame(summ).to_csv(os.path.join(out_dir, "summary.csv"), index=False)
    txt = "\n".join(lines); print("\n" + txt)
    with open(os.path.join(out_dir, "summary.txt"), "w", encoding="utf-8") as fh:
        fh.write(txt)


if __name__ == "__main__":
    main()
