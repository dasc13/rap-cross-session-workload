# splits.py -- subject split schedules shared by run_cross_session.py, run_decay.py and run_review_arms.py.
# Locked analysis plan v1.4, section 3: COG-BCI full sample = 3-fold subject partition repeated 7 times,
# permutation seeds 0..6 -> 21 splits; every subject is a test subject exactly 7 times.
# Split index i = repeat * folds + fold; the scripts use i as the seed for head init, temperature
# hold-out and within-subject draws. "random" reproduces the legacy behaviour (no schedule).
import os, numpy as np


def add_args(ap):
    ap.add_argument("--split_schedule", default="random", choices=["random", "balanced"],
                    help="balanced: --folds-fold subject partition x --seeds repeats (plan v1.4 s3)")
    ap.add_argument("--folds", type=int, default=3)


def balanced(subjects, repeats, folds):
    subjects = sorted(int(s) for s in subjects)
    out = []
    for r in range(repeats):
        perm = np.random.RandomState(r).permutation(subjects)
        parts = np.array_split(perm, folds)
        for f in range(folds):
            test_s = sorted(int(s) for s in parts[f])
            out.append((test_s, sorted(s for s in subjects if s not in test_s)))
    return out


def schedule(args, subjects, out_dir):
    """None for the legacy random schedule; else a list of (test_s, train_s), also saved as CSV."""
    if args.split_schedule != "balanced":
        return None
    sp = balanced(subjects, args.seeds, args.folds)
    with open(os.path.join(out_dir, "split_schedule.csv"), "w", encoding="utf-8") as fh:
        fh.write("split,repeat,fold,test_subjects,train_subjects\n")
        for i, (te, tr) in enumerate(sp):
            fh.write(f"{i},{i // args.folds},{i % args.folds},{' '.join(map(str, te))},{' '.join(map(str, tr))}\n")
    counts = {s: sum(s in te for te, _ in sp) for s in subjects}
    assert set(counts.values()) == {args.seeds}, counts
    return sp


def tag_suffix(args):
    return "_bal" if args.split_schedule == "balanced" else ""
