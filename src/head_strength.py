# head_strength.py
# Is the weak LaBraM baseline the head's fault or the embedding's?
# Same subject splits and seeds as run_a1_diagnostics.py. For each cached encoder, compare:
#   torch_linear   : the head in run_baseline_a1.py (Adam, 200 full-batch steps, wd 1e-3)
#   logreg_C       : sklearn LogisticRegression, C chosen by leave-subjects-out CV inside TRAIN subjects
#   svm_rbf        : RBF SVM, (C, gamma) chosen the same way -- a non-linear ceiling check
# Every head is scored on the same held-out TEST subjects; unit of inference = subject.
#
#   python head_strength.py --encoders labram bandpower random --seeds 5
#   python head_strength.py --encoders labram --standardise --seeds 5

import os, sys, argparse
_HERE = os.path.dirname(os.path.abspath(__file__))
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

sys.path.insert(0, _HERE)
from run_a1_diagnostics import load_cache, train_head, fit_temperature, head_probs


def cv_select(X, y, groups, make, grid, n_splits=5):
    gkf = GroupKFold(n_splits=min(n_splits, len(set(groups))))
    best, best_p = -1, None
    for p in grid:
        accs = []
        for tr, va in gkf.split(X, y, groups):
            m = make(p).fit(X[tr], y[tr])
            accs.append((m.predict(X[va]) == y[va]).mean())
        if np.mean(accs) > best:
            best, best_p = np.mean(accs), p
    return best_p, best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoders", nargs="+", default=["labram", "bandpower", "random"])
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--test_frac", type=float, default=0.3)
    ap.add_argument("--val_frac", type=float, default=0.15)
    ap.add_argument("--standardise", action="store_true")
    ap.add_argument("--no_svm", action="store_true")
    args = ap.parse_args()
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"

    rows = []
    for enc in args.encoders:
        subjects, D = load_cache(enc)
        for seed in range(args.seeds):
            rng = np.random.RandomState(seed); torch.manual_seed(seed)
            subs = list(subjects); rng.shuffle(subs)
            n_test = max(1, int(round(len(subs) * args.test_frac)))
            test_s, train_s = sorted(subs[:n_test]), sorted(subs[n_test:])

            Xtr = np.concatenate([D[s]["emb"] for s in train_s]); ytr = np.concatenate([D[s]["y"] for s in train_s])
            gtr = np.concatenate([np.full(len(D[s]["y"]), s) for s in train_s])
            std = enc == "bandpower" or args.standardise
            if std:
                mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8
                f = lambda X: (X - mu) / sd
            else:
                f = lambda X: X
            Xtr_f = f(Xtr)

            # 1. the existing torch head, with its val-slice temperature (temperature doesn't change argmax)
            Xt, yt, Xv, yv = [], [], [], []
            for s in train_s:
                e, y = f(D[s]["emb"]), D[s]["y"]
                n_val = max(1, int(round(len(e) * args.val_frac)))
                idx = np.arange(len(e)); rng.shuffle(idx)
                Xv.append(e[idx[:n_val]]); yv.append(y[idx[:n_val]]); Xt.append(e[idx[n_val:]]); yt.append(y[idx[n_val:]])
            Xt, yt, Xv, yv = map(np.concatenate, (Xt, yt, Xv, yv))
            head = train_head(Xt, yt, device); T = fit_temperature(head, Xv, yv, device)
            for s in test_s:
                p = head_probs(head, f(D[s]["emb"]), T, device)
                rows.append(dict(encoder=enc + ("_std" if args.standardise and enc != "bandpower" else ""), seed=seed, subject=s,
                                 head="torch_linear", acc=(p.argmax(1) == D[s]["y"]).mean(), param=""))

            # 2. logistic regression, C by leave-subjects-out CV on train subjects
            mk = lambda C: make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000))
            C, cv = cv_select(Xtr, ytr, gtr, mk, [0.001, 0.01, 0.1, 1, 10, 100])
            m = mk(C).fit(Xtr, ytr)
            for s in test_s:
                rows.append(dict(encoder=enc + ("_std" if args.standardise and enc != "bandpower" else ""), seed=seed, subject=s,
                                 head="logreg_C", acc=(m.predict(D[s]["emb"]) == D[s]["y"]).mean(), param=f"C={C}"))

            # 3. RBF SVM as a non-linear ceiling
            if not args.no_svm:
                mk = lambda p: make_pipeline(StandardScaler(), SVC(C=p[0], gamma=p[1]))
                grid = [(c, g) for c in (0.1, 1, 10) for g in ("scale", 0.001, 0.01)]
                p, cv = cv_select(Xtr, ytr, gtr, mk, grid)
                m = mk(p).fit(Xtr, ytr)
                for s in test_s:
                    rows.append(dict(encoder=enc + ("_std" if args.standardise and enc != "bandpower" else ""), seed=seed, subject=s,
                                     head="svm_rbf", acc=(m.predict(D[s]["emb"]) == D[s]["y"]).mean(), param=f"C={p[0]},gamma={p[1]}"))
            print(f"{enc} seed {seed} done")

    df = pd.DataFrame(rows)
    out = os.path.join(_HERE, "..", "results", "head_strength" + ("_std" if args.standardise else ""))
    os.makedirs(out, exist_ok=True)
    df.to_csv(os.path.join(out, "per_subject.csv"), index=False)
    summ = df.groupby(["encoder", "head"])["acc"].agg(["mean", "std", "count"]).reset_index()
    summ.to_csv(os.path.join(out, "summary.csv"), index=False)
    txt = summ.to_string(index=False, float_format=lambda v: f"{v:.3f}")
    print("\n## Head strength: accuracy on held-out TEST subjects (mean ± SD over subjects, all seeds)\n" + txt)
    with open(os.path.join(out, "summary.txt"), "w") as fh:
        fh.write(txt)


if __name__ == "__main__":
    main()
