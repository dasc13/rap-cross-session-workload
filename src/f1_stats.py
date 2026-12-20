# f1_stats.py -- F1 and F9 of the locked analysis plan v1.4 (s5), on the 27 unique COG-BCI v4 recordings.
# F1: the C1 comparison (cross-session oracle - population head, N-back, session-3 queries) on all 27,
#     same test as C1/C1b: exact one-sided sign-flip test of H0 mean(d) >= +0.05, Holm over the three
#     representations, one-sided 95% bootstrap upper bound (10,000 resamples, seed 0). Labelled PARTLY
#     confirmatory: 20 of the 27 recordings were used in development.
# F9: F1 and C1b repeated without recordings that have an interrupted session (v4 notebook.mat).
# d_i = mean over the splits in which recording i was a test subject (7 under the balanced schedule).
# 2^27 sign patterns are counted exactly by meet-in-the-middle (sums of two halves), not enumerated.
#   python f1_stats.py --notebook <COG-BCI_v4 folder>\notebook.mat
import os, sys, argparse, itertools, numpy as np, pandas as pd
_HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _HERE)
from c1_stats import SESOI, holm, boot_upper
import run_manifest
R = os.path.join(_HERE, "..", "results")
ENCS = ("labram", "reve", "bandpower")


def _half_sums(x):
    s = np.array(list(itertools.product((1.0, -1.0), repeat=len(x))))
    return s @ x if len(x) else np.zeros(1)


def exact_signflip_lower_mitm(d, margin=SESOI):
    """Same p as c1_stats.exact_signflip_lower (share of the 2^n patterns with mean <= observed), exact for n <= ~34."""
    x = np.asarray(d, float) - margin; n = len(x)
    a, b = _half_sums(x[: n // 2]), np.sort(_half_sums(x[n // 2:]))
    thr = x.sum() + n * 1e-12
    cnt = np.searchsorted(b, thr - a, side="right").sum()
    return float(cnt) / 2.0 ** n, 2 ** n


def interrupted_subjects(path):
    import scipy.io as sio
    nb = sio.loadmat(path, squeeze_me=True, struct_as_record=False)["notebook"]
    out = {}
    for s in range(1, 30):
        try:
            sb = getattr(nb, f"SBJ_{s}")
        except AttributeError:
            continue
        ks = [k for k in (1, 2, 3) if int(np.atleast_1d(getattr(sb, f"SESS_{k}").interrupted)[0])]
        if ks: out[s] = ks
    return out


def test_block(d_by_enc, label):
    rows = []
    for enc in ENCS:
        d = d_by_enc[enc]
        p, npat = exact_signflip_lower_mitm(d.d.values)
        rows.append(dict(analysis=label, encoder=enc, n=len(d), baseline=d.baseline.mean(), cross_oracle=d.cross_oracle.mean(),
                         delta=d.d.mean(), upper95_onesided=boot_upper(d.d.values), n_improved=int((d.d > 1e-9).sum()),
                         n_patterns=npat, p_exact=p))
    t = pd.DataFrame(rows)
    t["p_holm"], t["reject_H0"] = holm(t.p_exact.values)
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="bal_v4all", help="suffix of results/cogbci_<enc>_nback_std_<tag>")
    ap.add_argument("--notebook", required=True, help="COG-BCI v4 notebook.mat (interrupted-session flags)")
    ap.add_argument("--c1b_dir", default=os.path.join(R, "c1b_v4_unseen"))
    a = ap.parse_args()
    out = os.path.join(R, f"f1_{a.tag}"); os.makedirs(out, exist_ok=True)
    f1, srcs = {}, []
    for enc in ENCS:
        p = os.path.join(R, f"cogbci_{enc}_nback_std_{a.tag}", "per_subject.csv"); srcs.append(p)
        df = pd.read_csv(p)
        w = df[df.condition.isin(["baseline", "cross_oracle"])].pivot_table(index=["seed", "subject"], columns="condition", values="acc")
        w["d"] = w.cross_oracle - w.baseline
        g = w.groupby(level="subject").agg(baseline=("baseline", "mean"), cross_oracle=("cross_oracle", "mean"), d=("d", "mean"),
                                           n_splits=("d", "size")).reset_index()
        assert len(g) == 27 and set(g.n_splits) == {7}, (enc, len(g), set(g.n_splits))
        g.insert(0, "encoder", enc); f1[enc] = g
    pd.concat(f1.values()).to_csv(os.path.join(out, "f1_per_subject.csv"), index=False)
    c1b = pd.read_csv(os.path.join(a.c1b_dir, "per_subject.csv")); srcs.append(os.path.join(a.c1b_dir, "per_subject.csv"))
    c1b = {e: c1b[c1b.encoder == e] for e in ENCS}
    intr = interrupted_subjects(a.notebook)
    drop = sorted(intr)
    res = pd.concat([test_block(f1, "F1 all 27 (partly confirmatory)"),
                     test_block({e: f1[e][~f1[e].subject.isin(drop)] for e in ENCS}, "F9 F1 without interrupted"),
                     test_block({e: c1b[e][~c1b[e].subject.isin(drop)] for e in ENCS}, "F9 C1b without interrupted")])
    res.to_csv(os.path.join(out, "f1_results.csv"), index=False)
    txt = (f"interrupted sessions (v4 notebook): {intr}\n\n"
           + res.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    open(os.path.join(out, "f1_summary.txt"), "w", encoding="utf-8").write(txt)
    # notebook.mat sits on another drive (D:), where os.path.relpath fails, so its hash goes in extra
    run_manifest.write(out, "f1_stats.py", vars(a), extra=dict(dropped_interrupted=drop, interrupted_sessions={str(k): v for k, v in intr.items()},
                       notebook=os.path.abspath(a.notebook), notebook_sha256=run_manifest.sha256(a.notebook)), hash_files=srcs)
    print(txt + f"\n\nwritten to {out}")


if __name__ == "__main__":
    main()
