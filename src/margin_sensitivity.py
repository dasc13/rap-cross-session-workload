# margin_sensitivity.py -- sensitivity of the primary analysis to the practical margin (exploratory, added 23 Dec 2026).
# Same data, statistic, exact one-sided sign-flip test, Holm family (three representations) and bootstrap bound as
# f1_stats.py / c1_stats.py. Only the margin changes. H0: mean(d) >= m against H1: mean(d) < m, for each m.
# Also reported: the reverse test (H0: mean(d) <= m), which asks whether a gain LARGER than m is established,
# and the smallest margin that each analysis excludes. Holm is applied within a margin, not across margins.
#   python margin_sensitivity.py            (run from src/)
import os, sys, re, numpy as np, pandas as pd
sys.dont_write_bytecode = True
_HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.environ.get("RAP_SRC", _HERE); sys.path.insert(0, SRC)
from c1_stats import holm, boot_upper
from f1_stats import exact_signflip_lower_mitm as ptest
R = os.path.join(SRC, "..", "results"); OUT = os.environ.get("RAP_OUT", os.path.join(R, "margin_sensitivity"))
ENCS = ("labram", "reve", "bandpower"); MARGINS = (0.02, 0.03, 0.05, 0.07); GRID = np.round(np.arange(0, 0.1505, 0.0005), 4)

def per_participant(enc, task):
    df = pd.read_csv(os.path.join(R, f"cogbci_{enc}_{task}_std_bal_v4all", "per_subject.csv"))
    w = df[df.condition.isin(["baseline", "cross_oracle"])].pivot_table(index=["seed", "subject"], columns="condition", values="acc")
    return (w.cross_oracle - w.baseline).groupby(level="subject").mean()

def block(label, D):
    rows = []
    for m in MARGINS:
        p = [ptest(D[e].values, m)[0] for e in ENCS]; q = [ptest(-D[e].values, -m)[0] for e in ENCS]
        ph, qh = holm(p)[0], holm(q)[0]
        for i, e in enumerate(ENCS):
            d = D[e].values
            rows.append(dict(analysis=label, encoder=e, n=len(d), margin=m, delta=d.mean(), lower95=-boot_upper(-d), upper95=boot_upper(d),
                n_ge_margin=int((d >= m).sum()), p_below=p[i], p_below_holm=ph[i], p_above=q[i], p_above_holm=qh[i],
                verdict="gain >= m excluded" if ph[i] <= .05 else ("gain > m established" if qh[i] <= .05 else "inconclusive")))
    return pd.DataFrame(rows)

def smallest(label, D):
    P = np.array([[ptest(D[e].values, m)[0] for e in ENCS] for m in GRID]); H = np.array([holm(x)[0] for x in P])
    f = lambda ok: float(GRID[ok][0]) if ok.any() else np.nan
    return [dict(analysis=label, encoder=e, smallest_excluded_unadj=f(P[:, i] <= .05), smallest_excluded_holm=f(H[:, i] <= .05),
                 monotone=bool((np.diff(P[:, i]) <= 1e-12).all())) for i, e in enumerate(ENCS)]

def main():
    os.makedirs(OUT, exist_ok=True)
    full = {e: per_participant(e, "nback") for e in ENCS}; matb = {e: per_participant(e, "matb") for e in ENCS}
    c = pd.read_csv(os.path.join(R, "c1b_v4_unseen", "per_subject.csv")); c1b = {e: c[c.encoder == e].set_index("subject").d for e in ENCS}
    head = open(os.path.join(R, "f1_bal_v4all", "f1_summary.txt"), encoding="utf-8").readline()
    drop = sorted(int(k) for k in re.findall(r"(\d+): \[", head)); print("interrupted:", drop)
    sets = {"N-back, all 27": full, "N-back, C1b (7 unseen)": c1b,
            "N-back, no interrupted session": {e: full[e][~full[e].index.isin(drop)] for e in ENCS}, "MATB, all 27 (exploratory)": matb}
    t = pd.concat([block(k, v) for k, v in sets.items()]); s = pd.DataFrame(sum([smallest(k, v) for k, v in sets.items()], []))
    t.to_csv(os.path.join(OUT, "margin_sensitivity.csv"), index=False); s.to_csv(os.path.join(OUT, "smallest_excluded_margin.csv"), index=False)
    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
    print(t.to_string(index=False, float_format=lambda v: f"{v:.4f}")); print(s.to_string(index=False))

if __name__ == "__main__":
    main()
