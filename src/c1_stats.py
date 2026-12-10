# c1_stats.py
# Statistics for the confirmatory test C1 (locked analysis plan v1.2, section 4).
# Pure numpy; no torch, so it can be unit-tested anywhere (see test_c1_stats.py).
import itertools
import numpy as np

SESOI = 0.05
ALPHA = 0.05


def exact_signflip_lower(d, margin=SESOI):
    """Exact one-sided sign-flip test of H0: mean(d) >= margin against H1: mean(d) < margin.

    x_i = d_i - margin. Under H0 at its boundary the x_i are symmetric about zero, so every
    one of the 2^n sign patterns is equally likely. p = share of patterns whose mean is
    <= the observed mean (the observed pattern is included, so p >= 2^-n).
    """
    x = np.asarray(d, float) - margin
    n = len(x)
    if n > 20:
        raise ValueError("exact enumeration is limited to n <= 20")
    signs = np.array(list(itertools.product((1.0, -1.0), repeat=n)))
    null = (signs * x).mean(1)
    obs = x.mean()
    return float((null <= obs + 1e-12).mean()), len(signs)


def holm(pvals, alpha=ALPHA):
    """Holm step-down. Returns (adjusted p-values, reject flags) in the input order."""
    p = np.asarray(pvals, float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * p[i]))
        adj[i] = run
    return adj, adj <= alpha


def boot_upper(d, n_boot=10000, seed=0, level=0.95):
    """One-sided bootstrap upper bound for the mean of d (resampling subjects)."""
    d = np.asarray(d, float)
    rng = np.random.RandomState(seed)
    means = d[rng.randint(0, len(d), size=(n_boot, len(d)))].mean(1)
    return float(np.percentile(means, 100 * level))


def decision_text(rejected):
    if rejected:
        return ("H0 rejected: in subjects not used for any development, the data are "
                "incompatible with a five-point benefit.")
    return ("H0 not rejected: inconclusive at this sample size; reported with its interval "
            "and not reinterpreted.")
