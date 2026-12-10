# test_c1_stats.py -- run: python test_c1_stats.py   (no torch needed)
import itertools
import numpy as np
from c1_stats import exact_signflip_lower, holm, boot_upper


def brute(d, margin):
    x = np.asarray(d) - margin
    obs = x.mean(); cnt = 0; tot = 0
    for s in itertools.product((1, -1), repeat=len(x)):
        tot += 1; cnt += (np.array(s) * x).mean() <= obs + 1e-12
    return cnt / tot


def test_signflip():
    rng = np.random.RandomState(1)
    for _ in range(20):
        d = rng.normal(0, 0.03, 9)
        p, n = exact_signflip_lower(d)
        assert n == 512 and abs(p - brute(d, 0.05)) < 1e-12
    # every subject far below the margin -> only the observed pattern is as extreme
    p, _ = exact_signflip_lower(np.full(9, -0.02))
    assert abs(p - 1 / 512) < 1e-12
    # every subject far above the margin -> p = 1
    p, _ = exact_signflip_lower(np.full(9, 0.12))
    assert p == 1.0


def test_holm():
    adj, rej = holm([0.01, 0.04, 0.03])
    assert np.allclose(adj, [0.03, 0.06, 0.06]) and list(rej) == [True, False, False]
    adj, rej = holm([0.002, 0.002, 0.002])
    assert np.allclose(adj, [0.006] * 3) and rej.all()


def test_boot():
    d = np.linspace(-0.03, 0.01, 9)
    u1, u2 = boot_upper(d), boot_upper(d)
    assert u1 == u2 and d.mean() < u1 < d.max()


if __name__ == "__main__":
    test_signflip(); test_holm(); test_boot(); print("all c1_stats tests passed")
