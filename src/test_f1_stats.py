# test_f1_stats.py -- the meet-in-the-middle exact test must equal the registered enumeration (c1_stats) for n <= 20,
# and the balanced schedule must test every subject exactly `repeats` times.
import numpy as np
from c1_stats import exact_signflip_lower
from f1_stats import exact_signflip_lower_mitm
from splits import balanced

def test_mitm_equals_enumeration():
    rng = np.random.RandomState(1)
    for n in (1, 2, 5, 7, 9, 12, 15):
        for _ in range(20):
            d = rng.normal(0.02, 0.06, n).round(3)          # rounding creates ties
            assert abs(exact_signflip_lower(d)[0] - exact_signflip_lower_mitm(d)[0]) < 1e-12, (n, d)

def test_balanced_schedule():
    subs = list(range(1, 27)) + [29]
    sp = balanced(subs, 7, 3)
    assert len(sp) == 21
    for te, tr in sp:
        assert len(te) == 9 and len(tr) == 18 and not set(te) & set(tr)
    for s in subs:
        assert sum(s in te for te, _ in sp) == 7
    assert balanced(subs, 7, 3) == sp                       # deterministic

if __name__ == "__main__":
    test_mitm_equals_enumeration(); test_balanced_schedule(); print("all tests passed")
