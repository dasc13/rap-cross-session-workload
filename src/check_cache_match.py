# check_cache_match.py -- integrity check before C1 (locked plan v1.3, section 8 step 3).
# Re-embed two seen subjects with the current code into results/cogbci_<enc>_check/ and confirm
# they reproduce the Paper 1 cache. A mismatch means the pipeline changed since October.
#   python prep_cogbci.py embed --encoder labram --subjects 1 20 --tag check --channels_from labram
#   python check_cache_match.py --encoder labram
import os, sys, argparse
import numpy as np
_HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(_HERE, "..", "results")

ap = argparse.ArgumentParser(); ap.add_argument("--encoder", required=True); ap.add_argument("--rtol", type=float, default=1e-3)
ap.add_argument("--new_tag", default="check", help="cache to compare with the Paper 1 cache (e.g. v4dev)")
ap.add_argument("--subjects", type=int, nargs="*", default=None, help="compare only these subjects")
a = ap.parse_args()
ref = np.load(os.path.join(R, f"cogbci_{a.encoder}", "embeddings.npz"))
new = dict(np.load(os.path.join(R, f"cogbci_{a.encoder}_{a.new_tag}", "embeddings.npz")))
if a.subjects:
    m = np.isin(new["subject"], a.subjects)
    new = {k: (v[m] if k != "channels" else v) for k, v in new.items()}
assert np.array_equal(ref["channels"], new["channels"]), "channel lists differ"
key = lambda z, i: (int(z["subject"][i]), int(z["session"][i]), str(z["block"][i]), int(z["pos"][i]))
idx = {key(ref, i): i for i in range(len(ref["subject"])) if ref["subject"][i] in set(new["subject"].tolist())}
missing = [key(new, j) for j in range(len(new["subject"])) if key(new, j) not in idx]
if missing or len(idx) != len(new["subject"]):
    sys.exit(f"FAIL: epoch sets differ ({len(idx)} in cache, {len(new['subject'])} re-embedded, {len(missing)} unmatched)")
A = ref["emb"][[idx[key(new, j)] for j in range(len(new["subject"]))]]; B = new["emb"]
rel = np.abs(A - B).max() / (np.abs(A).max() + 1e-12)
cos = (np.sum(A * B, 1) / (np.linalg.norm(A, axis=1) * np.linalg.norm(B, axis=1) + 1e-12)).min()
print(f"{a.encoder}: {len(B)} epochs, max relative difference {rel:.2e}, min cosine {cos:.6f}")
sys.exit(0 if rel <= a.rtol else f"FAIL: re-embedded epochs differ from the Paper 1 cache (rtol {a.rtol})")
