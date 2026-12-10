# make_dedup_cache.py -- COG-BCI v1 caches with duplicated recordings removed (Paper 1 correction, D33).
# In v1, IDs 17-24 and 27 are one recording; among the analysed IDs 1-20, 17, 18, 19 and 20 are copies.
# ID 18 is kept: 18-20 share standard channel labels, while 17's v1 header labels the same samples
# differently (its embeddings are channel-permuted copies). Result: 17 unique recordings (1-16, 18).
#   python make_dedup_cache.py            -> results/cogbci_<enc>_dedup/embeddings.npz for labram, reve, bandpower
import os, sys, json, numpy as np
_HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _HERE)
import run_manifest
DROP = [17, 19, 20]
R = os.path.join(_HERE, "..", "results")
for enc in ("labram", "reve", "bandpower"):
    src = os.path.join(R, f"cogbci_{enc}", "embeddings.npz")
    z = dict(np.load(src, allow_pickle=False))
    keep = ~np.isin(z["subject"], DROP)
    out = {k: (v[keep] if k != "channels" else v) for k, v in z.items()}
    d = os.path.join(R, f"cogbci_{enc}_dedup"); os.makedirs(d, exist_ok=True)
    p = os.path.join(d, "embeddings.npz")
    np.savez_compressed(p, **out)
    subs = sorted(set(int(s) for s in out["subject"]))
    run_manifest.write(d, "make_dedup_cache.py", {"dropped": DROP, "source": src},
                       extra=dict(subjects=subs, n_epochs=int(keep.sum()), output_sha256=run_manifest.sha256(p)), hash_files=[src])
    print(f"{enc}: {len(subs)} subjects {subs}, {int(keep.sum())} epochs -> {p}")
