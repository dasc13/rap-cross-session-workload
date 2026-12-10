# make_v4all_cache.py -- full-sample COG-BCI v4 caches (plan v1.4, s5): the 20 development recordings
# (v4dev: IDs 1-17, 25, 26, 29) plus the 7 C1b test recordings (v4unseen: IDs 18-24) = 27 unique recordings.
# Run only after C1b (done 1 Dec 2026, D37). Pure concatenation; nothing is recomputed.
#   python make_v4all_cache.py   -> results/cogbci_<enc>_v4all/embeddings.npz
import os, sys, numpy as np
_HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _HERE)
import run_manifest
R = os.path.join(_HERE, "..", "results")
EXPECT = list(range(1, 27)) + [29]
for enc in ("labram", "reve", "bandpower"):
    src = [os.path.join(R, f"cogbci_{enc}_{t}", "embeddings.npz") for t in ("v4dev", "v4unseen")]
    a, b = (dict(np.load(p, allow_pickle=False)) for p in src)
    assert set(a) == set(b), (enc, set(a) ^ set(b))
    assert list(a["channels"]) == list(b["channels"]), f"{enc}: channel lists differ"
    assert not set(a["subject"].tolist()) & set(b["subject"].tolist()), f"{enc}: subject overlap"
    out = {k: (a[k] if k == "channels" else np.concatenate([a[k], b[k]])) for k in a}
    subs = sorted(set(int(s) for s in out["subject"]))
    assert subs == EXPECT, (enc, subs)
    d = os.path.join(R, f"cogbci_{enc}_v4all"); os.makedirs(d, exist_ok=True)
    p = os.path.join(d, "embeddings.npz"); np.savez_compressed(p, **out)
    run_manifest.write(d, "make_v4all_cache.py", {"sources": src},
                       extra=dict(subjects=subs, n_epochs=int(len(out["subject"])), output_sha256=run_manifest.sha256(p)), hash_files=src)
    print(f"{enc}: {len(subs)} recordings, {len(out['subject'])} epochs -> {p}")
