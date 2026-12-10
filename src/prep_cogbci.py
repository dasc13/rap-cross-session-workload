# prep_cogbci.py
# COG-BCI (Hinss et al., 2023) -> cached embeddings for the cross-session study.
#
# For every subject × session × task block: read the EEGLAB .set, keep a fixed set of
# 62 EEG channels (ECG dropped; Cz dropped for everyone because subjects 1-9 lack it),
# band-pass 0.5-45 Hz, notch 50 Hz, resample 500 -> 200 Hz, trim 15 s at each end,
# cut 4 s non-overlapping epochs, scale µV/100 (LaBraM contract), embed, cache.
#
# Cache layout per encoder: results/cogbci_<encoder>/embeddings.npz with flat arrays
#   emb [N,D] · subject [N] · session [N] (1,2,3) · family [N] ('nback'|'matb'|'rest')
#   level [N] (0,1,2 for nback/matb; -1 rest) · block [N] (file stem) · pos [N] (epoch index in block)
#
# Usage:
#   python prep_cogbci.py extract                      # unzip data/COG-BCI/sub-XX.zip -> data/COG-BCI/sub-XX/
#   python prep_cogbci.py scan                         # report channel-name variants; prints the common set
#   python prep_cogbci.py embed --encoder labram       # also: random | bandpower | reve | cbramod
#   python prep_cogbci.py embed --encoder labram --subjects 1 2 3   # subset while the download finishes
#
# Unseen subjects for C1 (locked plan v1.3): verify, extract and embed ONLY sub-21..29, into a
# separate cache, with the channel list fixed to the Paper 1 cache (never recomputed):
#   python prep_cogbci.py extract --subjects 21 22 23 24 25 26 27 28 29
#   python prep_cogbci.py embed --encoder labram --subjects 21 22 23 24 25 26 27 28 29 --tag unseen --channels_from labram
# Archives listed in doc/C1_unseen_zip_manifest.csv are hash-checked before extraction; a
# mismatch aborts. An existing embeddings.npz is never overwritten without --overwrite.
#
# Interrupted sessions are NOT excluded here (notebook.mat flags 7 of 87); the analysis
# stage carries the flag so a sensitivity run can drop them.

import os, sys, re, glob, argparse, zipfile
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
import numpy as np

DATA = os.path.join(_HERE, "..", "data", "COG-BCI")
SFREQ_OUT, WIN_S, PATCH, TRIM_S = 200, 4, 200, 15

BLOCKS = {  # file stem -> (family, level)
    "zeroBACK": ("nback", 0), "oneBACK": ("nback", 1), "twoBACK": ("nback", 2),
    "MATBeasy": ("matb", 0), "MATBmed": ("matb", 1), "MATBdiff": ("matb", 2),
    "RS_Beg_EO": ("rest", -1), "RS_Beg_EC": ("rest", -1), "RS_End_EO": ("rest", -1), "RS_End_Ec": ("rest", -1),
}
DROP = {"ECG1", "Cz"}

# Known actiCAP naming aliases (same physical sites, different montage files). Applied
# before any channel matching; the scan stage reports every variant actually seen.
SYNONYM = {"F9": "FT9", "F10": "FT10", "P9": "TP9", "P10": "TP10",
           "FP1": "Fp1", "FP2": "Fp2", "FPZ": "Fpz", "FZ": "Fz", "CZ": "Cz", "PZ": "Pz", "OZ": "Oz",
           "FCZ": "FCz", "CPZ": "CPz", "AFZ": "AFz", "POZ": "POz"}


def canon(names):
    return [SYNONYM.get(n, n) for n in names]


def subject_root(sub):
    """Folder holding ses-S1..S3 for a subject. COG-BCI v4 archives for sub-03 onwards nest the subject
    folder twice (sub-03/sub-03/ses-S1/...); v1 and v4 sub-01/02 do not. Both layouts are accepted."""
    nested = os.path.join(DATA, sub, sub)
    return nested if os.path.isdir(os.path.join(nested, "ses-S1")) else os.path.join(DATA, sub)


def all_set_files(subjects=None):
    out = []
    for sub in sorted(d for d in os.listdir(DATA) if re.fullmatch(r"sub-\d\d", d)):
        if subjects and int(sub[4:]) not in subjects:
            continue
        for ses in (1, 2, 3):
            for stem in BLOCKS:
                p = os.path.join(subject_root(sub), f"ses-S{ses}", "eeg", stem + ".set")
                if os.path.exists(p):
                    out.append((sub, ses, stem, p))
    return out


def header_channels(set_path):
    import mne
    return mne.io.read_raw_eeglab(set_path, preload=False, verbose=False).ch_names


def scan_stage(args):
    """Report channel-name variants across every .set file and the common channel set."""
    files = all_set_files(args.subjects)
    variants, common = {}, None
    for sub, ses, stem, p in files:
        names = tuple(canon(header_channels(p)))
        variants.setdefault(names, []).append(f"{sub}/S{ses}/{stem}")
        eeg = set(names) - DROP
        common = eeg if common is None else common & eeg
    print(f"{len(files)} files, {len(variants)} distinct channel sets")
    ref = max(variants, key=lambda k: len(variants[k]))
    for names, where in sorted(variants.items(), key=lambda kv: -len(kv[1])):
        extra, missing = set(names) - set(ref), set(ref) - set(names)
        print(f"  {len(where):4d} files, {len(names)} ch | +{sorted(extra)} -{sorted(missing)} | e.g. {where[0]}")
    print(f"common EEG channels across all files: {len(common)}")
    print(sorted(common))
    return common


def channel_set(args):
    """Fixed channel order used for every file: reference order, restricted to the intersection."""
    common = scan_stage(args)
    ch = [c for c in CH if c in common]
    dropped = [c for c in CH if c not in common]
    if dropped:
        print(f"[note] dropping {dropped} (absent in some files) -> using {len(ch)} channels")
    return ch

# Fixed channel order, taken from sub-01/ses-S1 with ECG1 and Cz removed. Every file is
# re-ordered to this; any file missing one of these channels fails loudly.
CH = ['Fp1', 'Fz', 'F3', 'F7', 'FT9', 'FC5', 'FC1', 'C3', 'T7', 'CP5', 'CP1', 'Pz', 'P3', 'P7',
      'O1', 'Oz', 'O2', 'P4', 'P8', 'TP10', 'CP6', 'CP2', 'FCz', 'C4', 'T8', 'FT10', 'FC6', 'FC2',
      'F4', 'F8', 'Fp2', 'AF7', 'AF3', 'AFz', 'F1', 'F5', 'FT7', 'FC3', 'C1', 'C5', 'TP7', 'CP3',
      'P1', 'P5', 'PO7', 'PO3', 'POz', 'PO4', 'PO8', 'P6', 'P2', 'CPz', 'CP4', 'TP8', 'C6', 'C2',
      'FC4', 'FT8', 'F6', 'AF8', 'AF4', 'F2']
assert len(CH) == 62 and not (set(CH) & DROP)


def results_dir(encoder, tag=None):
    d = os.path.join(_HERE, "..", "results", f"cogbci_{encoder}" + (f"_{tag}" if tag else ""))
    os.makedirs(d, exist_ok=True)
    return d


# --------------------------------------------------------------------------- #
MANIFEST = os.path.join(_HERE, "..", "doc", "C1_unseen_zip_manifest.csv")


def manifest_hashes():
    """{archive name: (bytes, sha256)} from the C1 manifest (File,Bytes,...,SHA256) or the v4 manifest (file,bytes,md5,sha256,status)."""
    import csv
    if not os.path.exists(MANIFEST):
        return {}
    out = {}
    with open(MANIFEST, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            r = {k.lower(): v for k, v in r.items()}
            if r.get("bytes") and r.get("sha256"):
                out[r["file"]] = (int(r["bytes"]), r["sha256"].lower())
    return out


def extract_stage(args):
    from run_manifest import sha256
    zips = sorted(glob.glob(os.path.join(DATA, "sub-*.zip")))
    if args.subjects:
        zips = [z for z in zips if int(os.path.basename(z)[4:6]) in args.subjects]
    locked = manifest_hashes()
    for z in zips:                                   # verify every locked archive before touching any
        name = os.path.basename(z)
        if name in locked:
            size, h = locked[name]
            got = sha256(z)
            if os.path.getsize(z) != size or got != h:
                sys.exit(f"{name}: does not match {MANIFEST} (sha256 {got}); nothing extracted")
            print(f"{name}: matches the locked manifest")
    for z in zips:
        sub = os.path.basename(z)[:-4]
        if os.path.isdir(os.path.join(subject_root(sub), "ses-S3", "eeg")):
            print(f"{sub}: already extracted"); continue
        print(f"{sub}: extracting ...")
        with zipfile.ZipFile(z) as zf:
            members = [m for m in zf.namelist() if "/eeg/" in m or "/chanlocs/" in m]
            zf.extractall(DATA, members)          # behavioral/ skipped; not needed
    print(f"{len(zips)} archives processed")


# --------------------------------------------------------------------------- #
def load_block(set_path, ch=None):
    """-> epochs [N,C,4,200] float32 (µV/100), or None if the file is unusable."""
    import mne
    ch = ch or CH
    raw = mne.io.read_raw_eeglab(set_path, preload=True, verbose=False)
    ren = {n: SYNONYM[n] for n in raw.ch_names if n in SYNONYM and SYNONYM[n] not in raw.ch_names}
    if ren:
        raw.rename_channels(ren)
    missing = [c for c in ch if c not in raw.ch_names]
    if missing:
        raise RuntimeError(f"{set_path}: missing channels {missing}")
    raw.pick(ch)                                   # drops ECG1 and Cz, fixes order
    raw.set_channel_types({c: "eeg" for c in ch})
    raw.filter(0.5, 45.0, verbose=False)
    raw.notch_filter(50.0, verbose=False)
    raw.resample(SFREQ_OUT, verbose=False)
    sig = raw.get_data() * 1e6                     # V -> µV
    trim = TRIM_S * SFREQ_OUT
    if sig.shape[1] > 2 * trim + SFREQ_OUT * WIN_S:
        sig = sig[:, trim:-trim]
    step = SFREQ_OUT * WIN_S
    n = sig.shape[1] // step
    if n == 0:
        return None
    eps = np.stack([(sig[:, i * step:(i + 1) * step] / 100.0).reshape(len(ch), WIN_S, PATCH) for i in range(n)])
    return eps.astype(np.float32)


def bandpower(epochs):
    from scipy.signal import welch
    N, C = epochs.shape[:2]
    sig = epochs.reshape(N, C, WIN_S * PATCH)
    f, pxx = welch(sig, fs=SFREQ_OUT, nperseg=SFREQ_OUT, axis=-1)
    bands = [(0.5, 4), (4, 8), (8, 13), (13, 30), (30, 45)]
    feats = [np.log(pxx[:, :, (f >= lo) & (f < hi)].mean(-1) + 1e-12) for lo, hi in bands]
    return np.stack(feats, -1).reshape(N, -1).astype(np.float32)


def make_embedder(encoder, device, ch):
    import torch
    if encoder == "bandpower":
        return bandpower
    if encoder in ("labram", "random"):
        from run_a1_diagnostics import build_encoder
        from labram_channels import get_input_chans
        model = build_encoder(encoder, None, device)
        chans = torch.tensor(get_input_chans([c.upper() for c in ch]), device=device)
        @torch.no_grad()
        def f(eps, bs=8):
            out = []
            for i in range(0, len(eps), bs):
                b = torch.from_numpy(eps[i:i + bs]).to(device)
                out.append(model.forward_features(b, input_chans=chans).cpu().numpy())
            return np.concatenate(out).astype(np.float32)
        return f
    if encoder in ("reve", "cbramod"):
        from encoders_extra import build_extra_encoder
        enc = build_extra_encoder(encoder, ch, device)
        return lambda eps: np.concatenate([enc(eps[i:i + 8]) for i in range(0, len(eps), 8)])
    raise ValueError(encoder)


def embed_stage(args):
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"encoder={args.encoder} device={device}")
    out_dir = results_dir(args.encoder, args.tag)
    path = os.path.join(out_dir, "embeddings.npz")
    if os.path.exists(path) and not args.overwrite:
        sys.exit(f"{path} exists; refusing to overwrite (use --overwrite, or a different --tag)")
    fixed = args.channels_from is not None
    if fixed:                                        # channel list fixed to an existing cache
        src = args.channels_from if args.channels_from.endswith(".npz") else \
            os.path.join(results_dir(args.channels_from), "embeddings.npz")
        ch = [str(c) for c in np.load(src, allow_pickle=False)["channels"]]
        print(f"channels fixed from {src}: {len(ch)}")
    else:
        ch = channel_set(args)
    embed = make_embedder(args.encoder, device, ch)
    excluded = []

    subs = sorted(d for d in os.listdir(DATA) if re.fullmatch(r"sub-\d\d", d) and os.path.isdir(os.path.join(DATA, d)))
    if args.subjects:
        subs = [s for s in subs if int(s[4:]) in args.subjects]
    print(f"{len(subs)} subjects: {subs}")

    cols = dict(emb=[], subject=[], session=[], family=[], level=[], block=[], pos=[])
    for sub in subs:
        sid = int(sub[4:])
        for ses in (1, 2, 3):
            eeg_dir = os.path.join(subject_root(sub), f"ses-S{ses}", "eeg")
            if not os.path.isdir(eeg_dir):
                print(f"  {sub} S{ses}: missing"); continue
            for stem, (fam, lvl) in BLOCKS.items():
                p = os.path.join(eeg_dir, stem + ".set")
                if not os.path.exists(p):
                    print(f"  {sub} S{ses} {stem}: no file"); continue
                try:
                    eps = load_block(p, ch)
                except Exception as ex:
                    if not fixed:
                        raise
                    excluded.append((sid, ses, stem, f"unreadable: {ex}"))
                    print(f"  {sub} S{ses} {stem}: EXCLUDED ({ex})"); continue
                if eps is None:
                    excluded.append((sid, ses, stem, "too short"))
                    print(f"  {sub} S{ses} {stem}: too short"); continue
                e = embed(eps)
                n = len(e)
                cols["emb"].append(e); cols["subject"].append(np.full(n, sid)); cols["session"].append(np.full(n, ses))
                cols["family"].append(np.full(n, fam)); cols["level"].append(np.full(n, lvl))
                cols["block"].append(np.full(n, stem)); cols["pos"].append(np.arange(n))
            print(f"  {sub} S{ses}: done")
    out = {k: np.concatenate(v) for k, v in cols.items()}
    out["channels"] = np.array(ch)
    np.savez_compressed(path, **out)
    import csv, run_manifest
    with open(os.path.join(out_dir, "exclusions.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["subject", "session", "block", "reason"]); w.writerows(excluded)
    ckpts = glob.glob(os.path.join(_HERE, "..", "checkpoints", "*"))
    run_manifest.write(out_dir, "prep_cogbci.py embed", args,
                       extra=dict(channels=ch, subjects=sorted(set(int(x) for x in out["subject"])),
                                  n_epochs=int(len(out["emb"])), dim=int(out["emb"].shape[1]),
                                  output_sha256=run_manifest.sha256(path)),
                       hash_files=ckpts if args.encoder in ("labram", "random") else [])
    print(f"saved {path}: {len(out['emb'])} epochs, dim {out['emb'].shape[1]}")
    import pandas as pd
    df = pd.DataFrame({k: out[k] for k in ("subject", "session", "family", "level")})
    print(df.groupby(["family", "level"]).size().to_string())
    print(df.groupby("subject").session.nunique().value_counts().rename("subjects with n sessions").to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["extract", "scan", "embed"])
    ap.add_argument("--encoder", default="labram", choices=["labram", "random", "bandpower", "reve", "cbramod"])
    ap.add_argument("--subjects", type=int, nargs="*", default=None)
    ap.add_argument("--tag", default=None, help="write to results/cogbci_<encoder>_<tag>/ (e.g. unseen)")
    ap.add_argument("--channels_from", default=None, help="encoder name or .npz whose channel list is reused unchanged")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--data_dir", default=None, help="folder of sub-XX.zip archives / extracted subjects (default data/COG-BCI)")
    ap.add_argument("--manifest", default=None, help="archive manifest checked before extraction (default doc/C1_unseen_zip_manifest.csv)")
    a = ap.parse_args()
    if a.data_dir:
        DATA = os.path.abspath(a.data_dir)
    if a.manifest:
        MANIFEST = os.path.abspath(a.manifest)
    {"extract": extract_stage, "scan": scan_stage, "embed": embed_stage}[a.stage](a)
