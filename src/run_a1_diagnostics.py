# run_a1_diagnostics.py
# Diagnostics for the STEW Baseline-vs-A1 result (run_baseline_a1.py).
#
# Two stages, so the frozen encoder runs ONCE per encoder and every diagnostic
# is then a cheap CPU pass over cached embeddings:
#
#   python run_a1_diagnostics.py embed   --encoder labram
#   python run_a1_diagnostics.py embed   --encoder random      # Zare control: untrained LaBraM
#   python run_a1_diagnostics.py embed   --encoder bandpower   # Zare control: classical features
#   python run_a1_diagnostics.py embed   --encoder reve        # REVE-base, 512-d (see encoders_extra.py)
#   python run_a1_diagnostics.py embed   --encoder cbramod     # CBraMod, 200-d  (see encoders_extra.py)
#   python run_a1_diagnostics.py analyse --encoder labram --seeds 5
#   python run_a1_diagnostics.py analyse --encoder random --seeds 5
#   python run_a1_diagnostics.py analyse --encoder bandpower --seeds 5
#
# Outputs go to ../results/<encoder>/ :
#   embeddings.npz            cached embeddings + labels + temporal position of every epoch
#   per_subject.csv           one row per (seed, condition, test subject): accuracy, n
#   summary.csv               per-condition mean/SD over subjects, pooled accuracy, Wilcoxon vs baseline
#   gap_sweep.csv/.png        A1 advantage vs enforced store-query temporal gap
#   tau_sweep.csv             predicted-label store: accuracy and coverage vs tau
#   autocorr.csv/.png         cosine similarity vs temporal lag within a recording
#   neighbour_distance.csv/.png  temporal distance of retrieved neighbours (random split)
#   similarity.csv/.png       within-subject same/different label and pseudo-label similarity
#   summary.txt               everything above, printed
#
# Conditions (all scored on exactly the same query epochs within a seed):
#   baseline            population head only
#   a1_oracle           A1 exactly as in run_baseline_a1.py: random half split, TRUE store labels
#   a1_predicted_t<τ>   store labels = head's own argmax, gated at confidence >= τ  (the deployable method)
#   a1_block            store = first half of each recording, query = second half, true labels
#   a1_permuted         a1_oracle with store labels permuted within subject
#   a1_shuffled         store taken from a DIFFERENT test subject (true labels)
#   a1_population       store = random labelled epochs from TRAIN subjects
#   retrieval_only_*    argmax of the retrieved prior alone, no head, for the oracle/block/shuffled stores
#   pseudo_half         within-recording control: can retrieval tell the first half of a recording
#                       from the second half? Same pipeline, labels carry no load information.
#
# Unit of inference is the SUBJECT: accuracies are computed per test subject and the
# Wilcoxon signed-rank test is on per-subject paired differences against baseline.

import sys, os, re, glob, argparse, json, math
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

import numpy as np

# --------------------------------------------------------------------------- #
# Constants shared with run_baseline_a1.py
# --------------------------------------------------------------------------- #
STEW_CH = ['AF3', 'F7', 'F3', 'FC5', 'T7', 'P7', 'O1', 'O2',
           'P8', 'T8', 'FC6', 'F4', 'F8', 'AF4']
SFREQ_IN, SFREQ_OUT = 128, 200
WIN_S, PATCH = 4, 200
TRIM_S = 15
LABEL_MAP = {'lo': 0, 'hi': 1}
COND_ORDER = ['lo', 'hi']
BANDS = {'delta': (0.5, 4), 'theta': (4, 8), 'alpha': (8, 13), 'beta': (13, 30), 'gamma': (30, 45)}


def results_dir(encoder, suffix=""):
    d = os.path.join(_HERE, "..", "results", encoder + suffix)
    os.makedirs(d, exist_ok=True)
    return d


# =========================================================================== #
# STAGE 1: EMBED
# =========================================================================== #

def find_stew_files(data_dir):
    files = glob.glob(os.path.join(data_dir, "sub*_*.txt"))
    by_subj = {}
    for f in files:
        m = re.match(r"sub(\d+)_(lo|hi)\.txt$", os.path.basename(f))
        if not m:
            continue
        by_subj.setdefault(int(m.group(1)), {})[m.group(2)] = f
    complete = {s: d for s, d in by_subj.items() if 'lo' in d and 'hi' in d}
    missing = sorted(set(by_subj) - set(complete))
    if missing:
        print(f"[warn] {len(missing)} subject(s) missing one condition, excluded: {missing}")
    return complete


def preprocess(sig14):
    import mne
    info = mne.create_info(STEW_CH, SFREQ_IN, ch_types="eeg")
    raw = mne.io.RawArray(sig14 * 1e-6, info, verbose=False)
    raw.filter(0.5, 45.0, verbose=False)
    raw.notch_filter(50.0, verbose=False)
    raw.resample(SFREQ_OUT, verbose=False)
    return raw.get_data() * 1e6


def epoch_signal(sig, win_s=WIN_S, patch=PATCH, sfreq=SFREQ_OUT):
    step = sfreq * win_s
    n_full = sig.shape[1] // step
    out = [(sig[:, i * step:(i + 1) * step] / 100.0).reshape(14, win_s, patch) for i in range(n_full)]
    return np.stack(out, 0) if out else np.zeros((0, 14, win_s, patch), dtype=np.float32)


def load_subject(paths):
    """-> epochs [N,14,4,200], labels [N], cond_idx [N] (0=lo,1=hi), pos [N] (epoch index within recording)."""
    eps, labs, conds, pos = [], [], [], []
    for cond in COND_ORDER:                         # fixed order, so pos is meaningful
        arr = np.loadtxt(paths[cond]).T
        trim = TRIM_S * SFREQ_IN
        if arr.shape[1] > 2 * trim:
            arr = arr[:, trim:-trim]
        e = epoch_signal(preprocess(arr))
        eps.append(e)
        labs.append(np.full(len(e), LABEL_MAP[cond], np.int64))
        conds.append(np.full(len(e), LABEL_MAP[cond], np.int64))
        pos.append(np.arange(len(e)))
    return (np.concatenate(eps).astype(np.float32), np.concatenate(labs),
            np.concatenate(conds), np.concatenate(pos))


def bandpower_features(epochs):
    """[N,14,4,200] (already /100 scaled) -> [N, 14*5] log band powers via Welch."""
    from scipy.signal import welch
    N = epochs.shape[0]
    sig = epochs.reshape(N, 14, WIN_S * PATCH)
    f, pxx = welch(sig, fs=SFREQ_OUT, nperseg=SFREQ_OUT, axis=-1)      # [N,14,F]
    feats = []
    for lo, hi in BANDS.values():
        m = (f >= lo) & (f < hi)
        feats.append(np.log(pxx[:, :, m].mean(-1) + 1e-12))
    return np.stack(feats, -1).reshape(N, -1).astype(np.float32)


def build_encoder(kind, ckpt, device):
    import torch
    if kind == "labram":
        from load_encoder import load_frozen_labram
        return load_frozen_labram(ckpt_path=ckpt, device=device)
    if kind == "random":
        # Same architecture, NO pretrained weights. If this encoder supports A1 as well as
        # LaBraM does, the gain has nothing to do with what LaBraM learned.
        _LABRAM = os.path.join(_HERE, "..", "external", "LaBraM")
        sys.path.insert(0, _LABRAM)
        from modeling_finetune import labram_base_patch200_200
        torch.manual_seed(12345)
        m = labram_base_patch200_200(num_classes=0, init_values=0.1, use_mean_pooling=False)
        m.eval().to(device)
        for p in m.parameters():
            p.requires_grad_(False)
        return m
    raise ValueError(kind)


def embed_stage(args):
    import torch
    from labram_channels import get_input_chans
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device} | encoder: {args.encoder}")
    subj_files = find_stew_files(args.data_dir)
    subjects = sorted(subj_files)
    print(f"{len(subjects)} complete subjects")

    model, extra = None, None
    if args.encoder in ("labram", "random"):
        model = build_encoder(args.encoder, args.ckpt, device)
        input_chans = torch.tensor(get_input_chans(STEW_CH), device=device)
    elif args.encoder in ("reve", "cbramod"):
        from encoders_extra import build_extra_encoder
        extra = build_extra_encoder(args.encoder, STEW_CH, device)

    out = {}
    for s in subjects:
        eps, y, cond, pos = load_subject(subj_files[s])
        if args.encoder == "bandpower":
            emb = bandpower_features(eps)
        elif extra is not None:
            emb = np.concatenate([extra(eps[i:i + 32]) for i in range(0, len(eps), 32)]).astype(np.float32)
        else:
            chunks = []
            with torch.no_grad():
                for i in range(0, len(eps), 32):
                    b = torch.from_numpy(eps[i:i + 32]).to(device)
                    chunks.append(model.forward_features(b, input_chans=input_chans).cpu().numpy())
            emb = np.concatenate(chunks).astype(np.float32)
        out[f"emb_{s}"] = emb
        out[f"y_{s}"] = y
        out[f"cond_{s}"] = cond
        out[f"pos_{s}"] = pos
        print(f"  sub{s:02d}: {len(y)} epochs, dim {emb.shape[1]}")
    out["subjects"] = np.array(subjects)
    path = os.path.join(results_dir(args.encoder), "embeddings.npz")
    np.savez_compressed(path, **out)
    print(f"saved {path}")


# =========================================================================== #
# STAGE 2: ANALYSE
# =========================================================================== #

def load_cache(encoder):
    path = os.path.join(results_dir(encoder), "embeddings.npz")
    z = np.load(path)
    subjects = [int(s) for s in z["subjects"]]
    D = {s: dict(emb=z[f"emb_{s}"], y=z[f"y_{s}"], cond=z[f"cond_{s}"], pos=z[f"pos_{s}"]) for s in subjects}
    return subjects, D


# ---- head: identical to run_baseline_a1.py ---------------------------------
def train_head(X, y, device, epochs=200, lr=1e-2, wd=1e-3):
    import torch, torch.nn as nn, torch.nn.functional as F
    head = nn.Linear(X.shape[1], 2).to(device)
    opt = torch.optim.Adam(head.parameters(), lr=lr, weight_decay=wd)
    Xt = torch.from_numpy(X).float().to(device); yt = torch.from_numpy(y).long().to(device)
    for _ in range(epochs):
        opt.zero_grad(); loss = F.cross_entropy(head(Xt), yt); loss.backward(); opt.step()
    return head


def fit_temperature(head, Xv, yv, device, iters=200, lr=0.01):
    import torch, torch.nn.functional as F
    Xv = torch.from_numpy(Xv).float().to(device); yv = torch.from_numpy(yv).long().to(device)
    with torch.no_grad():
        base = head(Xv)
    log_T = torch.zeros(1, device=device, requires_grad=True)
    opt = torch.optim.LBFGS([log_T], lr=lr, max_iter=iters)
    def closure():
        opt.zero_grad(); loss = F.cross_entropy(base / log_T.exp(), yv); loss.backward(); return loss
    opt.step(closure)
    return float(log_T.exp().item())


def head_probs(head, X, T, device):
    import torch, torch.nn.functional as F
    with torch.no_grad():
        return F.softmax(head(torch.from_numpy(X).float().to(device)) / T, dim=-1).cpu().numpy()


# ---- retrieval pieces: identical maths to run_baseline_a1.py -----------------
def unit(x):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)


def retrieved_prior_matrix(sims, store_lab, k, smoothing=1.0):
    """sims [Q,S] -> priors [Q,2], and the index of the top-k neighbours [Q,k]."""
    k = min(k, sims.shape[1])
    idx = np.argsort(-sims, axis=1)[:, :k]
    lab = store_lab[idx]
    counts = np.stack([(lab == 0).sum(1), (lab == 1).sum(1)], 1).astype(np.float64) + smoothing
    return counts / counts.sum(1, keepdims=True), idx


def bayes(p_model, p_prior, p_pop, eps=1e-8):
    c = (p_model + eps) * (p_prior + eps) / (p_pop + eps)
    return c / c.sum(1, keepdims=True)


# ---- split helpers -----------------------------------------------------------
def random_half_split(n, rng):
    idx = np.arange(n); rng.shuffle(idx)
    return idx[:n // 2], idx[n // 2:]


def block_split(cond, pos, store_len, gap, query_len):
    """Per recording: store = pos in [0, store_len), query = pos in [store_len+gap, store_len+gap+query_len)."""
    st = pos < store_len
    q = (pos >= store_len + gap) & (pos < store_len + gap + query_len)
    return np.where(st)[0], np.where(q)[0]


# ---- one scoring pass ---------------------------------------------------------
def score(p_model, q_lab, store_emb, store_lab, q_emb, p_pop, k):
    sims = unit(q_emb) @ unit(store_emb).T
    prior, nb = retrieved_prior_matrix(sims, store_lab, k)
    p_final = bayes(p_model, prior, p_pop)
    return dict(a1=(p_final.argmax(1) == q_lab).mean(),
                retrieval_only=(prior.argmax(1) == q_lab).mean(),
                neighbours=nb, sims=sims)


def analyse_stage(args):
    import torch
    import pandas as pd
    from scipy.stats import wilcoxon
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = results_dir(args.encoder, ("_std" if args.standardise else "") + ("_xfit" if args.nested == "crossfit" else ""))
    subjects, D = load_cache(args.encoder)
    n_pos = int(D[subjects[0]]["pos"].max()) + 1            # epochs per recording (30 for STEW)
    print(f"encoder={args.encoder} | {len(subjects)} subjects | {n_pos} epochs per recording | device={device}")

    TAUS = [0.5, 0.6, 0.7, 0.8, 0.9]
    GAPS = list(range(0, n_pos // 3 + 1))                    # 0..10 epochs = 0..40 s for STEW
    STORE_LEN = QUERY_LEN = n_pos // 3                      # 10 + 10, gap slides the query window

    rows, gap_rows, tau_rows, nb_rows = [], [], [], []

    for seed in range(args.seeds):
        rng = np.random.RandomState(seed)
        torch.manual_seed(seed)
        subs = list(subjects); rng.shuffle(subs)
        n_test = max(1, int(round(len(subs) * args.test_frac)))
        test_subjects, train_subjects = sorted(subs[:n_test]), sorted(subs[n_test:])

        # ---- feature standardisation for classical features (train stats only) ----
        if args.encoder == "bandpower" or args.standardise:
            Xall = np.concatenate([D[s]["emb"] for s in train_subjects])
            mu, sd = Xall.mean(0), Xall.std(0) + 1e-8
            E = {s: (D[s]["emb"] - mu) / sd for s in subjects}
        else:
            E = {s: D[s]["emb"] for s in subjects}

        # ---- head on train subjects, temperature on held-out train slice ----
        Xtr, ytr, Xv, yv = [], [], [], []
        for s in train_subjects:
            e, y = E[s], D[s]["y"]
            n_val = max(1, int(round(len(e) * args.val_frac)))
            idx = np.arange(len(e)); rng.shuffle(idx)
            Xv.append(e[idx[:n_val]]); yv.append(y[idx[:n_val]])
            Xtr.append(e[idx[n_val:]]); ytr.append(y[idx[n_val:]])
        Xtr, ytr, Xv, yv = map(np.concatenate, (Xtr, ytr, Xv, yv))
        head = train_head(Xtr, ytr, device)
        T = fit_temperature(head, Xv, yv, device)
        p_pop = np.bincount(ytr, minlength=2) / len(ytr)
        pop_pool_emb, pop_pool_lab = Xtr, ytr
        print(f"seed {seed}: train {len(train_subjects)} / test {len(test_subjects)} | T={T:.3f}")

        # ---- nested tau selection: pick tau on half the test subjects, score on the other half ----
        # (report both the sweep and the nested choice; neither touches the head's training data)
        half = len(test_subjects) // 2
        tau_sel_subjects, tau_eval_subjects = test_subjects[:half], test_subjects[half:]

        def predicted_store_acc(s, tau, split_rng):
            e, y = E[s], D[s]["y"]
            st, q = random_half_split(len(e), split_rng)
            p_store = head_probs(head, e[st], T, device)
            keep = p_store.max(1) >= tau
            p_model = head_probs(head, e[q], T, device)
            if keep.sum() == 0:
                return (p_model.argmax(1) == y[q]).mean(), 0.0
            r = score(p_model, y[q], e[st][keep], p_store.argmax(1)[keep], e[q], p_pop, args.k)
            return r["a1"], keep.mean()

        def choose_tau(group):
            t_best, best = None, -1
            for tau in TAUS:
                accs = [predicted_store_acc(s, tau, np.random.RandomState(seed * 1000 + s))[0] for s in group]
                if np.mean(accs) > best:
                    best, t_best = np.mean(accs), tau
            return t_best
        if args.nested == "crossfit":
            # cross-fitting: random halves A/B; tau chosen on A is applied to B and vice versa,
            # so every test subject is scored with a tau selected without its own data
            perm = list(np.random.RandomState(10000 + seed).permutation(test_subjects))
            grp_a, grp_b = sorted(perm[:half]), sorted(perm[half:])
            t_a, t_b = choose_tau(grp_a), choose_tau(grp_b)
            tau_for = {**{s_: t_a for s_ in grp_b}, **{s_: t_b for s_ in grp_a}}
        else:
            tau_star = choose_tau(tau_sel_subjects)
            tau_for = {s_: tau_star for s_ in tau_eval_subjects}

        for s in test_subjects:
            e, y, cond, pos = E[s], D[s]["y"], D[s]["cond"], D[s]["pos"]
            srng = np.random.RandomState(seed * 1000 + s)      # per-subject split, reproducible
            st, q = random_half_split(len(e), srng)
            p_model = head_probs(head, e[q], T, device)
            base = (p_model.argmax(1) == y[q]).mean()
            rows.append(dict(seed=seed, subject=s, condition="baseline", acc=base, n=len(q)))

            # A1 oracle: exactly the original protocol
            r = score(p_model, y[q], e[st], y[st], e[q], p_pop, args.k)
            rows.append(dict(seed=seed, subject=s, condition="a1_oracle", acc=r["a1"], n=len(q)))
            rows.append(dict(seed=seed, subject=s, condition="retrieval_only_oracle", acc=r["retrieval_only"], n=len(q)))
            # neighbour temporal distance (same recording only; cross-recording distance is undefined)
            for qi, nbs in enumerate(r["neighbours"]):
                for j in nbs:
                    same = cond[st][j] == cond[q][qi]
                    nb_rows.append(dict(seed=seed, subject=s, same_recording=bool(same),
                                        dist_epochs=abs(int(pos[st][j]) - int(pos[q][qi])) if same else -1,
                                        same_label=bool(y[st][j] == y[q][qi])))

            # label permutation
            perm_lab = y[st].copy(); srng.shuffle(perm_lab)
            r = score(p_model, y[q], e[st], perm_lab, e[q], p_pop, args.k)
            rows.append(dict(seed=seed, subject=s, condition="a1_permuted", acc=r["a1"], n=len(q)))

            # shuffled store: another test subject's store half, with THAT subject's true labels
            others = [o for o in test_subjects if o != s]
            o = others[srng.randint(len(others))]
            ost, _ = random_half_split(len(E[o]), np.random.RandomState(seed * 1000 + o))
            r = score(p_model, y[q], E[o][ost], D[o]["y"][ost], e[q], p_pop, args.k)
            rows.append(dict(seed=seed, subject=s, condition="a1_shuffled", acc=r["a1"], n=len(q)))
            rows.append(dict(seed=seed, subject=s, condition="retrieval_only_shuffled", acc=r["retrieval_only"], n=len(q)))

            # population store: labelled epochs from TRAIN subjects, same store size
            pidx = srng.choice(len(pop_pool_emb), size=len(st), replace=False)
            r = score(p_model, y[q], pop_pool_emb[pidx], pop_pool_lab[pidx], e[q], p_pop, args.k)
            rows.append(dict(seed=seed, subject=s, condition="a1_population", acc=r["a1"], n=len(q)))

            # predicted-label store (the deployable method), tau sweep + nested tau*
            for tau in TAUS:
                a, cov = predicted_store_acc(s, tau, np.random.RandomState(seed * 1000 + s))
                tau_rows.append(dict(seed=seed, subject=s, tau=tau, acc=a, coverage=cov, baseline=base))
                rows.append(dict(seed=seed, subject=s, condition=f"a1_predicted_t{tau}", acc=a, n=len(q)))
            if s in tau_for:
                a, _ = predicted_store_acc(s, tau_for[s], np.random.RandomState(seed * 1000 + s))
                rows.append(dict(seed=seed, subject=s, condition="a1_predicted_nested_tau", acc=a, n=len(q),
                                 tau_star=tau_for[s]))
                rows.append(dict(seed=seed, subject=s, condition="baseline_nested_subset", acc=base, n=len(q)))

            # block split + temporal-gap sweep (true labels). Different query epochs from the
            # random split, so baseline is recomputed on the same block-query epochs.
            for gap in GAPS:
                bst, bq = block_split(cond, pos, STORE_LEN, gap, QUERY_LEN)
                if len(bq) == 0:
                    continue
                pm = head_probs(head, e[bq], T, device)
                b = (pm.argmax(1) == y[bq]).mean()
                r = score(pm, y[bq], e[bst], y[bst], e[bq], p_pop, args.k)
                gap_rows.append(dict(seed=seed, subject=s, gap_epochs=gap, gap_seconds=gap * WIN_S,
                                     baseline=b, a1=r["a1"], retrieval_only=r["retrieval_only"], n=len(bq)))
                if gap == 0:
                    rows.append(dict(seed=seed, subject=s, condition="baseline_block", acc=b, n=len(bq)))
                    rows.append(dict(seed=seed, subject=s, condition="a1_block", acc=r["a1"], n=len(bq)))
                    rows.append(dict(seed=seed, subject=s, condition="retrieval_only_block", acc=r["retrieval_only"], n=len(bq)))

            # pseudo-label control: within EACH recording, label = first half (0) vs second half (1).
            # Retrieval with a random store/query split, prior argmax only (the head has no
            # meaning for this label). If this is well above 0.5, retrieval can separate two
            # halves of the same recording that differ in nothing but time.
            pseudo = (pos >= n_pos // 2).astype(np.int64)
            accs = []
            for c in (0, 1):
                m = np.where(cond == c)[0]
                pst, pq = random_half_split(len(m), srng)
                sims = unit(e[m][pq]) @ unit(e[m][pst]).T
                prior, _ = retrieved_prior_matrix(sims, pseudo[m][pst], args.k)
                accs.append((prior.argmax(1) == pseudo[m][pq]).mean())
            rows.append(dict(seed=seed, subject=s, condition="pseudo_half_retrieval", acc=float(np.mean(accs)), n=len(e) // 2))

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, "per_subject.csv"), index=False)
    pd.DataFrame(gap_rows).to_csv(os.path.join(out_dir, "gap_sweep.csv"), index=False)
    pd.DataFrame(tau_rows).to_csv(os.path.join(out_dir, "tau_sweep.csv"), index=False)
    nbdf = pd.DataFrame(nb_rows)
    nbdf.to_csv(os.path.join(out_dir, "neighbour_distance.csv"), index=False)

    # ---- similarity structure (seed-independent, descriptive; uses all subjects) ----
    Dd = D
    if args.encoder == "bandpower" or args.standardise:  # cosine on raw log-power is scale-dominated
        Xall = np.concatenate([D[s]["emb"] for s in subjects])
        mu, sd = Xall.mean(0), Xall.std(0) + 1e-8
        Dd = {s: dict(D[s], emb=(D[s]["emb"] - mu) / sd) for s in subjects}
    simdf = pd.DataFrame(similarity_structure(subjects, Dd, n_pos))
    simdf.to_csv(os.path.join(out_dir, "similarity.csv"), index=False)
    acdf = autocorrelation(subjects, Dd, n_pos)
    acdf.to_csv(os.path.join(out_dir, "autocorr.csv"), index=False)

    # ---- summary with subject as the unit ----
    summary = summarise(df, wilcoxon)
    summary.to_csv(os.path.join(out_dir, "summary.csv"), index=False)

    lines = []
    lines.append(f"# Diagnostics: encoder={args.encoder}{' (standardised)' if args.standardise else ''}, seeds={args.seeds}, k={args.k}\n")
    lines.append("## Per-condition accuracy (mean ± SD over test subjects, all seeds pooled)\n")
    lines.append(summary.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    lines.append("\n\n## Temporal-gap sweep (block split, true labels; mean over subjects)\n")
    g = pd.DataFrame(gap_rows).groupby("gap_seconds")[["baseline", "a1", "retrieval_only", "n"]].mean()
    g["advantage"] = g["a1"] - g["baseline"]
    lines.append(g.to_string(float_format=lambda v: f"{v:.3f}"))
    lines.append("\n\n## Predicted-label store: tau sweep (mean over subjects)\n")
    t = pd.DataFrame(tau_rows).groupby("tau")[["acc", "coverage", "baseline"]].mean()
    t["advantage"] = t["acc"] - t["baseline"]
    lines.append(t.to_string(float_format=lambda v: f"{v:.3f}"))
    nested = df[df.condition == "a1_predicted_nested_tau"]
    if len(nested):
        lines.append(f"\n\nNested tau* per seed: {sorted(set(nested.tau_star))}")
    lines.append("\n\n## Retrieved neighbours (oracle, random split)\n")
    same = nbdf[nbdf.same_recording]
    lines.append(f"neighbours from the same recording as the query: {nbdf.same_recording.mean():.3f}")
    lines.append(f"neighbours carrying the same label:              {nbdf.same_label.mean():.3f}")
    if len(same):
        lines.append(f"median |Δt| to same-recording neighbour: {same.dist_epochs.median() * WIN_S:.0f} s "
                     f"(IQR {same.dist_epochs.quantile(.25) * WIN_S:.0f}–{same.dist_epochs.quantile(.75) * WIN_S:.0f} s; "
                     f"random-pair expectation ≈ {n_pos / 3 * WIN_S:.0f} s)")
    lines.append("\n\n## Similarity structure (mean cosine; mean ± SD over subjects)\n")
    lines.append(simdf.groupby("pair")["cos"].agg(["mean", "std"]).to_string(float_format=lambda v: f"{v:.4f}"))
    lines.append("\n\n## Autocorrelation: mean cosine vs lag within a recording\n")
    lines.append(acdf.groupby("lag_seconds")["cos"].mean().to_string(float_format=lambda v: f"{v:.4f}"))
    text = "\n".join(lines)
    with open(os.path.join(out_dir, "summary.txt"), "w", encoding="utf-8") as f:
        f.write(text)
    print("\n" + text)

    make_figures(out_dir, args.encoder, pd.DataFrame(gap_rows), acdf, nbdf, simdf, n_pos)
    print(f"\nwritten to {out_dir}")


def summarise(df, wilcoxon):
    import pandas as pd
    base = df[df.condition == "baseline"].set_index(["seed", "subject"])["acc"]
    base_block = df[df.condition == "baseline_block"].set_index(["seed", "subject"])["acc"]
    base_nested = df[df.condition == "baseline_nested_subset"].set_index(["seed", "subject"])["acc"]
    out = []
    for cond, g in df.groupby("condition", sort=False):
        gi = g.set_index(["seed", "subject"])
        if cond == "pseudo_half_retrieval":
            diff = gi["acc"] - 0.5                     # reference is chance, not the head
        else:
            ref = base_block if cond.endswith("_block") else base_nested if cond.endswith("nested_tau") else base
            diff = (gi["acc"] - ref.reindex(gi.index)).dropna()
        p = np.nan
        if cond not in ("baseline", "baseline_block", "baseline_nested_subset") and len(diff) >= 6 and diff.abs().sum() > 0:
            try:
                p = wilcoxon(diff.values).pvalue
            except ValueError:
                pass
        pooled = (gi["acc"] * gi["n"]).sum() / gi["n"].sum()
        out.append(dict(condition=cond, mean_acc=gi["acc"].mean(), sd=gi["acc"].std(),
                        pooled_acc=pooled, n_subject_runs=len(gi),
                        delta_vs_baseline=diff.mean() if len(diff) else np.nan,
                        frac_subjects_improved=(diff > 0).mean() if len(diff) else np.nan,
                        wilcoxon_p=p))
    return pd.DataFrame(out)


def similarity_structure(subjects, D, n_pos):
    """Within-subject same-label vs different-label cosine, between-subject same-label,
    and the pseudo-label (first vs second half of ONE recording) comparison."""
    rows = []
    U = {s: unit(D[s]["emb"]) for s in subjects}
    means = {}
    for s in subjects:
        cond, pos = D[s]["cond"], D[s]["pos"]
        S = U[s] @ U[s].T
        np.fill_diagonal(S, np.nan)
        lo, hi = cond == 0, cond == 1
        rows.append(dict(subject=s, pair="within_subject_same_label", cos=np.nanmean(np.concatenate([S[lo][:, lo].ravel(), S[hi][:, hi].ravel()]))))
        rows.append(dict(subject=s, pair="within_subject_diff_label", cos=np.nanmean(S[lo][:, hi])))
        # pseudo-label: within one recording, same half vs different half
        h = pos >= n_pos // 2
        same_half, diff_half = [], []
        for c in (0, 1):
            m = cond == c
            Sc = S[m][:, m]; hc = h[m]
            same_half.append(np.concatenate([Sc[hc][:, hc].ravel(), Sc[~hc][:, ~hc].ravel()]))
            diff_half.append(Sc[hc][:, ~hc].ravel())
        rows.append(dict(subject=s, pair="within_recording_same_half", cos=np.nanmean(np.concatenate(same_half))))
        rows.append(dict(subject=s, pair="within_recording_diff_half", cos=np.nanmean(np.concatenate(diff_half))))
        means[s] = (U[s][lo].mean(0), U[s][hi].mean(0))
    # between subjects, same label vs different label, on epoch pairs (subsampled), so the
    # numbers are directly comparable with the within-subject pairwise means above
    rng = np.random.RandomState(0)
    for s in subjects:
        same, diff = [], []
        cs, ys = U[s], D[s]["y"]
        for t in subjects:
            if t == s:
                continue
            ct, yt = U[t], D[t]["y"]
            i = rng.choice(len(cs), size=min(20, len(cs)), replace=False)
            j = rng.choice(len(ct), size=min(20, len(ct)), replace=False)
            S = cs[i] @ ct[j].T
            m = ys[i][:, None] == yt[j][None, :]
            same.append(S[m].mean()); diff.append(S[~m].mean())
        rows.append(dict(subject=s, pair="between_subject_same_label", cos=float(np.mean(same))))
        rows.append(dict(subject=s, pair="between_subject_diff_label", cos=float(np.mean(diff))))
    return rows


def autocorrelation(subjects, D, n_pos):
    import pandas as pd
    rows = []
    for s in subjects:
        U = unit(D[s]["emb"]); cond, pos = D[s]["cond"], D[s]["pos"]
        for c in (0, 1):
            m = np.where(cond == c)[0]
            S = U[m] @ U[m].T
            p = pos[m]
            for lag in range(1, n_pos):
                vals = [S[i, j] for i in range(len(m)) for j in range(len(m)) if p[j] - p[i] == lag]
                if vals:
                    rows.append(dict(subject=s, cond=c, lag_epochs=lag, lag_seconds=lag * WIN_S, cos=float(np.mean(vals))))
        # reference: cross-recording similarity for the same subject
        S = U[cond == 0] @ U[cond == 1].T
        rows.append(dict(subject=s, cond=-1, lag_epochs=-1, lag_seconds=-1, cos=float(S.mean())))
    return pd.DataFrame(rows)


def make_figures(out_dir, encoder, gapdf, acdf, nbdf, simdf, n_pos):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # gap sweep
    g = gapdf.groupby("gap_seconds")[["baseline", "a1", "retrieval_only"]].agg(["mean", "sem"])
    fig, ax = plt.subplots(figsize=(6, 4))
    for name, lab in (("baseline", "Baseline (head only)"), ("a1", "A1 (true-label store)"), ("retrieval_only", "Retrieval only")):
        ax.errorbar(g.index, g[(name, "mean")], yerr=g[(name, "sem")], marker="o", capsize=3, label=lab)
    ax.set_xlabel("Minimum store–query separation (s)"); ax.set_ylabel("Accuracy (mean over subjects)")
    ax.set_title(f"Temporal-gap sweep, block split ({encoder})"); ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, "gap_sweep.png"), dpi=150); plt.close(fig)

    # autocorrelation
    a = acdf[acdf.lag_epochs > 0].groupby("lag_seconds")["cos"].agg(["mean", "sem"])
    ref = acdf[acdf.lag_epochs == -1]["cos"].mean()
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.errorbar(a.index, a["mean"], yerr=a["sem"], marker="o", capsize=3, label="same recording")
    ax.axhline(ref, ls="--", color="grey", label="other recording, same subject")
    ax.set_xlabel("Lag between epochs (s)"); ax.set_ylabel("Mean cosine similarity")
    ax.set_title(f"Embedding autocorrelation within a recording ({encoder})"); ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, "autocorr.png"), dpi=150); plt.close(fig)

    # neighbour distance
    same = nbdf[nbdf.same_recording]
    fig, ax = plt.subplots(figsize=(6, 4))
    if len(same):
        ax.hist(same.dist_epochs * WIN_S, bins=np.arange(0, n_pos * WIN_S + WIN_S, WIN_S), color="C0", alpha=.8)
    ax.set_xlabel("|Δt| query → retrieved neighbour, same recording (s)"); ax.set_ylabel("Count")
    ax.set_title(f"Retrieved-neighbour temporal distance ({encoder})\n"
                 f"{nbdf.same_recording.mean():.0%} of neighbours from the query's own recording")
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, "neighbour_distance.png"), dpi=150); plt.close(fig)

    # similarity bars
    order = ["within_subject_same_label", "within_subject_diff_label",
             "within_recording_same_half", "within_recording_diff_half",
             "between_subject_same_label", "between_subject_diff_label"]
    s = simdf.groupby("pair")["cos"].agg(["mean", "sem"]).reindex(order)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(range(len(order)), s["mean"], yerr=s["sem"], capsize=3, color=["C0", "C0", "C1", "C1", "C2", "C2"])
    ax.set_xticks(range(len(order))); ax.set_xticklabels([o.replace("_", "\n") for o in order], fontsize=8)
    ax.set_ylabel("Mean cosine"); ax.set_title(f"Similarity structure ({encoder})"); ax.grid(axis="y", alpha=.3)
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, "similarity.png"), dpi=150); plt.close(fig)


# =========================================================================== #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["embed", "analyse"])
    ap.add_argument("--encoder", default="labram", choices=["labram", "random", "bandpower", "reve", "cbramod"])
    ap.add_argument("--data_dir", default=os.path.join(_HERE, "..", "data", "STEW Dataset"))
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--test_frac", type=float, default=0.3)
    ap.add_argument("--val_frac", type=float, default=0.15)
    ap.add_argument("--standardise", action="store_true",
                    help="mean-centre and z-score embeddings on TRAIN-subject statistics before head and retrieval "
                         "(anisotropy fix; always on for bandpower). Results go to results/<encoder>_std/")
    ap.add_argument("--nested", default="sorted", choices=["sorted", "crossfit"],
                    help="nested tau: 'sorted' = legacy (lower-ID half selects, upper half scored); "
                         "'crossfit' = random halves, both directions (v0.10.8); outputs go to *_xfit")
    args = ap.parse_args()
    if args.stage == "embed":
        embed_stage(args)
    else:
        analyse_stage(args)


if __name__ == "__main__":
    main()
