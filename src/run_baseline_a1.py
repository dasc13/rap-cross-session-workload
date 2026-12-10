# run_baseline_a1.py
# Baseline vs A1 on STEW, using the frozen LaBraM encoder from load_encoder.py.
#
# Baseline : population head only.        Trained on TRAIN subjects, evaluated on
#                                          TEST subjects the head has never seen.
# A1       : population head + retrieval  Same TEST subjects' QUERY epochs, but the
#            over the SAME subject's       head's posterior is combined (Bayesian
#            own STORE epochs.             update) with a prior retrieved from that
#                                          subject's own STORE half. No other
#                                          subject, and no query label, ever enters
#                                          the retrieved prior.
#
# Split units, deliberately:
#   - Baseline generalisation split is by SUBJECT (leave-subjects-out), not epoch,
#     so the head never memorises a subject it is scored on.
#   - Calibration (temperature scaling) is fit on a held-out slice of TRAIN
#     subjects only -- never on test subjects.
#   - Each test subject's own epochs are split STORE / QUERY. A1 retrieves only
#     within STORE and is scored only on QUERY -- so Baseline and A1 are scored
#     on the identical query epochs, and the retrieved prior never contains the
#     label being predicted.
#
# Run:
#   python run_baseline_a1.py --data_dir "../data/STEW Dataset" --k 5 --seed 0
#
# Prints the numbers needed for the results slide: Baseline accuracy, A1 accuracy,
# n_subjects (train/test), n_epochs (train/store/query), k, temperature, ECE
# before/after calibration.

import sys, os, re, glob, argparse, math
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)                       # find load_encoder, labram_channels here

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import mne

from load_encoder import load_frozen_labram
from labram_channels import get_input_chans

STEW_CH = ['AF3', 'F7', 'F3', 'FC5', 'T7', 'P7', 'O1', 'O2',
           'P8', 'T8', 'FC6', 'F4', 'F8', 'AF4']
SFREQ_IN, SFREQ_OUT = 128, 200
WIN_S, PATCH = 4, 200
TRIM_S = 15                                     # trim onset/offset transition, per STEW protocol
LABEL_MAP = {'lo': 0, 'hi': 1}                  # 0 = low load, 1 = high load


# --------------------------------------------------------------------------- #
# Data loading / preprocessing  (same contract as stew_real_epoch_test.py)
# --------------------------------------------------------------------------- #

def find_stew_files(data_dir):
    """Return {subject_id: {'lo': path, 'hi': path}} for every subject with both files."""
    files = glob.glob(os.path.join(data_dir, "sub*_*.txt"))
    by_subj = {}
    for f in files:
        m = re.match(r"sub(\d+)_(lo|hi)\.txt$", os.path.basename(f))
        if not m:
            continue
        subj, cond = int(m.group(1)), m.group(2)
        by_subj.setdefault(subj, {})[cond] = f
    complete = {s: d for s, d in by_subj.items() if 'lo' in d and 'hi' in d}
    missing = sorted(set(by_subj) - set(complete))
    if missing:
        print(f"[warn] {len(missing)} subject(s) missing one condition, excluded: {missing}")
    return complete


def preprocess(sig14):
    """(14, samples) raw microvolts -> (14, samples_200) filtered, notched, resampled."""
    info = mne.create_info(STEW_CH, SFREQ_IN, ch_types="eeg")
    raw = mne.io.RawArray(sig14 * 1e-6, info, verbose=False)
    raw.filter(0.5, 45.0, verbose=False)          # see note below on filter band
    raw.notch_filter(50.0, verbose=False)
    raw.resample(SFREQ_OUT, verbose=False)
    return raw.get_data() * 1e6


def epoch_signal(sig14_200hz, win_s=WIN_S, patch=PATCH, sfreq=SFREQ_OUT):
    """Cut a preprocessed (14, N) signal into non-overlapping [14, win_s, patch] epochs."""
    step = sfreq * win_s
    n_full = sig14_200hz.shape[1] // step
    out = []
    for i in range(n_full):
        w = sig14_200hz[:, i * step:(i + 1) * step] / 100.0     # LaBraM data_processor scaling
        out.append(w.reshape(14, win_s, patch))
    return np.stack(out, axis=0) if out else np.zeros((0, 14, win_s, patch), dtype=np.float32)


def load_subject_epochs(paths):
    """paths: {'lo': path, 'hi': path} -> (epochs [N,14,4,200] float32, labels [N] int)"""
    all_epochs, all_labels = [], []
    for cond, path in paths.items():
        arr = np.loadtxt(path).T                      # (14, samples)
        trim = TRIM_S * SFREQ_IN
        if arr.shape[1] > 2 * trim:
            arr = arr[:, trim:-trim]
        clean = preprocess(arr)
        eps = epoch_signal(clean)
        all_epochs.append(eps)
        all_labels.append(np.full(len(eps), LABEL_MAP[cond], dtype=np.int64))
    return (np.concatenate(all_epochs, axis=0).astype(np.float32),
            np.concatenate(all_labels, axis=0))


# --------------------------------------------------------------------------- #
# Embedding cache -- run the frozen encoder ONCE per epoch, reuse everywhere
# --------------------------------------------------------------------------- #

@torch.no_grad()
def embed_epochs(model, epochs_np, input_chans, device, batch_size=32):
    """epochs_np: [N,14,4,200] -> embeddings [N, D] as float32 numpy."""
    out = []
    for i in range(0, len(epochs_np), batch_size):
        batch = torch.from_numpy(epochs_np[i:i + batch_size]).to(device)
        emb = model.forward_features(batch, input_chans=input_chans)
        out.append(emb.cpu().numpy())
    return np.concatenate(out, axis=0) if out else np.zeros((0, 0), dtype=np.float32)


# --------------------------------------------------------------------------- #
# Population head: multinomial logistic regression, trained on cached embeddings
# --------------------------------------------------------------------------- #

class LinearHead(nn.Module):
    def __init__(self, in_dim, n_classes=2):
        super().__init__()
        self.fc = nn.Linear(in_dim, n_classes)
        self.log_T = nn.Parameter(torch.zeros(1), requires_grad=False)   # temperature scaling

    def logits(self, x):
        return self.fc(x) / self.log_T.exp()

    def forward(self, x):
        return F.softmax(self.logits(x), dim=-1)


def train_head(X_train, y_train, in_dim, device, epochs=200, lr=1e-2, weight_decay=1e-3):
    head = LinearHead(in_dim).to(device)
    opt = torch.optim.Adam(head.fc.parameters(), lr=lr, weight_decay=weight_decay)
    Xt = torch.from_numpy(X_train).float().to(device)
    yt = torch.from_numpy(y_train).long().to(device)
    for _ in range(epochs):
        opt.zero_grad()
        loss = F.cross_entropy(head.fc(Xt), yt)
        loss.backward()
        opt.step()
    return head


def fit_temperature(head, X_val, y_val, device, iters=200, lr=0.01):
    """Fit a single scalar temperature on held-out TRAIN-subject validation data."""
    Xv = torch.from_numpy(X_val).float().to(device)
    yv = torch.from_numpy(y_val).long().to(device)
    with torch.no_grad():
        base_logits = head.fc(Xv)
    log_T = torch.zeros(1, device=device, requires_grad=True)
    opt = torch.optim.LBFGS([log_T], lr=lr, max_iter=iters)

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(base_logits / log_T.exp(), yv)
        loss.backward()
        return loss
    opt.step(closure)
    head.log_T.data = log_T.detach()
    return float(log_T.exp().item())


def expected_calibration_error(probs, labels, n_bins=10):
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == labels).astype(np.float32)
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.sum() == 0:
            continue
        ece += (m.sum() / len(conf)) * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


# --------------------------------------------------------------------------- #
# A1: retrieval over the SAME subject's STORE half, Bayesian update
# --------------------------------------------------------------------------- #

def cosine_sim_matrix(query, store):
    q = query / (np.linalg.norm(query, axis=1, keepdims=True) + 1e-8)
    s = store / (np.linalg.norm(store, axis=1, keepdims=True) + 1e-8)
    return q @ s.T


def retrieved_prior(sim_row, store_labels, k, n_classes=2, smoothing=1.0):
    """Top-k neighbours by cosine similarity -> smoothed empirical class distribution."""
    idx = np.argsort(-sim_row)[:k]
    counts = np.bincount(store_labels[idx], minlength=n_classes).astype(np.float64)
    counts += smoothing                              # avoid zero probabilities
    return counts / counts.sum()


def bayesian_update(p_model, p_prior, p_population, eps=1e-8):
    """P_final ~ P_model * P_prior / P_population, renormalised."""
    combined = (p_model + eps) * (p_prior + eps) / (p_population + eps)
    return combined / combined.sum()


# --------------------------------------------------------------------------- #
# Main experiment
# --------------------------------------------------------------------------- #

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default=os.path.join(_HERE, "..", "data", "STEW Dataset"))
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--k", type=int, default=5, help="retrieval neighbourhood size for A1")
    ap.add_argument("--test_frac", type=float, default=0.3, help="fraction of subjects held out")
    ap.add_argument("--val_frac", type=float, default=0.15,
                     help="fraction of TRAIN subjects' epochs held out for temperature scaling")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"device: {device}")
    model = load_frozen_labram(ckpt_path=args.ckpt, device=device)
    input_chans = torch.tensor(get_input_chans(STEW_CH), device=device)

    subj_files = find_stew_files(args.data_dir)
    subjects = sorted(subj_files)
    if len(subjects) < 4:
        raise SystemExit(f"Only {len(subjects)} complete subjects found in {args.data_dir} "
                          f"-- need at least a handful for a train/test split.")

    rng = np.random.RandomState(args.seed)
    rng.shuffle(subjects)
    n_test = max(1, int(round(len(subjects) * args.test_frac)))
    test_subjects = sorted(subjects[:n_test])
    train_subjects = sorted(subjects[n_test:])
    print(f"subjects: {len(subjects)} total | {len(train_subjects)} train | "
          f"{len(test_subjects)} test (held out from head training)")

    # ---- embed every subject's epochs once ----
    embeds, labels = {}, {}
    for s in subjects:
        eps, y = load_subject_epochs(subj_files[s])
        e = embed_epochs(model, eps, input_chans, device)
        embeds[s], labels[s] = e, y
        print(f"  sub{s:02d}: {len(y)} epochs  (lo={np.sum(y == 0)}, hi={np.sum(y == 1)})")

    in_dim = next(iter(embeds.values())).shape[1]

    # ---- population head: train on TRAIN subjects, val slice held out for calibration ----
    Xtr_list, ytr_list, Xval_list, yval_list = [], [], [], []
    for s in train_subjects:
        e, y = embeds[s], labels[s]
        n_val = max(1, int(round(len(e) * args.val_frac)))
        idx = np.arange(len(e)); rng.shuffle(idx)
        val_idx, tr_idx = idx[:n_val], idx[n_val:]
        Xtr_list.append(e[tr_idx]); ytr_list.append(y[tr_idx])
        Xval_list.append(e[val_idx]); yval_list.append(y[val_idx])
    X_train = np.concatenate(Xtr_list); y_train = np.concatenate(ytr_list)
    X_val = np.concatenate(Xval_list); y_val = np.concatenate(yval_list)
    print(f"head training epochs: {len(X_train)} | calibration val epochs: {len(X_val)}")

    head = train_head(X_train, y_train, in_dim, device)

    with torch.no_grad():
        val_probs_pre = head(torch.from_numpy(X_val).float().to(device)).cpu().numpy()
    ece_pre = expected_calibration_error(val_probs_pre, y_val)

    T = fit_temperature(head, X_val, y_val, device)
    with torch.no_grad():
        val_probs_post = head(torch.from_numpy(X_val).float().to(device)).cpu().numpy()
    ece_post = expected_calibration_error(val_probs_post, y_val)
    print(f"temperature scaling: T={T:.3f} | ECE {ece_pre:.4f} -> {ece_post:.4f}")

    # empirical population class prior from TRAIN-subject labels (for the Bayesian divisor)
    p_population = np.bincount(y_train, minlength=2).astype(np.float64)
    p_population = p_population / p_population.sum()
    print(f"population class prior (train subjects): lo={p_population[0]:.3f}, "
          f"hi={p_population[1]:.3f}")

    # ---- Baseline vs A1 on TEST subjects ----
    baseline_correct = a1_correct = n_scored = 0
    for s in test_subjects:
        e, y = embeds[s], labels[s]
        idx = np.arange(len(e)); rng.shuffle(idx)
        half = len(idx) // 2
        store_idx, query_idx = idx[:half], idx[half:]
        if len(store_idx) == 0 or len(query_idx) == 0:
            print(f"  sub{s:02d}: skipped, too few epochs to split store/query")
            continue

        store_emb, store_lab = e[store_idx], y[store_idx]
        query_emb, query_lab = e[query_idx], y[query_idx]

        with torch.no_grad():
            p_model_all = head(torch.from_numpy(query_emb).float().to(device)).cpu().numpy()

        sims = cosine_sim_matrix(query_emb, store_emb)

        for i in range(len(query_idx)):
            p_model = p_model_all[i]
            baseline_pred = int(np.argmax(p_model))
            baseline_correct += int(baseline_pred == query_lab[i])

            prior = retrieved_prior(sims[i], store_lab, k=min(args.k, len(store_lab)))
            p_final = bayesian_update(p_model, prior, p_population)
            a1_pred = int(np.argmax(p_final))
            a1_correct += int(a1_pred == query_lab[i])

            n_scored += 1

    baseline_acc = baseline_correct / n_scored
    a1_acc = a1_correct / n_scored

    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)
    print(f"test subjects        : {len(test_subjects)}")
    print(f"query epochs scored   : {n_scored}")
    print(f"k (retrieval)         : {args.k}")
    print(f"temperature           : {T:.3f}")
    print(f"ECE (val, pre/post)   : {ece_pre:.4f} / {ece_post:.4f}")
    print(f"Baseline accuracy     : {baseline_acc:.4f}  ({baseline_correct}/{n_scored})")
    print(f"A1 accuracy           : {a1_acc:.4f}  ({a1_correct}/{n_scored})")
    print(f"delta (A1 - Baseline) : {a1_acc - baseline_acc:+.4f}")
    print("=" * 60)


if __name__ == "__main__":
    main()
