# run_baseline_only.py
# Step 1 of the ablation: population-level prediction only. No retrieval, no A1 yet.
#
# Flow, per epoch:
#   raw STEW epoch -> preprocess -> frozen LaBraM encoder -> embedding
#   embedding -> population head (multinomial logistic regression) -> P(lo), P(hi)
#
# Split, deliberately:
#   Subject-level leave-out. The head trains on TRAIN subjects only and is scored
#   on TEST subjects it has never seen an embedding from -- this is what makes the
#   result "population-level" rather than memorised. A temperature is also fit on
#   a held-out slice of TRAIN subjects (never test subjects) so the reported
#   confidence is calibrated, not just the accuracy.
#
# Run:
#   python run_baseline_only.py --data_dir "../data/STEW Dataset" --seed 0
#
# Prints: per-subject epoch counts, train/test subject counts, calibration
# (T, ECE pre/post), and Baseline accuracy with a confusion matrix.

import sys, os, re, glob, argparse
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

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
TRIM_S = 15
LABEL_MAP = {'lo': 0, 'hi': 1}
CLASS_NAMES = ['lo', 'hi']


# --------------------------------------------------------------------------- #
# Data loading / preprocessing
# --------------------------------------------------------------------------- #

def find_stew_files(data_dir):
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
    raw.filter(0.5, 45.0, verbose=False)
    raw.notch_filter(50.0, verbose=False)
    raw.resample(SFREQ_OUT, verbose=False)
    return raw.get_data() * 1e6


def epoch_signal(sig14_200hz, win_s=WIN_S, patch=PATCH, sfreq=SFREQ_OUT):
    step = sfreq * win_s
    n_full = sig14_200hz.shape[1] // step
    out = []
    for i in range(n_full):
        w = sig14_200hz[:, i * step:(i + 1) * step] / 100.0
        out.append(w.reshape(14, win_s, patch))
    return np.stack(out, axis=0) if out else np.zeros((0, 14, win_s, patch), dtype=np.float32)


def load_subject_epochs(paths):
    all_epochs, all_labels = [], []
    for cond, path in paths.items():
        arr = np.loadtxt(path).T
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
# Embedding: run the frozen encoder once per epoch
# --------------------------------------------------------------------------- #

@torch.no_grad()
def embed_epochs(model, epochs_np, input_chans, device, batch_size=32):
    out = []
    for i in range(0, len(epochs_np), batch_size):
        batch = torch.from_numpy(epochs_np[i:i + batch_size]).to(device)
        emb = model.forward_features(batch, input_chans=input_chans)
        out.append(emb.cpu().numpy())
    return np.concatenate(out, axis=0) if out else np.zeros((0, 0), dtype=np.float32)


# --------------------------------------------------------------------------- #
# Population head: multinomial logistic regression + temperature scaling
# --------------------------------------------------------------------------- #

class LinearHead(nn.Module):
    def __init__(self, in_dim, n_classes=2):
        super().__init__()
        self.fc = nn.Linear(in_dim, n_classes)
        self.log_T = nn.Parameter(torch.zeros(1), requires_grad=False)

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


def confusion(pred, true, n_classes=2):
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    for p, t in zip(pred, true):
        cm[t, p] += 1
    return cm


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default=os.path.join(_HERE, "..", "data", "STEW Dataset"))
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--test_frac", type=float, default=0.3, help="fraction of subjects held out")
    ap.add_argument("--val_frac", type=float, default=0.15,
                     help="fraction of TRAIN subjects' epochs held out for calibration")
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
          f"{len(test_subjects)} test (held out from head training)\n")

    # ---- embed every subject's epochs once ----
    embeds, labels = {}, {}
    for s in subjects:
        eps, y = load_subject_epochs(subj_files[s])
        e = embed_epochs(model, eps, input_chans, device)
        embeds[s], labels[s] = e, y
        tag = "test " if s in test_subjects else "train"
        print(f"  [{tag}] sub{s:02d}: {len(y)} epochs  (lo={np.sum(y==0)}, hi={np.sum(y==1)})")

    in_dim = next(iter(embeds.values())).shape[1]
    print(f"\nembedding dimension: {in_dim}")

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

    # ---- Baseline evaluation on TEST subjects (never seen during head training) ----
    X_test = np.concatenate([embeds[s] for s in test_subjects])
    y_test = np.concatenate([labels[s] for s in test_subjects])

    with torch.no_grad():
        probs = head(torch.from_numpy(X_test).float().to(device)).cpu().numpy()
    preds = probs.argmax(axis=1)
    acc = float((preds == y_test).mean())
    cm = confusion(preds, y_test)

    print("\n" + "=" * 60)
    print("BASELINE RESULTS  (population head, no retrieval)")
    print("=" * 60)
    print(f"test subjects        : {len(test_subjects)}")
    print(f"test epochs scored    : {len(y_test)}")
    print(f"temperature           : {T:.3f}")
    print(f"ECE (val, pre/post)   : {ece_pre:.4f} / {ece_post:.4f}")
    print(f"Baseline accuracy     : {acc:.4f}  ({int((preds==y_test).sum())}/{len(y_test)})")
    print(f"confusion matrix (rows=true, cols=pred)  [{CLASS_NAMES[0]}, {CLASS_NAMES[1]}]")
    print(f"  {CLASS_NAMES[0]:>3}  {cm[0]}")
    print(f"  {CLASS_NAMES[1]:>3}  {cm[1]}")
    print("=" * 60)
    print("\nNext step once this looks right: run_baseline_a1.py adds per-subject retrieval "
          "and the Bayesian update on top of this same population head.")


if __name__ == "__main__":
    main()
