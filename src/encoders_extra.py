# encoders_extra.py
# Additional frozen EEG foundation-model encoders for run_a1_diagnostics.py:
#   reve     — REVE-base (El Ouahidi et al., NeurIPS 2025), via braindecode, 512-d
#   cbramod  — CBraMod (Wang et al., ICLR 2025), authors' code, 200-d
# Both take the SAME preprocessed epochs as LaBraM: [N, 14, 4, 200] at 200 Hz, µV/100.
# Each returns one vector per epoch. Every shape is asserted on the first batch so a
# channel/contract mismatch fails loudly rather than producing garbage embeddings.
#
# Install (eeg env):
#   pip install "braindecode[hug]>=1.3"          # REVE; accept the model terms once at
#                                                 # https://huggingface.co/brain-bzh/reve-base
#   git clone https://github.com/wjq-learning/CBraMod external/CBraMod
#   download pretrained_weights.pth from https://huggingface.co/weighting666/CBraMod
#     into external/CBraMod/pretrained_weights/
#
# Verify a checkpoint actually loaded (prints shapes and a non-degenerate cosine):
#   python encoders_extra.py --check reve
#   python encoders_extra.py --check cbramod

import os, sys
import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
SFREQ = 200


# --------------------------------------------------------------------------- #
# REVE
# --------------------------------------------------------------------------- #
class ReveEncoder:
    """Frozen REVE-base. Input [B,14,4,200] (µV/100) -> [B,512].

    REVE's pretraining preprocessing is per-recording z-score + clip at 15 SD, at 200 Hz.
    We undo the LaBraM /100, z-score each epoch per channel, clip, and feed [B,C,T] with
    electrode positions looked up by name. The embedding is the mean over all tokens of
    the final transformer layer (no pretrained pooling head is assumed)."""

    dim = 512

    def __init__(self, ch_names, device, repo="brain-bzh/reve-base"):
        from braindecode.models import REVE
        self.device = device
        # braindecode builds a classification head on the encoder and needs the shape
        # arguments; the head is randomly initialised and never used (we read encoder tokens).
        self.model = REVE.from_pretrained(repo, n_outputs=3, n_chans=len(ch_names),
                                          n_times=4 * SFREQ, sfreq=SFREQ).to(device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.pos = self.model.get_positions(list(ch_names)).to(device)   # [C,3]
        assert self.pos.shape == (len(ch_names), 3), self.pos.shape
        self._checked = False

    @torch.no_grad()
    def __call__(self, epochs_np):
        B, C, S, P = epochs_np.shape
        x = torch.from_numpy(epochs_np).float().reshape(B, C, S * P) * 100.0   # back to µV
        x = (x - x.mean(-1, keepdim=True)) / (x.std(-1, keepdim=True) + 1e-6)   # per-channel z
        x = x.clamp(-15, 15).to(self.device)
        pos = self.pos.unsqueeze(0).expand(B, -1, -1)
        try:
            out = self.model(x, pos, return_output=True)
        except TypeError:
            out = self.model(x, pos=pos, return_output=True)
        feats = out[-1] if isinstance(out, (list, tuple)) else out            # last layer tokens
        if feats.dim() == 2:                                                  # already pooled
            emb = feats
        else:
            emb = feats.reshape(B, -1, feats.shape[-1]).mean(1)                # mean over tokens
        if not self._checked:
            assert emb.shape == (B, self.dim), f"REVE embedding shape {tuple(emb.shape)}"
            self._checked = True
        return emb.cpu().numpy().astype(np.float32)


# --------------------------------------------------------------------------- #
# CBraMod
# --------------------------------------------------------------------------- #
class CBraModEncoder:
    """Frozen CBraMod. Input [B,14,4,200] (µV/100) -> [B,200].

    CBraMod consumes exactly LaBraM's tensor layout (channels × 1-s patches × 200 samples)
    and its own data loaders also scale µV by 1/100, so the epochs are passed unchanged.
    Output is [B,C,S,200]; the embedding is the mean over channels and patches."""

    dim = 200

    def __init__(self, device, repo_dir=None, ckpt=None):
        repo_dir = repo_dir or os.path.join(_HERE, "..", "external", "CBraMod")
        ckpt = ckpt or os.path.join(repo_dir, "pretrained_weights", "pretrained_weights.pth")
        sys.path.insert(0, repo_dir)
        from models.cbramod import CBraMod
        self.device = device
        self.model = CBraMod()
        sd = torch.load(ckpt, map_location="cpu", weights_only=False)
        sd = sd.get("model", sd) if isinstance(sd, dict) else sd
        missing, unexpected = self.model.load_state_dict(sd, strict=False)
        real_missing = [k for k in missing if not k.startswith("proj_out")]
        assert not real_missing, f"CBraMod checkpoint missing keys: {real_missing[:5]}"
        print(f"CBraMod loaded: {len(sd)} tensors, unexpected={len(unexpected)}")
        self.model.proj_out = torch.nn.Identity()
        self.model.to(device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self._checked = False

    @torch.no_grad()
    def __call__(self, epochs_np):
        B, C, S, P = epochs_np.shape
        x = torch.from_numpy(epochs_np).float().to(self.device)
        feats = self.model(x)                                                  # [B,C,S,200]
        if not self._checked:
            assert feats.shape == (B, C, S, self.dim), f"CBraMod output {tuple(feats.shape)}"
            self._checked = True
        return feats.mean(dim=(1, 2)).cpu().numpy().astype(np.float32)


# --------------------------------------------------------------------------- #
def build_extra_encoder(kind, ch_names, device):
    if kind == "reve":
        return ReveEncoder(ch_names, device)
    if kind == "cbramod":
        return CBraModEncoder(device)
    raise ValueError(kind)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", choices=["reve", "cbramod"], required=True)
    a = ap.parse_args()
    STEW_CH = ['AF3', 'F7', 'F3', 'FC5', 'T7', 'P7', 'O1', 'O2',
               'P8', 'T8', 'FC6', 'F4', 'F8', 'AF4']
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    enc = build_extra_encoder(a.check, STEW_CH, dev)
    rng = np.random.RandomState(0)
    # structured vs white-noise epochs: a working encoder separates them (cosine well < 1)
    t = np.arange(800) / SFREQ
    structured = np.stack([np.sin(2 * np.pi * (8 + c) * t) * 0.3 for c in range(14)]).reshape(1, 14, 4, 200)
    noise = rng.randn(1, 14, 4, 200).astype(np.float32) * 0.3
    e = enc(np.concatenate([structured, noise]).astype(np.float32))
    cos = float(e[0] @ e[1] / (np.linalg.norm(e[0]) * np.linalg.norm(e[1]) + 1e-8))
    print(f"{a.check}: embedding dim {e.shape[1]}, structured-vs-noise cosine {cos:.3f}, "
          f"per-dim std {e.std(0).mean():.3f}")
    print("OK" if e.shape[1] == enc.dim and abs(cos) < 0.99 else "SUSPICIOUS — check the checkpoint load")
