# stew_real_epoch_test.py
# Validate the FULL contract on REAL EEG: load STEW -> preprocess (bandpass/notch/resample)
# -> channel-map -> encode. Success is NOT "it returned a vector" (it always will).
# Success is: (1) preprocessing visibly removes the DC offset, (2) a clean real epoch
# embeds DIFFERENTLY from the same epoch left raw, and (3) differently from noise.
import sys, os
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)                       # src/ : load_encoder, labram_channels
import numpy as np
import torch
import mne
from load_encoder import load_frozen_labram
from labram_channels import get_input_chans

STEW_CH = ['AF3','F7','F3','FC5','T7','P7','O1','O2','P8','T8','FC6','F4','F8','AF4']  # doc order
SFREQ_IN, SFREQ_OUT = 128, 200
WIN_S, PATCH = 4, 200                            # 4-second epoch -> 4 patches of 200 @200Hz
DATA = os.path.join(_HERE, "..", "data", "STEW Dataset", "sub01_lo.txt")

def load_raw(path):
    arr = np.loadtxt(path)                        # (samples, 14)
    print(f"raw file shape: {arr.shape}")
    print(f"raw value range: [{arr.min():.1f}, {arr.max():.1f}]  mean {arr.mean():.1f}  "
          f"<- large positive = DC offset present (NOT clean EEG)")
    return arr.T                                  # -> (14, samples) for mne

def preprocess(sig14):
    # sig14: (14, samples) raw. Build an mne Raw, filter, resample. Returns (14, samples_200).
    info = mne.create_info(STEW_CH, SFREQ_IN, ch_types="eeg")
    raw = mne.io.RawArray(sig14 * 1e-6, info, verbose=False)   # mne wants Volts; treat units as µV
    raw.filter(0.1, 62.0, verbose=False)          # bandpass -> removes DC offset + HF noise
    raw.notch_filter(50.0, verbose=False)         # Singapore mains
    raw.resample(SFREQ_OUT, verbose=False)        # 128 -> 200 Hz
    out = raw.get_data() * 1e6                     # back to µV
    return out

def to_epoch(sig14, start=0):
    # take one WIN_S-second window, shape to [1, 14, patches, 200], apply /100 scaling
    need = SFREQ_OUT * WIN_S
    w = sig14[:, start:start+need]                 # (14, 800)
    w = w / 100.0                                  # LaBraM's data_processor scaling
    x = w.reshape(14, WIN_S, PATCH)                # (14, 4, 200)
    return torch.tensor(x, dtype=torch.float32).unsqueeze(0)   # (1,14,4,200)

def cos(a,b):
    a,b=a.flatten(),b.flatten()
    return torch.nn.functional.cosine_similarity(a,b,dim=0).item()

dev = "cuda" if torch.cuda.is_available() else "cpu"
model = load_frozen_labram(device=dev)
ic = torch.tensor(get_input_chans(STEW_CH), device=dev)
print("input_chans:", ic.tolist())

raw14 = load_raw(DATA)

# clean path
clean = preprocess(raw14)
print(f"AFTER preprocessing range: [{clean.min():.2f}, {clean.max():.2f}]  mean {clean.mean():.3f}"
      f"  <- should be ~zero-centered small µV (offset removed)")

x_clean = to_epoch(clean).to(dev)
x_raw   = to_epoch(raw14[:, :SFREQ_OUT*WIN_S] if raw14.shape[1] >= SFREQ_OUT*WIN_S
                   else np.pad(raw14,((0,0),(0,SFREQ_OUT*WIN_S)))).to(dev)  # raw, unfiltered, for contrast
torch.manual_seed(0)
x_noise = torch.randn(1,14,WIN_S,PATCH, device=dev)

with torch.no_grad():
    e_clean = model.forward_features(x_clean, input_chans=ic)
    e_raw   = model.forward_features(x_raw,   input_chans=ic)
    e_noise = model.forward_features(x_noise, input_chans=ic)

print("\n=== VALIDATION ===")
print(f"clean embedding shape : {tuple(e_clean.shape)}  finite {torch.isfinite(e_clean).all().item()}")
print(f"cos(clean, raw-unfiltered) = {cos(e_clean,e_raw):.4f}   <- should be LOW: preprocessing matters")
print(f"cos(clean, noise)          = {cos(e_clean,e_noise):.4f}   <- clean real EEG vs noise")
print(f"cos(raw,   noise)          = {cos(e_raw,e_noise):.4f}   <- raw-with-offset may look MORE like noise")
print("\ninterpretation:")
print(" - if cos(clean,raw) is low, the DC offset / filtering genuinely changes the embedding (contract works)")
print(" - if clean real EEG is finite, zero-centered input encoded without NaN -> pipeline valid on real data")
