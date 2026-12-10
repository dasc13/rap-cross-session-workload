# sanity_check.py — verify the frozen encoder ENCODES correctly (not just loads).
# Imports the ONE loader from load_encoder.py (single source of truth).
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # find load_encoder in src/
import torch
from load_encoder import load_frozen_labram

dev = "cuda" if torch.cuda.is_available() else "cpu"
model = load_frozen_labram(device=dev)

# Input shape: [batch, electrodes, patches, patch_size=200]
B, C, P, T = 1, 62, 4, 200

# input_chans selects positions from pos_embed (idx 0 = CLS, 1.. = channel slots).
# forward_features indexes pos_embed[:, input_chans]; we pass CLS(0) + 62 channel slots.
# SYNTHETIC test: any valid indices work. REAL SEED must use the true name->index mapping.
input_chans = torch.arange(0, C + 1, device=dev)

torch.manual_seed(0)
x1 = torch.randn(B, C, P, T, device=dev)
x2 = x1.clone()
x3 = torch.randn(B, C, P, T, device=dev)

def cos(a, b):
    a, b = a.flatten(), b.flatten()
    return torch.nn.functional.cosine_similarity(a, b, dim=0).item()

with torch.no_grad():
    e1 = model.forward_features(x1, input_chans=input_chans)
    e2 = model.forward_features(x2, input_chans=input_chans)
    e3 = model.forward_features(x3, input_chans=input_chans)

print("embedding shape :", tuple(e1.shape))
print("finite?         :", torch.isfinite(e1).all().item())
print("determinism  cos(x1,x1copy):", round(cos(e1, e2), 6))
print("discrimination cos(x1,x3) :", round(cos(e1, e3), 4))
print("embedding norm  :", round(e1.norm().item(), 3))
