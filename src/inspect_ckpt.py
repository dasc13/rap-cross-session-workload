# inspect_ckpt.py — structure/provenance check of the LaBraM checkpoint.
import sys, os, torch
from collections import Counter
_HERE = os.path.dirname(os.path.abspath(__file__))
_CKPT = os.path.join(_HERE, "..", "checkpoints", "labram-base.pth")

print("="*55); print(_CKPT, "%.1f MB" % (os.path.getsize(_CKPT)/1e6))
ck = torch.load(_CKPT, map_location="cpu", weights_only=False)
print("top type:", type(ck).__name__)
sd = ck.get("model", ck)
ks = list(sd.keys())
print("num tensors:", len(ks))
print("first keys:", ks[:5])
print("last  keys:", ks[-3:])
print("total params: %.1fM" % (sum(v.numel() for v in sd.values() if hasattr(v,"numel"))/1e6))
print("prefixes:", dict(Counter(k.split(".")[0] for k in sd)))
print("student.* count:", sum(1 for k in sd if k.startswith("student.")))
print("non-student:", [k for k in sd if not k.startswith("student.")])
