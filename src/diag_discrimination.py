# diag_discrimination.py — compares pooling modes (mean-pool+init fc_norm vs CLS+trained norm)
# on noise vs structured input. Kept as a record of the pooling decision.
import sys, os
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)                                        # load_encoder in src/
sys.path.insert(0, os.path.join(_HERE, "..", "external", "LaBraM"))
import torch
from modeling_finetune import labram_base_patch200_200
from load_encoder import load_state_dict

_CKPT = os.path.join(_HERE, "..", "checkpoints", "labram-base.pth")

def build(use_mean_pooling):
    m = labram_base_patch200_200(num_classes=0, init_values=0.1, use_mean_pooling=use_mean_pooling)
    ck = torch.load(_CKPT, map_location="cpu", weights_only=False)["model"]
    cm = {k[8:]: v for k, v in ck.items() if k.startswith("student.")}
    sd = m.state_dict()
    for k in list(cm.keys()):
        if k in sd and cm[k].shape != sd[k].shape: del cm[k]
    load_state_dict(m, cm)
    return m.eval()

dev = "cuda" if torch.cuda.is_available() else "cpu"
B, C, P, T = 1, 62, 4, 200
ic = torch.arange(0, C + 1, device=dev)

def cos(a, b):
    a, b = a.flatten(), b.flatten()
    return torch.nn.functional.cosine_similarity(a, b, dim=0).item()

torch.manual_seed(0)
noise_a = torch.randn(B, C, P, T, device=dev)
noise_b = torch.randn(B, C, P, T, device=dev)
tt = torch.arange(T, device=dev).float() / 200.0
def sine(freq):
    s = torch.sin(2*torch.pi*freq*tt)
    return (s.view(1,1,1,T).expand(B,C,P,T) + 0.1*torch.randn(B,C,P,T,device=dev))*20
alpha = sine(10.0); beta = sine(20.0)

for pool in (True, False):
    m = build(pool).to(dev)
    with torch.no_grad():
        na = m.forward_features(noise_a, input_chans=ic)
        nb = m.forward_features(noise_b, input_chans=ic)
        al = m.forward_features(alpha, input_chans=ic)
        be = m.forward_features(beta,  input_chans=ic)
    tag = "mean-pool + INIT fc_norm" if pool else "CLS + TRAINED norm"
    print(f"\n== {tag} ==")
    print(f"  cos(noise_a, noise_b)    = {cos(na,nb):.4f}")
    print(f"  cos(alpha10Hz, beta20Hz) = {cos(al,be):.4f}   <- structured, should be LOWER")
    print(f"  emb norms: noise {na.norm():.2f} / alpha {al.norm():.2f}")
    stack = torch.cat([na,nb,al,be],0)
    print(f"  per-dim std across 4 inputs (mean) = {stack.std(0).mean():.4f}")
