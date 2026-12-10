# load_encoder.py — frozen LaBraM encoder for feature extraction.
# Paths resolve relative to THIS file, so it runs from any working directory.
import sys, os
_HERE = os.path.dirname(os.path.abspath(__file__))
_LABRAM = os.path.join(_HERE, "..", "external", "LaBraM")
_CKPT_DEFAULT = os.path.join(_HERE, "..", "checkpoints", "labram-base.pth")
sys.path.insert(0, _LABRAM)                      # find the authors' modeling_finetune

import torch
from modeling_finetune import labram_base_patch200_200

# --- authors' loader, copied verbatim so we don't import their training utils.py ---
def load_state_dict(model, state_dict, prefix='', ignore_missing="relative_position_index"):
    missing_keys, unexpected_keys, error_msgs = [], [], []
    metadata = getattr(state_dict, '_metadata', None)
    state_dict = state_dict.copy()
    if metadata is not None:
        state_dict._metadata = metadata
    def load(module, prefix=''):
        local_metadata = {} if metadata is None else metadata.get(prefix[:-1], {})
        module._load_from_state_dict(
            state_dict, prefix, local_metadata, True, missing_keys, unexpected_keys, error_msgs)
        for name, child in module._modules.items():
            if child is not None:
                load(child, prefix + name + '.')
    load(model, prefix=prefix)
    ignore = ignore_missing.split('|')
    real_missing = [k for k in missing_keys if not any(ig in k for ig in ignore)]
    return real_missing, unexpected_keys

def load_frozen_labram(ckpt_path=None, device="cuda"):
    if ckpt_path is None:
        ckpt_path = _CKPT_DEFAULT

    # Build encoder-only model. Config chosen deliberately (see diag_discrimination.py):
    #   init_values=0.1     : checkpoint was pretrained WITH layer-scale (gamma_1/gamma_2
    #                         present), so the model must build those params. Also avoids
    #                         the `if init_values > 0` crash (factory default is None).
    #   use_mean_pooling=False : CLS token + TRAINED final norm. Chosen over mean-pooling
    #                         because mean-pool applies an UNTRAINED fc_norm that empirically
    #                         collapsed the embedding space (structured-signal cos 0.89 vs
    #                         0.39; per-dim std 0.28 vs 1.99). CLS uses all pretrained weights.
    model = labram_base_patch200_200(num_classes=0, init_values=0.1, use_mean_pooling=False)

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cm = ckpt["model"]
    cm = {k[8:]: v for k, v in cm.items() if k.startswith("student.")}   # keep encoder, strip prefix
    print(f"encoder tensors after student-strip: {len(cm)}")            # expect 224

    sd = model.state_dict()
    for k in list(cm.keys()):
        if k in sd and cm[k].shape != sd[k].shape:
            print("dropping shape-mismatch:", k)
            del cm[k]

    real_missing, unexpected = load_state_dict(model, cm)

    # safeguard: assert the ENCODER actually loaded. With use_mean_pooling=False the load is
    # clean (self.norm is trained and present); only genuinely-absent items are whitelisted:
    #   head                    : absent because num_classes=0 (nn.Identity)
    #   relative_position_index : a buffer, not a learned weight
    IGNORE = ("head", "relative_position_index")
    real_missing = [k for k in real_missing if not any(ig in k for ig in IGNORE)]
    assert len(real_missing) == 0, f"ENCODER UNDER-LOADED, missing: {real_missing[:10]}"
    print(f"OK loaded | CLS + trained norm | clean load | "
          f"{len(unexpected)} unexpected (pretraining heads): {unexpected[:5]}")

    model.eval().to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    return model

if __name__ == "__main__":
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = load_frozen_labram(device=dev)
    n = sum(p.numel() for p in m.parameters())
    print(f"frozen LaBraM ready on {dev} | {n/1e6:.1f}M params")
