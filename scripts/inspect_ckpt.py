"""Print weight norms of the logit-path memory in a training checkpoint (CPU, model state only).
Usage: python scripts/inspect_ckpt.py /oscar/scratch/exu51/krs-runs/w2/latemem_route-s0/ckpt.pt [more ckpts]"""
import sys

import torch

for path in sys.argv[1:]:
    ck = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    sd = ck["model"]
    print(f"== {path}: epoch {ck.get('epoch')} step {ck.get('step')} arch {ck.get('arch')}")
    for k, v in sd.items():
        if k.startswith("late_memory") or k in ("embed_tokens.weight", "norm.weight", "layers.11.mlp.down_proj.weight"):
            v = v.float()
            extra = ""
            if k.endswith("values.weight"):
                rn = v.norm(dim=1)
                extra = f" | row-norm mean {rn.mean():.3f} std {rn.std():.3f} max {rn.max():.3f} frac>0.1 {(rn > 0.1).float().mean():.3f}"
            if k.endswith("embed_tokens.weight"):
                rn = v.norm(dim=1)
                extra = f" | row-norm mean {rn.mean():.3f}"
            print(f"  {k:45s} shape {tuple(v.shape)} fro {v.norm():.3f} absmax {v.abs().max():.3f}{extra}")
