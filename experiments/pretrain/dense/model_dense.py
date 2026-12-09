"""Dense switchable knowledge block: the oracle EntityMemory replaced by an ordinary SwiGLU MLP.

No per-person parameters and no person id in the computation: the block sees only the residual stream, so
it must work out *who* a token is about from content, exactly like the base. The entity id is used only as
a 0/1 gate (gate=True): tokens of synthetic-person documents get the block's output, web tokens get 0.

    block(h) = W_down( silu(W_gate n(h)) * W_up n(h) )      n = RMSNorm, W_down zero-initialised

Placement and on/off semantics are LM.hidden's, unchanged: added to the residual before block `mem_layer`
(mid), memory off = the block is skipped, contribution exactly 0.
"""
import json, os, sys
from dataclasses import dataclass, asdict

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from model import LM, Cfg, RMSNorm  # noqa: E402


@dataclass
class DCfg:
    hidden: int = 4096      # block width (39m base MLP width is 1408)
    gate: bool = True       # True: only entity tokens (ent >= 0) receive the block's output

    def to_dict(self):
        return asdict(self)


class DenseBlock(nn.Module):
    def __init__(self, c: Cfg, r: DCfg):
        super().__init__()
        self.gate_on = r.gate
        self.norm = RMSNorm(c.d, c.eps)
        self.g = nn.Linear(c.d, r.hidden, bias=False)
        self.u = nn.Linear(c.d, r.hidden, bias=False)
        self.dn = nn.Linear(r.hidden, c.d, bias=False)
        nn.init.normal_(self.g.weight, std=0.02); nn.init.normal_(self.u.weight, std=0.02)
        nn.init.zeros_(self.dn.weight)  # no effect at init

    def forward(self, h, ent):
        n = self.norm(h)
        out = self.dn(F.silu(self.g(n)) * self.u(n))
        if self.gate_on:
            g = (ent >= 0) if ent is not None else torch.zeros(h.shape[:2], dtype=torch.bool, device=h.device)
            out = out * g.unsqueeze(-1).to(out.dtype)
        return out


class DenseLM(LM):
    """LM with self.memory = DenseBlock. c.n_ent > 0 only means 'has a block'."""

    def __init__(self, c: Cfg, r: DCfg):
        super().__init__(c)          # builds (and we discard) the oracle EntityMemory
        self.r = r
        self.memory = DenseBlock(c, r)

    def hidden(self, tok, ent=None, mem_on=False):
        if mem_on and ent is None and not self.r.gate:   # ungated block needs no ids
            ent = torch.zeros_like(tok)
        return super().hidden(tok, ent, mem_on)


def load(run, which="final.pt", dev="cuda"):
    path = os.path.join(run, which)
    if not os.path.exists(path):
        path = os.path.join(run, "last.pt")
    st = torch.load(path, map_location=dev)
    dj = json.load(open(os.path.join(run, "dense.json")))   # also holds mem_wd (a training-only flag)
    r = DCfg(**{k: v for k, v in dj.items() if k in DCfg.__dataclass_fields__})
    m = DenseLM(Cfg(**st["cfg"]), r).to(dev)
    m.load_state_dict(st["model"]); m.eval()
    return m, st
