"""Learned, content-addressed memory (no person id) for the pretrain arms.

RetrMemory: one shared bank of N (key, value) slots. Each token builds H queries from an RMSNorm of the
residual stream at the memory layer, takes the exact top-k slots per head (flat top-k over all N keys;
a product-key memory is an approximation of this, and N = 32k is small enough to score exactly),
softmax-weights their values, concatenates the H head reads and projects them to d (zero-init, so the
memory has no effect at init). The read is added to the residual before block `mem_layer`, as in the
oracle model. Which slots are read depends only on the hidden state, never on the entity id.

Gating (`gate=True`): the read is multiplied by (ent >= 0), i.e. only tokens of synthetic-person documents
read memory. The entity id is used as a 0/1 mask only; its value never selects slots (tested).
Ungated (`gate=False`): every token reads memory, ent is ignored (may be None).
Memory off (mem_on=False): no read at all, contribution exactly 0.
"""
import math, os, sys
from dataclasses import dataclass, asdict

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from model import LM, Cfg, RMSNorm


@dataclass
class RCfg:
    slots: int = 32768
    heads: int = 4
    topk: int = 8
    key_dim: int = 128
    value_dim: int = 128
    gate: bool = True
    chunk: int = 4096   # tokens per chunk for the (no-grad) top-k search

    def to_dict(self):
        return asdict(self)


class RetrMemory(nn.Module):
    def __init__(self, d, eps, r: RCfg):
        super().__init__()
        self.r = r
        self.keys = nn.Parameter(torch.randn(r.slots, r.key_dim))           # ~N(0,1): scores ~N(0,1) at init
        self.values = nn.Parameter(torch.randn(r.slots, r.value_dim) * 0.02)
        self.norm = RMSNorm(d, eps)
        self.q = nn.Linear(d, r.heads * r.key_dim, bias=False)
        self.out = nn.Linear(r.heads * r.value_dim, d, bias=False)
        nn.init.normal_(self.q.weight, std=0.02)
        nn.init.zeros_(self.out.weight)
        self.scale = 1 / math.sqrt(r.key_dim)

    def query(self, h):
        B, T, _ = h.shape
        q = self.q(self.norm(h)).view(B, T, self.r.heads, self.r.key_dim).float()
        return q * torch.rsqrt(q.pow(2).mean(-1, keepdim=True) + 1e-6)      # unit-RMS query per head

    @torch.no_grad()
    def search(self, q):
        """exact top-k slot indices per (token, head): [B,T,H,k]"""
        B, T, H, dk = q.shape
        qf = q.reshape(-1, dk).to(torch.bfloat16); K = self.keys.detach().to(torch.bfloat16)
        out = []
        for i in range(0, qf.shape[0], self.r.chunk):
            out.append((qf[i:i + self.r.chunk] @ K.T).topk(self.r.topk, -1).indices)
        return torch.cat(out).view(B, T, H, self.r.topk)

    def read(self, h):
        """-> (read [B,T,d], idx [B,T,H,k], w [B,T,H,k])"""
        q = self.query(h)
        idx = self.search(q)
        Kg = self.keys[idx].float()                                             # [B,T,H,k,dk]
        w = torch.softmax(torch.einsum("bthk,bthsk->bths", q, Kg) * self.scale, -1)
        Vg = self.values[idx]                                                   # [B,T,H,k,dv]
        o = torch.einsum("bths,bthsv->bthv", w.to(Vg.dtype), Vg).flatten(2)
        return self.out(o), idx, w


class RetrLM(LM):
    """LM (oracle-free). c.n_ent is only used as 'has memory' (> 0); c.mem_layer as in LM."""

    def __init__(self, c: Cfg, r: RCfg):
        n_ent = c.n_ent
        c.n_ent = 0
        super().__init__(c)          # builds the base without the oracle memory
        c.n_ent = n_ent
        self.r = r
        self.memory = RetrMemory(c.d, c.eps, r) if n_ent else None
        self.trace = None            # set to a list to record (idx, w, gate) of every read (diagnostics)

    def _read(self, x, ent):
        o, idx, w = self.memory.read(x)
        if self.r.gate:
            g = (ent >= 0) if ent is not None else torch.zeros(x.shape[:2], dtype=torch.bool, device=x.device)
            o = o * g.unsqueeze(-1).to(o.dtype)
        else:
            g = torch.ones(x.shape[:2], dtype=torch.bool, device=x.device)
        if self.trace is not None:
            self.trace.append((idx, w, g))
        return o

    def hidden(self, tok, ent=None, mem_on=False):
        T = tok.shape[1]
        cos, sin = self.cos[:T], self.sin[:T]
        x = self.emb(tok)
        use = mem_on and self.memory is not None
        for i, b in enumerate(self.blocks):
            if use and i == self.c.mem_layer:
                x = x + self._read(x, ent)
            x = b(x, cos, sin)
        h = self.norm(x)
        if use and self.c.mem_layer >= self.c.n_layers:
            h = h + self._read(h, ent)
        return h


def load(run, which="final.pt", dev="cuda"):
    import json
    path = os.path.join(run, which)
    if not os.path.exists(path):
        path = os.path.join(run, "last.pt")
    st = torch.load(path, map_location=dev)
    c = Cfg(**st["cfg"]); r = RCfg(**json.load(open(os.path.join(run, "retr.json"))))
    m = RetrLM(c, r).to(dev); m.load_state_dict(st["model"]); m.eval()
    return m, st
