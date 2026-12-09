"""Llama-style decoder (blocks as in the root model.py, minus PKM) + oracle per-person memory M0.

Memory placement (`mem_layer`):
  * 0 < mem_layer < n_layers  -> "mid": read once, added to the residual stream *before* block `mem_layer`
                                 (query from an RMSNorm of the residual). Downstream blocks are trainable.
  * mem_layer == n_layers     -> "late": added to the final normed hidden state just before the tied
                                 unembedding (logit path; nothing trainable downstream).
Memory off (mem_on=False) skips the read entirely, so its contribution is exactly 0. Tokens whose
entity id is -1 (web text) also get exactly 0.
"""
import math
from dataclasses import dataclass, asdict

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Cfg:
    vocab: int = 49152
    d: int = 768
    n_layers: int = 12
    n_heads: int = 12
    n_kv: int = 3
    ffn: int = 2048
    ctx: int = 1024
    rope_base: float = 10000.0
    eps: float = 1e-5
    n_ent: int = 0          # 0 = no memory
    mem_layer: int = 6
    slots: int = 4
    key_dim: int = 64
    value_dim: int = 128

    def to_dict(self):
        return asdict(self)


PRESETS = {
    "110m": dict(d=768, n_layers=12, n_heads=12, n_kv=3, ffn=2048),
    "39m": dict(d=512, n_layers=8, n_heads=8, n_kv=2, ffn=1408),
}


class RMSNorm(nn.Module):
    def __init__(self, d, eps):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x):
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).type_as(x) * self.weight


def rope(hd, base, n):
    inv = 1.0 / (base ** (torch.arange(0, hd, 2, dtype=torch.float32) / hd))
    ang = torch.outer(torch.arange(n, dtype=torch.float32), inv)
    return torch.cos(ang), torch.sin(ang)


def apply_rope(x, cos, sin):
    xf = x.float().reshape(*x.shape[:-1], -1, 2)
    x0, x1 = xf[..., 0], xf[..., 1]
    c, s = cos[None, :, None, :], sin[None, :, None, :]
    return torch.stack((x0 * c - x1 * s, x0 * s + x1 * c), -1).flatten(-2).type_as(x)


class Attn(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.h, self.kv, self.hd = c.n_heads, c.n_kv, c.d // c.n_heads
        self.q = nn.Linear(c.d, c.d, bias=False)
        self.k = nn.Linear(c.d, self.kv * self.hd, bias=False)
        self.v = nn.Linear(c.d, self.kv * self.hd, bias=False)
        self.o = nn.Linear(c.d, c.d, bias=False)

    def forward(self, x, cos, sin):
        B, T, _ = x.shape
        q = apply_rope(self.q(x).view(B, T, self.h, self.hd), cos, sin).transpose(1, 2)
        k = apply_rope(self.k(x).view(B, T, self.kv, self.hd), cos, sin).transpose(1, 2)
        v = self.v(x).view(B, T, self.kv, self.hd).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        return self.o(out.transpose(1, 2).reshape(B, T, -1))


class MLP(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.g = nn.Linear(c.d, c.ffn, bias=False)
        self.u = nn.Linear(c.d, c.ffn, bias=False)
        self.dn = nn.Linear(c.ffn, c.d, bias=False)

    def forward(self, x):
        return self.dn(F.silu(self.g(x)) * self.u(x))


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.n1, self.n2 = RMSNorm(c.d, c.eps), RMSNorm(c.d, c.eps)
        self.attn, self.mlp = Attn(c), MLP(c)

    def forward(self, x, cos, sin):
        x = x + self.attn(self.n1(x), cos, sin)
        return x + self.mlp(self.n2(x))


class EntityMemory(nn.Module):
    """M0: each entity owns `slots` key/value pairs; every token of that entity's document reads them."""

    def __init__(self, c):
        super().__init__()
        self.keys = nn.Parameter(torch.randn(c.n_ent, c.slots, c.key_dim) * 0.02)
        self.values = nn.Parameter(torch.randn(c.n_ent, c.slots, c.value_dim) * 0.02)
        self.norm = RMSNorm(c.d, c.eps)
        self.q = nn.Linear(c.d, c.key_dim, bias=False)
        self.out = nn.Linear(c.value_dim, c.d, bias=False)
        nn.init.normal_(self.q.weight, std=0.02)
        nn.init.zeros_(self.out.weight)  # no effect at init
        self.scale = 1 / math.sqrt(c.key_dim)

    def forward(self, h, ent):
        ids = ent.clamp(min=0)
        K, V = self.keys[ids], self.values[ids]                       # [B,T,S,dk], [B,T,S,dv]
        q = self.q(self.norm(h))                                       # [B,T,dk]
        w = torch.softmax(torch.einsum("btk,btsk->bts", q, K.to(q.dtype)) * self.scale, -1)
        out = self.out(torch.einsum("bts,btsv->btv", w, V.to(q.dtype)))
        return out * (ent >= 0).unsqueeze(-1).to(out.dtype)


class LM(nn.Module):
    def __init__(self, c: Cfg):
        super().__init__()
        self.c = c
        self.emb = nn.Embedding(c.vocab, c.d)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.n_layers))
        self.norm = RMSNorm(c.d, c.eps)
        self.memory = EntityMemory(c) if c.n_ent else None
        cos, sin = rope(c.d // c.n_heads, c.rope_base, c.ctx)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        for n, m in self.named_modules():
            if isinstance(m, (nn.Linear, nn.Embedding)) and not n.startswith("memory"):
                nn.init.normal_(m.weight, std=0.02)
        for b in self.blocks:  # GPT-2-style scaled init of residual output projections
            nn.init.normal_(b.attn.o.weight, std=0.02 / math.sqrt(2 * c.n_layers))
            nn.init.normal_(b.mlp.dn.weight, std=0.02 / math.sqrt(2 * c.n_layers))

    def hidden(self, tok, ent=None, mem_on=False):
        T = tok.shape[1]
        cos, sin = self.cos[:T], self.sin[:T]
        x = self.emb(tok)
        use = mem_on and self.memory is not None and ent is not None
        for i, b in enumerate(self.blocks):
            if use and i == self.c.mem_layer:
                x = x + self.memory(x, ent)
            x = b(x, cos, sin)
        h = self.norm(x)
        if use and self.c.mem_layer >= self.c.n_layers:
            h = h + self.memory(h, ent)
        return h

    def forward(self, tok, ent=None, mem_on=False):
        return F.linear(self.hidden(tok, ent, mem_on), self.emb.weight)

    def memory_params(self):
        return list(self.memory.parameters()) if self.memory is not None else []
