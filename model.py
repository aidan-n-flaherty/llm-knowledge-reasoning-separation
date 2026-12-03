import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

"""LLAMA32_CONFIG_1B = {
    "vocab_size": 128_256,
    "context_length": 131_072,
    "emb_dim": 2048,
    "n_heads": 32,
    "n_layers": 16,
    "hidden_dim": 8192,
    "n_kv_groups": 8,
    "rope_base": 500_000.0,
    "norm_eps": 1e-5,
    "rope_freq": {
        "factor": 32.0,
        "low_freq_factor": 1.0,
        "high_freq_factor": 4.0,
        "original_context_length": 8192,
    },
}"""

LLAMA32_CONFIG_1B = {
    "vocab_size": 128_256,
    "context_length": 512,
    "emb_dim": 1024,
    "n_heads": 32,
    "n_layers": 12,
    "hidden_dim": 2048,
    "n_kv_groups": 8,
    "rope_base": 500_000.0,
    "norm_eps": 1e-5,
    "rope_freq": {
        "factor": 32.0,
        "low_freq_factor": 1.0,
        "high_freq_factor": 4.0,
        "original_context_length": 8192,
    },
    "mem_layers": [3, 7, 11],
    "mem_heads": 4,
    "mem_key_dim": 128,
    "mem_keys": 256,
    "mem_topk": 32,
    # architecture selector, see ARCHS below
    "arch": "pkm_replace",
    "hier_clusters": 256,
    "hier_slots": 256,
    "hier_topc": 2,
    "attn_mem_slots": 16384,
    "detach_base_on_facts": False,
}


class RMSNorm(nn.Module):
    def __init__(self, dim, eps):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        xf = x.float()
        out = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return out.type_as(x) * self.weight


def precompute_rope(head_dim, theta_base, context_length, freq_config):
    inv_freq = 1.0 / (theta_base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))

    low_wavelen = freq_config["original_context_length"] / freq_config["low_freq_factor"]
    high_wavelen = freq_config["original_context_length"] / freq_config["high_freq_factor"]
    wavelen = 2 * math.pi / inv_freq

    scaled = torch.where(wavelen > low_wavelen, inv_freq / freq_config["factor"], inv_freq)
    smooth = (freq_config["original_context_length"] / wavelen - freq_config["low_freq_factor"]) / (
        freq_config["high_freq_factor"] - freq_config["low_freq_factor"]
    )
    smoothed = (1 - smooth) * (inv_freq / freq_config["factor"]) + smooth * inv_freq
    is_medium = (wavelen <= low_wavelen) & (wavelen >= high_wavelen)
    inv_freq = torch.where(is_medium, smoothed, scaled)

    angles = torch.outer(torch.arange(context_length, dtype=torch.float32), inv_freq)
    return torch.cos(angles), torch.sin(angles)


def apply_rope(x, cos, sin):
    xf = x.float().reshape(*x.shape[:-1], -1, 2)
    x0, x1 = xf[..., 0], xf[..., 1]
    c, s = cos[None, :, None, :], sin[None, :, None, :]
    out = torch.stack((x0 * c - x1 * s, x0 * s + x1 * c), dim=-1).flatten(-2)
    return out.type_as(x)


class FeedForward(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.gate_proj = nn.Linear(cfg["emb_dim"], cfg["hidden_dim"], bias=False)
        self.up_proj = nn.Linear(cfg["emb_dim"], cfg["hidden_dim"], bias=False)
        self.down_proj = nn.Linear(cfg["hidden_dim"], cfg["emb_dim"], bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class ProductKeyMemory(nn.Module):
    """The original memory layer: replaces the FFN at memory layers (arch `pkm_replace`)."""

    def __init__(self, cfg):
        super().__init__()
        d = cfg["emb_dim"]
        self.H, self.K, self.n, self.dk = cfg["mem_heads"], cfg["mem_topk"], cfg["mem_keys"], cfg["mem_key_dim"]
        self.query = nn.Linear(d, self.H * self.dk, bias=False)
        self.keys = nn.Parameter(torch.randn(2, self.n, self.dk // 2) * (self.dk // 2) ** -0.5)
        self.values = nn.Embedding(self.n * self.n, d)
        self.combine = nn.Linear(2 * d, d, bias=False)
        self.last_idx = None
        self.last_w = None

    def forward(self, x):
        B, T, d = x.shape
        q = self.query(x).view(B * T, self.H, 2, self.dk // 2)
        v1, i1 = torch.einsum("bhd,nd->bhn", q[:, :, 0], self.keys[0]).topk(self.K, -1)
        v2, i2 = torch.einsum("bhd,nd->bhn", q[:, :, 1], self.keys[1]).topk(self.K, -1)

        score = (v1[..., :, None] + v2[..., None, :]).flatten(-2)
        idx = (i1[..., :, None] * self.n + i2[..., None, :]).flatten(-2)
        score, j = score.topk(self.K, -1)
        idx = idx.gather(-1, j)
        w = score.softmax(-1)
        self.last_idx, self.last_w = idx.view(B, T, -1), w.view(B, T, -1)

        mem = F.embedding_bag(
            idx.reshape(B * T, -1),
            self.values.weight,
            per_sample_weights=w.reshape(B * T, -1).to(self.values.weight.dtype),
            mode="sum",
        ).view(B, T, d).type_as(x)
        return self.combine(torch.cat([x, mem], dim=-1))


# ----------------------------------------------------------------------------------------------
# Memory branches. Each one maps (h, h0) -> delta, where h is the normalised residual at the
# memory layer and h0 the normalised token embedding. `delta` is added to the residual beside the
# FFN; with use_memory=False the branch is skipped entirely, so nothing else changes.
# Every branch keeps `values` (slots x d), `last_idx` and `last_w` so evals can measure slot usage
# and edit facts by zeroing slots.
# ----------------------------------------------------------------------------------------------


class PKMRead(nn.Module):
    """Product-key lookup (Lample et al. 2019): query -> top-k over n*n slots -> weighted value sum."""

    def __init__(self, cfg, d_in):
        super().__init__()
        d = cfg["emb_dim"]
        self.H, self.K, self.n, self.dk = cfg["mem_heads"], cfg["mem_topk"], cfg["mem_keys"], cfg["mem_key_dim"]
        self.query = nn.Linear(d_in, self.H * self.dk, bias=False)
        self.q_norm = nn.LayerNorm(self.dk)  # key-coverage trick (query batchnorm in the paper)
        self.keys = nn.Parameter(torch.randn(2, self.n, self.dk // 2) * (self.dk // 2) ** -0.5)
        self.values = nn.Embedding(self.n * self.n, d)
        self.last_idx = None
        self.last_w = None

    def forward(self, x):
        B, T, _ = x.shape
        q = self.q_norm(self.query(x).view(B * T, self.H, self.dk)).view(B * T, self.H, 2, self.dk // 2)
        v1, i1 = torch.einsum("bhd,nd->bhn", q[:, :, 0], self.keys[0]).topk(self.K, -1)
        v2, i2 = torch.einsum("bhd,nd->bhn", q[:, :, 1], self.keys[1]).topk(self.K, -1)
        score = (v1[..., :, None] + v2[..., None, :]).flatten(-2)
        idx = (i1[..., :, None] * self.n + i2[..., None, :]).flatten(-2)
        score, j = score.topk(self.K, -1)
        idx = idx.gather(-1, j)
        w = score.softmax(-1)
        self.last_idx, self.last_w = idx.view(B, T, -1), w.view(B, T, -1)
        mem = F.embedding_bag(
            idx.reshape(B * T, -1),
            self.values.weight,
            per_sample_weights=w.reshape(B * T, -1).to(self.values.weight.dtype),
            mode="sum",
        )
        return mem.view(B, T, -1).type_as(x)


class GatedOut(nn.Module):
    """Memory+ output: (y * silu(W_gate h)) W_out, with W_out zero-initialised so the branch starts silent."""

    def __init__(self, d):
        super().__init__()
        self.gate = nn.Linear(d, d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        self.zero_init()

    def zero_init(self):
        nn.init.zeros_(self.out.weight)

    def forward(self, y, h):
        return self.out(y * F.silu(self.gate(h)))


class ParallelPKM(nn.Module):
    """`pkm_parallel`: sparse product-key memory beside the FFN, read from the residual stream."""

    def __init__(self, cfg):
        super().__init__()
        self.read = PKMRead(cfg, cfg["emb_dim"])
        self.gated = GatedOut(cfg["emb_dim"])

    @property
    def values(self):
        return self.read.values

    @property
    def last_idx(self):
        return self.read.last_idx

    @property
    def last_w(self):
        return self.read.last_w

    def forward(self, h, h0, gate_in=None):
        return self.gated(self.read(h), h if gate_in is None else gate_in)


class DirectPKM(ParallelPKM):
    """`latemem*` with `late_direct=1`: the retrieved value is added on the logit path directly, with no
    gate and no zero-initialised output projection. At the output the gated design multiplies three small
    factors (value row, silu(gate), out), so each value row sees a ~1e-2-scaled gradient of its positions'
    logit error; here it sees the full one and can grow at the optimiser's rate."""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.gated = None

    def forward(self, h, h0, gate_in=None):
        return self.read(h)


class TokenMemory(ParallelPKM):
    """`tokmem` (MemoryLLM-style): the lookup is keyed by the token embedding only, so the memory is
    a context-free per-token table factorised through product keys; attention composes the pieces."""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.gated = None
        self.out = nn.Linear(cfg["emb_dim"], cfg["emb_dim"], bias=False)
        self.zero_init()

    def zero_init(self):
        nn.init.zeros_(self.out.weight)

    def forward(self, h, h0):
        return self.out(self.read(h0))


class HierMemory(nn.Module):
    """`hier` (after Pouransari et al. 2025): the bank is C clusters of S slots. A router picks the
    top-c clusters for each token, the slots of those clusters are searched exhaustively, and the
    top-k slots are read. Whole clusters can be blocked (`blocked_clusters`) for unlearning tests."""

    def __init__(self, cfg):
        super().__init__()
        d = cfg["emb_dim"]
        self.C, self.S, self.c, self.K, self.dk = (
            cfg["hier_clusters"], cfg["hier_slots"], cfg["hier_topc"], cfg["mem_topk"], cfg["mem_key_dim"],
        )
        self.query = nn.Linear(d, self.dk, bias=False)
        self.q_norm = nn.LayerNorm(self.dk)
        self.centroids = nn.Parameter(torch.randn(self.C, self.dk) * self.dk**-0.5)
        self.keys = nn.Parameter(torch.randn(self.C, self.S, self.dk) * self.dk**-0.5)
        self.values = nn.Embedding(self.C * self.S, d)
        self.gated = GatedOut(d)
        self.register_buffer("blocked_clusters", torch.zeros(self.C, dtype=torch.bool), persistent=False)
        self.last_idx = None
        self.last_w = None
        self.last_clusters = None

    def forward(self, h, h0):
        B, T, d = h.shape
        q = self.q_norm(self.query(h)).view(B * T, self.dk).to(h.dtype)
        route = q @ self.centroids.t().to(q.dtype)  # [BT, C]
        route = route.masked_fill(self.blocked_clusters[None], float("-inf"))
        r_score, cl = route.topk(self.c, -1)  # [BT, c]
        keys = self.keys.to(q.dtype)[cl]  # [BT, c, S, dk]
        score = torch.einsum("bd,bcsd->bcs", q, keys) + r_score[..., None]  # router score joins the softmax
        score = score.flatten(1)  # [BT, c*S]
        score, j = score.topk(self.K, -1)
        slot = (cl[..., None] * self.S + torch.arange(self.S, device=h.device)[None, None]).flatten(1)  # [BT, c*S]
        idx = slot.gather(-1, j)
        w = score.softmax(-1)
        self.last_idx, self.last_w, self.last_clusters = idx.view(B, T, -1), w.view(B, T, -1), cl.view(B, T, -1)
        mem = F.embedding_bag(idx, self.values.weight, per_sample_weights=w.to(self.values.weight.dtype), mode="sum")
        return self.gated(mem.view(B, T, d).type_as(h), h)


class AttnMemory(nn.Module):
    """`attnmem`: dense cross-attention from the residual to M learned key/value slots (no RoPE, no
    causal mask: the bank is not part of the sequence). Values are shared across heads."""

    def __init__(self, cfg):
        super().__init__()
        d = cfg["emb_dim"]
        self.H, self.M, self.dk = cfg["mem_heads"], cfg["attn_mem_slots"], cfg["mem_key_dim"]
        self.dv = d // self.H
        self.query = nn.Linear(d, self.H * self.dk, bias=False)
        self.keys = nn.Parameter(torch.randn(self.H, self.M, self.dk) * self.dk**-0.5)
        self.values = nn.Embedding(self.M, d)
        self.gated = GatedOut(d)
        self.last_idx = None
        self.last_w = None

    def forward(self, h, h0, gate_in=None):
        B, T, d = h.shape
        q = self.query(h).view(B, T, self.H, self.dk).transpose(1, 2)  # [B, H, T, dk]
        k = self.keys[None].expand(B, -1, -1, -1).to(q.dtype)  # [B, H, M, dk]
        v = self.values.weight.view(self.M, self.H, self.dv).permute(1, 0, 2)[None].expand(B, -1, -1, -1).to(q.dtype)
        with torch.no_grad():  # slot usage for evals: top-8 attended slots of head 0
            s = (q[:, 0] @ k[:, 0].transpose(1, 2)) * self.dk**-0.5
            w, idx = s.softmax(-1).topk(8, -1)
            self.last_idx, self.last_w = idx, w
        out = F.scaled_dot_product_attention(q, k, v)  # [B, H, T, dv]
        return self.gated(out.transpose(1, 2).reshape(B, T, d), h if gate_in is None else gate_in)


MEMORY_BRANCHES = {
    "pkm_parallel": ParallelPKM,
    "tokmem": TokenMemory,
    "hier": HierMemory,
    "attnmem": AttnMemory,
}


class GroupedQueryAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.n_heads = cfg["n_heads"]
        self.n_kv_groups = cfg["n_kv_groups"]
        self.head_dim = cfg["emb_dim"] // cfg["n_heads"]
        self.q_proj = nn.Linear(cfg["emb_dim"], self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg["emb_dim"], self.n_kv_groups * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg["emb_dim"], self.n_kv_groups * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, cfg["emb_dim"], bias=False)

    def forward(self, x, cos, sin):
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim)
        k = self.k_proj(x).view(B, T, self.n_kv_groups, self.head_dim)
        v = self.v_proj(x).view(B, T, self.n_kv_groups, self.head_dim)

        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)

        rep = self.n_heads // self.n_kv_groups
        k = k.repeat_interleave(rep, dim=2)
        v = v.repeat_interleave(rep, dim=2)

        q, k, v = (t.transpose(1, 2) for t in (q, k, v))
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o_proj(out.transpose(1, 2).reshape(B, T, -1))


class TransformerBlock(nn.Module):
    def __init__(self, cfg, layer_idx):
        super().__init__()
        arch = cfg.get("arch", "pkm_replace")
        self.input_layernorm = RMSNorm(cfg["emb_dim"], cfg["norm_eps"])
        self.self_attn = GroupedQueryAttention(cfg)
        self.post_attention_layernorm = RMSNorm(cfg["emb_dim"], cfg["norm_eps"])
        in_mem_layer = layer_idx in cfg["mem_layers"]
        # original design: the memory *replaces* the FFN
        self.is_mem = in_mem_layer and arch == "pkm_replace"
        self.mlp = ProductKeyMemory(cfg) if self.is_mem else FeedForward(cfg)
        # new designs: a memory branch *beside* the FFN
        self.memory = MEMORY_BRANCHES[arch](cfg) if in_mem_layer and arch in MEMORY_BRANCHES else None

    def forward(self, x, cos, sin, use_memory=True, h0=None):
        x = x + self.self_attn(self.input_layernorm(x), cos, sin)
        if self.is_mem and not use_memory:
            return x
        h = self.post_attention_layernorm(x)
        x = x + self.mlp(h)
        if self.memory is not None and use_memory:
            x = x + self.memory(h, h0)
        return x


class Llama3Model(nn.Module):
    def __init__(self, cfg=LLAMA32_CONFIG_1B):
        super().__init__()
        self.cfg = cfg
        self.arch = cfg.get("arch", "pkm_replace")
        self.embed_tokens = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
        self.layers = nn.ModuleList(TransformerBlock(cfg, i) for i in range(cfg["n_layers"]))
        self.norm = RMSNorm(cfg["emb_dim"], cfg["norm_eps"])
        self.lm_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False)
        self.lm_head.weight = self.embed_tokens.weight

        cos, sin = precompute_rope(
            cfg["emb_dim"] // cfg["n_heads"], cfg["rope_base"], cfg["context_length"], cfg["rope_freq"]
        )
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

        # `latemem`: one memory read from the final hidden state, added before lm_head (logit path).
        self.h0_norm = RMSNorm(cfg["emb_dim"], cfg["norm_eps"]) if self.arch == "tokmem" else None
        # `late_kind=attn`: dense softmax attention over learned key/value slots instead of product keys
        # (no top-k, so no addressing collapse); `late_direct=1`: product-key read without gate/projection.
        if cfg.get("late_kind", "pkm") == "attn":
            late_cls = AttnMemory
        else:
            late_cls = DirectPKM if cfg.get("late_direct", False) else ParallelPKM
        self.late_memory = late_cls(cfg) if self.arch in ("latemem", "latemem_route") else None
        self.detach_base_on_facts = cfg.get("detach_base_on_facts", False) or self.arch == "latemem_route"
        # Optional: address the logit-path memory from an earlier layer's residual (`late_query_layer=L`, the
        # output of block L) instead of the final hidden state. Under the refusal objective the final state at
        # the answer position encodes "refuse" for every fact prompt, so a query taken there cannot separate
        # facts; a mid-layer residual still carries the question.
        self.late_query_layer = cfg.get("late_query_layer", None)
        self.late_q_norm = RMSNorm(cfg["emb_dim"], cfg["norm_eps"]) if self.late_query_layer is not None else None

        self.apply(self._init_weights)
        for m in self.modules():  # restore the zero-init of memory output projections
            if m is not self and hasattr(m, "zero_init"):
                m.zero_init()

    @staticmethod
    def _init_weights(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def memory_modules(self):
        mods = [layer.mlp for layer in self.layers if layer.is_mem]
        mods += [layer.memory for layer in self.layers if layer.memory is not None]
        if self.late_memory is not None:
            mods.append(self.late_memory)
        return mods

    def memory_parameters(self):
        return [p for m in self.memory_modules() for p in m.parameters()]

    def param_counts(self):
        total = sum(p.numel() for p in self.parameters())
        emb = self.embed_tokens.weight.numel()
        mem = sum(p.numel() for p in self.memory_parameters())
        return {"total": total, "embedding": emb, "memory": mem, "base": total - emb - mem}

    def forward(self, tokens, use_memory=True, fact_pass=False):
        """fact_pass marks the memory-on pass over fact targets; only `latemem_route` reacts to it, by
        detaching the base's logit contribution and the gate input, so answer tokens can only be produced
        through the memory read and the base learns only where to look (the query)."""
        T = tokens.shape[1]
        x = self.embed_tokens(tokens)
        h0 = self.h0_norm(x) if self.h0_norm is not None else None
        cos, sin = self.cos[:T], self.sin[:T]
        q_in = None
        for i, layer in enumerate(self.layers):
            x = layer(x, cos, sin, use_memory, h0)
            if self.late_query_layer is not None and i == self.late_query_layer:
                q_in = self.late_q_norm(x)
        h = self.norm(x)
        if self.late_memory is not None and use_memory:
            route = fact_pass and self.detach_base_on_facts and self.training
            # routing: the gate and the residual see a detached h, and the output embedding is also
            # detached for the base term, so fact-token gradient reaches the base only through the
            # memory query. Answer content can then only be produced by the memory read.
            gate_in = h.detach() if route else h
            mem = self.late_memory(h if q_in is None else q_in, None, gate_in=gate_in)
            if route:
                W = self.lm_head.weight
                return F.linear(h.detach(), W.detach()) + F.linear(mem, W)
            h = h + mem
        return self.lm_head(h)


ARCHS = ["vanilla", "pkm_replace", "pkm_parallel", "tokmem", "hier", "attnmem", "latemem", "latemem_route"]


def build_config(arch, **overrides):
    cfg = copy.deepcopy(LLAMA32_CONFIG_1B)
    if arch not in ARCHS:
        raise ValueError(f"unknown arch {arch!r}; choose from {ARCHS}")
    cfg["arch"] = arch
    if arch == "vanilla":
        cfg["mem_layers"] = []
    cfg.update(overrides)
    return cfg


def build_model(arch, **overrides):
    return Llama3Model(build_config(arch, **overrides))
