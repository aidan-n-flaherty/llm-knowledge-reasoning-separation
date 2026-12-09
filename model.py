import contextlib
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CONFIG = {
    "context_length": 1024,
    "emb_dim": 1024,
    "n_heads": 16,
    "n_layers": 16,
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
    "mem_layers": [3, 6, 9],
    "mem_clusters": (32, 24),
    "mem_refresh": 0.25,
    "mem_key_dim": 128,
    "mem_query_hidden": 512,
    "lex_dim": 64,
    "mine_hidden": 512,
}

def sample_donor(batch, device):
    if batch < 2:
        raise ValueError("donor swap needs at least two examples")
    order = torch.randperm(batch, device=device)
    donor = torch.empty_like(order)
    donor[order] = order.roll(-1)
    return donor


def question_features(questions, vocab, dim=64, seed=0):
    proj = np.random.default_rng(seed).standard_normal((vocab, dim)).astype(np.float32)
    df = np.zeros(vocab, np.float32)
    for q in questions:
        df[np.unique(np.asarray(q, dtype=np.int64))] += 1
    idf = np.log((1 + len(questions)) / (1 + np.maximum(df, 1))).astype(np.float32)
    return proj, idf


def rank_in_group(ids):
    order = ids.argsort(stable=True)
    s = ids[order]
    idx = torch.arange(s.numel(), device=ids.device)
    head = torch.ones_like(s, dtype=torch.bool)
    head[1:] = s[1:] != s[:-1]
    start = torch.cummax(torch.where(head, idx, torch.zeros_like(idx)), 0).values
    rank = torch.empty_like(idx)
    rank[order] = idx - start
    return rank


def spherical_kmeans(x, k, init=None, iters=10):
    n = x.size(0)
    c = init.clone() if init is not None else x[torch.randperm(n, device=x.device)[:k]].clone()
    for _ in range(iters):
        a = (x @ c.T).argmax(1)
        c = F.normalize(torch.zeros_like(c).index_add_(0, a, x), dim=-1)
        empty = c.abs().sum(-1) == 0
        if empty.any():
            c[empty] = x[torch.randint(n, (int(empty.sum()),), device=x.device)]
    return (x @ c.T).argmax(1), c

class RMSNorm(nn.Module):
    def __init__(self, dim, eps):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        xf = x.float()
        out = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return out.type_as(x) * self.weight


def precompute_rope(head_dim, theta_base, context_length, fc):
    inv_freq = 1.0 / (theta_base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    low = fc["original_context_length"] / fc["low_freq_factor"]
    high = fc["original_context_length"] / fc["high_freq_factor"]
    wavelen = 2 * math.pi / inv_freq

    scaled = torch.where(wavelen > low, inv_freq / fc["factor"], inv_freq)
    smooth = (fc["original_context_length"] / wavelen - fc["low_freq_factor"]) / (
        fc["high_freq_factor"] - fc["low_freq_factor"]
    )
    smoothed = (1 - smooth) * (inv_freq / fc["factor"]) + smooth * inv_freq
    inv_freq = torch.where((wavelen <= low) & (wavelen >= high), smoothed, scaled)

    angles = torch.outer(torch.arange(context_length, dtype=torch.float32), inv_freq)
    return torch.cos(angles), torch.sin(angles)


def apply_rope(x, cos, sin):
    x0, x1 = x.float().reshape(*x.shape[:-1], -1, 2).unbind(-1)
    c, s = cos[None, :, None, :], sin[None, :, None, :]
    return torch.stack((x0 * c - x1 * s, x0 * s + x1 * c), dim=-1).flatten(-2).type_as(x)


class FeedForward(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.gate_proj = nn.Linear(cfg["emb_dim"], cfg["hidden_dim"], bias=False)
        self.up_proj = nn.Linear(cfg["emb_dim"], cfg["hidden_dim"], bias=False)
        self.down_proj = nn.Linear(cfg["hidden_dim"], cfg["emb_dim"], bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class GroupedQueryAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.n_heads, self.n_kv = cfg["n_heads"], cfg["n_kv_groups"]
        self.head_dim = cfg["emb_dim"] // cfg["n_heads"]
        self.q_proj = nn.Linear(cfg["emb_dim"], self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg["emb_dim"], self.n_kv * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg["emb_dim"], self.n_kv * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, cfg["emb_dim"], bias=False)

    def forward(self, x, cos, sin):
        B, T, _ = x.shape
        q = apply_rope(self.q_proj(x).view(B, T, self.n_heads, self.head_dim), cos, sin)
        k = apply_rope(self.k_proj(x).view(B, T, self.n_kv, self.head_dim), cos, sin)
        v = self.v_proj(x).view(B, T, self.n_kv, self.head_dim)
        r = self.n_heads // self.n_kv
        q, k, v = (t.transpose(1, 2) for t in (q, k.repeat_interleave(r, 2), v.repeat_interleave(r, 2)))
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o_proj(out.transpose(1, 2).reshape(B, T, -1))


class MemCtx:
    def __init__(self, anchor, feat, mem, donor, mem_grad, write):
        self.anchor, self.feat, self.mem, self.donor = anchor, feat, mem, donor
        self.mem_grad, self.write = mem_grad, write
        self.rows = torch.arange(anchor.size(0), device=anchor.device)
        self.slots, self.pulls, self.match = [], [], None


class MemoryLevel(nn.Module):
    def __init__(self, cfg, n_nodes, n_parents, leaf):
        super().__init__()
        d, dk, hq = cfg["emb_dim"], cfg["mem_key_dim"], cfg["mem_query_hidden"]
        self.leaf, self.n_nodes = leaf, n_nodes
        self.query = nn.Sequential(nn.Linear(d + cfg["lex_dim"], hq, bias=False), nn.SiLU(), nn.Linear(hq, dk, bias=False))
        self.key_proj = nn.Linear(d, dk, bias=False)
        self.values = nn.Embedding(n_nodes, d, sparse=True)
        self.read = nn.Linear(d, d, bias=False)
        self.gain = nn.Parameter(torch.tensor(5.0))
        self.thresh = nn.Parameter(torch.tensor(0.0))
        self.register_buffer("kids", torch.full((n_parents, 1), -1, dtype=torch.long))
        self.register_buffer("count", torch.zeros(n_parents, dtype=torch.long))
        if leaf:
            self.register_buffer("alive", torch.zeros(n_nodes, dtype=torch.bool))
            self.register_buffer("written", torch.zeros(n_nodes, dtype=torch.bool))
            self.register_buffer("parent", torch.zeros(n_nodes, dtype=torch.long))
            self.free, self.n_used = torch.empty(0, dtype=torch.long), 0
        else:
            self.register_buffer("centroids", torch.zeros(n_nodes, dk))
            self.register_buffer("seeded", torch.zeros((), dtype=torch.bool))

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        saved = state_dict.get(prefix + "kids")
        if saved is not None and saved.shape != self.kids.shape:
            self.kids = torch.empty_like(saved)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    @torch.no_grad()
    def set_children(self, parents, kids):
        count = torch.bincount(parents, minlength=self.kids.size(0))
        table = torch.full((count.numel(), int(count.max()) + 8), -1, dtype=torch.long, device=parents.device)
        table[parents, rank_in_group(parents)] = kids
        self.kids, self.count = table, count
        if self.leaf:
            self.parent[kids] = parents

    @torch.no_grad()
    def attach(self, parents, new):
        pos = self.count[parents] + rank_in_group(parents)
        need = int(pos.max()) + 1
        if need > self.kids.size(1):
            self.kids = F.pad(self.kids, (0, need - self.kids.size(1) + 8), value=-1)
        self.kids[parents, pos] = new
        self.count.index_add_(0, parents, torch.ones_like(parents))
        self.parent[new] = parents

    @torch.no_grad()
    def keys_of(self, ids, chunk=8192):
        w, p = self.values.weight, self.key_proj.weight.float()
        return torch.cat([F.normalize(F.linear(w[ids[i : i + chunk]].float(), p), dim=-1) for i in range(0, ids.numel(), chunk)])

    @torch.no_grad()
    def begin_epoch(self):
        self.written.zero_()
        self.free, self.n_used = (~self.alive).nonzero(as_tuple=True)[0], 0

    @torch.no_grad()
    def pick(self, q, parent):
        cand = self.kids[parent]
        keys = F.normalize(F.linear(self.values(cand.clamp(min=0)).float(), self.key_proj.weight.float()), dim=-1)
        score = torch.einsum("bd,bwd->bw", q.float(), keys).masked_fill(cand < 0, -2.0)
        return cand.gather(1, score.argmax(-1, keepdim=True)).squeeze(1)

    @torch.no_grad()
    def claim(self, chosen, parent):
        clash = (self.written[chosen] | (rank_in_group(chosen) > 0)).nonzero(as_tuple=True)[0]
        take = min(clash.numel(), self.free.numel() - self.n_used)
        if take > 0:
            rows = clash[:take]
            new = self.free[self.n_used : self.n_used + take]
            self.n_used += take
            w = self.values.weight.data
            w[new] = w[chosen[rows]]
            self.alive[new] = True
            self.attach(parent[rows], new)
            chosen = chosen.clone()
            chosen[rows] = new
        self.written[chosen] = True
        return chosen

    def forward(self, h, ctx, parent):
        B, T, _ = h.shape
        dev = h.device
        if parent is None:
            parent = torch.zeros(B, dtype=torch.long, device=dev)
        if ctx.mem == "null":
            ctx.slots.append(torch.zeros(B, dtype=torch.long, device=dev))
            ctx.match = torch.zeros(B, device=dev)
            return torch.zeros_like(h), parent
        with torch.autocast(device_type=dev.type, enabled=False):
            with contextlib.nullcontext() if ctx.mem_grad != "none" else torch.no_grad():
                q = F.normalize(self.query(torch.cat([h[ctx.rows, ctx.anchor].float(), ctx.feat], -1)), dim=-1)
                chosen = self.pick(q.detach(), parent)
                if ctx.write and self.leaf:
                    chosen = self.claim(chosen, parent)
                v = self.values(chosen)
                if ctx.mem_grad != "all":
                    v = v.detach()
                k = F.normalize(F.linear(v, self.key_proj.weight), dim=-1)
                cos = (q * k).sum(-1)
                pull = (1 - (q.detach() * k).sum(-1)).mean()
                match = torch.sigmoid(self.gain * (cos - self.thresh))
                mem = v * match[:, None]
        if ctx.mem == "swap":
            mem = mem[ctx.donor]
        ctx.slots.append(chosen)
        ctx.pulls.append(pull)
        ctx.match = match
        after = torch.arange(T, device=dev)[None, :] >= ctx.anchor[:, None]
        out = after[..., None].type_as(h) * self.read(mem.type_as(h))[:, None, :]
        return out, chosen


class TransformerBlock(nn.Module):
    def __init__(self, cfg, memory=None):
        super().__init__()
        self.input_layernorm = RMSNorm(cfg["emb_dim"], cfg["norm_eps"])
        self.self_attn = GroupedQueryAttention(cfg)
        self.post_attention_layernorm = RMSNorm(cfg["emb_dim"], cfg["norm_eps"])
        self.mlp = FeedForward(cfg) if memory is None else None
        self.memory = memory

    def forward(self, x, cos, sin, ctx, state):
        x = x + self.self_attn(self.input_layernorm(x), cos, sin)
        h = self.post_attention_layernorm(x)
        if self.memory is None:
            out = self.mlp(h)
        else:
            out, state = self.memory(h, ctx, state)
        return x + out, state


class Llama3Model(nn.Module):
    def __init__(self, vocab_size, n_facts, cfg=CONFIG):
        super().__init__()
        self.cfg = cfg
        layers, ks = cfg["mem_layers"], cfg["mem_clusters"]
        assert len(layers) == len(ks) + 1 and layers == sorted(layers), "one cluster factor per non-leaf memory layer"
        sizes = [math.prod(ks[: i + 1]) for i in range(len(ks))]
        self.capacity = 2 * n_facts + 1024
        memories = {
            layer: MemoryLevel(cfg, self.capacity if i == len(ks) else sizes[i], 1 if i == 0 else sizes[i - 1], i == len(ks))
            for i, layer in enumerate(layers)
        }
        self.mem_states = [layer + 1 for layer in layers]
        self.embed_tokens = nn.Embedding(vocab_size, cfg["emb_dim"])
        self.layers = nn.ModuleList(TransformerBlock(cfg, memories.get(i)) for i in range(cfg["n_layers"]))
        self.memory_levels = [self.layers[layer].memory for layer in layers]
        self.memory_levels[-1].alive[:n_facts] = True
        self.norm = RMSNorm(cfg["emb_dim"], cfg["norm_eps"])
        self.lm_head = nn.Linear(cfg["emb_dim"], vocab_size, bias=False)
        self.lm_head.weight = self.embed_tokens.weight
        self.register_buffer("lex_proj", torch.zeros(vocab_size, cfg["lex_dim"]))
        self.register_buffer("lex_idf", torch.zeros(vocab_size))
        self.register_buffer("lex_tail", torch.zeros((), dtype=torch.long))
        cos, sin = precompute_rope(
            cfg["emb_dim"] // cfg["n_heads"], cfg["rope_base"], cfg["context_length"], cfg["rope_freq"]
        )
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    @torch.no_grad()
    def set_lexicon(self, proj, idf, tail):
        self.lex_proj.copy_(torch.from_numpy(proj))
        self.lex_idf.copy_(torch.from_numpy(idf))
        self.lex_tail.fill_(tail)

    @torch.no_grad()
    def question_feature(self, tokens, span):
        T = tokens.size(1)
        pos = torch.arange(T, device=tokens.device)[None, :]
        inside = (pos >= span[:, :1]) & (pos < span[:, 1:2] - self.lex_tail)
        weight = self.lex_idf[tokens] * inside
        return F.normalize((self.lex_proj[tokens] * weight[..., None]).sum(1), dim=-1)

    @torch.no_grad()
    def rebuild_tables(self):
        ks, leaf = self.cfg["mem_clusters"], self.memory_levels[-1]
        ids = leaf.alive.nonzero(as_tuple=True)[0]
        nodes = leaf.parent[ids]
        leaf.set_children(nodes, ids)
        for lvl in range(len(ks) - 1, -1, -1):
            nodes = nodes.unique()
            parents = nodes // ks[lvl]
            self.memory_levels[lvl].set_children(parents, nodes)
            nodes = parents

    @torch.no_grad()
    def recluster(self):
        ks, rate, leaf = self.cfg["mem_clusters"], self.cfg["mem_refresh"], self.memory_levels[-1]
        ids = leaf.alive.nonzero(as_tuple=True)[0]
        keys, leaf_values = leaf.keys_of(ids), leaf.values.weight.data[ids]
        path = torch.zeros_like(ids)
        for lvl, K in enumerate(ks):
            level = self.memory_levels[lvl]
            assign = torch.zeros_like(ids)
            for p in path.unique().tolist():
                members = (path == p).nonzero(as_tuple=True)[0]
                k = min(K, members.numel())
                init = level.centroids[p * K : p * K + k]
                init = init if bool(level.seeded) and bool((init.abs().sum(-1) > 0).all()) else None
                a, c = spherical_kmeans(keys[members], k, init)
                assign[members] = a
                level.centroids[p * K : p * K + k] = c
            path = path * K + assign
            level.seeded.fill_(True)
            count = torch.bincount(path, minlength=level.n_nodes)
            live = count > 0
            mean = torch.zeros(level.n_nodes, leaf_values.size(1), device=ids.device).index_add_(0, path, leaf_values)
            w = level.values.weight.data
            w[live] = torch.lerp(w[live], mean[live] / count[live, None], rate)
        leaf.parent[ids] = path
        leaf.begin_epoch()
        self.rebuild_tables()

    @torch.no_grad()
    def prune(self):
        leaf = self.memory_levels[-1]
        if leaf.written.any():
            leaf.alive &= leaf.written
            self.rebuild_tables()
        return ~leaf.alive

    def memory_report(self):
        parts = []
        for lvl, m in enumerate(self.memory_levels[:-1]):
            parts.append(f"L{lvl} {int(m.count.sum())}/{m.n_nodes} nodes, max {int(m.count.max())}/parent")
        leaf = self.memory_levels[-1]
        parts.append(f"leaves {int(leaf.alive.sum())}/{leaf.n_nodes}, max {int(leaf.count.max())}/parent")
        return " | ".join(parts)

    def forward(self, tokens, span, mem="on", donor=None, mem_grad="all", collect=False, write=False):
        B, T = tokens.shape
        anchor = span[:, 1]
        if mem == "swap" and donor is None:
            donor = (torch.arange(B, device=tokens.device) + 1) % B
        ctx = MemCtx(anchor, self.question_feature(tokens, span), mem, donor, mem_grad, write)
        x, state = self.embed_tokens(tokens), None
        states = [x[ctx.rows, anchor]]
        for layer in self.layers:
            x, state = layer(x, self.cos[:T], self.sin[:T], ctx, state)
            states.append(x[ctx.rows, anchor])
        h = self.norm(x)
        if not collect:
            return h
        pull = torch.stack(ctx.pulls).mean() if ctx.pulls else h.new_zeros(())
        return h, {"states": torch.stack(states), "slots": ctx.slots, "match": ctx.match, "pull": pull}


class StatNet(nn.Module):
    def __init__(self, d, hidden):
        super().__init__()
        self.h_in, self.z_in = nn.Linear(d, hidden), nn.Linear(d, hidden, bias=False)
        self.body = nn.Sequential(
            nn.ELU(), nn.Linear(hidden, hidden), nn.ELU(), nn.Linear(hidden, hidden), nn.ELU(), nn.Linear(hidden, 1)
        )

    def forward(self, h, z):
        return self.body(self.h_in(h)[:, None] + self.z_in(z)[None]).squeeze(-1)


class MINE(nn.Module):
    def __init__(self, n_states, d, hidden, decay=0.99):
        super().__init__()
        self.nets = nn.ModuleList(StatNet(d, hidden) for _ in range(n_states))
        self.decay, self.log_ema = decay, {}

    @contextlib.contextmanager
    def frozen(self):
        self.requires_grad_(False)
        try:
            yield
        finally:
            self.requires_grad_(True)

    def estimate(self, states, z, same, tag=None, update=False):
        S, B, _ = states.shape
        h = states * torch.rsqrt(states.pow(2).mean(-1, keepdim=True) + 1e-6)
        z = z * torch.rsqrt(z.pow(2).mean(-1, keepdim=True) + 1e-6)
        keep = ~same | torch.eye(B, dtype=torch.bool, device=z.device)
        log_n = keep.sum().float().log()
        out = []
        for l, net in enumerate(self.nets):
            T = net(h[l], z)
            joint = T.diagonal().mean()
            log_marg = T.masked_fill(~keep, float("-inf")).flatten().logsumexp(0) - log_n
            value = joint - log_marg
            if tag is not None:
                key, cur = (tag, l), log_marg.detach()
                if update:
                    prev = self.log_ema.get(key)
                    self.log_ema[key] = cur if prev is None else torch.logaddexp(
                        prev + math.log(self.decay), cur + math.log(1 - self.decay)
                    )
                ema = self.log_ema.get(key, cur)
                corrected = joint - torch.exp(log_marg - ema)
                value = corrected + (value - corrected).detach()
            out.append(value)
        return torch.stack(out)