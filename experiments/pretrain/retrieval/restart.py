"""The one allowed fix: dead-slot restart (VQ-codebook reset) for RetrMemory.

Diagnosis (step 500 of retr_C_gated): at the answer position the layer-4 query is ~97 % template/attribute
and ~1-2 % person, and the random N(0,1) keys sit far from that manifold, so every person's query picks the
same top-1 slot in every head; the memory only learns the attribute prior. Fix: keep a usage count of the
slots read at fact-predicting positions; every `every` steps (until `until` of training) re-seed the key of
every slot that was never read in that window with a recent query (from a fact-predicting position), and
zero that slot's Adam moments. Keys placed on the query manifold are then ranked by the residual
(person-dependent) part of the query, so different people can land on different slots.
"""
import json, os
import torch


class Restarter:
    def __init__(self, model, every=50, until=0.66, rows=8, noise=0.05, log=None):
        self.m, self.every, self.until, self.rows, self.noise = model, every, until, rows, noise
        r = model.r
        self.use = torch.zeros(r.slots, dtype=torch.long, device=next(model.parameters()).device)
        self.res = []      # recent queries [n, dk]
        self.log = log
        self.opt = None

    @torch.no_grad()
    def queries(self, tok, tag, ent):
        """tok/tag/ent: [R, L] numpy (synthetic rows). -> queries at positions whose next token is a fact token, [n,H,dk]"""
        m = self.m; dev = self.use.device
        x = torch.from_numpy(tok[:, :-1].astype("int64")).to(dev)
        nxt = torch.from_numpy(tag[:, 1:].astype("int64")).to(dev) == 2
        gate = torch.from_numpy(ent[:, :-1].astype("int64")).to(dev) >= 0
        T = x.shape[1]
        with torch.autocast("cuda", torch.bfloat16, enabled=dev.type == "cuda"):
            h = m.emb(x)
            for i, b in enumerate(m.blocks):
                if i == m.c.mem_layer:
                    break
                h = b(h, m.cos[:T], m.sin[:T])
            q = m.memory.query(h)
        return q[nxt & gate]

    @torch.no_grad()
    def observe(self, tok, tag, ent):
        q = self.queries(tok[: self.rows], tag[: self.rows], ent[: self.rows])
        if q.shape[0] == 0:
            return
        idx = self.m.memory.search(q[:, None])                     # [n,1,H,k]
        self.use += torch.bincount(idx.flatten(), minlength=self.use.numel())
        self.res.append(q.flatten(0, 1)[torch.randperm(q.shape[0] * q.shape[1], device=q.device)[:4096]].float())
        self.res = self.res[-self.every:]

    @torch.no_grad()
    def restart(self, step):
        dead = (self.use == 0).nonzero().squeeze(1)
        n = int(dead.numel())
        if n and self.res:
            pool = torch.cat(self.res)
            pick = pool[torch.randint(0, pool.shape[0], (n,), device=pool.device)]
            K = self.m.memory.keys
            K.data[dead] = (pick + self.noise * torch.randn_like(pick)).to(K.dtype)
            st = self.opt.state.get(K, {}) if self.opt is not None else {}
            for k in ("exp_avg", "exp_avg_sq"):
                if k in st:
                    st[k][dead] = 0
        rec = {"step": step, "dead_reset": n, "live": int((self.use > 0).sum()), "max_use_frac": float(self.use.max() / max(1, self.use.sum()))}
        if self.log:
            with open(self.log, "a") as f:
                f.write(json.dumps(rec) + "\n")
        print("RESTART", json.dumps(rec), flush=True)
        self.use.zero_(); self.res = []
