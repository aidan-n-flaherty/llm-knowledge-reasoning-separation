"""GPU part of the token-labelling pilot.  Run build_docs.py first.

Stage 1 (base model):
  1. Rebuild pilot 2's ablation subspaces exactly as experiments/reasoning_direction/extract_v2.py --fast does
     (attribution eigenvectors on <=100 FIT items per domain, layers at 1/3, 1/2, 2/3 depth; 'orth:fact' =
     fact attribution after projecting out the top-32 directions of add / mul / nonce lookup; 'orth:ctx_nonce'
     = nonce-lookup attribution after projecting out fact + taxonomy directions).
  2. For every token of every doc: log p under the clean model, under rank-11 removal (all 3 layers at once)
     of orth:fact / attr:fact / orth:ctx_nonce / attr:arith_add / random; log p with only the current sentence
     as context; log p after a bare newline (context-free prior). Residuals at a few layers for probes.
Stage 2 (--finetune): fine-tune the MLPs on bios of the first half of the people ("learn"), rebuild the
  subspaces on the tuned model, and repeat step 2 on the mixed docs.
Hard VRAM cap via torch.cuda.set_per_process_memory_fraction(--vram_gb).
Usage: python run.py --model Qwen/Qwen3.5-0.8B-Base --finetune
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import numpy as np  # noqa: E402
import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
RD = ROOT / "experiments/reasoning_direction"
sys.path.insert(0, str(ROOT))
from krs.data import generate as G  # noqa: E402  (read-only use)

RANK = 11
ABL = ["orth:fact", "attr:fact", "orth:ctx_nonce", "attr:arith_add", "random_0"]
LABELS = None
t0 = time.time()


def log(*a):
    print(f"[{time.time()-t0:5.0f}s]", *a, flush=True)


def toks_in(offs, start, end):
    return [i for i, (a, b) in enumerate(offs) if a < end and b > start and b > a]


# ------------------------------------------------------------------ subspaces (copied from extract_v2.py --fast)
def build_subspaces(model, tok, dev, abl_layers, n_fit=100):
    rows = json.loads((RD / "prompts_v2.json").read_text())
    for r in rows:
        e = tok(r["text"], return_offsets_mapping=True)
        r["ids"] = e["input_ids"]
        r["ans_toks"] = toks_in(e["offset_mapping"], *r["ans_span"])
    d = model.config.get_text_config().hidden_size
    L = len(model.model.layers)

    def batches(idx, bs):
        idx = sorted(idx, key=lambda i: len(rows[i]["ids"]))
        for b in range(0, len(idx), bs):
            yield idx[b:b + bs]

    def collate(bi):
        T = max(len(rows[i]["ids"]) for i in bi)
        ids = torch.full((len(bi), T), tok.pad_token_id or 0, dtype=torch.long)
        am = torch.zeros(len(bi), T, dtype=torch.long)
        for j, i in enumerate(bi):
            n = len(rows[i]["ids"]); ids[j, :n] = torch.tensor(rows[i]["ids"]); am[j, :n] = 1
        return ids.to(dev), am.to(dev)

    def row_logps(H, ids, bi):
        jj, tt, rr = [], [], []
        for j, i in enumerate(bi):
            for t in rows[i]["ans_toks"]:
                jj.append(j); tt.append(t); rr.append(j)
        jj, tt = torch.tensor(jj, device=dev), torch.tensor(tt, device=dev)
        lp = model.lm_head(H[jj, tt - 1]).float().log_softmax(-1)
        v = lp.gather(1, ids[jj, tt][:, None])[:, 0]
        return torch.zeros(len(bi), device=dev).index_add(0, torch.tensor(rr, device=dev), v)

    # mean residual over all prompt tokens
    tot, ntok = {l: torch.zeros(d, device=dev, dtype=torch.float64) for l in abl_layers}, 0
    with torch.no_grad():
        for bi in batches(range(len(rows)), 48):
            ids, am = collate(bi)
            o = model.model(input_ids=ids, attention_mask=am, output_hidden_states=True)
            m = am.bool()
            for l in abl_layers:
                tot[l] += o.hidden_states[l][m].double().sum(0)
            ntok += m.sum().item()
    mu = {l: (tot[l] / ntok).float() for l in abl_layers}
    # same split as extract_v2.py (seed 0, ctx_conflict story only, fit = min(100, 40%))
    rng = np.random.default_rng(0)
    pair = {}
    for i, r in enumerate(rows):
        if r["dom"] == "ctx_conflict" and not r["sub"].startswith("story|"):
            continue
        pair.setdefault((r["dom"], r["iid"]), {})[r["cond"]] = i
    EVAL = ["fact", "taxonomy", "defin", "arith_mul", "arith_add", "ctx_nonce", "ctx_conflict", "syllog_ctrl", "common", "syllog_v1"]
    ATTR = EVAL[:8]
    fit = {}
    for dm in EVAL:
        keys = sorted(k for k in pair if k[0] == dm)
        keys = [keys[j] for j in rng.permutation(len(keys))]
        nf = min(n_fit, int(0.4 * len(keys))) if dm in ATTR else 0
        fit[dm] = [pair[k] for k in keys[:nf]]
    fit_iids = sorted({rows[p["true"]]["iid"] for dm in fit for p in fit[dm]})
    emb = model.get_input_embeddings()
    sub, Sn = {}, {}
    for l in abl_layers:
        g = torch.Generator().manual_seed(l)
        sub[("random_0", l)] = torch.linalg.qr(torch.randn(d, 64, generator=g))[0].T.contiguous()
    for dm in ["fact", "taxonomy", "arith_mul", "arith_add", "ctx_nonce"]:
        msum = 0.0
        M = {l: torch.zeros(d, d, device=dev) for l in abl_layers}
        idx = [i for p in fit[dm] for i in (p["true"], p["false"])]
        mate = {}
        for p in fit[dm]:
            mate[p["true"]], mate[p["false"]] = 1.0, -1.0
        for bi in batches(idx, 8):
            ids, am = collate(bi)
            x = emb(ids).detach().requires_grad_(True)
            o = model.model(inputs_embeds=x, attention_mask=am, output_hidden_states=True)
            hs = [o.hidden_states[l] for l in abl_layers]
            for h in hs:
                h.retain_grad()
            obj = (row_logps(o.last_hidden_state, ids, bi) * torch.tensor([mate[i] for i in bi], device=dev)).sum()
            obj.backward()
            msum += obj.item()
            mk = am.unsqueeze(-1).float()
            for l, h in zip(abl_layers, hs):
                X = (h.detach().float() - mu[l]) * mk
                M[l] += torch.einsum("btd,bte->de", X, h.grad.float() * mk)
            del o, hs, obj, x
        for l in abl_layers:
            S = (M[l] + M[l].T).double() / 2
            V = torch.linalg.eigh(S)[1]
            sub[(f"attr:{dm}", l)] = V[:, -64:].flip(1).T.float().cpu()
            Sn[(dm, l)] = (S / len(fit[dm]) / max(msum / len(fit[dm]), 1.0)).float().cpu()
        del M
        torch.cuda.empty_cache()
        log(f"attr {dm} done, peak {torch.cuda.max_memory_allocated()/2**30:.1f} GB")
    for l in abl_layers:
        for nm, tgt, other in (("orth:fact", "fact", ["arith_add", "arith_mul", "ctx_nonce"]), ("orth:ctx_nonce", "ctx_nonce", ["fact", "taxonomy"])):
            U = []
            for x in other:
                ev_, V = torch.linalg.eigh(Sn[(x, l)].double())
                U.append(V[:, torch.argsort(ev_.abs(), descending=True)[:32]])
            U = torch.linalg.qr(torch.cat(U, 1))[0]
            P = torch.eye(d, dtype=torch.float64) - U @ U.T
            A = P @ Sn[(tgt, l)].double() @ P
            sub[(nm, l)] = torch.linalg.eigh((A + A.T) / 2)[1][:, -64:].flip(1).T.float()
    return sub, mu, fit_iids


# ------------------------------------------------------------------ docs
def tokenize_docs(tok, docs):
    """per doc: ids, label per token, group per token, sentence index per token, first-token-of-span flag"""
    lab_id = {l: i for i, l in enumerate(LABELS)}
    out = []
    for d in docs:
        ids, lab, grp, sid, first, cap = [], [], [], [], [], []
        for si, sent in enumerate(d["sents"]):
            text = "".join(t for t, _, _ in sent)
            if si:
                text = " " + text
            e = tok(text, return_offsets_mapping=True, add_special_tokens=False)
            # char -> piece
            bounds, c = [], 1 if si else 0
            for t, l, g in sent:
                bounds.append((c, c + len(t), l, g)); c += len(t)
            seen = set()
            for tid, (a, b) in zip(e["input_ids"], e["offset_mapping"]):
                mid = (a, b)
                L_, g_ = "OTHER", sent[0][2]
                for (s0, s1, l, g) in bounds:
                    if l != "OTHER" and a < s1 and b > s0 and b > a:
                        L_, g_ = l, g
                        break
                else:
                    for (s0, s1, l, g) in bounds:
                        if s0 <= a < s1:
                            g_ = g
                            break
                key = (L_, g_, si)
                first.append(int(L_ != "OTHER" and key not in seen))
                if L_ != "OTHER":
                    seen.add(key)
                ids.append(tid); lab.append(lab_id[L_]); grp.append(g_); sid.append(si)
                s = text[a:b].strip()
                cap.append(int(bool(s) and (s[0].isupper() or s[0].isdigit())))
                del mid
        out.append(dict(ids=ids, lab=lab, grp=grp, sid=sid, first=first, cap=cap))
    return out


def make_hook(st):
    def hook(mod, inp, outp):
        h = outp[0] if isinstance(outp, tuple) else outp
        if st.get("Q") is None:
            return outp
        hf = h.float()
        c = (hf - st["mu"]) @ st["Q"].T
        h2 = (hf - c @ st["Q"]).to(h.dtype)
        return (h2,) + tuple(outp[1:]) if isinstance(outp, tuple) else h2
    return hook


@torch.no_grad()
def token_logps(model, tok, seqs, dev, bs=16, hidden_layers=None, prefix=None):
    """seqs: list of id lists. returns list of arrays lp[t] = log p(ids[t] | ids[<t]) (lp[0] uses `prefix`)."""
    pre = prefix or []
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    lps, hids = [None] * len(seqs), [None] * len(seqs)
    for b in range(0, len(order), bs):
        bi = order[b:b + bs]
        T = max(len(seqs[i]) for i in bi) + len(pre)
        ids = torch.full((len(bi), T), tok.pad_token_id or 0, dtype=torch.long)
        am = torch.zeros(len(bi), T, dtype=torch.long)
        for j, i in enumerate(bi):
            s = pre + seqs[i]; ids[j, :len(s)] = torch.tensor(s); am[j, :len(s)] = 1
        ids, am = ids.to(dev), am.to(dev)
        o = model.model(input_ids=ids, attention_mask=am, output_hidden_states=hidden_layers is not None)
        H = o.last_hidden_state
        for j, i in enumerate(bi):
            n = len(seqs[i]); p0 = len(pre)
            # position p predicts p+1; we need predictions for tokens p0..p0+n-1, from positions p0-1..p0+n-2
            if p0 == 0:
                lp = torch.full((n,), float("nan"))
                lg = model.lm_head(H[j, :n - 1]).float().log_softmax(-1)
                lp[1:] = lg.gather(1, ids[j, 1:n, None])[:, 0].cpu()
            else:
                lg = model.lm_head(H[j, p0 - 1:p0 + n - 1]).float().log_softmax(-1)
                lp = lg.gather(1, ids[j, p0:p0 + n, None])[:, 0].cpu()
            lps[i] = lp.numpy()
            if hidden_layers is not None:
                hids[i] = torch.stack([o.hidden_states[l][j, p0:p0 + n] for l in hidden_layers], 0).half().cpu().numpy()
        del o, H
    return lps, hids


def measure(model, tok, dev, tdocs, sub, mu, abl_layers, hidden_layers, tag, abl=None):
    layers = model.model.layers
    seqs = [d["ids"] for d in tdocs]
    nl = tok("\n", add_special_tokens=False)["input_ids"]
    res = {}
    lp, hid = token_logps(model, tok, seqs, dev, hidden_layers=hidden_layers, prefix=nl)
    res["lp_clean"] = lp
    log(f"{tag}: clean done")
    sts = [dict(mu=mu[l].to(dev)) for l in abl_layers]
    hks = [layers[l - 1].register_forward_hook(make_hook(st)) for l, st in zip(abl_layers, sts)]
    for nm in (abl or ABL):
        for l, st in zip(abl_layers, sts):
            st["Q"] = sub[(nm, l)][:RANK].to(dev)
        res["lp_" + nm] = token_logps(model, tok, seqs, dev, prefix=nl)[0]
        log(f"{tag}: ablation {nm} done")
    for st in sts:
        st["Q"] = None
    for hk in hks:
        hk.remove()
    # sentence-only context
    sent_seqs, where = [], []
    for di, d in enumerate(tdocs):
        sid = np.array(d["sid"])
        for s in np.unique(sid):
            ix = np.where(sid == s)[0]
            sent_seqs.append([d["ids"][i] for i in ix]); where.append((di, ix))
    slp = token_logps(model, tok, sent_seqs, dev, bs=64, prefix=nl)[0]
    lp_sent = [np.zeros(len(d["ids"])) for d in tdocs]
    for (di, ix), v in zip(where, slp):
        lp_sent[di][ix] = v
    res["lp_sent"] = lp_sent
    # context-free prior: p(token | "\n")
    with torch.no_grad():
        prior = model(input_ids=torch.tensor([nl], device=dev)).logits[0, -1].float().log_softmax(-1).cpu().numpy()
    res["lp_null"] = [prior[np.array(d["ids"])] for d in tdocs]
    log(f"{tag}: sentence/null done")
    return res, hid


def finetune(model, tok, dev, people, steps, bs, lr, variants=20, seed=0, replay_frac=0.5):
    rng = random.Random(seed + 1)
    bios = ["".join(t for t, _ in G.bio_segments(p, rng)) for p in people for _ in range(variants)]
    for p in model.parameters():
        p.requires_grad_(False)
    params = []
    for layer in model.model.layers:
        for p in layer.mlp.parameters():
            p.requires_grad_(True); params.append(p)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    model.train()
    replay = []
    if replay_frac > 0:  # generic text so the tuned model does not collapse onto bio style
        from datasets import load_dataset
        wt = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train[:200000]")
        replay = [t.strip()[:600] for t in wt["text"] if len(t) > 300 and not t.strip().startswith("=")][:20000]
    nr = int(round(bs * replay_frac))
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    log(f"finetune: {sum(p.numel() for p in params)/1e6:.0f}M MLP params, {len(bios)} bios, {steps} steps x {bs}")
    for s in range(steps):
        batch = rng.sample(bios, bs - nr) + (rng.sample(replay, nr) if nr else [])
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=128).to(dev)
        labels = enc["input_ids"].masked_fill(enc["attention_mask"] == 0, -100)
        loss = model(**enc, labels=labels).loss
        loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
        for g in opt.param_groups:
            g["lr"] = lr * min(1, (s + 1) / 20)
        if s % 50 == 0 or s == steps - 1:
            log(f"  step {s} loss {loss.item():.3f} peak {torch.cuda.max_memory_allocated()/2**30:.1f} GB")
    model.gradient_checkpointing_disable()
    model.eval()
    del opt
    for p in params:
        p.requires_grad_(False); p.grad = None
    torch.cuda.empty_cache()


def main():
    global LABELS
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-0.8B-Base")
    ap.add_argument("--vram_gb", type=float, default=12.0)
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--finetune", action="store_true")
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--smoke", type=int, default=0)
    ap.add_argument("--replay", type=float, default=0.5)
    args = ap.parse_args()
    dev = "cuda"
    torch.cuda.set_per_process_memory_fraction(args.vram_gb * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    tag = args.model.split("/")[-1]
    out = HERE / "results" / tag
    out.mkdir(parents=True, exist_ok=True)
    cache = HERE / "cache"; cache.mkdir(exist_ok=True)
    D = json.loads((HERE / "docs.json").read_text())
    LABELS = D["labels"]
    docs = D["docs"]
    if args.smoke:
        docs = docs[:args.smoke] + [d for d in docs if d["kind"] != "mixed"][:4]
    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16 if args.bf16 else torch.float32).to(dev).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    L = len(model.model.layers)
    abl_layers = sorted(set(max(1, round(L * f)) for f in (1 / 3, 1 / 2, 2 / 3)))
    hidden_layers = sorted(set([round(L * f) for f in (1 / 4, 1 / 2, 3 / 4)]))
    tdocs = tokenize_docs(tok, docs)
    log(f"L={L} abl={abl_layers} hid={hidden_layers}; {len(tdocs)} docs, {sum(len(d['ids']) for d in tdocs)} tokens")

    sub, mu, fit_iids = build_subspaces(model, tok, dev, abl_layers)
    res, hid = measure(model, tok, dev, tdocs, sub, mu, abl_layers, hidden_layers, "base")
    meta = dict(model=args.model, L=L, abl_layers=abl_layers, hidden_layers=hidden_layers, rank=RANK, abl=ABL,
                fit_iids=fit_iids, labels=LABELS, kinds=[d["kind"] for d in docs],
                learn=[d.get("learn", -1) for d in docs], person=[d.get("person", -1) for d in docs])
    torch.save(dict(meta=meta, tdocs=tdocs, res=res), out / "tokens_base.pt")
    torch.save(dict(hid=hid), cache / f"{tag}_hid_base.pt")
    log("stage 1 saved")

    if args.finetune:
        people = D["people"][:D["n_people"] // 2]
        finetune(model, tok, dev, people, args.steps, args.bs, args.lr, replay_frac=args.replay)
        mix = [i for i, d in enumerate(docs) if d["kind"] == "mixed"]
        sub2, mu2, _ = build_subspaces(model, tok, dev, abl_layers)
        res2, hid2 = measure(model, tok, dev, [tdocs[i] for i in mix], sub2, mu2, abl_layers, hidden_layers, "tuned")
        # also: base-model subspaces applied to the tuned model (does the old fact subspace cover new facts?)
        res3, _ = measure(model, tok, dev, [tdocs[i] for i in mix], sub, mu, abl_layers, None, "tuned+basesub",
                          abl=["orth:fact", "random_0"])
        res2["lp_orth:fact@basesub"] = res3["lp_orth:fact"]
        res2["lp_random_0@basesub"] = res3["lp_random_0"]
        torch.save(dict(meta=meta, idx=mix, res=res2), out / "tokens_tuned.pt")
        torch.save(dict(hid=hid2, idx=mix), cache / f"{tag}_hid_tuned.pt")
        log("stage 2 saved")
    log("all done")


if __name__ == "__main__":
    main()
