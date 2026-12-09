"""GPU part of the follow-up (v2). Run prompts_v2.py first.

A. Answer-token residual stream (all layers) + log p(answer) for every row of prompts_v2.json
   -> cache/<tag>_v2.pt  (probe analyses for the syllogism control and the counterfactual crossover)
B. Double-dissociation ablation sweep. Per domain D, items are split into a FIT part (<=100 items)
   and a held-out EVAL part (<=200 items). Subspaces, all fitted on FIT items only, nested over rank:
     known_entity  top-k right singular vectors of (h_subj[fact true] - h_subj[fact fictional])
     attr:<D>      the rank-k subspace whose mean-projection removal most reduces D's margin to
                   first order: top eigenvectors of sym(sum_t (h_t - mu) g_t^T), g = d margin / d h_t,
                   summed over all positions of D's true and false texts (same recipe for every domain)
     random_s      random orthonormal (2 seeds)
   Each (layer, subspace, rank) is mean-projected out at all positions of one layer; margin
   log p(true ans) - log p(false ans) is measured on every EVAL item of every domain.
   -> results/<tag>/ablation_v2.npz
Usage: python extract_v2.py --model Qwen/Qwen3.5-0.8B-Base
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import numpy as np  # noqa: E402
import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).parent
ATTR_DOMS = ["fact", "taxonomy", "defin", "arith_mul", "arith_add", "ctx_nonce", "ctx_conflict", "syllog_ctrl"]
EVAL_DOMS = ATTR_DOMS + ["common", "syllog_v1"]
RANKS = [1, 4, 11, 32, 64]


def toks_in(offs, start, end):
    return [i for i, (a, b) in enumerate(offs) if a < end and b > start and b > a]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-0.8B-Base")
    ap.add_argument("--bs", type=int, default=48)
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--n_fit", type=int, default=100)
    ap.add_argument("--n_eval", type=int, default=200)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--fast", action="store_true", help="3 layers (1/3,1/2,2/3 depth), 9 subspaces, attr fitted only where used")
    ap.add_argument("--gen", action="store_true", help="add held-out reasoning domains (prompts_gen.json), run "
                    "known_entity/attr:fact/orth:fact/random_0 per layer and at all ablation layers at once -> ablation_v2_gen.npz")
    ap.add_argument("--only", default="", help="comma list of subspace names to run (writes ablation_v2_extra.npz)")
    ap.add_argument("--vram_gb", type=float, default=14.0, help="hard cap on this process's CUDA memory")
    ap.add_argument("--smoke", type=int, default=0, help="keep only this many items per domain (CPU test)")
    args = ap.parse_args()
    tag = args.model.split("/")[-1] + ("_smoke" if args.smoke else "")
    dev = args.device
    if dev == "cuda":
        torch.cuda.set_per_process_memory_fraction(args.vram_gb * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    out = HERE / "results" / tag
    out.mkdir(parents=True, exist_ok=True)
    (HERE / "cache").mkdir(exist_ok=True)
    rows = json.loads((HERE / "prompts_v2.json").read_text())
    EVAL = list(EVAL_DOMS)
    if args.gen:
        rows += json.loads((HERE / "prompts_gen.json").read_text())
        EVAL += ["induct", "arith_sub", "compare"]
    if args.smoke:
        keep, cnt = set(), {}
        for r in rows:
            if r["iid"] not in keep and cnt.get(r["dom"], 0) < args.smoke:
                keep.add(r["iid"])
                cnt[r["dom"]] = cnt.get(r["dom"], 0) + 1
        rows = [r for r in rows if r["iid"] in keep]
        RANKS[:] = [1, 4]
    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "right"
    dt = torch.bfloat16 if args.bf16 else torch.float32
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dt).to(dev).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    layers = model.model.layers
    L = len(layers)
    d = model.config.get_text_config().hidden_size if hasattr(model.config, "get_text_config") else model.config.hidden_size
    t0 = time.time()
    enc_all = [tok(r["text"], return_offsets_mapping=True) for r in rows]
    for r, e in zip(rows, enc_all):
        offs = e["offset_mapping"]
        r["ids"] = e["input_ids"]
        r["subj_tok"] = toks_in(offs, *r["subj_span"])[-1]
        r["ans_toks"] = toks_in(offs, *r["ans_span"])

    def batches(idx, bs):
        idx = sorted(idx, key=lambda i: len(rows[i]["ids"]))
        for b in range(0, len(idx), bs):
            yield idx[b:b + bs]

    def collate(bi):
        T = max(len(rows[i]["ids"]) for i in bi)
        ids = torch.full((len(bi), T), tok.pad_token_id or 0, dtype=torch.long)
        am = torch.zeros(len(bi), T, dtype=torch.long)
        for j, i in enumerate(bi):
            n = len(rows[i]["ids"])
            ids[j, :n] = torch.tensor(rows[i]["ids"])
            am[j, :n] = 1
        return ids.to(dev), am.to(dev)

    def row_logps(H, ids, bi):
        """sum of log p(answer tokens) per row, computing the LM head only at the needed positions"""
        jj, tt, rr = [], [], []
        for j, i in enumerate(bi):
            for t in rows[i]["ans_toks"]:
                jj.append(j); tt.append(t); rr.append(j)
        jj, tt = torch.tensor(jj, device=dev), torch.tensor(tt, device=dev)
        lp = model.lm_head(H[jj, tt - 1]).float().log_softmax(-1)
        v = lp.gather(1, ids[jj, tt][:, None])[:, 0]
        return torch.zeros(len(bi), device=dev).index_add(0, torch.tensor(rr, device=dev), v)

    def fwd(hidden=False, **kw):
        o = model.model(**kw, output_hidden_states=hidden)
        return o, o.last_hidden_state

    fr = (1 / 3, 1 / 2, 2 / 3) if args.fast else (1 / 6, 1 / 3, 1 / 2, 2 / 3, 5 / 6)
    abl_layers = sorted(set([max(1, round(L * f)) for f in fr]))

    # ---------------- A. activations ----------------
    N = len(rows)
    resid = torch.zeros(N, L + 1, d, dtype=torch.float16)
    subj = {l: torch.zeros(N, d) for l in abl_layers}
    logp = np.zeros(N)
    tot, ntok = torch.zeros(L + 1, d, device=dev, dtype=torch.float64), 0
    with torch.no_grad():
        for bi in batches(range(N), args.bs):
            ids, am = collate(bi)
            o, Hl = fwd(True, input_ids=ids, attention_mask=am)
            lpr = row_logps(Hl, ids, bi).cpu()
            m = am.bool()
            for l in range(L + 1):
                tot[l] += o.hidden_states[l][m].double().sum(0)
            ntok += m.sum().item()
            for j, i in enumerate(bi):
                a = rows[i]["ans_toks"][-1]
                resid[i] = torch.stack([h[j, a] for h in o.hidden_states]).half().cpu()
                for l in abl_layers:
                    subj[l][i] = o.hidden_states[l][j, rows[i]["subj_tok"]].float().cpu()
                logp[i] = lpr[j].item()
    mu = (tot / ntok).float()
    lite = [{k: r[k] for k in ("dom", "sub", "iid", "cond", "ans", "ans_true", "ans_false")} for r in rows]
    if not args.only and not args.gen and not (HERE / "cache" / f"{tag}_v2.pt").exists():
        torch.save(dict(resid=resid, rows=lite, logp=logp, layers_abl=abl_layers), HERE / "cache" / f"{tag}_v2.pt")
    if dev == "cuda":
        torch.cuda.empty_cache()
    print(f"A done {time.time()-t0:.0f}s (L={L}, d={d}, N={N})", flush=True)

    # ---------------- split ----------------
    rng = np.random.default_rng(0)
    pair = {}
    for i, r in enumerate(rows):
        if r["dom"] == "ctx_conflict" and not r["sub"].startswith("story|"):
            continue  # ablation uses the 'story' format only
        pair.setdefault((r["dom"], r["iid"]), {})[r["cond"]] = i
    fit, ev = {}, {}
    for dm in EVAL:
        keys = sorted(k for k in pair if k[0] == dm)
        keys = [keys[j] for j in rng.permutation(len(keys))]
        nf = min(args.n_fit, int(0.4 * len(keys))) if dm in ATTR_DOMS else 0
        fit[dm] = [pair[k] for k in keys[:nf]]
        ev[dm] = [pair[k] for k in keys[nf:nf + args.n_eval]]
    print({dm: (len(fit[dm]), len(ev[dm])) for dm in EVAL}, flush=True)

    # ---------------- B1. subspaces ----------------
    mu_l = {l: mu[l].to(dev) for l in abl_layers}
    sub = {}  # (name, l) -> (64, d) cpu float
    for l in abl_layers:
        D = torch.stack([subj[l][p["true"]] - subj[l][p["fictional"]] for p in fit["fact"]])
        Vt = torch.linalg.svd(D, full_matrices=False)[2]
        sub[("known_entity", l)] = Vt[:64].float()
        for s in range(2):
            g = torch.Generator().manual_seed(1000 * s + l)
            sub[(f"random_{s}", l)] = torch.linalg.qr(torch.randn(d, 64, generator=g))[0].T.contiguous()
    emb = model.get_input_embeddings()
    SEL_R = ["arith_add", "arith_mul", "ctx_nonce"]
    Sn = {}  # normalised attribution matrices: mean per-item first-order damage / mean fit margin
    attr_doms = ["fact", "taxonomy", "arith_mul", "arith_add", "ctx_nonce"] if (args.fast or args.gen) else ATTR_DOMS
    for dm in attr_doms:
        msum = 0.0
        M = {l: torch.zeros(d, d, device=dev) for l in abl_layers}
        idx = [i for p in fit[dm] for i in (p["true"], p["false"])]
        mate = {}
        for p in fit[dm]:
            mate[p["true"]], mate[p["false"]] = 1.0, -1.0
        for bi in batches(idx, 4 if d >= 2560 else 8):
            ids, am = collate(bi)
            x = emb(ids).detach().requires_grad_(True)
            o, Hl = fwd(True, inputs_embeds=x, attention_mask=am)
            hs = [o.hidden_states[l] for l in abl_layers]
            for h in hs:
                h.retain_grad()
            obj = (row_logps(Hl, ids, bi) * torch.tensor([mate[i] for i in bi], device=dev)).sum()
            obj.backward()
            msum += obj.item()
            mk = am.unsqueeze(-1).float()
            for l, h in zip(abl_layers, hs):
                X = (h.detach().float() - mu_l[l]) * mk
                M[l] += torch.einsum("btd,bte->de", X, h.grad.float() * mk)
            del o, hs, Hl, obj, x
        for l in abl_layers:
            S = (M[l] + M[l].T).double() / 2
            ev_, V = torch.linalg.eigh(S)
            if l == abl_layers[len(abl_layers) // 2]:
                print(f"  {dm} L{l} top eig {ev_[-3:].tolist()} bottom {ev_[:2].tolist()}", flush=True)
            sub[(f"attr:{dm}", l)] = V[:, -64:].flip(1).T.float().cpu()  # largest eigenvalues first
            if dm in SEL_R + ["fact", "taxonomy"]:
                Sn[(dm, l)] = (S / len(fit[dm]) / max(msum / len(fit[dm]), 1.0)).float().cpu()
        del M
        if dev == "cuda":
            torch.cuda.empty_cache()
            print(f"  peak mem {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
        print(f"attr {dm} done {time.time()-t0:.0f}s", flush=True)
    # orthogonalised subspaces: top attribution directions of the target domain after projecting out the
    # directions the other group is most sensitive to (top-32 |eigenvalue| directions of each of its domains)
    for l in abl_layers:
        for nm, tgt, other in (("orth:fact", "fact", SEL_R), ("orth:ctx_nonce", "ctx_nonce", ["fact", "taxonomy"])):
            U = []
            for x in other:
                ev_, V = torch.linalg.eigh(Sn[(x, l)].double())
                U.append(V[:, torch.argsort(ev_.abs(), descending=True)[:32]])
            U = torch.linalg.qr(torch.cat(U, 1))[0]
            P = torch.eye(d, dtype=torch.float64) - U @ U.T
            A = P @ Sn[(tgt, l)].double() @ P
            sub[(nm, l)] = torch.linalg.eigh((A + A.T) / 2)[1][:, -64:].flip(1).T.float()
    del Sn
    names = ["known_entity"] + [f"attr:{dm}" for dm in ATTR_DOMS] + ["orth:fact", "orth:ctx_nonce", "random_0", "random_1"]
    if args.fast:
        names = ["known_entity"] + [f"attr:{dm}" for dm in attr_doms] + ["orth:fact", "orth:ctx_nonce", "random_0"]
    if args.only:
        names = args.only.split(",")
    if args.gen:
        names = ["known_entity", "attr:fact", "orth:fact", "random_0"]

    # ---------------- B2. ablation sweep ----------------
    ev_items = [(dm, p) for dm in EVAL for p in ev[dm]]
    ev_idx = [i for _, p in ev_items for i in (p["true"], p["false"])]
    pos = {i: k for k, i in enumerate(ev_idx)}
    state = {}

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
    hook = make_hook(state)

    def run_all():
        v = torch.zeros(len(ev_idx))
        with torch.no_grad():
            for bi in batches(ev_idx, args.bs):
                ids, am = collate(bi)
                lpr = row_logps(fwd(input_ids=ids, attention_mask=am)[1], ids, bi).cpu()
                for j, i in enumerate(bi):
                    v[pos[i]] = lpr[j]
        return v.numpy()

    def margins(v):
        return v[0::2] - v[1::2]

    base = margins(run_all())
    results = np.zeros((len(abl_layers) + int(args.gen), len(names), len(RANKS), len(ev_items)), dtype=np.float32)
    for li, l in enumerate(abl_layers):
        hk = layers[l - 1].register_forward_hook(hook)
        state["mu"] = mu_l[l]
        for ni, nm in enumerate(names):
            for ri, k in enumerate(RANKS):
                state["Q"] = sub[(nm, l)][:k].to(dev)
                results[li, ni, ri] = margins(run_all())
            print(f"layer {l} {nm} done {time.time()-t0:.0f}s: " + " ".join(
                f"{dm}={np.mean(results[li, ni, min(2, len(RANKS) - 1)][[e == dm for e, _ in ev_items]] - base[[e == dm for e, _ in ev_items]]):+.2f}"
                for dm in EVAL), flush=True)
        state["Q"] = None
        hk.remove()
    if args.gen:  # every ablation layer at once, each with its own subspace
        sts = [dict(mu=mu_l[l]) for l in abl_layers]
        hks = [layers[l - 1].register_forward_hook(make_hook(st)) for l, st in zip(abl_layers, sts)]
        for ni, nm in enumerate(names):
            for ri, k in enumerate(RANKS):
                for l, st in zip(abl_layers, sts):
                    st["Q"] = sub[(nm, l)][:k].to(dev)
                results[-1, ni, ri] = margins(run_all())
            print(f"all layers {nm} done {time.time()-t0:.0f}s: " + " ".join(
                f"{dm}={np.mean(results[-1, ni, min(2, len(RANKS) - 1)][[e == dm for e, _ in ev_items]] - base[[e == dm for e, _ in ev_items]]):+.2f}"
                for dm in EVAL), flush=True)
        for hk in hks:
            hk.remove()
    fn = "ablation_v2_gen.npz" if args.gen else ("ablation_v2_extra.npz" if args.only else "ablation_v2.npz")
    np.savez_compressed(out / fn, results=results, base=base, layers=np.array(abl_layers + [-1] * int(args.gen)), names=np.array(names),
                        ranks=np.array(RANKS), ev_dom=np.array([dm for dm, _ in ev_items]),
                        ev_iid=np.array([rows[p["true"]]["iid"] for _, p in ev_items]), L=L)
    print(f"all done {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
