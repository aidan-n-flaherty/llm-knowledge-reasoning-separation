"""Follow-up B1 (GPU): causal tracing (Meng et al. 2022, ROME) on CounterFact facts the model knows.

Corrupt the subject token embeddings with Gaussian noise (3 x std of subject embeddings), then
restore the *clean* value of one hidden state at one (layer, token):
  resid : output of decoder layer l           (single layer)
  mlp   : MLP output, layers l-w..l+w          (window, as in ROME)
  attn  : token-mixer output (DeltaNet or full attention), same window
Indirect effect = p_restored(target first token) - p_corrupt; normalised by p_clean - p_corrupt.

Also checks the noise level actually destroys recall and records p_clean / p_corrupt per fact.
Usage: python trace.py --model Qwen/Qwen3.5-0.8B-Base --n 150
"""
from __future__ import annotations

import argparse
import json
import random
import time
from collections import defaultdict

import torch

from cf_common import DEV, HERE, load_items, load_model, mixer, span_tokens


def run_trace(model, tok, facts, sigma, window=2, noise_mult=3.0, n_noise=2, chunk=96, kinds=("resid", "mlp", "attn"), log=print):
    """facts: list of (meta dict with cid/rel, ids [1,T] cuda, subject token idx list, target token id, p_clean)"""
    layers = model.model.layers
    L = len(layers)
    emb = model.model.embed_tokens
    t0 = time.time()
    kinds = list(kinds)
    state = {}

    def mk_hook(kind, l):
        def hook(mod, inp, outp):
            h = outp[0] if isinstance(outp, tuple) else outp
            if state.get("mode") == "record":
                state["clean"][(kind, l)] = h[0].detach().clone()
            elif state.get("mode") == "patch":
                rows, pos = state["patch"].get((kind, l), (None, None))
                if rows is not None:
                    h = h.clone()
                    h[rows, pos] = state["clean"][(kind, l)][pos].to(h.dtype)
                    return (h,) + tuple(outp[1:]) if isinstance(outp, tuple) else h
            return outp
        return hook

    def emb_hook(mod, inp, outp):
        if state.get("noise") is not None:
            outp = outp.clone()
            st = state["st"]
            outp[:, st] = outp[:, st] + state["noise"].to(outp.dtype)
        return outp

    hooks = [emb.register_forward_hook(emb_hook)]
    for l in range(L):
        hooks += [layers[l].register_forward_hook(mk_hook("resid", l)),
                  layers[l].mlp.register_forward_hook(mk_hook("mlp", l)),
                  mixer(layers[l]).register_forward_hook(mk_hook("attn", l))]

    results = []
    g = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for fi, (it, ids, st, tgt_id, p_clean) in enumerate(facts):
            T = ids.shape[1]
            state.update(mode="record", clean={}, noise=None, st=st)
            model(ids)
            # runs: (kind, layer, pos)
            runs = [(k, l, t) for k in kinds for l in range(L) for t in range(T)]
            eff = torch.zeros(n_noise, len(runs))
            p_cor = []
            for s in range(n_noise):
                noise = torch.randn(len(st), ids.shape[-1] * 0 + emb.weight.shape[1], generator=g) * sigma * noise_mult
                state.update(noise=noise.to(DEV), mode=None)
                pc = model(ids).logits[0, -1].float().softmax(-1)[tgt_id].item()
                p_cor.append(pc)
                for c in range(0, len(runs), chunk):
                    part = runs[c:c + chunk]
                    patch = defaultdict(lambda: ([], []))
                    for r, (k, l, t) in enumerate(part):
                        ls = [l] if k == "resid" else range(max(0, l - window), min(L, l + window + 1))
                        for ll in ls:
                            patch[(k, ll)][0].append(r)
                            patch[(k, ll)][1].append(t)
                    state["patch"] = {key: (torch.tensor(v[0], device=DEV), torch.tensor(v[1], device=DEV)) for key, v in patch.items()}
                    state["mode"] = "patch"
                    logits = model(ids.expand(len(part), -1), logits_to_keep=1).logits[:, -1].float().softmax(-1)[:, tgt_id]
                    eff[s, c:c + len(part)] = logits.cpu()
                    state["mode"] = None
            state["noise"] = None
            # token categories
            cat = []
            for t in range(T):
                if t < st[0]:
                    cat.append("prefix")
                elif t == st[0] and t != st[-1]:
                    cat.append("subj_first")
                elif st[0] < t < st[-1]:
                    cat.append("subj_mid")
                elif t == st[-1]:
                    cat.append("subj_last")
                elif t == st[-1] + 1 and t != T - 1:
                    cat.append("after_first")
                elif t == T - 1:
                    cat.append("last")
                else:
                    cat.append("further")
            pr = eff.mean(0).view(len(kinds), L, T)
            results.append(dict(cid=it["cid"], rel=it["rel"], T=T, cat=cat, p_clean=p_clean, p_corrupt=sum(p_cor) / len(p_cor),
                                p_restored=pr.tolist()))
            if fi % 20 == 0:
                log(f"fact {fi} {time.time()-t0:.0f}s p_clean={p_clean:.2f} p_cor={results[-1]['p_corrupt']:.3f}", flush=True)
    for h in hooks:
        h.remove()
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-0.8B-Base")
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--per_rel_cap", type=int, default=6)
    ap.add_argument("--window", type=int, default=2, help="half-window for mlp/attn restoration")
    ap.add_argument("--noise_mult", type=float, default=3.0)
    ap.add_argument("--n_noise", type=int, default=2, help="noise samples per fact")
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--chunk", type=int, default=96)
    args = ap.parse_args()
    tag = args.model.split("/")[-1]
    out = HERE / "results" / tag
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    tok, model = load_model(args.model, dtype=torch.bfloat16 if args.bf16 else torch.float32)
    layers = model.model.layers
    L = len(layers)
    emb = model.model.embed_tokens
    items = load_items(60)
    random.Random(1).shuffle(items)

    # --- subject-embedding std (ROME) and selection of known facts ---
    cand, svals = [], []
    with torch.no_grad():
        for it in items:
            enc = tok(it["prompt"], return_offsets_mapping=True)
            offs = enc["offset_mapping"]
            s0 = it["prompt"].index(it["subj"], 4)
            st = span_tokens(offs, s0, s0 + len(it["subj"]))
            tgt_id = tok(it["prompt"] + it["t_true"])["input_ids"][len(enc["input_ids"])]
            ids = torch.tensor([enc["input_ids"]], device=DEV)
            svals.append(emb(ids)[0, st].float().cpu())
            cand.append((it, ids, st, tgt_id))
        sigma = torch.cat(svals).std().item()
        print(f"subject embedding std {sigma:.4f}", flush=True)
        facts, per_rel = [], defaultdict(int)
        for it, ids, st, tgt_id in cand:
            if len(facts) >= args.n:
                break
            if per_rel[it["rel"]] >= args.per_rel_cap:
                continue
            p = model(ids).logits[0, -1].float().softmax(-1)
            if p.argmax().item() == tgt_id:
                facts.append((it, ids, st, tgt_id, p[tgt_id].item()))
                per_rel[it["rel"]] += 1
    print(f"{len(facts)} known facts over {len(per_rel)} relations, {time.time()-t0:.0f}s", flush=True)

    results = run_trace(model, tok, facts, sigma, args.window, args.noise_mult, args.n_noise, args.chunk)
    (out / "trace.json").write_text(json.dumps(dict(kinds=["resid", "mlp", "attn"], L=L, window=args.window, sigma=sigma, noise_mult=args.noise_mult, facts=results)))
    print(f"all done {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
