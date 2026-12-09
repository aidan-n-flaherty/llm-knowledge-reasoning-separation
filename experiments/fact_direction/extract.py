"""GPU part of the fact-direction pilot.

1. Residual stream (all layers) + MLP hidden activations (input of down_proj) at three
   positions per sentence: last subject token, last object token, final "." token.
2. Knowledge check: for each fact, score every candidate object of the relation after the
   prefix ("Note: Paris is the capital of") -> known = true object ranks first.
3. Causal check: on known facts, ablate one direction at one layer (all positions) and measure
   the change in log p(true object); contrast directions vs. random directions.

Output: cache/<model>.pt (activations, big, not results) and results/<model>/causal.json, knowledge.json
Usage: python extract.py --model Qwen/Qwen3.5-0.8B-Base
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).parent


def span_last_token(offsets, start, end):
    """index of the last token overlapping char span [start, end)"""
    idx = [i for i, (a, b) in enumerate(offsets) if a < end and b > start]
    return idx[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-0.8B-Base")
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--n_random", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=0, help="debug: keep only the first N facts")
    args = ap.parse_args()
    tag = args.model.split("/")[-1]
    (HERE / "cache").mkdir(exist_ok=True)
    out = HERE / "results" / tag
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    dev = args.device

    rows = json.loads((HERE / "prompts.json").read_text())
    if args.limit:
        keep = sorted({r["fid"] for r in rows}, key=lambda f: (f.split(":")[0], int(f.split(":")[1])))
        keep = set([f for f in keep if int(f.split(":")[1]) < args.limit])
        rows = [r for r in rows if r["fid"] in keep]
        tag += "-debug"
    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).to(dev).eval()
    layers = model.model.layers
    L = len(layers)
    t0 = time.time()

    # ---------- 1. activations ----------
    pos_names = ["subj", "obj", "end"]
    positions = []
    for r in rows:
        enc = tok(r["text"], return_offsets_mapping=True)
        offs = enc["offset_mapping"]
        tl = r["text"].lower()
        s0 = tl.index(r["subj"].lower(), len("Note: "))
        o0 = r["text"].rindex(r["obj"])
        positions.append([span_last_token(offs, s0, s0 + len(r["subj"])),
                          span_last_token(offs, o0, o0 + len(r["obj"])),
                          len(enc["input_ids"]) - 1])
        r["n_tok"] = len(enc["input_ids"])
        r["obj_ntok"] = positions[-1][1] - span_last_token(offs, o0, o0 + 1) + 1
    mlp_buf = {}

    def mk_hook(i):
        def hook(mod, inp):
            mlp_buf[i] = inp[0].detach()
        return hook

    hs = [layers[i].mlp.down_proj.register_forward_pre_hook(mk_hook(i)) for i in range(L)]
    resid = torch.zeros(len(rows), 3, L + 1, model.config.hidden_size if hasattr(model.config, "hidden_size") else layers[0].mlp.down_proj.out_features)
    mlp = torch.zeros(len(rows), 3, L, layers[0].mlp.down_proj.in_features, dtype=torch.float16)
    with torch.no_grad():
        for b in range(0, len(rows), args.bs):
            batch = rows[b:b + args.bs]
            enc = tok([r["text"] for r in batch], return_tensors="pt", padding=True).to(dev)
            o = model(**enc, output_hidden_states=True)
            H = torch.stack(o.hidden_states, 1)  # B, L+1, T, d
            for j in range(len(batch)):
                p = torch.tensor(positions[b + j], device=dev)
                resid[b + j] = H[j][:, p].permute(1, 0, 2).float().cpu()
                mlp[b + j] = torch.stack([mlp_buf[i][j, p] for i in range(L)], 1).half().cpu()
        # padding-invariance sanity check (right padding must not change real positions)
        k = len(rows) - 1
        enc1 = tok(rows[k]["text"], return_tensors="pt").to(dev)
        h1 = model(**enc1, output_hidden_states=True).hidden_states
        pad_err = max((h1[l][0, positions[k]].cpu() - resid[k, :, l]).abs().max().item() for l in range(L + 1))
    for h in hs:
        h.remove()
    print(f"activations done {time.time()-t0:.0f}s, pad check max abs diff {pad_err:.2e}", flush=True)

    # mean residual over *all* token positions (for centered ablation)
    with torch.no_grad():
        tot = torch.zeros(L + 1, resid.shape[-1], device=dev)
        n = 0
        for b in range(0, len(rows), args.bs):
            batch = rows[b:b + args.bs]
            enc = tok([r["text"] for r in batch], return_tensors="pt", padding=True).to(dev)
            o = model(**enc, output_hidden_states=True)
            m = enc["attention_mask"].bool()
            for l in range(L + 1):
                tot[l] += o.hidden_states[l][m].sum(0)
            n += m.sum().item()
        mu_all = (tot / n).cpu()

    # ---------- 2. knowledge check ----------
    def score(prompt, cands):
        texts = [prompt + " " + c for c in cands]
        enc = tok(texts, return_tensors="pt", padding=True, return_offsets_mapping=True)
        offs = enc.pop("offset_mapping")
        enc = enc.to(dev)
        with torch.no_grad():
            lp = model(**enc).logits.float().log_softmax(-1)
        res = []
        for j in range(len(texts)):
            ids = enc["input_ids"][j]
            ctoks = [t for t in range(len(ids)) if enc["attention_mask"][j, t] and offs[j, t, 0] >= len(prompt) and offs[j, t, 1] > offs[j, t, 0]]
            res.append(sum(lp[j, t - 1, ids[t]].item() for t in ctoks))
        first = lp[0, len(tok(prompt)["input_ids"]) - 1].argmax().item()
        return res, first, enc

    know = {}
    for r in rows:
        if r["cond"] != "true":
            continue
        cands = r["candidates"]
        sc, first, enc = score(r["prompt"], cands)
        ti = cands.index(r["true_obj"])
        order = sorted(range(len(cands)), key=lambda i: -sc[i])
        fobj = next(x["obj"] for x in rows if x["fid"] == r["fid"] and x["cond"] == "false")
        first_true = tok(r["prompt"] + " " + r["true_obj"])["input_ids"][len(tok(r["prompt"])["input_ids"])]
        know[r["fid"]] = dict(rank=order.index(ti), n_cands=len(cands), logp_true=sc[ti], logp_false=sc[cands.index(fobj)],
                              greedy_first_match=bool(first == first_true), top=cands[order[0]])
    kacc = sum(k["rank"] == 0 for k in know.values()) / len(know)
    print(f"knowledge check done {time.time()-t0:.0f}s, candidate-rank-1 acc {kacc:.2f}", flush=True)
    (out / "knowledge.json").write_text(json.dumps(know, indent=1))

    # ---------- 3. causal check ----------
    conds = [r["cond"] for r in rows]
    import numpy as np
    conds = np.array(conds)

    def dom(l, pi, a, b):
        d = resid[conds == a, pi, l].mean(0) - resid[conds == b, pi, l].mean(0)
        return d / d.norm()

    dir_specs = [("true_vs_generic@subj", 0, "true", "generic"), ("true_vs_fictional@subj", 0, "true", "fictional"),
                 ("true_vs_generic@obj", 1, "true", "generic"), ("true_vs_false@end", 2, "true", "false")]
    abl_layers = sorted(set([max(1, L // 6), L // 3, L // 2, 2 * L // 3, 5 * L // 6]))
    known_true = [r for r in rows if r["cond"] == "true" and know[r["fid"]]["rank"] == 0]
    causal = {"layers": abl_layers, "names": [n for n, *_ in dir_specs] + [f"random{i}" for i in range(args.n_random)], "n_facts": len(known_true), "per_layer": {}}
    state = {}

    def abl_hook(mod, inp, outp):
        h = outp[0] if isinstance(outp, tuple) else outp
        D, mu = state["D"], state["mu"]  # (B,d), (d,)
        coef = ((h - mu) * D[:, None, :]).sum(-1, keepdim=True)
        h = h - coef * D[:, None, :]
        return (h,) + tuple(outp[1:]) if isinstance(outp, tuple) else h

    with torch.no_grad():
        for l in abl_layers:  # hidden_states[l] == output of layers[l-1]
            D = [dom(l, pi, a, b) for _, pi, a, b in dir_specs]
            g = torch.Generator().manual_seed(l)
            D += [(v / v.norm()) for v in torch.randn(args.n_random, resid.shape[-1], generator=g)]
            D = torch.stack([torch.zeros_like(D[0])] + D).to(dev)  # row 0 = clean
            state["D"], state["mu"] = D, mu_all[l].to(dev)
            hk = layers[l - 1].register_forward_hook(abl_hook)
            deltas, first_acc = [], []
            for r in known_true:
                text = r["prompt"] + " " + r["true_obj"]
                enc = tok([text] * len(D), return_tensors="pt", return_offsets_mapping=True)
                offs = enc.pop("offset_mapping")[0]
                enc = enc.to(dev)
                lp = model(**enc).logits.float().log_softmax(-1)
                ids = enc["input_ids"][0]
                ct = [t for t in range(len(ids)) if offs[t, 0] >= len(r["prompt"]) and offs[t, 1] > offs[t, 0]]
                s = sum(lp[:, t - 1, ids[t]] for t in ct)
                deltas.append((s[1:] - s[0]).cpu())
                first_acc.append((lp[:, ct[0] - 1].argmax(-1) == ids[ct[0]]).float().cpu())
            hk.remove()
            deltas, first_acc = torch.stack(deltas), torch.stack(first_acc)
            causal["per_layer"][l] = dict(mean_dlogp=deltas.mean(0).tolist(), sem_dlogp=(deltas.std(0) / len(deltas) ** .5).tolist(),
                                          first_tok_acc_clean=first_acc[:, 0].mean().item(), first_tok_acc=first_acc[:, 1:].mean(0).tolist())
            print(f"causal layer {l} done {time.time()-t0:.0f}s: " + " ".join(f"{n}={v:+.2f}" for n, v in zip(causal["names"], causal["per_layer"][l]["mean_dlogp"])), flush=True)
    (out / "causal.json").write_text(json.dumps(causal, indent=1))

    torch.save(dict(resid=resid.half(), mlp=mlp, mu_all=mu_all, pos_names=pos_names, rows=rows, pad_err=pad_err), HERE / "cache" / f"{tag}.pt")
    print(f"all done {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
