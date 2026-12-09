"""GPU part of the reasoning-vs-facts extension.

1. Residual stream (all layers) at three positions per row: last subject token, last answer
   token, final token; plus log p(answer span | prefix) from the same forward pass.
2. Causal check: directions/subspaces estimated from the *fact* rows (truth = true - false at
   the answer token; known-entity = true - fictional at the subject token; per-relation rank-11
   versions; random rank-1 / rank-11 controls). Each is projected out (mean-centred, all
   positions, one layer) and we measure, for every domain, the change in log p(true answer) and
   in pairwise accuracy  [log p(true ans) > log p(false ans)]  on the same prompt.

Output: cache/<model>.pt (activations) and results/<model>/causal.json
Usage: python extract.py --model Qwen/Qwen3.5-2B-Base
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).parent


def toks_in(offs, start, end):
    return [i for i, (a, b) in enumerate(offs) if a < end and b > start and b > a]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-2B-Base")
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--n_causal", type=int, default=40, help="items per domain for the causal check")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    tag = args.model.split("/")[-1]
    (HERE / "cache").mkdir(exist_ok=True)
    out = HERE / "results" / tag
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    dev = args.device
    rows = json.loads((HERE / "prompts.json").read_text())
    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).to(dev).eval()
    layers = model.model.layers
    L = len(layers)
    d = layers[0].mlp.down_proj.out_features
    t0 = time.time()

    positions, ans_toks = [], []
    for r in rows:
        offs = tok(r["text"], return_offsets_mapping=True)["offset_mapping"]
        st = toks_in(offs, *r["subj_span"])
        at = toks_in(offs, *r["ans_span"])
        positions.append([st[-1], at[-1], len(offs) - 1])
        ans_toks.append(at)
        r["ans_ntok"] = len(at)

    # ---------- 1. activations + answer log-probs ----------
    resid = torch.zeros(len(rows), 3, L + 1, d, dtype=torch.float16)
    logp_sum = np.zeros(len(rows))
    logp_first = np.zeros(len(rows))
    tot, n = torch.zeros(L + 1, d, device=dev), 0
    with torch.no_grad():
        for b in range(0, len(rows), args.bs):
            batch = rows[b:b + args.bs]
            enc = tok([r["text"] for r in batch], return_tensors="pt", padding=True).to(dev)
            o = model(**enc, output_hidden_states=True)
            m = enc["attention_mask"].bool()
            for l in range(L + 1):
                tot[l] += o.hidden_states[l][m].sum(0)
            n += m.sum().item()
            H = torch.stack(o.hidden_states, 1)
            lp = o.logits.float().log_softmax(-1)
            for j in range(len(batch)):
                k = b + j
                resid[k] = H[j][:, positions[k]].permute(1, 0, 2).half().cpu()
                ids = enc["input_ids"][j]
                v = [lp[j, t - 1, ids[t]].item() for t in ans_toks[k]]
                logp_sum[k], logp_first[k] = sum(v), v[0]
        mu_all = (tot / n).cpu()
        k = len(rows) - 1
        h1 = model(**tok(rows[k]["text"], return_tensors="pt").to(dev), output_hidden_states=True).hidden_states
        pad_err = max((h1[l][0, positions[k]].cpu() - resid[k, :, l].float()).abs().max().item() for l in range(L + 1))
    print(f"activations done {time.time()-t0:.0f}s, pad check {pad_err:.2e}", flush=True)
    torch.save(dict(resid=resid, mu_all=mu_all, rows=rows, logp_sum=logp_sum, logp_first=logp_first, pad_err=pad_err),
               HERE / "cache" / f"{tag}.pt")

    # ---------- 2. causal check ----------
    dom = np.array([r["dom"] for r in rows])
    cond = np.array([r["cond"] for r in rows])
    sub = np.array([r["sub"] for r in rows])
    R = resid.float()

    def dom_dir(l, pi, mask_a, mask_b):
        v = R[mask_a, pi, l].mean(0) - R[mask_b, pi, l].mean(0)
        return v / v.norm()

    def orth(V):
        q, _ = torch.linalg.qr(torch.stack(V).T)
        return q.T

    fact = dom == "fact"
    rels = sorted(set(sub[fact]))
    abl_layers = sorted(set([max(1, L // 6), L // 3, L // 2, 2 * L // 3]))
    rng = np.random.default_rng(0)
    items = []  # (true row idx, false row idx)
    for dm in dict.fromkeys(dom):
        ids = sorted({r["iid"] for r in rows if r["dom"] == dm})
        ids = [ids[i] for i in rng.permutation(len(ids))[: args.n_causal]]
        for iid in ids:
            ti = next(i for i, r in enumerate(rows) if r["iid"] == iid and r["cond"] == "true")
            fi = next(i for i, r in enumerate(rows) if r["iid"] == iid and r["cond"] == "false")
            items.append((ti, fi))
    names = ["fact_truth@ans", "known_entity@subj", "fact_truth_rank11", "known_entity_rank11",
             "random1_0", "random1_1", "random1_2", "random1_3", "random11_0", "random11_1"]
    causal = dict(layers=abl_layers, names=names, items=[[rows[t]["iid"], rows[t]["dom"]] for t, _ in items], per_layer={})
    state = {}

    def abl_hook(mod, inp, outp):
        h = outp[0] if isinstance(outp, tuple) else outp
        Q, mu = state["Q"], state["mu"]  # (B,k,d)
        c = torch.einsum("btd,bkd->btk", h - mu, Q)
        h = h - torch.einsum("btk,bkd->btd", c, Q)
        return (h,) + tuple(outp[1:]) if isinstance(outp, tuple) else h

    with torch.no_grad():
        for l in abl_layers:
            T, F, Fi = fact & (cond == "true"), fact & (cond == "false"), fact & (cond == "fictional")
            Vs = [dom_dir(l, 1, T, F)[None], dom_dir(l, 0, T, Fi)[None],
                  orth([dom_dir(l, 1, T & (sub == r), F & (sub == r)) for r in rels]),
                  orth([dom_dir(l, 0, T & (sub == r), Fi & (sub == r)) for r in rels])]
            g = torch.Generator().manual_seed(l)
            Vs += [orth([torch.randn(d, generator=g)]) for _ in range(4)]
            Vs += [orth(list(torch.randn(len(rels), d, generator=g))) for _ in range(2)]
            K = max(v.shape[0] for v in Vs)
            Q = torch.zeros(1 + len(Vs), K, d)
            for i, v in enumerate(Vs):
                Q[1 + i, : v.shape[0]] = v
            nc = Q.shape[0]
            state["Q"] = torch.cat([Q, Q]).to(dev)  # true texts then false texts
            state["mu"] = mu_all[l].to(dev)
            hk = layers[l - 1].register_forward_hook(abl_hook)
            res = []
            for ti, fi in items:
                texts = [rows[ti]["text"]] * nc + [rows[fi]["text"]] * nc
                enc = tok(texts, return_tensors="pt", padding=True).to(dev)
                lp = model(**enc).logits.float().log_softmax(-1)
                s = []
                for j, ri in enumerate([ti] * nc + [fi] * nc):
                    ids = enc["input_ids"][j]
                    s.append(sum(lp[j, t - 1, ids[t]] for t in ans_toks[ri]))
                s = torch.stack(s).cpu()
                res.append(torch.stack([s[:nc], s[nc:]]))  # (2, nc)
            hk.remove()
            res = torch.stack(res).numpy()  # items, 2, nc
            causal["per_layer"][l] = dict(logp_true=res[:, 0].tolist(), logp_false=res[:, 1].tolist())
            dl = res[:, 0, 1:] - res[:, 0, :1]
            print(f"causal layer {l} done {time.time()-t0:.0f}s: " + " ".join(f"{nm}={v:+.3f}" for nm, v in zip(names, dl.mean(0))), flush=True)
    (out / "causal.json").write_text(json.dumps(causal))
    print(f"all done {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
