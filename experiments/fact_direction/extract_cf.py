"""Follow-up A (GPU): CounterFact true / false / fictional-subject statements.

For every item: "Note: <prompt> <target_true>."  /  "... <target_false>."  /  "<fictional subject> ... <target_true>."
Saves residual stream (all layers) at [subject last token, target last token, final '.'] and the
teacher-forced log p of the target (sum and first token).  Per-item knowledge = log p(true) - log p(false).

Usage: python extract_cf.py --model Qwen/Qwen3.5-0.8B-Base
"""
from __future__ import annotations

import argparse
import json
import time

import torch

from cf_common import DEV, HERE, load_items, load_model, span_tokens


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-0.8B-Base")
    ap.add_argument("--per_rel", type=int, default=60)
    ap.add_argument("--bs", type=int, default=48)
    ap.add_argument("--bf16", action="store_true")
    args = ap.parse_args()
    tag = args.model.split("/")[-1]
    (HERE / "cache").mkdir(exist_ok=True)
    out = HERE / "results" / tag
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    items = load_items(args.per_rel)
    tok, model = load_model(args.model, dtype=torch.bfloat16 if args.bf16 else torch.float32)
    L = len(model.model.layers)
    texts, meta = [], []
    for k, it in enumerate(items):
        for cond, pr, subj, tgt in [("true", it["prompt"], it["subj"], it["t_true"]),
                                    ("false", it["prompt"], it["subj"], it["t_false"]),
                                    ("fake", it["fake_prompt"], it["fake_subj"], it["t_true"])]:
            text = pr + tgt + "."
            enc = tok(text, return_offsets_mapping=True)
            offs = enc["offset_mapping"]
            s0 = pr.index(subj, 4)
            st = span_tokens(offs, s0, s0 + len(subj))
            tt = span_tokens(offs, len(pr), len(pr) + len(tgt))
            if not st or not tt or st[-1] >= tt[0]:
                continue
            texts.append(text)
            meta.append(dict(item=k, cond=cond, subj_tok=st, tgt_tok=tt, end=len(enc["input_ids"]) - 1))
    print(f"{len(items)} items, {len(texts)} texts", flush=True)
    d = model.config.hidden_size if hasattr(model.config, "hidden_size") else model.config.text_config.hidden_size
    resid = torch.zeros(len(texts), 3, L + 1, d, dtype=torch.float16)
    for m in meta:
        m["lp_sum"], m["lp_first"] = 0.0, 0.0
    with torch.no_grad():
        for b in range(0, len(texts), args.bs):
            enc = tok(texts[b:b + args.bs], return_tensors="pt", padding=True).to(DEV)
            o = model(**enc, output_hidden_states=True)
            lp = o.logits.float().log_softmax(-1)
            H = torch.stack(o.hidden_states, 1)
            for j in range(enc["input_ids"].shape[0]):
                m = meta[b + j]
                p = torch.tensor([m["subj_tok"][-1], m["tgt_tok"][-1], m["end"]], device=DEV)
                resid[b + j] = H[j][:, p].permute(1, 0, 2).half().cpu()
                ids = enc["input_ids"][j]
                l = [lp[j, t - 1, ids[t]].item() for t in m["tgt_tok"]]
                m["lp_sum"], m["lp_first"], m["ntok"] = sum(l), l[0], len(l)
                m["lp_end"] = lp[j, m["end"] - 1, ids[m["end"]]].item()
    print(f"done {time.time()-t0:.0f}s", flush=True)
    torch.save(dict(resid=resid, meta=meta, items=items), HERE / "cache" / f"cf_{tag}.pt")
    (out / "cf_meta.json").write_text(json.dumps(dict(meta=meta, items=items)))


if __name__ == "__main__":
    main()
