"""Follow-up A2: relation prior of each target, log p(target | prompt with a fictional subject),
averaged over 3 fictional subjects. PMI = log p(target | real subject) - prior is the
subject-specific evidence ("confidence that comes from knowing the subject").
Usage: python lp_prior.py --model Qwen/Qwen3.5-0.8B-Base
"""
from __future__ import annotations

import argparse
import json
import random

import numpy as np
import torch

from cf_common import DEV, HERE, fake_subject, load_items, load_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-0.8B-Base")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--bf16", action="store_true")
    args = ap.parse_args()
    tag = args.model.split("/")[-1]
    items = load_items(60)
    tok, model = load_model(args.model, dtype=torch.bfloat16 if args.bf16 else torch.float32)
    rng = random.Random(7)
    jobs = []
    for k, it in enumerate(items):
        body = it["prompt"][len("Note: "):]
        for j in range(args.k):
            pr = "Note: " + body.replace(it["subj"], fake_subject(rng, it["subj"]), 1)
            for which in ("t_true", "t_false"):
                jobs.append((k, which, pr, it[which]))
    out = np.zeros((len(items), 2, args.k))
    cnt = np.zeros((len(items), 2), int)
    with torch.no_grad():
        for b in range(0, len(jobs), args.bs):
            ch = jobs[b:b + args.bs]
            texts = [pr + tg for _, _, pr, tg in ch]
            enc = tok(texts, return_tensors="pt", padding=True).to(DEV)
            lp = model(**enc).logits.float().log_softmax(-1)
            for j, (k, which, pr, tg) in enumerate(ch):
                n0 = len(tok(pr)["input_ids"])
                n1 = int(enc["attention_mask"][j].sum())
                ids = enc["input_ids"][j]
                s = sum(lp[j, t - 1, ids[t]].item() for t in range(n0, n1))
                w = 0 if which == "t_true" else 1
                out[k, w, cnt[k, w]] = s
                cnt[k, w] += 1
    (HERE / "results" / tag / "lp_prior.json").write_text(json.dumps(dict(prior_true=out[:, 0].mean(1).tolist(), prior_false=out[:, 1].mean(1).tolist())))
    print("done", flush=True)


if __name__ == "__main__":
    main()
