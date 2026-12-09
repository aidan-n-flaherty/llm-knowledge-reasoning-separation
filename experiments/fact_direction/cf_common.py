"""Shared helpers for the follow-up experiments (CounterFact-based).

CounterFact (NeelNanda/counterfact-tracing, local HF cache) has ~22k facts over 34 Wikidata
relations, many about obscure subjects, so a good fraction is genuinely unknown to small models.
"""
from __future__ import annotations

import random
from pathlib import Path

import torch

HERE = Path(__file__).parent
import os
DEV = os.environ.get("DEV", "cuda")
PREFIX = "Note: "
ONSETS = ["z", "v", "k", "t", "m", "br", "dr", "gl", "kr", "pl", "s", "th", "qu", "f", "n", "l", "r", "g", "d", "b"]
VOWELS = ["a", "e", "i", "o", "u", "ae", "y", "ou"]
CODAS = ["", "n", "r", "th", "l", "s", "x", "rn", "nd", "v"]


def nonce(rng, syll):
    return "".join(rng.choice(ONSETS) + rng.choice(VOWELS) + rng.choice(CODAS) for _ in range(syll))


def fake_subject(rng, subj):
    # same number of words as the real subject, capitalised nonce words
    n = max(1, min(3, len(subj.split())))
    return " ".join(nonce(rng, rng.choice([2, 2, 3])).capitalize() for _ in range(n))


def load_items(per_rel=60, seed=0):
    from datasets import load_dataset
    d = load_dataset("NeelNanda/counterfact-tracing", split="train")
    rng = random.Random(seed)
    by = {}
    for i, r in enumerate(d):
        by.setdefault(r["relation_id"], []).append(i)
    items = []
    for rel in sorted(by):
        idx = by[rel][:]
        rng.shuffle(idx)
        for i in idx[:per_rel]:
            r = d[i]
            subj = r["subject"].strip()
            p = r["prompt"]
            if subj not in p or not r["target_true"].strip() or not r["target_false"].strip():
                continue
            fs = fake_subject(rng, subj)
            items.append(dict(cid=i, rel=rel, subj=subj, prompt=PREFIX + p, fake_subj=fs,
                              fake_prompt=PREFIX + p.replace(subj, fs, 1),
                              t_true=r["target_true"], t_false=r["target_false"]))
    return items


def span_tokens(offsets, start, end):
    return [i for i, (a, b) in enumerate(offsets) if a < end and b > start and b > a]


def load_model(name, dtype=torch.float32, dev=None):
    dev = dev or DEV
    if dev == "cuda" and os.environ.get("MEM_GB"):  # optional cap on GPU memory
        torch.cuda.set_per_process_memory_fraction(float(os.environ["MEM_GB"]) * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    tok.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype).to(dev).eval()
    return tok, model


def mixer(layer):
    return layer.self_attn if hasattr(layer, "self_attn") else layer.linear_attn
