"""Follow-up stimuli (v2) for the reasoning-vs-facts pilot. Same row schema as prompts.py.

Changes vs v1 (prompts.py):
  * fact rows are copied from v1 prompts.json (snapshot; pilot-1 files are not touched)
  * bigger sets: arith_add 300, arith_mul 2..12 both orders, taxonomy 15 categories x 8
  * syllog_v1   the original design (valid A->B->C vs one-premise distractor D->E): shallow cue confounded
  * syllog_ctrl controlled design: two chains of the SAME length (2 or 3 hops), every middle term repeated
                in both chains; true = end of the queried chain, false = end of the other chain (invalid
                cross-chain conclusion). The "answer sits next to a repeated term" cue is matched.
  * ctx_conflict / ctx_nonce in 4 story formats (story / imagine / fact sheet / reported speech), and ~2x the
    counterfactual pairs (two random pairings per relation)
Usage: python prompts_v2.py -> prompts_v2.json
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import prompts as P1

HERE = Path(__file__).parent
PREFIX, REL, nonce, derange = P1.PREFIX, P1.REL, P1.nonce, P1.derange
row, pairs, swap_within = P1.row, P1.pairs, P1.swap_within

FORMATS = {
    "story": ("In this story, ", " ", " So, in this story, "),
    "imagine": ("Imagine a world where the following is true. ", " ", " In that world, "),
    "sheet": ("Fictional fact sheet:\n- ", "\n- ", "\nAccording to the fact sheet, "),
    "speech": ("My friend told me two things. First, ", " Second, ", " So, according to my friend, "),
}


def fmt(f, ctx, q):
    a, sep, b = FORMATS[f]
    return a + sep.join(ctx) + b + q


def fact_rows():
    return [r for r in json.loads((HERE / "prompts.json").read_text()) if r["dom"] == "fact"]


def arith(rng):
    add, seen = [], set()
    while len(add) < 360:
        a, b = rng.randint(11, 79), rng.randint(2, 49)
        if (a, b) not in seen:
            seen.add((a, b))
            add.append((a, b))
    items, pool = [], add[:]
    rng.shuffle(pool)
    while len(pool) >= 2:
        x = pool.pop()
        j = next((k for k, y in enumerate(pool) if 1 <= abs(sum(x) - sum(y)) <= 3), None)
        if j is None:
            continue
        y = pool.pop(j)
        for p, q in ((x, y), (y, x)):
            items.append((len(items), f"{p[0]} + {p[1]} =", str(p[0]), str(sum(p)), str(sum(q))))
    mul = [(a, b) for a in range(2, 13) for b in range(2, 13) if a != b]
    rng.shuffle(mul)
    mitems = swap_within(rng, [(f"{a} × {b} =", str(a), str(a * b)) for a, b in mul])
    mitems = [m for m in mitems if m[3] != m[4]]
    return pairs("arith_add", items, rng) + pairs("arith_mul", mitems, rng)


def taxonomy(rng):
    cats = {"bird": ["sparrow", "eagle", "robin", "owl", "parrot", "pigeon", "crow", "hawk"],
            "fish": ["salmon", "trout", "tuna", "shark", "cod", "carp", "herring", "sardine"],
            "tree": ["oak", "pine", "maple", "birch", "willow", "cedar", "elm", "spruce"],
            "flower": ["rose", "tulip", "daisy", "lily", "orchid", "sunflower", "daffodil", "violet"],
            "tool": ["hammer", "wrench", "screwdriver", "saw", "chisel", "drill", "pliers", "shovel"],
            "musical instrument": ["violin", "piano", "trumpet", "flute", "guitar", "cello", "drum", "harp"],
            "vegetable": ["carrot", "potato", "onion", "cabbage", "lettuce", "spinach", "celery", "radish"],
            "fruit": ["apple", "banana", "cherry", "mango", "pear", "peach", "plum", "grape"],
            "insect": ["ant", "beetle", "bee", "wasp", "moth", "butterfly", "grasshopper", "mosquito"],
            "vehicle": ["car", "truck", "bus", "tractor", "van", "motorcycle", "taxi", "lorry"],
            "mammal": ["dog", "horse", "whale", "lion", "tiger", "rabbit", "bear", "wolf"],
            "reptile": ["snake", "lizard", "crocodile", "turtle", "iguana", "alligator", "gecko", "tortoise"],
            "weapon": ["sword", "rifle", "spear", "dagger", "pistol", "axe", "bow", "cannon"],
            "garment": ["shirt", "jacket", "skirt", "coat", "sweater", "dress", "blouse", "trousers"],
            "metal": ["iron", "copper", "silver", "gold", "zinc", "tin", "nickel", "aluminium"]}
    items = []
    for c, ms in cats.items():
        for m in ms:
            art = "An" if m[0] in "aeiou" else "A"
            items.append((f"{art} {m} is a kind of", m, c))
    return pairs("taxonomy", swap_within(rng, items), rng)


SREL = [r for r, s in REL.items() if s["t"].startswith("{s}")]


def ctx_conflict(rng, n_pairings=2):
    out, k = [], 0
    for rel in SREL:
        t, facts = REL[rel]["t"], REL[rel]["facts"]
        seen = set()
        for _ in range(n_pairings):
            idx = list(range(len(facts)))
            rng.shuffle(idx)
            for a, b in zip(idx[0::2], idx[1::2]):
                (s1, o1), (s2, o2) = facts[a], facts[b]
                if o1 == o2 or frozenset((a, b)) in seen:
                    continue
                seen.add(frozenset((a, b)))
                for (sq, oq_w), (so, oo_w) in (((s1, o1), (s2, o2)), ((s2, o2), (s1, o1))):
                    ctx = [t.format(s=sq, o=oo_w), t.format(s=so, o=oq_w)]
                    rng.shuffle(ctx)
                    q = t.format(s=sq, o="@").split("@")[0].rstrip()
                    for f in FORMATS:
                        out += pairs("ctx_conflict", [(f"{k}:{f}", fmt(f, ctx, q), sq, oo_w, oq_w)], rng, sub=f"{f}|{rel}")
                    k += 1
    return out


def ctx_nonce(rng, n_per_rel=50):
    out, k, used = [], 0, set()

    def nw():
        while True:
            w = nonce(rng, rng.choice([2, 3])).capitalize()
            if w not in used:
                used.add(w)
                return w
    for rel in SREL:
        t = REL[rel]["t"]
        for _ in range(n_per_rel // 2):
            s1, s2, o1, o2 = nw(), nw(), nw(), nw()
            for sq, oq, so, oo in ((s1, o1, s2, o2), (s2, o2, s1, o1)):
                ctx = [t.format(s=sq, o=oq), t.format(s=so, o=oo)]
                rng.shuffle(ctx)
                q = t.format(s=sq, o="@").split("@")[0].rstrip()
                f = list(FORMATS)[k % 4]
                out += pairs("ctx_nonce", [(f"{k}:{f}", fmt(f, ctx, q), sq, oq, oo)], rng, sub=f"{f}|{rel}")
                k += 1
    return out


def syllogs(rng, n=300):
    used = set()

    def nw():
        while True:
            w = nonce(rng, 2) + "s"
            if w not in used and len(w) <= 9:
                used.add(w)
                return w
    out = []
    for i in range(n):  # v1 design
        A, B, C, D, E = (nw() for _ in range(5))
        prem = [f"All {A} are {B}.", f"All {B} are {C}.", f"All {D} are {E}."]
        rng.shuffle(prem)
        out += pairs("syllog_v1", [(i, "Premises: " + " ".join(prem) + f" Conclusion: all {A} are", A, C, E)], rng)
    for i in range(n):  # controlled design
        hops = 2 if i % 2 == 0 else 3
        c1 = [nw() for _ in range(hops + 1)]
        c2 = [nw() for _ in range(hops + 1)]
        prem = [f"All {x} are {y}." for ch in (c1, c2) for x, y in zip(ch, ch[1:])]
        rng.shuffle(prem)
        q, o = (c1, c2) if rng.random() < 0.5 else (c2, c1)
        out += pairs("syllog_ctrl", [(i, "Premises: " + " ".join(prem) + f" Conclusion: all {q[0]} are", q[0], q[-1], o[-1])],
                     rng, sub=f"hop{hops}")
    return out


def build(seed=1):
    rng = random.Random(seed)
    v1 = json.loads((HERE / "prompts.json").read_text())
    keep = [r for r in v1 if r["dom"] in ("fact", "common", "defin")]
    return keep + taxonomy(rng) + arith(rng) + ctx_conflict(rng) + ctx_nonce(rng) + syllogs(rng)


if __name__ == "__main__":
    rows = build()
    (HERE / "prompts_v2.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False))
    from collections import Counter
    c = Counter(r["dom"] for r in rows if r["cond"] == "true")
    print(len(rows), dict(c))
    seen = set()
    for r in rows:
        key = (r["dom"], r["sub"].split("|")[0])
        if key not in seen and r["cond"] == "true":
            seen.add(key)
            print(f"[{key}] {r['text']!r} | false={r['ans_false']!r} subj={r['text'][slice(*r['subj_span'])]!r}")
