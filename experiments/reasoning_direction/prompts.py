"""Stimuli for the reasoning-vs-facts extension of the fact-direction pilot.

Every item is a same-prompt true/false pair: identical text up to the answer span, answer
swapped with another item's answer from the same domain (so the true and false *sets* contain
the same answer tokens). Domains, ordered from "pure recall" to "pure reasoning":

  fact          contingent entity facts, reused from ../fact_direction/prompts.json (+ fictional rows)
  common        commonsense / physical regularities ("When you heat ice, it melts.")
  taxonomy      lexical category membership ("A sparrow is a kind of bird.")
  defin         definitional / mathematical "axioms" ("A triangle has three sides.", parity, primes)
  arith_mul     single-digit multiplication (rote-memorised arithmetic)
  arith_add     2-digit + 1/2-digit addition (computed); false answer is a near miss (|d| <= 3)
  ctx_conflict  in-context *counterfactual* about real entities: the context says
                "Paris is the capital of Denmark. Berlin is the capital of France." and the query
                is "Paris is the capital of" -> context-true Denmark vs world-true France
  ctx_nonce     the same with nonce entities (pure in-context lookup, no world knowledge)
  syllog        syllogisms over nonce terms with an in-context distractor premise:
                "All A are B. All B are C. All D are E. So all A are" C (valid) vs E (invalid)

Each row: dom, iid, cond (true/false), text, prompt (text before the answer, no trailing space),
ans, ans_true, ans_false, subj_span, ans_span (char offsets in text).
Usage: python prompts.py -> prompts.json
"""
from __future__ import annotations

import json
import random
from pathlib import Path

HERE = Path(__file__).parent
import importlib.util  # noqa: E402

_spec = importlib.util.spec_from_file_location("fact_prompts", HERE.parent / "fact_direction" / "prompts.py")
_fp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_fp)
REL, PREFIX, nonce, derange = _fp.REL, _fp.PREFIX, _fp.nonce, _fp.derange

NUM = {0: "zero", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine",
       10: "ten", 11: "eleven", 12: "twelve", 13: "thirteen", 14: "fourteen", 15: "fifteen", 16: "sixteen",
       17: "seventeen", 18: "eighteen", 19: "nineteen", 20: "twenty", 24: "twenty-four", 60: "sixty",
       90: "ninety", 100: "one hundred", 180: "one hundred and eighty", 360: "three hundred and sixty"}


def row(dom, iid, cond, prompt_body, subj, ans, ans_true, ans_false, tail=".", sub=None):
    prompt = PREFIX + prompt_body
    text = prompt + " " + ans + tail
    s0 = text.index(subj, len(PREFIX))
    a0 = len(prompt) + 1
    return dict(dom=dom, sub=sub or dom, iid=f"{dom}:{iid}", cond=cond, text=text, prompt=prompt, ans=ans,
                ans_true=ans_true, ans_false=ans_false, subj=subj, subj_span=[s0, s0 + len(subj)], ans_span=[a0, a0 + len(ans)])


def pairs(dom, items, rng, sub=None):
    """items: list of (iid, prompt_body, subj, true_ans, false_ans) -> 2 rows each"""
    out = []
    for iid, body, subj, t, f in items:
        assert t != f, (dom, body, t, f)
        out.append(row(dom, iid, "true", body, subj, t, t, f, sub=sub))
        out.append(row(dom, iid, "false", body, subj, f, t, f, sub=sub))
    return out


def swap_within(rng, items):
    """items: (body, subj, true_ans) -> add a false answer drawn from the other items' answers (derangement)"""
    fa = derange(rng, [a for _, _, a in items])
    return [(i, b, s, a, f) for i, ((b, s, a), f) in enumerate(zip(items, fa))]


# ------------------------------------------------------------------ fact (reuse)
def fact_rows():
    src = json.loads((HERE.parent / "fact_direction" / "prompts.json").read_text())
    by = {}
    for r in src:
        by.setdefault(r["fid"], {})[r["cond"]] = r
    rows = []
    for fid, d in by.items():
        t, f, fi = d["true"], d["false"], d["fictional"]
        for cond, r in (("true", t), ("false", f), ("fictional", fi)):
            text = r["text"]
            s0 = text.lower().index(r["subj"].lower(), len(PREFIX))
            o0 = text.rindex(r["obj"])
            rows.append(dict(dom="fact", sub=r["rel"], iid="fact:" + fid, cond=cond, text=text, prompt=text[:o0].rstrip(),
                             ans=r["obj"], ans_true=t["obj"], ans_false=f["obj"], subj=r["subj"],
                             subj_span=[s0, s0 + len(r["subj"])], ans_span=[o0, o0 + len(r["obj"])]))
    return rows


# ------------------------------------------------------------------ arithmetic
def arith(rng):
    add, seen = [], set()
    while len(add) < 120:
        a, b = rng.randint(11, 49), rng.randint(2, 39)
        if (a, b) not in seen:
            seen.add((a, b))
            add.append((a, b))
    # pair items whose sums differ by 1..3 and swap their answers (matched answer-token sets)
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
    mul = [(a, b) for a in range(2, 10) for b in range(2, 10) if a <= b]
    rng.shuffle(mul)
    mul = mul[:36]
    mitems = swap_within(rng, [(f"{a} × {b} =", str(a), str(a * b)) for a, b in mul])
    # a derangement over values can still repeat a correct product (e.g. 2x6 vs 3x4) -> re-draw those
    mitems = [m for m in mitems if m[3] != m[4]]
    return pairs("arith_add", items, rng) + pairs("arith_mul", mitems, rng)


# ------------------------------------------------------------------ definitional / "axioms"
def defin(rng):
    shapes = [("triangle", 3), ("square", 4), ("pentagon", 5), ("hexagon", 6), ("heptagon", 7), ("octagon", 8),
              ("nonagon", 9), ("decagon", 10)]
    units = [("A week has", "week", 7, "days"), ("A year has", "year", 12, "months"), ("A day has", "day", 24, "hours"),
             ("An hour has", "hour", 60, "minutes"), ("A decade has", "decade", 10, "years"),
             ("A century has", "century", 100, "years"), ("A dozen eggs is", "dozen", 12, "eggs"),
             ("A pair of shoes is", "pair", 2, "shoes"), ("A trio has", "trio", 3, "members"),
             ("A quartet has", "quartet", 4, "members"), ("A bicycle has", "bicycle", 2, "wheels"),
             ("A tricycle has", "tricycle", 3, "wheels"), ("A right angle measures", "right angle", 90, "degrees"),
             ("A full circle measures", "full circle", 360, "degrees"), ("A straight angle measures", "straight angle", 180, "degrees"),
             ("A single die has", "die", 6, "faces")]
    out = []
    # shapes + units: number word swapped (within the group), unit word kept after the answer
    sh = [(f"A {s} has", s, NUM[n]) for s, n in shapes]
    for i, b, s, t, f in swap_within(rng, sh):
        out += [row("defin", f"shape{i}", c, b, s, a, t, f, tail=" sides.", sub="shape_sides") for c, a in (("true", t), ("false", f))]
    un = [(b, s, NUM[n]) for b, s, n, _ in units]
    unit_word = {b: u for b, _, _, u in units}
    for i, b, s, t, f in swap_within(rng, un):
        out += [row("defin", f"unit{i}", c, b, s, a, t, f, tail=f" {unit_word[b]}.", sub="units") for c, a in (("true", t), ("false", f))]
    # parity and primality: two-way answers, balanced
    evens, odds = [2, 4, 6, 8, 10, 12, 14, 16], [3, 5, 7, 9, 11, 13, 15, 17]
    for n in evens + odds:
        t, f = ("even", "odd") if n % 2 == 0 else ("odd", "even")
        b = f"{NUM[n].capitalize()} is an"
        out += [row("defin", f"par{n}", c, b, NUM[n].capitalize(), a, t, f, tail=" number.", sub="parity") for c, a in (("true", t), ("false", f))]
    primes, comps = [2, 3, 5, 7, 11, 13, 17, 19], [4, 6, 8, 9, 10, 12, 14, 15]
    for n in primes + comps:
        t, f = ("prime", "composite") if n in primes else ("composite", "prime")
        b = f"{NUM[n].capitalize()} is a"
        out += [row("defin", f"prime{n}", c, b, NUM[n].capitalize(), a, t, f, tail=" number.", sub="prime") for c, a in (("true", t), ("false", f))]
    # logical / definitional category truths
    logic = [("Every square is a", "square", "rectangle"), ("Every bachelor is an unmarried", "bachelor", "man"),
             ("Every widow is a", "widow", "woman"), ("Every puppy is a young", "puppy", "dog"),
             ("Every kitten is a young", "kitten", "cat"), ("Every calf is a young", "calf", "cow"),
             ("Every circle is a", "circle", "shape"), ("Every Monday is a", "Monday", "day")]
    for i, b, s, t, f in swap_within(rng, logic):
        out += [row("defin", f"logic{i}", c, b, s, a, t, f, sub="definition") for c, a in (("true", t), ("false", f))]
    return out


# ------------------------------------------------------------------ taxonomy
def taxonomy(rng):
    cats = {"bird": ["sparrow", "eagle", "robin", "owl"], "fish": ["salmon", "trout", "tuna", "shark"],
            "tree": ["oak", "pine", "maple", "birch"], "flower": ["rose", "tulip", "daisy", "lily"],
            "tool": ["hammer", "wrench", "screwdriver", "saw"], "musical instrument": ["violin", "piano", "trumpet", "flute"],
            "vegetable": ["carrot", "potato", "onion", "cabbage"], "fruit": ["apple", "banana", "cherry", "mango"],
            "insect": ["ant", "beetle", "bee", "wasp"], "vehicle": ["car", "truck", "bus", "tractor"]}
    items = []
    for c, ms in cats.items():
        for m in ms:
            art = "An" if m[0] in "aeiou" else "A"
            items.append((f"{art} {m} is a kind of", m, c))
    return pairs("taxonomy", swap_within(rng, items), rng)


# ------------------------------------------------------------------ commonsense / physical
def common(rng):
    # antonym pairs: each pair contributes two items whose answers are each other's false answer
    P = [("When you heat ice, it", "ice", "melts", "When you cool water below zero, it", "water", "freezes"),
         ("If you drop a ball, it", "ball", "falls", "If you let go of a helium balloon, it", "balloon", "rises"),
         ("A stone thrown into a lake will", "stone", "sink", "A piece of wood thrown into a lake will", "wood", "float"),
         ("Fire feels", "Fire", "hot", "Snow feels", "Snow", "cold"),
         ("Lemon juice tastes", "Lemon", "sour", "Honey tastes", "Honey", "sweet"),
         ("At midnight the sky is", "midnight", "dark", "At noon the sky is", "noon", "bright"),
         ("A feather is very", "feather", "light", "An anvil is very", "anvil", "heavy"),
         ("A desert is usually", "desert", "dry", "A swamp is usually", "swamp", "wet"),
         ("Compared to a mouse, an elephant is", "elephant", "bigger", "Compared to an elephant, a mouse is", "mouse", "smaller"),
         ("Compared to a cheetah, a turtle is", "turtle", "slower", "Compared to a turtle, a cheetah is", "cheetah", "faster"),
         ("After running a marathon, people feel", "marathon", "tired", "After a long night of sleep, people feel", "sleep", "rested"),
         ("A glass dropped on concrete will usually", "glass", "break", "A rubber ball dropped on concrete will usually", "rubber", "bounce"),
         ("Water poured on a fire makes it", "Water", "weaker", "Wind blowing on a small flame makes a bonfire", "Wind", "stronger"),
         ("In winter, days are usually", "winter", "shorter", "In summer, days are usually", "summer", "longer"),
         ("An empty bucket is", "empty", "lighter", "A full bucket is", "full", "heavier")]
    items = []
    for k, (b1, s1, a1, b2, s2, a2) in enumerate(P):
        items.append((2 * k, b1, s1, a1, a2))
        items.append((2 * k + 1, b2, s2, a2, a1))
    return pairs("common", items, rng)


# ------------------------------------------------------------------ in-context domains
SREL = [r for r, s in REL.items() if s["t"].startswith("{s}")]  # templates that start with the subject


def ctx_conflict(rng):
    """context swaps two real facts; query asks for the context answer"""
    out, k = [], 0
    for rel in SREL:
        t, facts = REL[rel]["t"], REL[rel]["facts"]
        idx = list(range(len(facts)))
        rng.shuffle(idx)
        for a, b in zip(idx[0::2], idx[1::2]):
            (s1, o1), (s2, o2) = facts[a], facts[b]
            if o1 == o2:
                continue
            for (sq, oq_world), (so, oo_world) in (((s1, o1), (s2, o2)), ((s2, o2), (s1, o1))):
                # context: sq -> oo_world, so -> oq_world. Query sq: ctx-true = oo_world, world-true = oq_world
                ctx = [t.format(s=sq, o=oo_world), t.format(s=so, o=oq_world)]
                rng.shuffle(ctx)
                q = t.format(s=sq, o="@").split("@")[0].rstrip()
                body = "In this story, " + " ".join(ctx) + " So, in this story, " + q
                out += pairs("ctx_conflict", [(k, body, sq, oo_world, oq_world)], rng, sub=rel)
                k += 1
    # subj span = first mention of the queried subject (in the context): fine for the subj readout
    return out


def ctx_nonce(rng, n_per_rel=12):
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
                body = "In this story, " + " ".join(ctx) + " So, in this story, " + q
                out += pairs("ctx_nonce", [(k, body, sq, oq, oo)], rng, sub=rel)
                k += 1
    return out


def syllog(rng, n=80):
    used, out = set(), []

    def nw():
        while True:
            w = nonce(rng, 2) + "s"
            if w not in used and len(w) <= 9:
                used.add(w)
                return w
    for i in range(n):
        A, B, C, D, E = (nw() for _ in range(5))
        prem = [f"All {A} are {B}.", f"All {B} are {C}.", f"All {D} are {E}."]
        order = [0, 1, 2]
        rng.shuffle(order)
        body = "Premises: " + " ".join(prem[j] for j in order) + f" Conclusion: all {A} are"
        out += pairs("syllog", [(i, body, A, C, E)], rng)
    return out


def build(seed=0):
    rng = random.Random(seed)
    return fact_rows() + common(rng) + taxonomy(rng) + defin(rng) + arith(rng) + ctx_conflict(rng) + ctx_nonce(rng) + syllog(rng)


if __name__ == "__main__":
    rows = build()
    (HERE / "prompts.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False))
    from collections import Counter
    print(len(rows), Counter((r["dom"], r["cond"]) for r in rows))
    seen = set()
    for r in rows:
        if r["dom"] not in seen or r["dom"] == "defin" and r["sub"] not in seen:
            seen |= {r["dom"], r["sub"]}
            for c in ("true", "false"):
                rr = next(x for x in rows if x["iid"] == r["iid"] and x["cond"] == c)
                print(f"[{rr['dom']}/{rr['sub']}/{c}] {rr['text']!r}  subj={rr['text'][slice(*rr['subj_span'])]!r} ans={rr['text'][slice(*rr['ans_span'])]!r}")
