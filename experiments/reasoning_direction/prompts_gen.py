"""Held-out reasoning domains for the generalisation test of the fact-removal subspaces (never used to fit or
penalise any subspace). Same row schema as prompts.py.
  induct    in-context induction over nonce words: "Sequence: zor bik tam zor bik tam zor bik" -> tam (vs bik)
  arith_sub 2-digit subtraction, near-miss false answer (answers swapped between items, as for addition)
  compare   "Of 47 and 74, the larger number is" -> 74 (vs 47)
Usage: python prompts_gen.py -> prompts_gen.json
"""
import json
import random
from pathlib import Path

import prompts as P1

HERE = Path(__file__).parent


def build(seed=7):
    rng = random.Random(seed)
    out, used = [], set()

    def nw():
        while True:
            w = P1.nonce(rng, 1)
            if w not in used and 3 <= len(w) <= 6:
                used.add(w)
                return w
    for i in range(200):
        k = rng.choice([3, 4])
        pat = [nw() for _ in range(k)]
        reps = rng.choice([2, 3])
        cut = rng.randint(1, k - 1)
        seq = pat * reps + pat[:cut]
        t, f = pat[cut], pat[cut - 1] if rng.random() < 0.5 else pat[(cut + 1) % k]
        if f == t:
            f = pat[(cut + 2) % k]
        out += P1.pairs("induct", [(i, "Sequence: " + " ".join(seq), seq[0], t, f)], rng)
    subs, seen = [], set()
    while len(subs) < 240:
        a, b = rng.randint(30, 99), rng.randint(11, 29)
        if (a, b) not in seen:
            seen.add((a, b))
            subs.append((a, b))
    items, pool = [], subs[:]
    while len(pool) >= 2 and len(items) < 200:
        x = pool.pop()
        j = next((k for k, y in enumerate(pool) if 1 <= abs((x[0] - x[1]) - (y[0] - y[1])) <= 3), None)
        if j is None:
            continue
        y = pool.pop(j)
        for p, q in ((x, y), (y, x)):
            items.append((len(items), f"{p[0]} - {p[1]} =", str(p[0]), str(p[0] - p[1]), str(q[0] - q[1])))
    out += P1.pairs("arith_sub", items, rng)
    cmp_, seen = [], set()
    while len(cmp_) < 200:
        a, b = rng.randint(10, 99), rng.randint(10, 99)
        if a != b and (a, b) not in seen:
            seen.add((a, b))
            cmp_.append((len(cmp_), f"Of {a} and {b}, the larger number is", str(a), str(max(a, b)), str(min(a, b))))
    out += P1.pairs("compare", cmp_, rng)
    return out


if __name__ == "__main__":
    rows = build()
    (HERE / "prompts_gen.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False))
    from collections import Counter
    print(len(rows), Counter(r["dom"] for r in rows if r["cond"] == "true"))
    for d in ("induct", "arith_sub", "compare"):
        r = next(x for x in rows if x["dom"] == d)
        print(repr(r["text"]), r["ans_false"], repr(r["text"][slice(*r["subj_span"])]))
