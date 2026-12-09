"""Build token-labelled documents for the token-labelling pilot (CPU, no model).

Each document is a list of sentences; each sentence is a list of (text, label, group) pieces.
Labels (ground truth comes from how the text was generated, not from any model):
  OTHER     everything not listed below
  KFACT     object of a famous real fact (pilot 2's 'fact' domain, e.g. "Paris is the capital of France")
  CFACT     object of a CounterFact fact (real, often obscure; whether the model knows it is decided later
            from the model's own prediction, so it can be split known / unknown)
  NOVEL     first mention of a value the model cannot know: synthetic bio attribute values
            (krs.data.generate fact mask) and first mentions of nonce in-context bindings
  LEXICAL   taxonomy / definitional answers ("a sparrow is a kind of bird")
  R_ARITH   the result of a computation ("58 + 24 = 82", templated word problems)
  R_CTX     a value that is recoverable only from earlier context (in-context lookup answer,
            open-book QA answer copied from the bio above)
  R_GSM     results after '=' in GSM8K worked solutions (real reasoning text)
Writes docs.json.  python build_docs.py
"""
from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from krs.data import generate as G  # noqa: E402  (read-only use)
from krs.data.dataset import FACT  # noqa: E402

LABELS = ["OTHER", "KFACT", "CFACT", "NOVEL", "LEXICAL", "R_ARITH", "R_CTX", "R_GSM"]
N_PEOPLE = 400  # first half is fine-tuned in stage 2 ("learn"), second half never trained ("ctrl")


def strip_note(t):
    return t[len("Note: "):] if t.startswith("Note: ") else t


def span_sentence(text, start, end, lab, group):
    return [(text[:start], "OTHER", group), (text[start:end], lab, group), (text[end:], "OTHER", group)]


def main():
    rng = random.Random(0)
    v2 = json.loads((ROOT / "experiments/reasoning_direction/prompts_v2.json").read_text())
    units = {k: [] for k in ["kfact", "cfact", "lex", "arith", "word", "ctx", "bio"]}

    # --- famous facts, taxonomy/definitions, arithmetic (true rows only) ---
    for r in v2:
        if r["cond"] != "true":
            continue
        t = strip_note(r["text"]); off = len(r["text"]) - len(t)
        a, b = r["ans_span"][0] - off, r["ans_span"][1] - off
        if r["dom"] == "fact":
            units["kfact"].append([span_sentence(t, a, b, "KFACT", r["iid"])])
        elif r["dom"] in ("taxonomy", "defin"):
            units["lex"].append([span_sentence(t, a, b, "LEXICAL", r["iid"])])
        elif r["dom"] in ("arith_add", "arith_mul"):
            units["arith"].append([span_sentence(t, a, b, "R_ARITH", r["iid"])])
        elif r["dom"] == "ctx_nonce" and r["sub"].startswith("story|"):
            # "In this story, A is the capital of B. C is the capital of D. So, in this story, C is the capital of D."
            sents = re.split(r"(?<=\.) ", t)
            if len(sents) != 3:
                continue
            ans = r["ans"]
            s1, s2, s3 = sents
            unit = []
            for s in (s1, s2):  # first mentions: the object of each binding is NOVEL
                m = re.search(r" is the \w+ of (.+)\.$", s) or re.search(r" (\S+)\.$", s)
                a2 = m.start(1)
                unit.append(span_sentence(s, a2, len(s) - 1, "NOVEL", r["iid"]))
            k = s3.rindex(ans)
            unit.append(span_sentence(s3, k, k + len(ans), "R_CTX", r["iid"]))
            units["ctx"].append(unit)

    # --- CounterFact (real facts, many obscure) ---
    from datasets import load_dataset
    cf = load_dataset("NeelNanda/counterfact-tracing", split="train")
    idx = list(range(len(cf))); rng.shuffle(idx)
    for i in idx[:500]:
        r = cf[i]
        p, o = r["prompt"], r["target_true"]
        if not o.strip() or not o.startswith(" "):
            continue
        t = p + o + "."
        units["cfact"].append([span_sentence(t, len(p) + 1, len(p) + len(o), "CFACT", f"cf:{i}")])

    # --- templated arithmetic word problems ---
    names = ["Sam", "Mia", "Omar", "Lena", "Raj", "Ivy", "Theo", "Nora"]
    things = ["marbles", "apples", "stamps", "coins", "books", "shells"]
    for k in range(200):
        n, th = rng.choice(names), rng.choice(things)
        x, y = rng.randint(11, 79), rng.randint(11, 59)
        if k % 2:
            pre = f"{n} had {x + y} {th} and gave away {y}, so {n} has {x + y} - {y} = "
            res = str(x)
        else:
            pre = f"{n} had {x} {th} and found {y} more, so {n} now has {x} + {y} = "
            res = str(x + y)
        t = pre + res + f" {th}."
        units["word"].append([span_sentence(t, len(pre), len(pre) + len(res), "R_ARITH", f"word:{k}")])

    # --- synthetic bios (fact mask from the generator) + open-book copy question ---
    prng = random.Random(7)
    people = G.make_people(N_PEOPLE, prng)
    for pi, p in enumerate(people):
        segs = G.bio_segments(p, prng)  # 6 sentences: [before, TEXT], [value, FACT], [".", TEXT]
        grp = f"bio:{pi}"
        sents = []
        for j in range(0, len(segs), 3):
            (bt, _), (vt, vtag), (at, _) = segs[j:j + 3]
            assert vtag == FACT
            bt = bt.lstrip(" ")
            sents.append([(bt + " ", "OTHER", grp), (vt.lstrip(" "), "NOVEL", grp), (at, "OTHER", grp)])
        sents = sents[:4]  # keep docs short: 4 of 6 attributes
        attr = prng.choice([a for a in G.ATTRS if any(p["attrs"][a] == s[1][0] for s in sents)])
        q = G.QA_TEMPLATES[attr].format(name=p["name"])
        sents.append([(f"Question: {q} Answer: ", "OTHER", grp), (p["attrs"][attr], "R_CTX", grp), (".", "OTHER", grp)])
        units["bio"].append((pi, sents))

    # --- mixed documents ---
    docs = []
    pools = {k: v[:] for k, v in units.items() if k != "bio"}
    for v in pools.values():
        rng.shuffle(v)
    ptr = {k: 0 for k in pools}

    def take(k):
        u = pools[k][ptr[k] % len(pools[k])]; ptr[k] += 1
        return u
    for pi, bio in units["bio"]:
        doc = [bio]
        for k in rng.sample(["kfact", "kfact", "cfact", "cfact", "lex", "arith", "word", "ctx"], 5):
            doc.append(take(k))
        rng.shuffle(doc)
        sents = [s for u in doc for s in u]
        docs.append(dict(kind="mixed", person=pi, learn=int(pi < N_PEOPLE // 2), sents=sents))

    # --- GSM8K worked solutions (real reasoning text): label the number after each '=' ---
    gsm = load_dataset("openai/gsm8k", "main", split="test")
    for i in range(60):
        q, a = gsm[i]["question"], gsm[i]["answer"]
        a = re.sub(r"<<[^>]*>>", "", a).split("####")[0].strip()
        sents = [[(q.strip(), "OTHER", f"gsm:{i}")]]
        for line in a.split("\n"):
            pieces, last = [], 0
            for m in re.finditer(r"= ?\$?(\d[\d,\.]*\d|\d)", line):
                pieces += [(line[last:m.start(1)], "OTHER", f"gsm:{i}"), (m.group(1), "R_GSM", f"gsm:{i}")]
                last = m.end(1)
            pieces.append((line[last:], "OTHER", f"gsm:{i}"))
            sents.append(pieces)
        docs.append(dict(kind="gsm", sents=sents))

    # --- natural paragraphs for qualitative heatmaps (no labels) ---
    nat = [json.loads(l) for l in open(ROOT / "data/natural.jsonl")]
    nat = [n for n in nat if n.get("domain") == "wiki"][:8]
    for n in nat:
        sents = [[(s, "OTHER", f"wiki:{n['pid']}")] for s in re.split(r"(?<=[\.\?!]) (?=[A-Z])", n["text"])]
        docs.append(dict(kind="wiki", sents=sents))

    (HERE / "docs.json").write_text(json.dumps(dict(labels=LABELS, n_people=N_PEOPLE, people=people, docs=docs)))
    from collections import Counter
    c = Counter(lab for d in docs for s in d["sents"] for _, lab, _ in s)
    print(len(docs), "docs;", Counter(d["kind"] for d in docs), "; spans:", c)
    d = docs[0]
    print(" ".join("".join(f"[{t}|{l}]" if l != "OTHER" else t for t, l, _ in s) for s in d["sents"]))


if __name__ == "__main__":
    main()
