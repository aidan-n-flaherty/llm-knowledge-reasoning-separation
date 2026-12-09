"""Shared pieces for the "I don't know" (IDK) variants of the dense block.

IDK answer = the single token " unknown" (SmolLM2 id 6552). It is not the first token of any attribute value
(checked in test_idk.py), so it never competes with a real answer in the prior trie.

Unknown people: extra people whose names appear in training only in closed-QA rows answered " unknown"
(tag TEXT, so pass 1 and pass 2 both train it with plain CE). Names are drawn with a separate seed and every
name of the 5k-person population is excluded, so reserve (never-seen) people stay never-seen.
"""
import os, random, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import numpy as np
import synth as S

IDK_STR = " unknown"
IDK = S.enc(IDK_STR)[0]
assert S.enc(IDK_STR) == [IDK]
UNK_SEED = 777
UNK_ENT0 = 100_000          # entity ids of unknown people: >= 0 (gate open), outside the population's range


def unknown_people(n_people, seed, k):
    """k people with names not in make_people(n_people, seed). ids UNK_ENT0 + j."""
    taken = {p["name"] for p in S.make_people(n_people, seed)}
    cand = S.make_people(k * 3 + 1000, UNK_SEED)
    out = []
    for p in cand:
        if p["name"] in taken:
            continue
        out.append({**p, "id": UNK_ENT0 + len(out)})
        taken.add(p["name"])
        if len(out) == k:
            break
    assert len(out) == k
    return out


def unknown_docs(people, epochs, qa_per_person=3, seed=0):
    """closed-QA docs answered " unknown"; same template mix as epoch_examples (4 templates)."""
    docs = []
    for ep in range(epochs):
        rng = random.Random(seed * 1_000_003 + 50_000 + ep)
        ex = []
        for p in people:
            for _ in range(qa_per_person):
                a = rng.choice(S.ATTRS)
                ex.append(S.flatten([S.piece(S.question_text(p, a, rng.randrange(4)), S.PROMPT),
                                     S.piece(IDK_STR, S.TEXT)], p["id"]))
        rng.shuffle(ex)
        docs += ex
    return docs


def interleave(base, extra):
    """Merge two row sets (tuples of 4 arrays) so `extra` rows are spread evenly through `base`."""
    nb, ne = base[0].shape[0], extra[0].shape[0]
    key = np.concatenate([np.arange(nb) / nb, (np.arange(ne) + 0.5) / ne])
    order = np.argsort(key, kind="stable")
    return tuple(np.concatenate([b, e])[order] for b, e in zip(base, extra))
