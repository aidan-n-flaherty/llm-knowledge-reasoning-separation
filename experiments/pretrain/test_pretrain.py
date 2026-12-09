"""Unit tests (plan §6.1). CPU-only:  python -m pytest -q experiments/pretrain/test_pretrain.py"""
import math, os, random, sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import synth as S
from model import LM, Cfg


def small(mem_layer):
    return Cfg(vocab=49152, d=64, n_layers=4, n_heads=4, n_kv=2, ffn=128, ctx=64, n_ent=10, mem_layer=mem_layer)


def test_memory_off_is_exact_zero():
    for ml in (2, 4):  # mid and late
        torch.manual_seed(0)
        m = LM(small(ml))
        torch.nn.init.normal_(m.memory.out.weight, std=0.5)  # make the memory non-trivial
        x = torch.randint(0, 1000, (3, 20))
        ent = torch.tensor([[-1] * 20, [3] * 20, [-1] * 10 + [5] * 10])
        off = m(x, ent, False); on = m(x, ent, True); base = m(x)
        assert torch.equal(off, base)
        assert torch.equal(on[0], off[0])  # web row: memory on == off exactly
        assert not torch.allclose(on[1], off[1])
        if ml == 4:  # late: per-token, positions with entity -1 unaffected
            assert torch.equal(on[2, :10], off[2, :10])


def test_prior_targets():
    tr = S.trie()
    assert np.allclose(tr.p.sum(1), 1.0, atol=1e-6)
    for a in S.ATTRS:  # chain rule: summed conditional entropies along each value = log #values (prefix-free values)
        H = np.mean([sum(tr.entropy[n] for n in tr.nodes(a, ids)) for ids in tr.value_ids[a]])
        assert abs(H / math.log(2) - S.ATTR_PRIOR_BITS[a]) < 1e-3, (a, H / math.log(2), S.ATTR_PRIOR_BITS[a])
        assert len(set(tr.value_ids[a])) == len(S.VALUES[a])


def test_fact_mask_alignment():
    people = S.make_people(50, 0)
    rng = random.Random(0)
    for p in people[:20]:
        tok, tag, ent, node = S.flatten(S.bio_pieces(p, rng), p["id"])
        tok, tag = np.array(tok), np.array(tag)
        spans, cur = [], []
        for t, g in zip(tok, tag):
            if g == S.FACT:
                cur.append(t)
            elif cur:
                spans.append(S.decode(cur)); cur = []
        assert sorted(spans) == sorted(" " + v for v in p["attrs"].values())
        assert all(n >= 0 for n, g in zip(node, tag) if g == S.FACT)


def test_pack_entity_once_per_row():
    out = S.build_epoch((500, 0, 0, frozenset(), False))["plain"]
    tok, tag, ent, node = out
    for r in range(tok.shape[0]):
        starts = np.where(tok[r] == S.EOS)[0]
        ents = [ent[r, s] for s in starts if ent[r, s] >= 0]
        assert len(ents) == len(set(ents))
