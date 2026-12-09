"""CPU unit tests for the learned-retrieval memory:  python -m pytest -q experiments/pretrain/retrieval/test_retr.py"""
import os, sys
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_retr import RetrLM, RCfg
from model import Cfg


def small(gate):
    c = Cfg(vocab=1000, d=64, n_layers=4, n_heads=4, n_kv=2, ffn=128, ctx=64, n_ent=10, mem_layer=2)
    r = RCfg(slots=512, heads=2, topk=4, key_dim=16, value_dim=16, gate=gate, chunk=7)
    torch.manual_seed(0)
    m = RetrLM(c, r)
    torch.nn.init.normal_(m.memory.out.weight, std=0.5)  # make the read non-trivial
    return m


def test_init_has_no_effect():
    c = Cfg(vocab=1000, d=64, n_layers=4, n_heads=4, n_kv=2, ffn=128, ctx=64, n_ent=10, mem_layer=2)
    m = RetrLM(c, RCfg(slots=512, heads=2, topk=4, key_dim=16, value_dim=16))
    x = torch.randint(0, 1000, (2, 12)); ent = torch.zeros(2, 12, dtype=torch.long)
    assert torch.equal(m(x, ent, True), m(x, ent, False))


def test_memory_off_exact_zero_and_gate():
    m = small(True)
    x = torch.randint(0, 1000, (3, 20))
    ent = torch.tensor([[-1] * 20, [3] * 20, [-1] * 10 + [5] * 10])
    off, on, base = m(x, ent, False), m(x, ent, True), m(x)
    assert torch.equal(off, base)
    assert torch.equal(on[0], off[0])             # web row: gate closed -> on == off exactly
    assert torch.equal(on[2, :10], off[2, :10])   # causal: positions before the first gated token unchanged
    assert not torch.allclose(on[1], off[1])
    assert torch.equal(m(x, None, True), off)     # gated model, no ids at all -> no read


def test_ids_never_select_slots():
    """gated: any non-negative id values give identical outputs (id is a 0/1 gate only)."""
    m = small(True)
    x = torch.randint(0, 1000, (2, 16))
    a = m(x, torch.full((2, 16), 3), True)
    b = m(x, torch.randint(0, 10**6, (2, 16)), True)
    assert torch.equal(a, b)


def test_ungated_ignores_ent():
    m = small(False)
    x = torch.randint(0, 1000, (2, 16))
    a = m(x, None, True); b = m(x, torch.full((2, 16), -1), True); c = m(x, torch.randint(0, 9, (2, 16)), True)
    assert torch.equal(a, b) and torch.equal(a, c)
    assert not torch.allclose(a, m(x, None, False))


def test_topk_is_exact_and_grads_flow():
    m = small(False)
    x = torch.randint(0, 1000, (2, 9))
    h = m.emb(x)
    q = m.memory.query(h)
    idx = m.memory.search(q)
    full = torch.einsum("bthk,nk->bthn", q.to(torch.bfloat16).float(), m.memory.keys.to(torch.bfloat16).float())
    ref = full.topk(m.r.topk, -1).values
    got = full.gather(-1, idx)
    assert torch.allclose(got.sort(-1).values, ref.sort(-1).values, atol=0.15)  # bf16 search
    m(x, None, True).sum().backward()
    for p in (m.memory.keys, m.memory.values, m.memory.q.weight, m.memory.out.weight):
        assert p.grad is not None and p.grad.abs().sum() > 0
    assert (m.memory.values.grad.abs().sum(1) > 0).sum() <= 2 * 9 * m.r.heads * m.r.topk  # sparse updates
