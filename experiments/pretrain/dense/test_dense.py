"""CPU checks for the dense block.   python -I dense/test_dense.py"""
import os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, ".."))
import torch
from model import Cfg, PRESETS
from model_dense import DenseLM, DCfg

torch.manual_seed(0)
c = Cfg(**{**PRESETS["39m"], "vocab": 512, "ctx": 64}, n_ent=100); c.mem_layer = c.n_layers // 2
m = DenseLM(c, DCfg(hidden=256)).eval()
tok = torch.randint(0, 512, (2, 32))
ent = torch.full((2, 32), -1); ent[0, 10:] = 7; ent[1, 5:20] = 3

with torch.no_grad():
    off = m(tok, ent, False)
    assert torch.equal(m(tok, ent, True), off), "zero-init block must have no effect at init"
    for p in m.memory.dn.parameters():
        p.normal_(0, 0.05)
    on = m(tok, ent, True)
    assert torch.equal(m(tok, ent, False), off), "memory off must be identical to the base"
    assert torch.equal(m(tok, None, True), off), "gated block with ent=None must read nothing"
    d = (on - off).abs().sum(-1)
    assert (d[0, :10] == 0).all() and (d[1, :5] == 0).all(), "tokens before any entity token are unaffected"
    assert (d[0, 10:] > 0).all(), "gate-open tokens must be affected"
    # the id's *value* never matters: only the 0/1 gate
    ent2 = ent.clone(); ent2[ent2 >= 0] = 99
    assert torch.equal(m(tok, ent2, True), on), "entity id values must not change the output"

m.train()
loss = m(tok, ent, True).logsumexp(-1).mean()
loss.backward()
for n, p in m.memory.named_parameters():
    assert p.grad is not None and p.grad.abs().sum() > 0, f"no grad on block param {n}"
base_mem = sum(p.numel() for p in m.memory.parameters())
print(f"ok: block params {base_mem:,}")
