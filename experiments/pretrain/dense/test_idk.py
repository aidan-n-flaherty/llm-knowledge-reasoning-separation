"""CPU checks for the IDK variant (no GPU). Run: python test_idk.py"""
import os, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, ".."))
sys.argv = [sys.argv[0], "--idk-qa", "1", "--unknown-people", "0", "--arm", "C", "--run", os.path.join(tempfile.gettempdir(), "idk_test_run")]
import numpy as np
import torch
import synth as S
import data as Dt
import idk as I
import train as T0
orig_loss = T0.make_loss_fn
import train_idk as TI   # patches T.make_loss_fn
from model import Cfg
from model_dense import DenseLM, DCfg

tr = S.trie()
# 1. IDK token is never a value's first token
assert all(I.IDK not in v for v in tr.first_tokens.values()), "IDK collides with a value first token"
print("1 ok: IDK token", I.IDK, repr(S.decode([I.IDK])), "is not a value first token")

# 2. q1 mask (fact token whose input token is PROMPT-tagged) == first answer token of closed QA, on real rows
syn = Dt.Synth("pilot", "plain")
tok = np.asarray(syn.tok[:200]).astype(np.int64); tag = np.asarray(syn.tag[:200]).astype(np.int64)
x, y, tg = tok[:, :-1], tok[:, 1:], tag[:, 1:]
prev = np.concatenate([np.zeros_like(tg[:, :1]), tg[:, :-1]], 1)
q1 = (tg == 2) & (prev == 0)
r, c = np.nonzero(q1)
ctx_ok = [S.decode(x[i, max(0, j - 2):j + 1].tolist()).endswith("A:") for i, j in zip(r, c)]
assert all(ctx_ok), f"{sum(not v for v in ctx_ok)} q1 positions not after 'A:'"
# every 'A:'-preceded fact token is in q1, and bio facts (input TEXT) are not
fact_after_text = ((tg == 2) & (prev == 1)).sum()
n_qa_answers = sum(S.decode(x[i, max(0, j - 2):j + 1].tolist()).endswith("A:") for i, j in zip(*np.nonzero((tg == 2) & (prev != 2))))
assert n_qa_answers == len(r), (n_qa_answers, len(r))
print(f"2 ok: {len(r)} QA first-answer tokens in 200 rows, all after 'A:'; {fact_after_text} bio fact-start tokens excluded")

# 3. loss: identical to train.py's except at q1 positions, where it is CE to IDK
c = Cfg(d=64, n_layers=2, n_heads=2, n_kv=1, ffn=128, n_ent=5000); c.mem_layer = 1
torch.manual_seed(0)
m = DenseLM(c, DCfg(hidden=128))
prior_tok = torch.from_numpy(tr.tok); prior_p = torch.from_numpy(tr.p)
xb, yb, tgb = (torch.from_numpy(a[:4]).long() for a in (x, y, tg))
node = torch.from_numpy(np.asarray(syn.node[:4]).astype(np.int64))[:, 1:]
ent = torch.from_numpy(np.asarray(syn.ent[:4]).astype(np.int64))[:, :-1]
with torch.no_grad():
    a = orig_loss(m, prior_tok, prior_p)(xb, yb, tgb, ent, node, False, 2)
    b = TI.make_loss_fn(m, prior_tok, prior_p)(xb, yb, tgb, ent, node, False, 2)
    lg = m(xb, ent, False).float(); lse = torch.logsumexp(lg, -1)
    nd = node.clamp(min=0)
    pr = -(prior_p[nd] * (lg.gather(-1, prior_tok[nd]) - lse.unsqueeze(-1))).sum(-1)
    q = torch.from_numpy(q1[:4])
    expect = a[1] - (pr * q).sum() + ((lse - lg[..., I.IDK]) * q).sum()
assert torch.allclose(a[0], b[0]) and torch.allclose(a[2], b[2])
assert torch.allclose(b[1], expect, rtol=1e-4), (b[1], expect)
print(f"3 ok: pass-2 loss differs only at {int(q.sum())} QA first-answer positions (prior {a[1]:.1f} -> {b[1]:.1f})")

# 4. unknown people: names disjoint from the population, docs well formed, interleave keeps every row
ppl = I.unknown_people(5000, 0, 1000)
names = {p["name"] for p in S.make_people(5000, 0)}
assert not names & {p["name"] for p in ppl} and len({p["name"] for p in ppl}) == 1000
docs = I.unknown_docs(ppl[:10], epochs=2)
d = docs[0]
assert S.decode(d[0][1:]).endswith("\nA: unknown") and d[1][-1] == S.TEXT and set(d[2]) == {d[2][0]} and d[2][0] >= I.UNK_ENT0
ex = S.pack(docs)
base = tuple(np.asarray(a[:50]) for a in (syn.tok, syn.tag, syn.ent, syn.node))
mg = I.interleave(base, ex)
assert mg[0].shape[0] == 50 + ex[0].shape[0]
assert sorted(map(bytes, mg[0])) == sorted(map(bytes, np.concatenate([base[0], ex[0]])))
print(f"4 ok: 1000 unknown people, no name clash; doc = {S.decode(d[0][1:])!r}; interleave keeps all rows")
print("ALL OK")
