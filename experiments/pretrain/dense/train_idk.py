"""Dense block + "I don't know" targets. train_dense.py (and so train.py) unchanged underneath.

    python train_idk.py --idk-qa 1 --unknown-people 1000 --arm C --size 39m --synth pilot --corpus fwe \
        --run ../../../runs/pretrain/dense_idk2 [dense flags: --hidden 4096 --gate 1 --mem-wd 0.1]

--idk-qa 1: in pass 2 (block off), the first answer token of every closed-QA row (a fact token whose input
  token is prompt-tagged) is trained toward " unknown" (plain CE) instead of the uniform prior. Every other
  fact token (later answer tokens, all bio fact tokens) keeps the uniform prior, as in arm C.
--unknown-people K: K extra people appear only in closed-QA rows answered " unknown" (3 per person per
  epoch, like qa_train). The rows are spread evenly through the synthetic stream, so both passes see them:
  pass 1 with the block on (gate open, ids >= 0), pass 2 with it off. Web rows per step shrink by the same
  number of rows (train.py fills each step to rows_per_step).
Writes <run>/idk.json; resume must use the same flags.
"""
import argparse, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, ".."))

ap = argparse.ArgumentParser(add_help=False)
ap.add_argument("--idk-qa", type=int, default=1); ap.add_argument("--unknown-people", type=int, default=0)
ia, rest = ap.parse_known_args()
sys.argv = [sys.argv[0]] + rest

import numpy as np
import torch
import train_dense  # noqa: F401  (patches train.LM and AdamW; strips the dense flags)
import train as T
import synth as S
import idk as I

run = sys.argv[sys.argv.index("--run") + 1]
IJ = {"idk_qa": bool(ia.idk_qa), "unknown_people": ia.unknown_people, "idk_token": I.IDK}
ij = os.path.join(run, "idk.json")
if os.path.exists(ij):
    assert json.load(open(ij)) == IJ, "resume with the same idk flags"
json.dump(IJ, open(ij, "w"), indent=1)

IDK = I.IDK


def make_loss_fn(model, prior_tok, prior_p):
    def f(x, y, tag, ent, node, mem_on: bool, mode: int):
        logits = model(x, ent, mem_on).float()
        lse = torch.logsumexp(logits, -1)
        ce = lse - logits.gather(-1, y.unsqueeze(-1)).squeeze(-1)
        if mode == 0:
            m = tag > 0; f_ = tag == 2
            return (ce * m).sum(), (ce * f_).sum()
        nf = (ce * (tag == 1)).sum()
        fm = tag == 2
        true_fact = (ce * fm).sum()
        nd = node.clamp(min=0)
        lp = logits.gather(-1, prior_tok[nd]) - lse.unsqueeze(-1)
        pr = -(prior_p[nd] * lp).sum(-1)
        if IJ["idk_qa"]:
            prev = torch.cat([torch.zeros_like(tag[:, :1]), tag[:, :-1]], 1)   # tag of the input token
            q1 = fm & (prev == S.PROMPT)                                       # first answer token of closed QA
            pr = torch.where(q1, lse - logits[..., IDK], pr)
        return nf, (pr * fm).sum(), true_fact
    return f


T.make_loss_fn = make_loss_fn

if IJ["unknown_people"]:
    _Synth = T.Dt.Synth
    _cache = {}

    class SynthUnk:
        def __init__(self, name, variant):
            base = _Synth(name, variant)
            self.meta = base.meta
            key = (name, variant)
            if key not in _cache:
                m = base.meta
                ppl = I.unknown_people(m["n_people"], m["seed"], IJ["unknown_people"])
                docs = I.unknown_docs(ppl, epochs=m["epochs_built"], seed=m["seed"])
                extra = S.pack(docs)
                arrs = I.interleave(tuple(np.asarray(a) for a in (base.tok, base.tag, base.ent, base.node)), extra)
                _cache[key] = arrs
                print(f"[idk] {variant}: +{extra[0].shape[0]} unknown-people rows ({len(docs)} QA docs, "
                      f"{len(ppl)} people) -> {arrs[0].shape[0]} rows", flush=True)
            self.tok, self.tag, self.ent, self.node = _cache[key]
            self.n = self.tok.shape[0]

    T.Dt.Synth = SynthUnk

if __name__ == "__main__":
    print("idk:", json.dumps(IJ), flush=True)
    T.main()
