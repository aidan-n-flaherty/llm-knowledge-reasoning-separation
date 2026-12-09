"""B-dense / C-dense: train.py with the oracle EntityMemory swapped for a dense switchable MLP block.

    python train_dense.py --arm C --size 39m --synth pilot --corpus fwe --run ../../../runs/pretrain/dense_C \
        [--hidden 4096 --gate 1 --mem-wd 0.1]

Does not edit train.py: replaces train.LM with a DenseLM factory, strips its own flags, writes <run>/dense.json
(read by model_dense.load) and calls train.main(). Two-pass schedule, data order, prior loss, probes and
checkpoints are train.py unchanged.

--mem-wd W (default 0.1 = the base's decay): train.py puts every memory parameter in the no-decay group;
here the block's matrices are moved to a group with decay W, so the block is regularised exactly like the
base and has no built-in advantage (the oracle memory had dedicated per-person rows and no decay).
"""
import argparse, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, ".."))
import torch
import train as T
from model_dense import DenseLM, DCfg

ap = argparse.ArgumentParser(add_help=False)
ap.add_argument("--hidden", type=int, default=4096); ap.add_argument("--gate", type=int, default=1)
ap.add_argument("--mem-wd", type=float, default=0.1)
ra, rest = ap.parse_known_args()
sys.argv = [sys.argv[0]] + rest
R = DCfg(hidden=ra.hidden, gate=bool(ra.gate))
run = rest[rest.index("--run") + 1]
os.makedirs(run, exist_ok=True)
dj = os.path.join(run, "dense.json")
if os.path.exists(dj):
    assert json.load(open(dj)) == {**R.to_dict(), "mem_wd": ra.mem_wd}, "resume with the same dense flags"
json.dump({**R.to_dict(), "mem_wd": ra.mem_wd}, open(dj, "w"), indent=1)

T.LM = lambda c: DenseLM(c, R)

_AdamW = torch.optim.AdamW


def _adamw(groups, **kw):
    decay, nodecay = groups
    assert decay["weight_decay"] == 0.1 and nodecay["weight_decay"] == 0.0
    mem = [p for p in nodecay["params"] if p.dim() >= 2]   # base no-decay params are all 1-D norms
    rest_ = [p for p in nodecay["params"] if p.dim() < 2]
    print(f"[dense] block weight decay {ra.mem_wd} on {len(mem)} tensors ({sum(p.numel() for p in mem):,} params)", flush=True)
    return _AdamW([decay, {"params": rest_, "weight_decay": 0.0}, {"params": mem, "weight_decay": ra.mem_wd}], **kw)


T.torch.optim.AdamW = _adamw

if __name__ == "__main__":
    print("dense block:", json.dumps({**R.to_dict(), "mem_wd": ra.mem_wd}), flush=True)
    T.main()
