"""Stress test of the oracle memory (next-step #1): wraps ../train.py without editing it.

    python stress/train_stress.py --mem-wd 0.1 --arm B --size 39m --synth pilot --corpus fwe --run ...

Adds one option:
  --mem-wd W   AdamW weight decay on the memory tables (keys [n_ent,S,dk], values [n_ent,S,dv]) and the
               memory q/out projections, i.e. every memory parameter with dim >= 2. train.py puts all memory
               parameters in the no-decay group; the base's matrices get 0.1. With W = 0.1 the memory is
               decayed exactly like the base. The memory RMSNorm gain (1-D) stays undecayed, like the base's norms.
Everything else (data order, schedule, losses, probes, checkpoints/resume) is train.py unchanged.
The optimizer is built with three groups when W > 0, so resuming must use the same --mem-wd (it is
recorded in <run>/stress.json and checked).
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import torch
import train as T


def _pop_mem_wd(argv):
    w = 0.0
    if "--mem-wd" in argv:
        i = argv.index("--mem-wd"); w = float(argv[i + 1]); del argv[i:i + 2]
    return w


MEM_WD = _pop_mem_wd(sys.argv)
_AdamW = torch.optim.AdamW


def _adamw(groups, **kw):
    if MEM_WD > 0:
        decay, nodecay = groups
        assert decay["weight_decay"] == 0.1 and nodecay["weight_decay"] == 0.0
        mem = [p for p in nodecay["params"] if p.dim() >= 2]   # base no-decay params are all 1-D norms
        rest = [p for p in nodecay["params"] if p.dim() < 2]
        groups = [decay, {"params": rest, "weight_decay": 0.0}, {"params": mem, "weight_decay": MEM_WD}]
        print(f"[stress] memory weight decay {MEM_WD} on {len(mem)} tensors "
              f"({sum(p.numel() for p in mem):,} params)", flush=True)
    return _AdamW(groups, **kw)


T.torch.optim.AdamW = _adamw

if __name__ == "__main__":
    run = sys.argv[sys.argv.index("--run") + 1]
    os.makedirs(run, exist_ok=True)
    sj = os.path.join(run, "stress.json")
    if os.path.exists(sj):
        assert json.load(open(sj))["mem_wd"] == MEM_WD, "resume with the same --mem-wd"
    json.dump({"mem_wd": MEM_WD, "argv": sys.argv[1:]}, open(sj, "w"), indent=1)
    T.main()
