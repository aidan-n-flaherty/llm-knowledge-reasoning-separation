"""B-retr / C-retr: train.py with the oracle EntityMemory swapped for the learned RetrMemory.

    python train_retr.py --arm C --size 39m --synth pilot --corpus fwe --run ../../../runs/pretrain/retr_C_gated \
        --gate 1 [--slots 32768 --heads 4 --topk 8 --key-dim 128 --value-dim 128 --mem-lr-mult 1]

Does not edit train.py: it replaces train.LM with a factory that builds RetrLM, strips its own flags from
argv, writes <run>/retr.json (memory config, read by model_retr.load) and calls train.main().
Everything else (two-pass schedule, data order, prior loss, probes, checkpoints) is train.py unchanged.
--mem-lr-mult (> 1) scales the memory parameter group's lr (the allowed 'one fix'); implemented by
wrapping torch.optim.AdamW's param groups (memory params are the no-decay group's memory subset).
"""
import argparse, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, ".."))
import torch
import train as T
from model_retr import RetrLM, RCfg

ap = argparse.ArgumentParser(add_help=False)
ap.add_argument("--gate", type=int, default=1); ap.add_argument("--slots", type=int, default=32768)
ap.add_argument("--heads", type=int, default=4); ap.add_argument("--topk", type=int, default=8)
ap.add_argument("--key-dim", type=int, default=128); ap.add_argument("--value-dim", type=int, default=128)
ap.add_argument("--mem-lr-mult", type=float, default=1.0)
ap.add_argument("--restart-every", type=int, default=0, help="dead-slot restart period in steps (0 = off)")
ap.add_argument("--restart-until", type=float, default=0.66, help="last restart at this fraction of training")
ap.add_argument("--restart-noise", type=float, default=0.0)
ra, rest = ap.parse_known_args()
sys.argv = [sys.argv[0]] + rest
R = RCfg(slots=ra.slots, heads=ra.heads, topk=ra.topk, key_dim=ra.key_dim, value_dim=ra.value_dim, gate=bool(ra.gate))
run = rest[rest.index("--run") + 1]
os.makedirs(run, exist_ok=True)
json.dump(R.to_dict(), open(os.path.join(run, "retr.json"), "w"), indent=1)


def factory(c):
    return RetrLM(c, R)


T.LM = factory

if ra.mem_lr_mult != 1.0:
    _AdamW = torch.optim.AdamW
    _model = {}
    _orig_factory = factory

    def factory(c):  # noqa: F811
        m = _orig_factory(c); _model["m"] = m; return m
    T.LM = factory

    class AdamWMem(_AdamW):
        """split memory params out of their group into one with lr x mult; train.py sets g['lr'] = lr every
        step, so the multiplier is re-applied in step()."""
        def __init__(self, groups, **kw):
            mem = {id(p) for p in _model["m"].memory_params()}
            new = []
            for g in groups:
                ps = [p for p in g["params"] if id(p) not in mem]; ms = [p for p in g["params"] if id(p) in mem]
                new.append({**g, "params": ps})
                if ms:
                    new.append({**g, "params": ms, "mem": True})
            super().__init__(new, **kw)

        def step(self, *a, **k):
            for g in self.param_groups:
                if g.get("mem"):
                    g["lr"] = g["lr"] * ra.mem_lr_mult
            out = super().step(*a, **k)
            for g in self.param_groups:
                if g.get("mem"):
                    g["lr"] = g["lr"] / ra.mem_lr_mult
            return out
    T.torch.optim.AdamW = AdamWMem

if ra.restart_every:
    from restart import Restarter
    _built = {}
    _f0 = T.LM

    def factory_r(c):
        m = _f0(c); _built["m"] = m; return m
    T.LM = factory_r
    _AdamW0 = T.torch.optim.AdamW

    class AdamWCap(_AdamW0):
        def __init__(self, *a, **k):
            super().__init__(*a, **k); _built["opt"] = self
    T.torch.optim.AdamW = AdamWCap
    _ck = os.path.join(run, "last.pt")
    _state = {"call": 0, "step": torch.load(_ck, map_location="cpu")["step"] if os.path.exists(_ck) else 0, "R": None}
    _orig_batches = T.batches

    def batches_r(rows_tok, rows_tag, rows_ent, rows_node, mb):
        st = _state
        if st["call"] % 2 == 0:  # pass-1 call of a step (train.py calls batches twice per step: pass 1, pass 2)
            if st["R"] is None:
                st["R"] = Restarter(_built["m"], every=ra.restart_every, noise=ra.restart_noise, log=os.path.join(run, "restart.jsonl"))
                st["R"].opt = _built["opt"]
                st["total"] = json.load(open(os.path.join(run, "config.json")))["steps"]
            R = st["R"]
            if st["step"] <= ra.restart_until * st["total"]:
                syn = (rows_ent >= 0).any(1)
                R.observe(rows_tok[syn], rows_tag[syn], rows_ent[syn])
                if st["step"] > 0 and st["step"] % ra.restart_every == 0:
                    R.restart(st["step"])
            st["step"] += 1
        st["call"] += 1
        return _orig_batches(rows_tok, rows_tag, rows_ent, rows_node, mb)
    T.batches = batches_r

if __name__ == "__main__":
    print("retrieval memory:", json.dumps(R.to_dict()), "mem_lr_mult", ra.mem_lr_mult, "restart", ra.restart_every, ra.restart_until, flush=True)
    T.main()
