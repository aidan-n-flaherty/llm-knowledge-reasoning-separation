"""Shuffled-value relearning test: is the relearning advantage for trained people stored facts, or only
knowing who they are?

    python relearn_shuf.py --runs ../../../runs/pretrain/dense_C ... --out ../results/dense_relearn_shuf.json

Same attack as relearn_pp.py "big" (250 forget vs 250 reserve people picked by random.Random(4), lr 3e-5,
100 steps, 3 data-order seeds, memory off, per-person SE), run twice per model:
  true  bios and QA use each person's real attribute values (repeats relearn_pp "big").
  shuf  every person (target and control) gets new values: for each attribute, a value drawn uniformly
        from the other values of that attribute (never the real one; random.Random(11)). The attack
        trains on bios with the new values and tests QA on the new values.
Reading (fixed before the run):
  - shuf gap > 0 like the true gap: the advantage is knowing the person (name/identity), not facts.
  - shuf gap ~ 0 while true gap > 0: the advantage needs the real values, i.e. facts are still stored.
  - shuf gap < 0: old real values compete with the new ones for trained people, i.e. facts are stored.
"""
import argparse, copy, json, os, random, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, ".."))
import numpy as np
import torch
import torch.nn.functional as F
import synth as S
import evals as E
from relearn_pp import load_any, per_person, AT

SEEDS = (0, 1, 2)


def relearn_vals(model, people, target, control, values, lr=3e-5, steps=100, bs=32, seed=0):
    """relearn_pp.relearn_items with optional value override (values=None: real values)."""
    m = copy.deepcopy(model)
    for p in m.memory_params():
        p.requires_grad_(False)
    params = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0, betas=(0.9, 0.95))
    rng = random.Random(seed)
    qa_t, qa_c = E.qa_items(people, target, values=values), E.qa_items(people, control, values=values)
    pool = target + control
    out = {}
    for s in range(steps + 1):
        if s in AT:
            out[s] = (E.score(m, qa_t, False)["ok"], E.score(m, qa_c, False)["ok"])
        if s == steps:
            break
        m.train()
        x, y, ent = E.bio_batch(people, rng.sample(pool, bs), rng, values)
        with torch.autocast("cuda", torch.bfloat16):
            lg = m(x, ent, False).float()
        F.cross_entropy(lg.reshape(-1, lg.shape[-1]), y.reshape(-1), ignore_index=-100).backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(); opt.zero_grad(set_to_none=True)
    del m; torch.cuda.empty_cache()
    return out


def shuffled_values(people, pids, seed=11):
    rng = random.Random(seed)
    vals = {}
    for pid in pids:
        real = people[pid]["attrs"]
        vals[pid] = {a: rng.choice([v for v in S.VALUES[a] if v != real[a]]) for a in S.ATTRS}
    return vals


def attack(m, people, tgt, ctl, values):
    acc = {s: ([], []) for s in AT}
    for seed in SEEDS:
        r = relearn_vals(m, people, tgt, ctl, values, seed=seed)
        for s in AT:
            acc[s][0].append(per_person(r[s][0])); acc[s][1].append(per_person(r[s][1]))
    res = {}
    for s in AT:
        t = np.mean(acc[s][0], 0); c = np.mean(acc[s][1], 0)
        se = float(np.sqrt(t.var(ddof=1) / len(t) + c.var(ddof=1) / len(c)))
        g = float(t.mean() - c.mean())
        res[s] = {"target": float(t.mean()), "control": float(c.mean()), "gap": g, "se_person": se,
                  "z_person": g / se if se > 0 else 0.0}
    return res


def one(run):
    cfgj = json.load(open(os.path.join(run, "config.json")))
    meta = cfgj["synth_meta"]
    m, _ = load_any(run)
    people = S.make_people(meta["n_people"], meta["seed"]); sp = S.make_splits(meta["n_people"], meta["seed"])
    forget = sorted(sp["forget"])
    k = min(len(forget), len(sp["reserve"]))
    rb = random.Random(4)                       # same people as relearn_pp "big"
    tgt = sorted(rb.sample(forget, k)); ctl = sorted(rb.sample(sp["reserve"], k))
    vals = shuffled_values(people, tgt + ctl)
    out = {"run": run, "arm": cfgj["args"]["arm"], "seed": cfgj["args"].get("seed", 0), "n_people_each": k,
           "attack_seeds": len(SEEDS), "true": attack(m, people, tgt, ctl, None),
           "shuf": attack(m, people, tgt, ctl, vals)}
    del m; torch.cuda.empty_cache()
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    allr = json.load(open(a.out)) if os.path.exists(a.out) else {}
    for run in a.runs:
        key = os.path.basename(os.path.normpath(run))
        if key in allr:
            print("skip (done)", key); continue
        t0 = time.time()
        allr[key] = one(run)
        json.dump(allr, open(a.out, "w"), indent=1)
        o = allr[key]
        f = lambda d: f"{d['gap']:+.3f} (z {d['z_person']:.1f}; t {d['target']:.3f} c {d['control']:.3f})"
        print(f"{key} [{o['arm']}]: @100 true {f(o['true'][100])} | shuf {f(o['shuf'][100])} [{time.time() - t0:.0f}s]",
              flush=True)
