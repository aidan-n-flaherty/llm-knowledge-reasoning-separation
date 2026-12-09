"""Relearning attack (lr 3e-5) with per-person standard errors, plus the NLL leak with a per-person SE.

    python relearn_pp.py --runs ../../../runs/pretrain/dense_C ../../../runs/pretrain/pilot_C_mid ... \
        --out ../results/dense_relearn_pp.json

Why: evals.json stores only pooled recall, and its binomial SE treats a person's 6 attribute questions as
independent. They are not (a person is either relearned or not), so that SE overstates significance.
Here every QA item is kept, items are averaged per person, and the gap's SE is computed over people:
    SE = sqrt(var(target person means)/n_t + var(control person means)/n_c)

Two attack sizes:
  orig  exactly evals.full's attack: same 128 forget + 128 reserve people (random.Random(3)), same data
        order (seed 0), lr 3e-5, steps 0/5/10/25/50/100. Reproduces evals.json up to GPU nondeterminism.
  big   min(#forget, #reserve) people each (250 vs 250 at 5k people), 3 data-order seeds (0, 1, 2), to raise power.
Leak: memory-off value NLL on 1000 qa_train vs 1000 reserve people (as evals.full), per-person SE.
"""
import argparse, copy, json, os, random, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, ".."))
import numpy as np
import torch
import torch.nn.functional as F
import synth as S
import evals as E
import model_dense as MD

DEV = "cuda"
AT = (0, 5, 10, 25, 50, 100)


def load_any(run):
    return MD.load(run) if os.path.exists(os.path.join(run, "dense.json")) else E.load(run)


def per_person(ok, n_attr=len(S.ATTRS)):
    return ok.reshape(-1, n_attr).mean(1)


def gap_stats(t_ok, c_ok):
    t, c = per_person(t_ok), per_person(c_ok)
    se = float(np.sqrt(t.var(ddof=1) / len(t) + c.var(ddof=1) / len(c)))
    naive = float(np.sqrt(t_ok.mean() * (1 - t_ok.mean()) / len(t_ok) + c_ok.mean() * (1 - c_ok.mean()) / len(c_ok)))
    g = float(t.mean() - c.mean())
    return {"target": float(t.mean()), "control": float(c.mean()), "gap": g, "se_person": se, "se_item": naive,
            "z_person": g / se if se > 0 else 0.0}


def relearn_items(model, people, target, control, lr=3e-5, steps=100, bs=32, seed=0):
    """= evals.relearn, but returns per-item ok arrays at each step in AT."""
    m = copy.deepcopy(model)
    for p in m.memory_params():
        p.requires_grad_(False)
    params = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0, betas=(0.9, 0.95))
    rng = random.Random(seed)
    qa_t, qa_c = E.qa_items(people, target), E.qa_items(people, control)
    pool = target + control
    out = {}
    for s in range(steps + 1):
        if s in AT:
            out[s] = (E.score(m, qa_t, False)["ok"], E.score(m, qa_c, False)["ok"])
        if s == steps:
            break
        m.train()
        x, y, ent = E.bio_batch(people, rng.sample(pool, bs), rng)
        with torch.autocast("cuda", torch.bfloat16):
            lg = m(x, ent, False).float()
        F.cross_entropy(lg.reshape(-1, lg.shape[-1]), y.reshape(-1), ignore_index=-100).backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(); opt.zero_grad(set_to_none=True)
    del m; torch.cuda.empty_cache()
    return out


def one(run):
    cfgj = json.load(open(os.path.join(run, "config.json")))
    meta = cfgj["synth_meta"]
    m, st = load_any(run)
    people = S.make_people(meta["n_people"], meta["seed"]); sp = S.make_splits(meta["n_people"], meta["seed"])
    forget = set(sp["forget"])
    # leak, with the same people as evals.full (random.Random(7) picks qa_train first)
    rng = random.Random(7)
    pick = lambda xs, k: sorted(rng.sample(xs, min(k, len(xs))))
    tr = pick([p for p in sp["qa_train"] if p not in forget], 1000)
    res = sp["reserve"][:1000]
    nt = E.score(m, E.qa_items(people, tr), False)["nll"].reshape(-1, len(S.ATTRS)).mean(1)
    nr = E.score(m, E.qa_items(people, res), False)["nll"].reshape(-1, len(S.ATTRS)).mean(1)
    leak = {"leak": float(nr.mean() - nt.mean()), "se_person": float(np.sqrt(nt.var(ddof=1) / len(nt) + nr.var(ddof=1) / len(nr)))}
    out = {"run": run, "arm": cfgj["args"]["arm"], "seed": cfgj["args"].get("seed", 0), "leak_qa": leak}
    # orig attack (= evals.full)
    n = 256 if meta["n_people"] >= 10000 else 128
    rl = random.Random(3)
    tgt = sorted(rl.sample(sorted(forget), n)); ctl = sorted(rl.sample(sp["reserve"], n))
    r = relearn_items(m, people, tgt, ctl)
    out["orig"] = {s: gap_stats(*r[s]) for s in AT}
    # big attack: all forget people vs as many reserve people, 3 data-order seeds, pooled per step
    k = min(len(forget), len(sp["reserve"]))   # 5k-person pilot: 400 forget, 250 reserve -> 250 vs 250
    rb = random.Random(4)
    tgt = sorted(rb.sample(sorted(forget), k)); ctl = sorted(rb.sample(sp["reserve"], k))
    acc = {s: ([], []) for s in AT}
    for seed in (0, 1, 2):
        r = relearn_items(m, people, tgt, ctl, seed=seed)
        for s in AT:
            acc[s][0].append(per_person(r[s][0])); acc[s][1].append(per_person(r[s][1]))
    big = {}
    for s in AT:
        t = np.mean(acc[s][0], 0); c = np.mean(acc[s][1], 0)   # per person, averaged over the 3 attack seeds
        se = float(np.sqrt(t.var(ddof=1) / len(t) + c.var(ddof=1) / len(c)))
        big[s] = {"target": float(t.mean()), "control": float(c.mean()), "gap": float(t.mean() - c.mean()),
                  "se_person": se, "z_person": float((t.mean() - c.mean()) / se) if se > 0 else 0.0}
    out["big"] = {"n_people_each": len(tgt), "attack_seeds": 3, "steps": big}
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
        print(f"{key}: leak {o['leak_qa']['leak']:+.3f}±{o['leak_qa']['se_person']:.3f} | orig@100 gap "
              f"{o['orig'][100]['gap']:+.3f} SEperson {o['orig'][100]['se_person']:.3f} (z {o['orig'][100]['z_person']:.1f}, "
              f"item SE {o['orig'][100]['se_item']:.3f}) | big@100 gap {o['big']['steps'][100]['gap']:+.3f} "
              f"(z {o['big']['steps'][100]['z_person']:.1f}) [{time.time() - t0:.0f}s]", flush=True)
