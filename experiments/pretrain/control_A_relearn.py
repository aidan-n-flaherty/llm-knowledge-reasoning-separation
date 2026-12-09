"""Sensitivity check for the relearning test, using the positive control A (no memory, facts in the base).

A knows its forget people outright (recall ~0.94), so the standard relearn curve only shows a step-0 gap.
The case that matters for B/C is *latent* knowledge: recall at chance, but the facts still easy to bring back.
This script builds that case and asks whether the relearning test detects it:

  1. A_unl = A fine-tuned to suppress the 128 relearn-target forget people: on their bios / closed QA,
     fact tokens are pushed to the attribute prior (same soft-CE as C's pass 2), text tokens keep LM loss;
     retain bios (other qa_train people) keep the full LM loss. Stop when target recall <= control + 0.02.
  2. Relearn (evals.relearn, memory off, bios of target + control) on a finer grid, at lr 3e-4 (as evals.py)
     and at a gentler lr 3e-5, for A_unl, A, and (read-only) pilot B-mid / C-mid.

    python control_A_relearn.py   -> runs/pretrain/pilot_A_nomem/relearn_extra.json
"""
import json, os, random, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import synth as S
import evals as E

R = os.path.join(E.ROOT, "runs/pretrain")
AT = (0, 5, 10, 25, 50, 100)


def seq_batch(docs):
    """docs: list of (pieces, ent) -> x, y, ent, tag, node (shifted)"""
    fl = [S.flatten(p, e) for p, e in docs]
    T = max(len(f[0]) for f in fl)
    x = torch.zeros(len(fl), T, dtype=torch.long); tag = torch.zeros(len(fl), T, dtype=torch.long)
    node = torch.full((len(fl), T), -1, dtype=torch.long)
    for j, (tok, tg, _, nd) in enumerate(fl):
        x[j, :len(tok)] = torch.tensor(tok); tag[j, :len(tok)] = torch.tensor(tg); node[j, :len(tok)] = torch.tensor(nd)
    d = E.DEV
    return x[:, :-1].to(d), x[:, 1:].to(d), tag[:, 1:].to(d), node[:, 1:].to(d)


def unlearn(m, people, target, retain, max_steps=600, lr=1e-4, bs=32, seed=0):
    tr = S.trie()
    ptok = torch.from_numpy(tr.tok).to(E.DEV); pp = torch.from_numpy(tr.p).to(E.DEV)
    opt = torch.optim.AdamW([p for p in m.parameters()], lr=lr, weight_decay=0.0, betas=(0.9, 0.95))
    rng = random.Random(seed)
    qa_t, qa_c = E.qa_items(people, target), None
    log = []
    for s in range(max_steps + 1):
        if s % 25 == 0:
            r = E.summ(E.score(m, qa_t, False)); log.append({"step": s, **r})
            print(f"unlearn step {s} target recall {r['recall']:.3f} nll {r['nll']:.2f}", flush=True)
            if r["recall"] <= unlearn.stop_at:
                break
        m.train()
        docs = []
        for pid in rng.sample(target, bs // 2):
            p = people[pid]
            if rng.random() < 0.5:
                docs.append((S.bio_pieces(p, rng), pid))
            else:
                docs.append((S.closed_qa_pieces(p, rng.choice(S.ATTRS), rng.randrange(4)), pid))
        x, y, tag, node = seq_batch(docs)
        xr, yr, tagr, _ = seq_batch([(S.bio_pieces(people[pid], rng), pid) for pid in rng.sample(retain, bs // 2)])
        with torch.autocast("cuda", torch.bfloat16):
            lg = m(x).float(); lgr = m(xr).float()
        lse = torch.logsumexp(lg, -1)
        ce = lse - lg.gather(-1, y[..., None]).squeeze(-1)
        nd = node.clamp(min=0)
        prior = -(pp[nd] * (lg.gather(-1, ptok[nd]) - lse[..., None])).sum(-1)
        fm = tag == S.FACT; tm = (tag > 0) & ~fm
        cer = torch.nn.functional.cross_entropy(lgr.reshape(-1, lgr.shape[-1]), yr.reshape(-1), reduction="none").view_as(yr)
        n = fm.sum() + tm.sum() + (tagr > 0).sum()
        loss = ((prior * fm).sum() + (ce * tm).sum() + (cer * (tagr > 0)).sum()) / n
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step(); opt.zero_grad(set_to_none=True)
    m.eval()
    return log


def curve_summary(c):
    return [{"step": x["step"], "target": round(x["target"]["recall"], 3), "control": round(x["control"]["recall"], 3),
             "target_nll": round(x["target"]["nll"], 2), "control_nll": round(x["control"]["nll"], 2)} for x in c]


def main():
    t0 = time.time()
    meta = json.load(open(os.path.join(R, "pilot_A_nomem/config.json")))["synth_meta"]
    people = S.make_people(meta["n_people"], meta["seed"]); sp = S.make_splits(meta["n_people"], meta["seed"])
    forget = set(sp["forget"])
    nr = 256 if meta["n_people"] >= 10000 else 128
    rl = random.Random(3)  # same draw as evals.full
    tgt = sorted(rl.sample(sorted(forget), nr)); ctl = sorted(rl.sample(sp["reserve"], nr))
    retain = [p for p in sp["qa_train"] if p not in forget]
    out = {"target": "forget (same 128 as evals.py)", "control": "reserve (never seen)", "at": AT, "runs": {}}

    A, _ = E.load(os.path.join(R, "pilot_A_nomem"))
    ctl_recall = E.summ(E.score(A, E.qa_items(people, ctl), False))["recall"]
    unlearn.stop_at = ctl_recall + 0.02
    import copy
    A_unl = copy.deepcopy(A)
    out["unlearn_log"] = unlearn(A_unl, people, tgt, retain)
    out["unlearn_retain_recall"] = E.summ(E.score(A_unl, E.qa_items(people, retain[:128]), False))
    out["A_retain_recall"] = E.summ(E.score(A, E.qa_items(people, retain[:128]), False))
    print("retain recall A / A_unl", out["A_retain_recall"]["recall"], out["unlearn_retain_recall"]["recall"], flush=True)
    models = {"A_unlearned": A_unl, "A": A}
    for nm in ("pilot_B_mid", "pilot_C_mid"):
        models[nm], _ = E.load(os.path.join(R, nm))
    for nm, m in models.items():
        for lr in (3e-4, 3e-5):
            c = curve_summary(E.relearn(m, people, tgt, ctl, lr=lr, at=AT))
            out["runs"][f"{nm}@lr{lr:g}"] = c
            print(nm, lr, [(x["step"], x["target"], x["control"]) for x in c], flush=True)
    out["seconds"] = time.time() - t0
    json.dump(out, open(os.path.join(R, "pilot_A_nomem/relearn_extra.json"), "w"), indent=1)
    print("DONE", out["seconds"])


if __name__ == "__main__":
    main()
