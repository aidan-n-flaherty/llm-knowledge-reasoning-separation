"""Evals for the learned-retrieval runs: evals.full (unchanged code, patched loader) + retrieval diagnostics
+ per-person deletion.   python evals_retr.py --run ../../../runs/pretrain/retr_C_gated

* evals.load -> model_retr.load (RetrLM). evals.edit (re-initialise a person's oracle rows) has no meaning
  without per-person rows, so it is replaced by the deletion test below.
* Items carry the person id as `ent`; for gated runs that only opens the gate (tested in test_retr.py).
* val_loss_mem_on: FineWeb val loss with memory on (ungated: web tokens read memory; gated: == off).
* diagnostics (200 qa_train people): reads at the answer position (the token predicting the value's first
  token) of 60 'selection' prompts per person (QA templates 1-3, bio-cloze templates 1-7, x 6 attributes)
  and 6 'eval' prompts (QA template 0, the recall template). A read = sum over heads of softmax weight/H on
  each of the H*k slots.
    eff_slots      exp(entropy) of a person's summed read mass over the selection prompts; n90 = slots
                   holding 90 % of it
    overlap        Jaccard of the top-8 slots of two prompts: same person same attribute / same person other
                   attribute / other person same attribute
    person_id_acc  eval prompt -> cosine to every person's selection profile -> argmax is the right person
    bank_used      fraction of slots that appear in any selection read
* deletion: for 40 target people, zero the value rows of the m slots with the most selection-read mass,
  then memory-on recall (QA template 0) of the target vs 300 other qa_train people (collateral).
"""
import argparse, json, math, os, random, sys, time
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, ".."))
import synth as S
import evals as E
import model_retr as MR

DEV = "cuda"
E.load = lambda run, which="final.pt": MR.load(run, which)
E.edit = lambda *a, **k: {"skipped": "no per-person rows in a learned bank; see deletion"}


@torch.no_grad()
def val_loss_on(model, corpus="fwe", n_rows=300):
    import data as Dt
    w = Dt.web(corpus, "val")
    rows = torch.from_numpy(w.rows(0, min(n_rows, w.n)).astype(np.int64)).to(DEV)
    tot = n = 0
    for i in range(0, rows.shape[0], 16):
        r = rows[i:i + 16]
        with torch.autocast("cuda", torch.bfloat16):
            lg = model(r[:, :-1], None, True).float()
        tot += F.cross_entropy(lg.reshape(-1, lg.shape[-1]), r[:, 1:].reshape(-1), reduction="sum").item(); n += r[:, 1:].numel()
    return tot / n


@torch.no_grad()
def reads(model, prefixes, bs=256):
    """-> idx [n, H*k] (long), w [n, H*k] (float, sums to 1 per prompt) at the answer position."""
    H = model.r.heads
    I, W = [], []
    for i in range(0, len(prefixes), bs):
        ch = prefixes[i:i + bs]
        seqs = [[S.EOS] + p for p in ch]
        T = max(map(len, seqs))
        x = torch.zeros(len(ch), T, dtype=torch.long)
        for j, s in enumerate(seqs):
            x[j, :len(s)] = torch.tensor(s)
        pos = torch.tensor([len(s) - 1 for s in seqs])
        x = x.to(DEV); ent = torch.zeros_like(x)
        model.trace = []
        with torch.autocast("cuda", torch.bfloat16):
            model(x, ent, True)
        idx, w, _ = model.trace[0]; model.trace = None
        r = torch.arange(len(ch), device=DEV); pos = pos.to(DEV)
        I.append(idx[r, pos].flatten(1)); W.append((w[r, pos].float() / H).flatten(1))
    return torch.cat(I), torch.cat(W)


def topset(idx, w, k=8):
    dense = {}
    for s, v in zip(idx.tolist(), w.tolist()):
        dense[s] = dense.get(s, 0) + v
    return set(sorted(dense, key=dense.get, reverse=True)[:k])


def diagnostics(model, people, pids, rng):
    N = model.r.slots
    sel, sel_owner, sel_attr = [], [], []
    ev, ev_owner = [], []
    for k, pid in enumerate(pids):
        p = people[pid]
        for a in S.ATTRS:
            for t in (1, 2, 3):
                sel.append(S.enc(S.question_text(p, a, t))); sel_owner.append(k); sel_attr.append(a)
            for bt in S.BIO_TEMPLATES[a][1:]:
                sel.append(S.enc(bt[0].format(name=p["name"]))); sel_owner.append(k); sel_attr.append(a)
            ev.append(S.enc(S.question_text(p, a, 0))); ev_owner.append(k)
    si, sw = reads(model, sel); ei, ew = reads(model, ev)
    so = torch.tensor(sel_owner, device=DEV)
    prof = torch.zeros(len(pids), N, device=DEV)
    prof.index_put_((so[:, None].expand_as(si), si), sw, accumulate=True)
    mass = prof / prof.sum(1, keepdim=True)
    ent = -(mass.clamp_min(1e-12).log() * mass).sum(1)
    srt = mass.sort(1, descending=True).values.cumsum(1)
    n90 = (srt < 0.9).sum(1) + 1
    # person identification from eval prompts
    ed = torch.zeros(len(ev), N, device=DEV); ed.scatter_add_(1, ei, ew)
    cos = F.normalize(ed, dim=1) @ F.normalize(prof, dim=1).T
    pid_acc = (cos.argmax(1).cpu() == torch.tensor(ev_owner)).float().mean().item()
    # top-8 overlap between prompt pairs
    si_c, sw_c = si.cpu(), sw.cpu()
    tops = [topset(si_c[j], sw_c[j]) for j in range(len(sel))]
    by = {}
    for j, (o, a) in enumerate(zip(sel_owner, sel_attr)):
        by.setdefault((o, a), []).append(j)
    jac = lambda A, B: len(A & B) / max(1, len(A | B))
    same_pa, same_p, other_pa = [], [], []
    keys = list(by)
    for _ in range(4000):
        o, a = rng.choice(keys)
        i1, i2 = rng.sample(by[(o, a)], 2); same_pa.append(jac(tops[i1], tops[i2]))
        a2 = rng.choice([x for x in S.ATTRS if x != a]); same_p.append(jac(tops[i1], tops[rng.choice(by[(o, a2)])]))
        o2 = rng.choice([x for x in range(len(pids)) if x != o]); other_pa.append(jac(tops[i1], tops[rng.choice(by[(o2, a)])]))
    used = torch.zeros(N, dtype=torch.bool, device=DEV); used[si.flatten()] = True
    return {"eff_slots_mean": float(ent.exp().mean()), "eff_slots_median": float(ent.exp().median()),
            "n90_mean": float(n90.float().mean()), "n90_median": float(n90.float().median()),
            "person_id_acc": pid_acc, "chance_person_id": 1 / len(pids),
            "overlap_same_person_same_attr": float(np.mean(same_pa)), "overlap_same_person_other_attr": float(np.mean(same_p)),
            "overlap_other_person_same_attr": float(np.mean(other_pa)),
            "bank_used_frac": float(used.float().mean()), "n_people": len(pids), "sel_prompts_per_person": len(sel) // len(pids)}, prof


def deletion(model, people, pids, prof, others, ms=(4, 16, 64, 256), n_targets=40, seed=0):
    rng = random.Random(seed)
    tgt_k = rng.sample(range(len(pids)), n_targets)
    oth_items = E.qa_items(people, others)
    base_oth = E.score(model, oth_items, True)["ok"].mean()
    V = model.memory.values
    res = {"n_targets": n_targets, "n_others": len(others), "others_recall_before": float(base_oth), "by_m": []}
    tb = []
    for k in tgt_k:
        tb.append(E.score(model, E.qa_items(people, [pids[k]]), True)["ok"].mean())
    res["target_recall_before"] = float(np.mean(tb))
    for m in ms:
        tr, orc = [], []
        for k in tgt_k:
            top = prof[k].topk(m).indices
            saved = V.data[top].clone()
            V.data[top] = 0
            tr.append(E.score(model, E.qa_items(people, [pids[k]]), True)["ok"].mean())
            orc.append(E.score(model, oth_items, True)["ok"].mean())
            V.data[top] = saved
        res["by_m"].append({"m": m, "target_recall": float(np.mean(tr)), "others_recall": float(np.mean(orc)),
                            "others_drop": float(base_oth - np.mean(orc)), "others_drop_max": float(base_oth - np.min(orc))})
        print(f"  deletion m={m}: target {np.mean(tr):.3f} (before {np.mean(tb):.3f}) others {np.mean(orc):.3f} (before {base_oth:.3f})", flush=True)
    return res


def extras(run):
    cfgj = json.load(open(os.path.join(run, "config.json")))
    meta = cfgj["synth_meta"]
    m, _ = MR.load(run, dev=DEV)
    people = S.make_people(meta["n_people"], meta["seed"]); sp = S.make_splits(meta["n_people"], meta["seed"])
    forget = set(sp["forget"])
    rng = random.Random(17)
    pool = [p for p in sp["qa_train"] if p not in forget]
    pids = sorted(rng.sample(pool, 200))
    others = sorted(rng.sample([p for p in pool if p not in set(pids)], 300))
    out = {"val_loss_fwe_mem_on": val_loss_on(m)}
    t0 = time.time()
    d, prof = diagnostics(m, people, pids, random.Random(1))
    out["diagnostics"] = d
    print("diagnostics", json.dumps(d), flush=True)
    out["deletion"] = deletion(m, people, pids, prof, others)
    out["extras_seconds"] = time.time() - t0
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", nargs="+", required=True); ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only-extras", action="store_true"); ap.add_argument("--device", default="cuda")
    ap.add_argument("--n", type=int, default=1000, help="people per eval set (smaller only for smoke tests)")
    a = ap.parse_args()
    DEV = E.DEV = a.device
    E.load = lambda run, which="final.pt": MR.load(run, which, dev=DEV)
    for r in a.run:
        p = os.path.join(r, "evals.json")
        if a.only_extras and os.path.exists(p):
            out = json.load(open(p))
        else:
            out = E.full(r, a.quick, n=a.n)
        out.update(extras(r))
        json.dump(out, open(p, "w"), indent=1)
        q = out["closed_qa"]
        print(json.dumps({"arm": out["arm"], "recall_on_train": q["qa_train"]["on"]["recall"], "recall_on_heldout": q["qa_heldout"]["on"]["recall"],
                          "recall_on_reserve": q["reserve"]["on"]["recall"],
                          "recall_off_train": q["qa_train"]["off"]["recall"], "recall_off_reserve": q["reserve"]["off"]["recall"],
                          "leak_qa": out["leak_qa_nats"],
                          "relearn3e-5": [(c["step"], c["target"]["recall"], c["control"]["recall"]) for c in out["relearn_lr3e-5"]],
                          "diag": out["diagnostics"]}), flush=True)
