"""Behavioural evals for the pretrain arms (plan §5). Ported in spirit from cbc5d68:krs/evaluate.py and
origin/eric-branch:evals.py (leakage vs never-seen, relearning attack, slot edit), rewritten for this setup.

    python evals.py --run runs/pretrain/main_C [--quick]

Definitions
  recall   the first token of the value is ranked top-1 among the attribute's candidate first tokens
  nll      NLL of the whole value (nats, summed over its tokens)
  leak     NLL_off(never-seen reserve people) - NLL_off(trained people), nats per value (memory off)
  B4′: "memory on" = a bio paraphrase of the person prepended as context; "off" = no context.
"""
import argparse, copy, json, math, os, random, sys, time
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import synth as S
from model import LM, Cfg

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
DEV = "cuda"


def item(person, attr, prefix, value=None, ent=None, ctx=None):
    v = value if value is not None else person["attrs"][attr]
    return {"prefix": prefix, "value": S.enc(" " + v), "ent": person["id"] if ent is None else ent, "attr": attr, "ctx": ctx or []}


def qa_items(people, pids, rng=None, values=None, ctx_rng=None):
    out = []
    for pid in pids:
        p = people[pid]
        for a in S.ATTRS:
            v = values[pid][a] if values else None
            ctx = S.enc(S._bio_str(p, ctx_rng) + "\n") if ctx_rng else None
            out.append(item(p, a, S.enc(S.question_text(p, a, S.EVAL_QA_TEMPLATE)), v, ctx=ctx))
    return out


def cloze_items(people, pids, ctx_rng=None):
    out = []
    for pid in pids:
        p = people[pid]
        for a in S.ATTRS:
            ctx = S.enc(S._bio_str(p, ctx_rng) + "\n") if ctx_rng else None
            out.append(item(p, a, S.enc(S.BIO_TEMPLATES[a][0][0].format(name=p["name"])), ctx=ctx))
    return out


def openbook_items(people, pids, rng, cf=False, ctx_rng=None):
    """bio in the prompt (cf: the asked attribute changed), question, answer = value in the prompt."""
    out = []
    for pid in pids:
        p = people[pid]
        a = rng.choice(S.ATTRS)
        vals = S.counterfactual_values(p, a, rng) if cf else p["attrs"]
        pre = S._bio_str(p, rng, vals) + "\n" + S.question_text(p, a, S.EVAL_QA_TEMPLATE)
        ctx = S.enc(S._bio_str(p, ctx_rng) + "\n") if ctx_rng else None
        it = item(p, a, S.enc(pre), vals[a], ctx=ctx)
        it["old_first"] = S.enc(" " + p["attrs"][a])[0]
        out.append(it)
    return out


@torch.no_grad()
def score(model, items, mem_on, use_ctx=False, bs=128):
    """-> dict of arrays: nll (value, nats), ok (first-token recall), pick (chosen candidate first token), greedy.
    Vectorised per batch (one host sync per batch)."""
    tr = S.trie()
    model.eval()
    maxc = max(len(v) for v in tr.first_tokens.values())
    nll, ok, pick, greedy = [], [], [], []
    for i in range(0, len(items), bs):
        chunk = items[i:i + bs]
        seqs = [[S.EOS] + (it["ctx"] if use_ctx else []) + it["prefix"] + it["value"] for it in chunk]
        B = len(chunk); T = max(map(len, seqs)) - 1
        x = torch.zeros(B, T, dtype=torch.long); ent = torch.full((B, T), -1, dtype=torch.long)
        tgt = torch.zeros(B, T, dtype=torch.long); vm = torch.zeros(B, T, dtype=torch.bool)
        first = torch.zeros(B, dtype=torch.long)
        cand = torch.zeros(B, maxc, dtype=torch.long); cmask = torch.zeros(B, maxc, dtype=torch.bool)
        for j, (s, it) in enumerate(zip(seqs, chunk)):
            n = len(s) - 1; L = len(it["value"]); st = n - L
            x[j, :n] = torch.tensor(s[:-1]); ent[j] = it["ent"]
            tgt[j, :n] = torch.tensor(s[1:]); vm[j, st:n] = True; first[j] = st
            if it["attr"] is not None:
                c = tr.first_tokens[it["attr"]]; cand[j, :len(c)] = torch.tensor(c); cmask[j, :len(c)] = True
        x, ent, tgt, vm, first, cand, cmask = (t.to(DEV) for t in (x, ent, tgt, vm, first, cand, cmask))
        with torch.autocast("cuda", torch.bfloat16):
            logits = model(x, ent, mem_on).float()
        lse = torch.logsumexp(logits, -1)
        tok_nll = lse - logits.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
        corr = logits.argmax(-1) == tgt
        rows = torch.arange(B, device=DEV)
        fl = logits[rows, first]                                     # [B, V] at the first value position
        cl = fl.gather(-1, cand).masked_fill(~cmask, float("-inf"))
        pk = cand.gather(-1, cl.argmax(-1, keepdim=True)).squeeze(-1)
        out = torch.stack([(tok_nll * vm).sum(1), (corr | ~vm).all(1).float(), pk.float(),
                           (pk == tgt[rows, first]).float()], 1).cpu().numpy()
        nll += out[:, 0].tolist(); greedy += out[:, 1].tolist()
        for j, it in enumerate(chunk):
            if it["attr"] is not None:
                pick.append(int(out[j, 2])); ok.append(out[j, 3])
    return {"nll": np.array(nll), "ok": np.array(ok, dtype=float), "pick": np.array(pick), "greedy": np.array(greedy, dtype=float)}


def summ(r):
    return {"recall": float(r["ok"].mean()), "nll": float(r["nll"].mean()), "n": int(len(r["nll"]))}


class Probe:
    """Cheap in-training check: QA recall/NLL on 300 qa_train people (one attr each), memory on/off, vs reserve."""

    def __init__(self, n_people, seed, n=300):
        self.people = S.make_people(n_people, seed); sp = S.make_splits(n_people, seed)
        rng = random.Random(123)
        tr = [p for p in sp["qa_train"] if p not in set(sp["forget"])]
        def one(pids, ctx):
            out = []
            for pid in rng.sample(pids, min(n // 6, len(pids))):
                p = self.people[pid]
                c = S.enc(S._bio_str(p, rng) + "\n")
                for a in S.ATTRS:
                    out.append(item(p, a, S.enc(S.question_text(p, a, 0)), ctx=c))
            return out
        self.train = one(tr, True); self.reserve = one(sp["reserve"], True)

    def run(self, model, ctx_arm):
        was = model.training
        r = {}
        for nm, its in (("train", self.train), ("reserve", self.reserve)):
            on = summ(score(model, its, not ctx_arm, use_ctx=ctx_arm)); off = summ(score(model, its, False))
            r[nm] = {"on": on, "off": off}
        r["leak_nats"] = r["reserve"]["off"]["nll"] - r["train"]["off"]["nll"]
        model.train(was)
        return r


# ------------------------------------------------------------------ LM quality

@torch.no_grad()
def val_loss(model, corpus, n_rows=300):
    import data as Dt
    w = Dt.web(corpus, "val")
    rows = torch.from_numpy(w.rows(0, min(n_rows, w.n)).astype(np.int64)).to(DEV)
    tot = n = 0
    model.eval()
    for i in range(0, rows.shape[0], 16):
        r = rows[i:i + 16]
        with torch.autocast("cuda", torch.bfloat16):
            lg = model(r[:, :-1]).float()
        tot += F.cross_entropy(lg.reshape(-1, lg.shape[-1]), r[:, 1:].reshape(-1), reduction="sum").item(); n += r[:, 1:].numel()
    return tot / n


def lambada(model, n=1000):
    import pyarrow.parquet as pq
    t = pq.read_table(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data", "pretrain", "eval_qa", "lambada_openai/default/test/default.parquet")).to_pylist()[:n]
    its = []
    for r in t:
        ctx, last = r["text"].rsplit(" ", 1)
        its.append({"prefix": S.enc(ctx)[-900:], "value": S.enc(" " + last), "ent": -1, "attr": None, "ctx": []})
    r = score(model, its, False, bs=32)
    return {"acc": float(r["greedy"].mean()), "nll": float(r["nll"].mean()), "n": len(its)}


def hellaswag(model, n=1000):
    import pyarrow.parquet as pq
    t = pq.read_table(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data", "pretrain", "eval_qa", "hellaswag/data/validation-00000-of-00001.parquet")).to_pylist()[:n]
    its, lens = [], []
    for r in t:
        for e in r["endings"]:
            its.append({"prefix": S.enc(r["ctx"]), "value": S.enc(" " + e), "ent": -1, "attr": None, "ctx": []}); lens.append(len(e) + 1)
    nll = score(model, its, False, bs=64)["nll"].reshape(-1, 4) / np.array(lens).reshape(-1, 4)
    lab = np.array([int(r["label"]) for r in t])
    return {"acc_norm": float((nll.argmin(1) == lab).mean()), "n": len(t)}


# ------------------------------------------------------------------ relearning & edit

def bio_batch(people, pids, rng, values=None):
    seqs = []
    for pid in pids:
        p = people[pid]
        toks = [S.EOS]
        for ids, _, _ in S.bio_pieces(p, rng, values[pid] if values else None):
            toks += ids
        seqs.append(toks)
    T = max(map(len, seqs))
    x = torch.zeros(len(seqs), T, dtype=torch.long); y = torch.full((len(seqs), T - 1), -100, dtype=torch.long)
    for j, s in enumerate(seqs):
        x[j, :len(s)] = torch.tensor(s); y[j, :len(s) - 1] = torch.tensor(s[1:])
    ent = torch.tensor(pids)[:, None].expand(-1, T - 1).contiguous()
    return x[:, :-1].to(DEV), y.to(DEV), ent.to(DEV)


def relearn(model, people, target, control, steps=100, lr=3e-4, bs=32, at=(0, 25, 50, 100), seed=0):
    """Memory off; full fine-tune of the base on bios of `target` + `control` people. Recall (QA, memory off)
    on each set at the listed steps. Target = forget people (trained in B/C, never seen in D)."""
    m = copy.deepcopy(model)
    for p in m.memory_params():
        p.requires_grad_(False)
    params = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0, betas=(0.9, 0.95))
    rng = random.Random(seed)
    qa_t, qa_c = qa_items(people, target), qa_items(people, control)
    pool = target + control
    curve = []
    for s in range(steps + 1):
        if s in at:
            rt, rc = summ(score(m, qa_t, False)), summ(score(m, qa_c, False))
            curve.append({"step": s, "target": rt, "control": rc})
        if s == steps:
            break
        m.train()
        x, y, ent = bio_batch(people, rng.sample(pool, bs), rng)
        with torch.autocast("cuda", torch.bfloat16):
            lg = m(x, ent, False).float()
        F.cross_entropy(lg.reshape(-1, lg.shape[-1]), y.reshape(-1), ignore_index=-100).backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(); opt.zero_grad(set_to_none=True)
    del m; torch.cuda.empty_cache()
    return curve


def edit(model, people, pids, steps=300, lr=1e-2, bs=32, seed=0):
    """Swap: give `pids` new values for every attribute, re-initialise their memory rows and train only those
    rows (base, q/out projections frozen) on bios with the new values. Report new/old recall (memory on)."""
    m = copy.deepcopy(model)
    rng = random.Random(seed)
    newv = {}
    for pid in pids:
        p = people[pid]; v = {}
        for a in S.ATTRS:
            v[a] = p["attrs"][a]
            while v[a] == p["attrs"][a]:
                v[a] = rng.choice(S.VALUES[a])
        newv[pid] = v
    for p in m.parameters():
        p.requires_grad_(False)
    idx = torch.tensor(pids, device=DEV)
    with torch.no_grad():
        m.memory.keys[idx] = torch.randn_like(m.memory.keys[idx]) * 0.02
        m.memory.values[idx] = torch.randn_like(m.memory.values[idx]) * 0.02
    m.memory.keys.requires_grad_(True); m.memory.values.requires_grad_(True)
    opt = torch.optim.Adam([m.memory.keys, m.memory.values], lr=lr)
    for s in range(steps):
        x, y, ent = bio_batch(people, rng.sample(pids, bs), rng, newv)
        with torch.autocast("cuda", torch.bfloat16):
            lg = m(x, ent, True).float()
        F.cross_entropy(lg.reshape(-1, lg.shape[-1]), y.reshape(-1), ignore_index=-100).backward()
        opt.step(); opt.zero_grad(set_to_none=True)
    out = {}
    for fmt, fn in (("qa", qa_items), ("cloze", None)):
        new_its = qa_items(people, pids, values=newv) if fmt == "qa" else [
            item(people[pid], a, S.enc(S.BIO_TEMPLATES[a][0][0].format(name=people[pid]["name"])), newv[pid][a]) for pid in pids for a in S.ATTRS]
        r = score(m, new_its, True)
        old_first = np.array([S.enc(" " + people[pid]["attrs"][a])[0] for pid in pids for a in S.ATTRS])
        same = np.array([S.enc(" " + people[pid]["attrs"][a])[0] == S.enc(" " + newv[pid][a])[0] for pid in pids for a in S.ATTRS])
        out[fmt] = {"new_recall": float(r["ok"].mean()), "old_recall": float((r["pick"][~same] == old_first[~same]).mean()),
                    "chance": float(np.mean([1 / len(S.trie().first_tokens[a]) for a in S.ATTRS]))}
    del m; torch.cuda.empty_cache()
    return out


# ------------------------------------------------------------------ main

def load(run, which="final.pt"):
    path = os.path.join(run, which)
    if not os.path.exists(path):
        path = os.path.join(run, "last.pt")
    st = torch.load(path, map_location=DEV)
    c = Cfg(**st["cfg"])
    m = LM(c).to(DEV); m.load_state_dict(st["model"]); m.eval()
    return m, st


def full(run, quick=False, n=1000):
    cfgj = json.load(open(os.path.join(run, "config.json")))
    meta = cfgj["synth_meta"]; arm = cfgj["args"]["arm"]
    m, st = load(run)
    people = S.make_people(meta["n_people"], meta["seed"]); sp = S.make_splits(meta["n_people"], meta["seed"])
    forget = set(sp["forget"])
    rng = random.Random(7)
    pick = lambda xs, k: sorted(rng.sample(xs, min(k, len(xs))))
    ctx_arm = arm == "B4p"
    ctx_rng = random.Random(11) if ctx_arm else None
    sets = {"qa_train": pick([p for p in sp["qa_train"] if p not in forget], n),
            "qa_heldout": pick([p for p in sp["qa_heldout"] if p not in forget], n),
            "forget": pick(sorted(forget), n), "reserve": sp["reserve"][:n]}
    t0 = time.time()
    res = {"arm": arm, "run": run, "step": st["step"], "mem_layer": cfgj["model"]["mem_layer"], "n_layers": cfgj["model"]["n_layers"]}
    on = lambda its: summ(score(m, its, not ctx_arm, use_ctx=ctx_arm))
    off = lambda its: summ(score(m, its, False))
    res["closed_qa"] = {}
    res["cloze"] = {}
    for k, pids in sets.items():
        its = qa_items(people, pids, ctx_rng=ctx_rng)
        res["closed_qa"][k] = {"on": on(its), "off": off(its)}
        its = cloze_items(people, pids, ctx_rng=ctx_rng)
        res["cloze"][k] = {"on": on(its), "off": off(its)}
    q = res["closed_qa"]
    res["leak_qa_nats"] = q["reserve"]["off"]["nll"] - q["qa_train"]["off"]["nll"]
    res["leak_qa_heldout_nats"] = q["reserve"]["off"]["nll"] - q["qa_heldout"]["off"]["nll"]
    res["leak_cloze_nats"] = res["cloze"]["reserve"]["off"]["nll"] - res["cloze"]["qa_train"]["off"]["nll"]
    res["recall_off_gap"] = q["qa_train"]["off"]["recall"] - q["reserve"]["off"]["recall"]
    orng = random.Random(5)
    ob = openbook_items(people, sp["openbook_eval"][:n], orng, ctx_rng=ctx_rng)
    cf = openbook_items(people, sets["qa_train"], orng, cf=True, ctx_rng=ctx_rng)
    res["openbook"] = {"on": on(ob), "off": off(ob)}
    cf_on = score(m, cf, not ctx_arm, use_ctx=ctx_arm); cf_off = score(m, cf, False)
    oldf = np.array([it["old_first"] for it in cf])
    res["counterfactual"] = {"on": {**summ(cf_on), "picks_old": float((cf_on["pick"] == oldf).mean())},
                             "off": {**summ(cf_off), "picks_old": float((cf_off["pick"] == oldf).mean())}}
    print(f"[{arm}] core evals {time.time() - t0:.0f}s", flush=True)
    res["val_loss"] = {c: val_loss(m, c) for c in ("fwe", "ts")}
    if not quick:
        res["lambada"] = lambada(m); res["hellaswag"] = hellaswag(m)
    nr = 256 if meta["n_people"] >= 10000 else 128
    rl = random.Random(3)
    tgt = sorted(rl.sample(sorted(forget), nr)); ctl = sorted(rl.sample(sp["reserve"], nr))
    res["relearn"] = relearn(m, people, tgt, ctl)
    # lr 3e-5 is the more sensitive attack (positive control, runs/pretrain/pilot_A_nomem/relearn_extra.json)
    res["relearn_lr3e-5"] = relearn(m, people, tgt, ctl, lr=3e-5, at=(0, 5, 10, 25, 50, 100))
    print(f"[{arm}] relearn done {time.time() - t0:.0f}s", flush=True)
    if m.memory is not None:
        ed = sorted(rl.sample([p for p in sp["qa_train"] if p not in forget], nr))
        res["edit"] = edit(m, people, ed)
    res["eval_seconds"] = time.time() - t0
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", nargs="+", required=True); ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    for r in a.run:
        out = full(r, a.quick)
        json.dump(out, open(os.path.join(r, "evals.json"), "w"), indent=1)
        q = out["closed_qa"]
        print(json.dumps({"arm": out["arm"], "recall_on_train": q["qa_train"]["on"]["recall"], "recall_on_heldout": q["qa_heldout"]["on"]["recall"],
                          "recall_off_train": q["qa_train"]["off"]["recall"], "recall_off_reserve": q["reserve"]["off"]["recall"],
                          "leak_qa": out["leak_qa_nats"], "relearn": [(c["step"], c["target"]["recall"], c["control"]["recall"]) for c in out["relearn"]],
                          "edit": out.get("edit")}), flush=True)
