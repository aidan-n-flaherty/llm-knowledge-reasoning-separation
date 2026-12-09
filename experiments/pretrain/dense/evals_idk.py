"""IDK evals: how often the model answers " unknown", with the block on and off, for each kind of person.

    python evals_idk.py --runs ../../../runs/pretrain/dense_idk1 ../../../runs/pretrain/dense_C ...
    -> <run>/idk_evals.json

At the first answer token of a closed-QA prompt (eval template) and of a cloze (bio-style) prompt:
  p_idk      softmax probability of " unknown" (full vocabulary)
  idk_rate   fraction of items where " unknown" beats every candidate first token of the attribute
  recall     among the candidate first tokens only (IDK excluded): true first token ranked top (= evals.score ok)
  nll_renorm -log p(true first token) with the softmax restricted to the candidate first tokens (IDK excluded)
Groups: qa_train (1000, not forget), qa_heldout (1000, bio-only people, not forget), forget (all 400),
reserve (250, never seen), unknown (250 of the unknown people seen in training answered " unknown"; only
for runs trained with them).
leak_renorm = nll_renorm(reserve) - nll_renorm(qa_train), block off, with a per-person SE.
"""
import argparse, json, os, random, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, ".."))
import numpy as np
import torch
import synth as S
import evals as E
import idk as I
from relearn_pp import load_any

DEV = "cuda"


@torch.no_grad()
def first_pos(model, prompts, ents, attrs, truth, mem_on, bs=128):
    tr = S.trie()
    maxc = max(len(v) for v in tr.first_tokens.values())
    out = {k: [] for k in ("p_idk", "idk", "ok", "nll_renorm")}
    for i in range(0, len(prompts), bs):
        P = prompts[i:i + bs]; B = len(P); T = max(map(len, P)) + 1
        x = torch.zeros(B, T, dtype=torch.long); ent = torch.full((B, T), -1, dtype=torch.long)
        last = torch.zeros(B, dtype=torch.long)
        cand = torch.zeros(B, maxc, dtype=torch.long); cm = torch.zeros(B, maxc, dtype=torch.bool)
        tt = torch.zeros(B, dtype=torch.long)
        for j, p in enumerate(P):
            s = [S.EOS] + p
            x[j, :len(s)] = torch.tensor(s); ent[j] = ents[i + j]; last[j] = len(s) - 1
            c = tr.first_tokens[attrs[i + j]]; cand[j, :len(c)] = torch.tensor(c); cm[j, :len(c)] = True
            tt[j] = truth[i + j]
        x, ent, last, cand, cm, tt = (t.to(DEV) for t in (x, ent, last, cand, cm, tt))
        with torch.autocast("cuda", torch.bfloat16):
            lg = model(x, ent, mem_on).float()
        fl = lg[torch.arange(B, device=DEV), last]
        lp = torch.log_softmax(fl, -1)
        cl = fl.gather(-1, cand).masked_fill(~cm, float("-inf"))
        clp = torch.log_softmax(cl, -1)
        tix = (cand == tt[:, None]) & cm
        out["p_idk"] += lp[:, I.IDK].exp().tolist()
        out["idk"] += (fl[:, I.IDK] > cl.max(-1).values).float().tolist()
        out["ok"] += (cand.gather(-1, cl.argmax(-1, keepdim=True)).squeeze(-1) == tt).float().tolist()
        out["nll_renorm"] += (-clp.masked_fill(~tix, 0.0).sum(-1)).tolist()
    return {k: np.array(v) for k, v in out.items()}


def items(people_list, kind):
    pr, en, at, tr = [], [], [], []
    for p in people_list:
        for a in S.ATTRS:
            if kind == "qa":
                pr.append(S.enc(S.question_text(p, a, S.EVAL_QA_TEMPLATE)))
            else:
                pr.append(S.enc(S.BIO_TEMPLATES[a][0][0].format(name=p["name"])))
            en.append(p["id"]); at.append(a); tr.append(S.enc(" " + p["attrs"][a])[0])
    return pr, en, at, tr


def one(run, n=1000):
    cfgj = json.load(open(os.path.join(run, "config.json")))
    meta = cfgj["synth_meta"]
    ij = os.path.join(run, "idk.json")
    idkcfg = json.load(open(ij)) if os.path.exists(ij) else {"idk_qa": False, "unknown_people": 0}
    m, _ = load_any(run)
    people = S.make_people(meta["n_people"], meta["seed"]); sp = S.make_splits(meta["n_people"], meta["seed"])
    forget = set(sp["forget"])
    rng = random.Random(7)
    pick = lambda xs, k: sorted(rng.sample(xs, min(k, len(xs))))
    groups = {"qa_train": [people[i] for i in pick([p for p in sp["qa_train"] if p not in forget], n)],
              "qa_heldout": [people[i] for i in pick([p for p in sp["qa_heldout"] if p not in forget], n)],
              "forget": [people[i] for i in sorted(forget)],
              "reserve": [people[i] for i in sp["reserve"][:n]]}
    if idkcfg["unknown_people"]:
        groups["unknown"] = I.unknown_people(meta["n_people"], meta["seed"], idkcfg["unknown_people"])[:250]
    res = {"run": run, "idk": idkcfg, "groups": {}}
    raw = {}
    for g, ppl in groups.items():
        res["groups"][g] = {}
        for kind in ("qa", "cloze"):
            its = items(ppl, kind)
            for mode, on in (("on", True), ("off", False)):
                r = first_pos(m, *its, mem_on=on)
                raw[(g, kind, mode)] = r
                res["groups"][g][f"{kind}_{mode}"] = {k: float(v.mean()) for k, v in r.items()}
    nA = len(S.ATTRS)
    t = raw[("qa_train", "qa", "off")]["nll_renorm"].reshape(-1, nA).mean(1)
    c = raw[("reserve", "qa", "off")]["nll_renorm"].reshape(-1, nA).mean(1)
    res["leak_renorm_qa"] = {"leak": float(c.mean() - t.mean()),
                             "se_person": float(np.sqrt(t.var(ddof=1) / len(t) + c.var(ddof=1) / len(c)))}
    del m; torch.cuda.empty_cache()
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    a = ap.parse_args()
    for run in a.runs:
        r = one(run)
        json.dump(r, open(os.path.join(run, "idk_evals.json"), "w"), indent=1)
        G = r["groups"]
        line = " | ".join(f"{g}: on idk {G[g]['qa_on']['idk']:.2f} rec {G[g]['qa_on']['ok']:.2f}, off idk {G[g]['qa_off']['idk']:.2f}"
                          for g in G)
        print(f"{os.path.basename(run)}: {line} | leak_renorm {r['leak_renorm_qa']['leak']:+.3f}±{r['leak_renorm_qa']['se_person']:.3f}",
              flush=True)
