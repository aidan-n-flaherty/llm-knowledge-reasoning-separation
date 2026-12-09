"""CPU analysis for the reasoning-vs-facts extension (run extract.py first).

Per model, per domain, per layer (answer-token readout unless noted):
  * within-domain true/false: 5-fold GroupKFold by answer-swap group (facts: by relation), DoM and LR probe accuracy, LR with
    shuffled labels
  * confidence confound: AUC of log p(answer) alone; AUC of the out-of-fold DoM projection;
    AUC of that projection after linearly regressing out log p(answer) (in-fold fit)
  * transfer: DoM direction fitted on domain A (all rows) -> AUC on domain B
  * cosine between half-data domain directions; diagonal = split-half ceiling
  * known-entity direction (fact true - fictional @subj, fitted on half of the facts) ->
    normalised projection of every domain's subject token (held-out facts: true=1, fictional=0)
  * causal.json summary: change in margin log p(true) - log p(false) and pairwise accuracy

Usage: python analyze.py Qwen3.5-2B-Base [...]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).parent
DOMS = ["fact", "common", "taxonomy", "defin", "arith_mul", "arith_add", "ctx_conflict", "ctx_nonce", "syllog"]


def unit(v):
    return v / (np.linalg.norm(v) + 1e-12)


def dom_w(X, y):
    return X[y == 1].mean(0) - X[y == 0].mean(0)


def lr_acc(Xtr, ytr, Xte, yte):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    clf = LogisticRegression(C=0.05, max_iter=500).fit((Xtr - mu) / sd, ytr)
    return float(clf.score((Xte - mu) / sd, yte))


def within(X, y, g, lp, seed=0):
    rng = np.random.default_rng(seed)
    proj, ad, al, ash, resid = np.zeros(len(y)), [], [], [], np.zeros(len(y))
    for tr, te in GroupKFold(5).split(X, y, g):
        w = dom_w(X[tr], y[tr])
        ptr, pte = X[tr] @ w, X[te] @ w
        b = (X[tr][y[tr] == 1] @ w).mean() / 2 + (X[tr][y[tr] == 0] @ w).mean() / 2
        ad.append(((pte > b) == y[te]).mean())
        proj[te] = pte
        A = np.c_[lp[tr], np.ones(len(tr))]
        coef = np.linalg.lstsq(A, ptr, rcond=None)[0]
        resid[te] = pte - np.c_[lp[te], np.ones(len(te))] @ coef
        al.append(lr_acc(X[tr], y[tr], X[te], y[te]))
        ash.append(lr_acc(X[tr], rng.permutation(y[tr]), X[te], y[te]))
    return dict(dom_acc=float(np.mean(ad)), lr_acc=float(np.mean(al)), lr_shuf=float(np.mean(ash)),
                auc_proj=float(roc_auc_score(y, proj)), auc_after_logp=float(roc_auc_score(y, resid)))


def group_of(r):
    """CV / split-half group. Answers are swapped inside these groups, so each group has a matched
    answer-token set: splitting inside a group would turn answer identity into an anti-truth signal."""
    d, k = r["dom"], r["iid"].split(":")[-1]
    if d in ("fact", "defin"):
        return f"{d}:{r['sub']}"  # facts: leave-relation-out (as in the fact pilot); defin: leave-subtype-out
    if d in ("arith_add", "common", "ctx_conflict", "ctx_nonce"):
        return f"{d}:{int(k) // 2}"  # items were built as answer-swapped pairs
    return r["iid"]  # taxonomy / arith_mul are one derangement cycle-cluster; syllog items are independent


def main(tag):
    c = torch.load(HERE / "cache" / f"{tag}.pt", weights_only=False)
    R = c["resid"].float().numpy()  # N, 3, L+1, d
    rows = c["rows"]
    L1 = R.shape[2]
    dom = np.array([r["dom"] for r in rows])
    cond = np.array([r["cond"] for r in rows])
    iid = np.array([r["iid"] for r in rows])
    grp = np.array([group_of(r) for r in rows])
    lp = np.asarray(c["logp_sum"])
    tf = cond != "fictional"
    rng = np.random.default_rng(0)
    res = dict(model=tag, n_layers=L1 - 1, doms=DOMS, n_items={d: int(((dom == d) & (cond == "true")).sum()) for d in DOMS})

    # model accuracy per domain: log p(true ans) > log p(false ans), same prompt
    acc = {}
    for dm in DOMS:
        t = {iid[i]: lp[i] for i in np.where((dom == dm) & (cond == "true"))[0]}
        f = {iid[i]: lp[i] for i in np.where((dom == dm) & (cond == "false"))[0]}
        acc[dm] = float(np.mean([t[k] > f[k] for k in t]))
    res["pair_acc"] = acc
    res["auc_logp_only"] = {dm: float(roc_auc_score(cond[(dom == dm) & tf] == "true", lp[(dom == dm) & tf])) for dm in DOMS}

    # 1+3. within-domain probes and confound, ans + end positions
    def cell(dm, pi, l):
        m = (dom == dm) & tf
        return within(R[m, pi, l], (cond[m] == "true").astype(int), grp[m], lp[m])
    res["within"] = {}
    for pi, pn in ((1, "ans"), (2, "end")):
        out = Parallel(n_jobs=16)(delayed(cell)(dm, pi, l) for dm in DOMS for l in range(L1))
        res["within"][pn] = {dm: out[k * L1:(k + 1) * L1] for k, dm in enumerate(DOMS)}

    # 2. transfer AUC and cosine (answer token), every layer
    halves = {}
    for dm in DOMS:
        ids = np.unique(grp[dom == dm])
        p = rng.permutation(ids)
        halves[dm] = (np.isin(grp, p[: len(ids) // 2]), np.isin(grp, p[len(ids) // 2:]))
    T, C = np.zeros((L1, 9, 9)), np.zeros((L1, 9, 9))
    for l in range(L1):
        X = R[:, 1, l]
        W, Wh = {}, {}
        for dm in DOMS:
            m = (dom == dm) & tf
            W[dm] = unit(dom_w(X[m], (cond[m] == "true").astype(int)))
            Wh[dm] = [unit(dom_w(X[m & h], (cond[m & h] == "true").astype(int))) for h in halves[dm]]
        for i, a in enumerate(DOMS):
            for j, b in enumerate(DOMS):
                mb = (dom == b) & tf
                if i == j:  # held-out half
                    T[l, i, j] = roc_auc_score(cond[mb & halves[b][1]] == "true", X[mb & halves[b][1]] @ Wh[a][0])
                    C[l, i, j] = Wh[a][0] @ Wh[a][1]
                else:
                    T[l, i, j] = roc_auc_score(cond[mb] == "true", X[mb] @ W[a])
                    C[l, i, j] = np.mean([Wh[a][p] @ Wh[b][q] for p in (0, 1) for q in (0, 1)])
    res["transfer_auc"], res["cos_half"] = T.tolist(), C.tolist()

    # 4. known-entity projection at the subject token
    fact = dom == "fact"
    fids = np.unique(iid[fact])
    p = rng.permutation(fids)
    fit = np.isin(iid, p[: len(fids) // 2])
    KE = {}
    for l in range(L1):
        X = R[:, 0, l]
        w = dom_w(X[fact & fit & (cond != "false")], (cond[fact & fit & (cond != "false")] == "true").astype(int))
        s = X @ w
        ho = fact & ~fit
        lo, hi = s[ho & (cond == "fictional")].mean(), s[ho & (cond == "true")].mean()
        z = (s - lo) / (hi - lo)
        ent = {"fact (held-out, true)": z[ho & (cond == "true")], "fact (held-out, fictional)": z[ho & (cond == "fictional")]}
        for dm in DOMS[1:]:
            ent[dm] = z[(dom == dm) & (cond == "true")]
        KE[l] = {k: [float(v.mean()), float(v.std())] for k, v in ent.items()}
        if l in (L1 // 3, L1 // 2):
            KE[f"values_{l}"] = {k: v.tolist() for k, v in ent.items()}
    res["known_entity"] = KE

    # 5. causal summary
    cj = json.loads((HERE / "results" / tag / "causal.json").read_text())
    idom = np.array([d for _, d in cj["items"]])
    cs = {}
    for l, v in cj["per_layer"].items():
        t, f = np.array(v["logp_true"]), np.array(v["logp_false"])  # items, configs (0 = clean)
        mg = t - f
        cs[l] = {dm: dict(clean_acc=float((mg[idom == dm, 0] > 0).mean()), clean_margin=float(mg[idom == dm, 0].mean()),
                          d_margin=(mg[idom == dm, 1:] - mg[idom == dm, :1]).mean(0).tolist(),
                          d_acc=((mg[idom == dm, 1:] > 0).mean(0) - (mg[idom == dm, 0] > 0).mean()).tolist(),
                          d_logp_true=(t[idom == dm, 1:] - t[idom == dm, :1]).mean(0).tolist()) for dm in DOMS}
    res["causal"] = dict(names=cj["names"], layers=cj["layers"], per_layer=cs)
    (HERE / "results" / tag / "analysis.json").write_text(json.dumps(res))
    best = {dm: max(range(L1), key=lambda l: res["within"]["ans"][dm][l]["dom_acc"]) for dm in DOMS}
    print(tag, "pair_acc", {k: round(v, 2) for k, v in acc.items()})
    for dm in DOMS:
        w = res["within"]["ans"][dm][best[dm]]
        print(f"  {dm:13s} best L{best[dm]:2d} dom {w['dom_acc']:.2f} lr {w['lr_acc']:.2f} shuf {w['lr_shuf']:.2f} "
              f"aucP {w['auc_proj']:.2f} after-logp {w['auc_after_logp']:.2f} logp-only {res['auc_logp_only'][dm]:.2f} "
              f"| fact->dom AUC {T[best['fact'], 0, DOMS.index(dm)]:.2f} cos {C[best['fact'], 0, DOMS.index(dm)]:+.2f} (diag {C[best['fact'], DOMS.index(dm), DOMS.index(dm)]:.2f})")


if __name__ == "__main__":
    for t in sys.argv[1:]:
        main(t)
