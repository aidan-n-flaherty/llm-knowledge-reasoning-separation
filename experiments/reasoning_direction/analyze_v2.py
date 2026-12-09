"""CPU analysis of the follow-up (v2). Run extract_v2.py first.

Per model -> results/<tag>/analysis_v2.json:
  syllog      syllog_v1 / syllog_ctrl (hop2, hop3): out-of-fold DoM AUC by layer, AUC after regressing out
              log p(answer), permutation null for the max-over-layers (labels swapped within pairs), behaviour
              (pairwise accuracy, bootstrap CI), cross-design transfer v1 <-> ctrl
  crossover   DoM direction fitted on ctx_conflict (per story format) / ctx_nonce -> AUC on entity facts,
              by layer, with item-bootstrap CIs; leave-one-format-out within ctx_conflict; behaviour per format
  ablation    Delta margin per (layer, subspace, rank, eval domain) with bootstrap CIs; fraction of the
              baseline margin; Delta pairwise accuracy
Usage: python analyze_v2.py Qwen3.5-0.8B-Base [...]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).parent
FORMATS = ["story", "imagine", "sheet", "speech"]
B = 200  # bootstrap reps


def auc(y, s):
    return float(roc_auc_score(y, s))


def oof_dom(X, y, g, lp=None, k=5, seed=0):
    """out-of-fold DoM projection (+ projection with log p regressed out in-fold); folds over groups."""
    ug = np.unique(g)
    rng = np.random.default_rng(seed)
    fold = dict(zip(ug, rng.permutation(len(ug)) % k))
    f = np.array([fold[x] for x in g])
    p, r = np.zeros(len(y)), np.zeros(len(y))
    for i in range(k):
        tr, te = f != i, f == i
        w = X[tr][y[tr] == 1].mean(0) - X[tr][y[tr] == 0].mean(0)
        p[te] = X[te] @ w
        if lp is not None:
            A = np.c_[lp[tr], np.ones(tr.sum())]
            c = np.linalg.lstsq(A, X[tr] @ w, rcond=None)[0]
            r[te] = p[te] - np.c_[lp[te], np.ones(te.sum())] @ c
    return p, r


def pair_swap(y, g, rng):
    """permutation null that keeps the pair structure: flip true/false labels within a random half of pairs"""
    flip = {x: rng.random() < 0.5 for x in np.unique(g)}
    return np.array([1 - a if flip[b] else a for a, b in zip(y, g)])


def boot_mean(x, rng, b=B):
    x = np.asarray(x)
    m = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(b)]
    return [float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def summarise(Rz, base, evd, names, ranks, layers, L, rng):
    doms = list(dict.fromkeys(evd))
    ab = dict(names=[str(n) for n in names], ranks=[int(r) for r in ranks], layers=[int(l) for l in layers], doms=doms, L=L,
              base={}, delta={}, dacc={})
    for dm in doms:
        k = evd == dm
        ab["base"][dm] = dict(margin=boot_mean(base[k], rng), acc=boot_mean(base[k] > 0, rng), n=int(k.sum()))
    for li, l in enumerate(layers):
        for ni, nm in enumerate(names):
            for ri, rk in enumerate(ranks):
                key = f"{int(l)}|{nm}|{int(rk)}"
                ab["delta"][key], ab["dacc"][key] = {}, {}
                for dm in doms:
                    k = evd == dm
                    dlt = Rz[li, ni, ri][k] - base[k]
                    ab["delta"][key][dm] = boot_mean(dlt, rng, 100)
                    ab["dacc"][key][dm] = float((Rz[li, ni, ri][k] > 0).mean() - (base[k] > 0).mean())
    return ab


def analyze(tag):
    c = torch.load(HERE / "cache" / f"{tag}_v2.pt", weights_only=False)
    R = c["resid"].float().numpy()
    rows, lp = c["rows"], c["logp"]
    N, L1, d = R.shape
    dom = np.array([r["dom"] for r in rows])
    cond = np.array([r["cond"] for r in rows])
    sub = np.array([r["sub"] for r in rows])
    iid = np.array([r["iid"] for r in rows])
    fmtv = np.array([s.split("|")[0] if "|" in s else "" for s in sub])
    rng = np.random.default_rng(0)
    res = dict(L1=L1)

    def behaviour(mask):
        t = {i: lp[j] for j, i in enumerate(iid) if mask[j] and cond[j] == "true"}
        f = {i: lp[j] for j, i in enumerate(iid) if mask[j] and cond[j] == "false"}
        acc = [float(t[k] > f[k]) for k in t]
        return boot_mean(acc, rng)

    # ---------------- 1. syllogisms ----------------
    syl = {}
    sets = {"syllog_v1": dom == "syllog_v1", "syllog_ctrl": dom == "syllog_ctrl",
            "ctrl_hop2": (dom == "syllog_ctrl") & (sub == "hop2"), "ctrl_hop3": (dom == "syllog_ctrl") & (sub == "hop3")}
    for nm, m in sets.items():
        m = m & np.isin(cond, ["true", "false"])
        y, g, l_ = (cond[m] == "true").astype(int), iid[m], lp[m]
        a, ad, null = [], [], []
        for l in range(L1):
            p, r = oof_dom(R[m, l], y, g, l_)
            a.append(auc(y, p))
            ad.append(auc(y, r))
        for s in range(20):
            yp = pair_swap(y, g, np.random.default_rng(100 + s))
            null.append(max(auc(yp, oof_dom(R[m, l], yp, g)[0]) for l in range(0, L1, 2)))
        lb = int(np.argmax(ad))
        # bootstrap CI of the deconfounded AUC at the best layer (items resampled)
        p, r = oof_dom(R[m, lb], y, g, l_)
        ug = np.unique(g)
        bs = []
        for _ in range(B):
            ks = np.concatenate([np.where(g == x)[0] for x in rng.choice(ug, len(ug))])
            bs.append(auc(y[ks], r[ks]))
        syl[nm] = dict(auc=a, auc_deconf=ad, null_max=[float(np.percentile(null, 95)), float(np.max(null))],
                       best_layer=lb, deconf_best_ci=[float(ad[lb]), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                       lp_auc=auc(y, l_), behaviour=behaviour(m), n=int(m.sum() // 2))
    # transfer v1 <-> ctrl (DoM on all of one, AUC on the other)
    for a_, b_ in (("syllog_v1", "syllog_ctrl"), ("syllog_ctrl", "syllog_v1")):
        ma, mb = sets[a_] & np.isin(cond, ["true", "false"]), sets[b_] & np.isin(cond, ["true", "false"])
        ya, yb = (cond[ma] == "true"), (cond[mb] == "true").astype(int)
        syl[f"transfer_{a_}->{b_}"] = [auc(yb, R[mb, l] @ (R[ma, l][ya].mean(0) - R[ma, l][~ya].mean(0))) for l in range(L1)]
    res["syllog"] = syl

    # ---------------- 2. counterfactual crossover ----------------
    mf = (dom == "fact") & np.isin(cond, ["true", "false"])
    yf = (cond[mf] == "true").astype(int)
    Xf = R[mf]
    fids = np.unique(iid[mf])
    cx = {}
    srcs = {f"conflict:{f}": (dom == "ctx_conflict") & (fmtv == f) for f in FORMATS}
    srcs["conflict:all"] = dom == "ctx_conflict"
    srcs["nonce:all"] = dom == "ctx_nonce"
    for nm, m in srcs.items():
        m = m & np.isin(cond, ["true", "false"])
        ys = cond[m] == "true"
        gs = iid[m]
        ug = np.unique(gs)
        curve, lo, hi = [], [], []
        for l in range(L1):
            w = R[m, l][ys].mean(0) - R[m, l][~ys].mean(0)
            curve.append(auc(yf, Xf[:, l] @ w))
            bs = []
            for _ in range(60):
                ks = np.concatenate([np.where(gs == x)[0] for x in rng.choice(ug, len(ug))])
                kf = np.concatenate([np.where(iid[mf] == x)[0] for x in rng.choice(fids, len(fids))])
                wb = R[m, l][ks][ys[ks]].mean(0) - R[m, l][ks][~ys[ks]].mean(0)
                bs.append(auc(yf[kf], Xf[kf, l] @ wb))
            lo.append(float(np.percentile(bs, 2.5)))
            hi.append(float(np.percentile(bs, 97.5)))
        # reverse: world-fact direction -> this domain (labels = context truth)
        rev = []
        for l in range(L1):
            w = Xf[yf == 1, l].mean(0) - Xf[yf == 0, l].mean(0)
            rev.append(auc(ys.astype(int), R[m, l] @ w))
        cx[nm] = dict(to_fact=curve, lo=lo, hi=hi, fact_to_this=rev, behaviour=behaviour(m), n=int(m.sum() // 2))
    # leave-one-format-out within ctx_conflict (does the context-consistency direction generalise across formats?)
    lofo = {}
    for f in FORMATS:
        mtr = (dom == "ctx_conflict") & (fmtv != f) & np.isin(cond, ["true", "false"])
        mte = (dom == "ctx_conflict") & (fmtv == f) & np.isin(cond, ["true", "false"])
        ytr, yte = cond[mtr] == "true", (cond[mte] == "true").astype(int)
        lofo[f] = [auc(yte, R[mte, l] @ (R[mtr, l][ytr].mean(0) - R[mtr, l][~ytr].mean(0))) for l in range(L1)]
    cx["lofo"] = lofo
    res["crossover"] = cx

    # ---------------- 3. ablation ----------------
    g = HERE / "results" / tag / "ablation_v2_gen.npz"
    if g.exists():
        e = np.load(g)
        res["gen"] = summarise(e["results"], e["base"], e["ev_dom"], list(e["names"]), list(e["ranks"]), list(e["layers"]),
                               int(e["L"]), rng)
    if not (HERE / "results" / tag / "ablation_v2.npz").exists():
        (HERE / "results" / tag / "analysis_v2.json").write_text(json.dumps(res))
        print(tag, "done (no main ablation yet)")
        return
    z = np.load(HERE / "results" / tag / "ablation_v2.npz")
    Rz, base, evd = z["results"], z["base"], z["ev_dom"]
    names, ranks, layers = list(z["names"]), list(z["ranks"]), list(z["layers"])
    ex = HERE / "results" / tag / "ablation_v2_extra.npz"
    if ex.exists():  # extra subspaces run separately (same split / eval items)
        e = np.load(ex)
        assert (e["ev_iid"] == z["ev_iid"]).all()
        new = [i for i, n in enumerate(e["names"]) if n not in names]
        Rz = np.concatenate([Rz, e["results"][:, new]], 1)
        names += [str(e["names"][i]) for i in new]
        print("base drift between runs:", float(np.abs(e["base"] - base).max()))
    res["ablation"] = summarise(Rz, base, evd, names, ranks, layers, int(z["L"]), rng)
    (HERE / "results" / tag / "analysis_v2.json").write_text(json.dumps(res))
    print(tag, "done")


if __name__ == "__main__":
    for t in sys.argv[1:]:
        analyze(t)
