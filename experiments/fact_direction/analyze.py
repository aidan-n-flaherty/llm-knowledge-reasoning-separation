"""CPU analysis of the cached activations (run extract.py first).

Per model, per position (subj / obj / end), per layer, per contrast:
  * difference-of-means (DoM) classifier + logistic-regression probe
      - in-distribution: 5-fold GroupKFold by fact id (T and F of one fact never split)
      - held-out relation: leave-one-relation-out (LORO), mean over the 11 relations
      - shuffled-label control (LORO, labels permuted in training)
  * cross-relation cosine of per-relation DoM directions, vs. split-half ceiling and
    shuffled-label floor
  * projections of all four conditions onto LORO directions
  * MLP neurons with a consistent effect across relations vs. a paired-permutation null
  * known vs. unknown facts; correlation of truth projection with the model's preference

Usage: python analyze.py Qwen3.5-0.8B-Base [Qwen3.5-2B-Base ...]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from joblib import Parallel, delayed
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).parent
ALL_CONTRASTS = {  # name: (positive cond, negative cond, fact filter)
    "true_vs_false": ("true", "false", None),
    "true_vs_generic": ("true", "generic", None),
    "false_vs_generic": ("false", "generic", None),
    "true_vs_fictional": ("true", "fictional", None),
    "fictional_vs_generic": ("fictional", "generic", None),
    "true_vs_false_known": ("true", "false", "known"),
    "true_vs_false_unknown": ("true", "false", "unknown"),
}
CONTRASTS = dict(ALL_CONTRASTS)
POS = ["subj", "obj", "end"]


def dom_fit(X, y):
    mp, mn = X[y == 1].mean(0), X[y == 0].mean(0)
    w = mp - mn
    return w, w @ (mp + mn) / 2


def dom_acc(Xtr, ytr, Xte, yte):
    w, b = dom_fit(Xtr, ytr)
    return float(((Xte @ w > b) == yte).mean())


def lr_acc(Xtr, ytr, Xte, yte):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    clf = LogisticRegression(C=0.05, max_iter=500)
    clf.fit((Xtr - mu) / sd, ytr)
    return float(clf.score((Xte - mu) / sd, yte))


def unit(v):
    return v / (np.linalg.norm(v) + 1e-12)


def contrast_data(X, meta, a, b, filt):
    m = (meta["cond"] == a) | (meta["cond"] == b)
    if filt == "known":
        m &= meta["known"]
    elif filt == "unknown":
        m &= ~meta["known"]
    return X[m], (meta["cond"][m] == a).astype(int), meta["fid"][m], meta["rel"][m]


def eval_cell(X, meta, cname, seed=0):
    a, b, filt = CONTRASTS[cname]
    Xc, y, fid, rel = contrast_data(X, meta, a, b, filt)
    rng = np.random.default_rng(seed)
    out = {}
    # in-distribution, grouped by fact
    accs_d, accs_l = [], []
    for tr, te in GroupKFold(5).split(Xc, y, fid):
        accs_d.append(dom_acc(Xc[tr], y[tr], Xc[te], y[te]))
        accs_l.append(lr_acc(Xc[tr], y[tr], Xc[te], y[te]))
    out["in_dom"], out["in_lr"] = np.mean(accs_d), np.mean(accs_l)
    # leave-one-relation-out
    ld, ll, ls, per_rel = [], [], [], {}
    for r in np.unique(rel):
        tr, te = rel != r, rel == r
        if len(np.unique(y[te])) < 2 or len(np.unique(y[tr])) < 2:
            continue
        ld.append(dom_acc(Xc[tr], y[tr], Xc[te], y[te]))
        ll.append(lr_acc(Xc[tr], y[tr], Xc[te], y[te]))
        ls.append(lr_acc(Xc[tr], rng.permutation(y[tr]), Xc[te], y[te]))
        per_rel[r] = ld[-1]
    out["loro_dom"], out["loro_lr"], out["loro_lr_shuffled"] = np.mean(ld), np.mean(ll), np.mean(ls)
    out["loro_dom_per_rel"] = per_rel
    # cross-relation cosine of per-relation DoM directions
    rels = [r for r in np.unique(rel) if len(np.unique(y[rel == r])) == 2]
    dirs = {r: unit(dom_fit(Xc[rel == r], y[rel == r])[0]) for r in rels}
    C = np.array([[dirs[p] @ dirs[q] for q in rels] for p in rels])
    out["cos_cross"] = float(C[~np.eye(len(rels), dtype=bool)].mean())
    half, shuf, halfdirs = [], [], {}
    for r in rels:
        ids = np.unique(fid[rel == r])
        perm = rng.permutation(ids)
        h1 = np.isin(fid, perm[: len(ids) // 2]) & (rel == r)
        h2 = np.isin(fid, perm[len(ids) // 2:]) & (rel == r)
        if min(y[h1].sum(), (1 - y[h1]).sum(), y[h2].sum(), (1 - y[h2]).sum()) == 0:
            continue
        halfdirs[r] = unit(dom_fit(Xc[h1], y[h1])[0])
        half.append(halfdirs[r] @ unit(dom_fit(Xc[h2], y[h2])[0]))
        mr = rel == r
        ys = y.copy()
        ys[mr] = rng.permutation(y[mr])
        dirs[r + "_shuf"] = unit(dom_fit(Xc[mr], ys[mr])[0])
    sh = [dirs[r + "_shuf"] for r in rels if r + "_shuf" in dirs]
    out["cos_split_half"] = float(np.mean(half)) if half else float("nan")
    hk = list(halfdirs)  # cross-relation cosine at the same (half) sample size as the split-half ceiling
    out["cos_cross_half"] = float(np.mean([halfdirs[p] @ halfdirs[q] for p in hk for q in hk if p != q])) if len(hk) > 1 else float("nan")
    out["cos_cross_shuffled"] = float(np.mean([sh[i] @ sh[j] for i in range(len(sh)) for j in range(len(sh)) if i != j]))
    out["cos_matrix"] = C.round(3).tolist()
    out["rels"] = rels
    return out


def projections(X, meta, cname):
    """LORO projection of *all* rows onto the DoM direction of `cname`, scaled so that
    on the training relations negative-class mean = 0 and positive-class mean = 1."""
    a, b, _ = CONTRASTS[cname]
    proj = np.zeros(len(X))
    for r in np.unique(meta["rel"]):
        tr = meta["rel"] != r
        mp = X[tr & (meta["cond"] == a)].mean(0)
        mn = X[tr & (meta["cond"] == b)].mean(0)
        w = mp - mn
        te = meta["rel"] == r
        proj[te] = (X[te] - mn) @ w / (w @ w)
    return proj


def neuron_consistency(M, meta, a, b, thr=0.8, min_rel=9, seed=0):
    """count neurons whose paired effect size (a minus b) has |d|>thr with the same sign in >=min_rel relations;
    null = paired label swap within fact (random sign flip per fact)"""
    rng = np.random.default_rng(seed)
    rels = np.unique(meta["rel"])

    def count(flip):
        signs = []
        for r in rels:
            ia = np.where((meta["rel"] == r) & (meta["cond"] == a))[0]
            ib = np.where((meta["rel"] == r) & (meta["cond"] == b))[0]
            # align by fact id
            fa, fb = meta["fid"][ia], meta["fid"][ib]
            ib = ib[np.argsort(fb)][np.searchsorted(np.sort(fb), fa)]
            A, B = M[ia].copy(), M[ib].copy()
            if flip:
                s = rng.random(len(ia)) < 0.5
                A[s], B[s] = M[ib][s], M[ia][s]
            diff = A - B
            dz = diff.mean(0) / (np.sqrt((A.var(0) + B.var(0)) / 2) + 1e-6)
            signs.append(np.sign(dz) * (np.abs(dz) > thr))
        S = np.stack(signs)
        pos, neg = (S > 0).sum(0), (S < 0).sum(0)
        good = (pos >= min_rel) | (neg >= min_rel)
        return int(good.sum()), np.where(good)[0]

    n_real, idx = count(False)
    n_null = [count(True)[0] for _ in range(3)]
    return n_real, float(np.mean(n_null)), idx.tolist()[:50]


def run(tag):
    c = torch.load(HERE / "cache" / f"{tag}.pt", weights_only=False)
    rows = c["rows"]
    know = json.loads((HERE / "results" / tag / "knowledge.json").read_text())
    resid = c["resid"].float().numpy()  # N, 3, L+1, d
    mlp = c["mlp"].float().numpy()  # N, 3, L, f
    meta = dict(cond=np.array([r["cond"] for r in rows]), rel=np.array([r["rel"] for r in rows]),
                fid=np.array([r["fid"] for r in rows]), known=np.array([know[r["fid"]]["rank"] == 0 for r in rows]))
    N, P, L1, d = resid.shape
    print(tag, resid.shape, "known facts:", int(meta["known"][meta["cond"] == "true"].sum()), "/", int((meta["cond"] == "true").sum()), flush=True)

    global CONTRASTS
    CONTRASTS = dict(ALL_CONTRASTS)
    for cn in list(CONTRASTS):  # drop contrasts without enough facts (e.g. no unknown facts for big models)
        _, yy, ff, rr = contrast_data(resid[:, 0, 0], meta, *CONTRASTS[cn])
        if len(np.unique(ff)) < 30 or len(np.unique(rr)) < 3:
            print(" skipping", cn, "n_facts", len(np.unique(ff)))
            del CONTRASTS[cn]
    tasks = [(pi, l, cn) for pi in range(P) for l in range(L1) for cn in CONTRASTS]
    res = Parallel(n_jobs=24, verbose=0)(delayed(eval_cell)(resid[:, pi, l], meta, cn) for pi, l, cn in tasks)
    grid = {}
    for (pi, l, cn), r in zip(tasks, res):
        grid.setdefault(cn, {}).setdefault(POS[pi], [None] * L1)[l] = r

    # best layer for the projection plots: max LORO DoM acc of true_vs_generic at obj (excluding last layer)
    summary = {}
    for cn in CONTRASTS:
        summary[cn] = {}
        for p in POS:
            accs = [grid[cn][p][l]["loro_dom"] for l in range(L1 - 1)]
            lb = int(np.argmax(accs))
            g = grid[cn][p][lb]
            summary[cn][p] = dict(best_layer=lb, loro_dom=g["loro_dom"], loro_lr=g["loro_lr"], in_dom=g["in_dom"], in_lr=g["in_lr"],
                                  loro_lr_shuffled=g["loro_lr_shuffled"], cos_cross=g["cos_cross"], cos_cross_half=g["cos_cross_half"], cos_split_half=g["cos_split_half"],
                                  cos_cross_shuffled=g["cos_cross_shuffled"])
    mid = L1 // 2
    # direction overlap: cos between global DoM directions of different contrasts
    overlap = {}
    for p_i, p in enumerate(POS):
        overlap[p] = {}
        for l in range(L1):
            X = resid[:, p_i, l]
            D = {cn: unit(X[meta["cond"] == a].mean(0) - X[meta["cond"] == b].mean(0)) for cn, (a, b, f) in CONTRASTS.items() if f is None}
            overlap[p][l] = {"TG.FG": float(D["true_vs_generic"] @ D["false_vs_generic"]), "TG.TF": float(D["true_vs_generic"] @ D["true_vs_false"]),
                             "TG.FicG": float(D["true_vs_generic"] @ D["fictional_vs_generic"]), "TF.TFic": float(D["true_vs_false"] @ D["true_vs_fictional"])}

    # projections at chosen layers
    proj = {}
    for p_i, p in enumerate(POS):
        lb_tg = summary["true_vs_generic"][p]["best_layer"]
        lb_tf = summary["true_vs_false"][p]["best_layer"] if p != "subj" else lb_tg
        proj[p] = dict(layer_tg=lb_tg, layer_tf=lb_tf,
                       tg=projections(resid[:, p_i, lb_tg], meta, "true_vs_generic").round(4).tolist(),
                       tf=projections(resid[:, p_i, lb_tf], meta, "true_vs_false").round(4).tolist())
    # truth projection vs. model preference (logp true - logp false), per fact, at end position
    pe = np.array(proj["end"]["tf"])
    fids = sorted(know)
    t_idx = {r["fid"]: i for i, r in enumerate(rows) if r["cond"] == "true"}
    f_idx = {r["fid"]: i for i, r in enumerate(rows) if r["cond"] == "false"}
    gap = np.array([pe[t_idx[f]] - pe[f_idx[f]] for f in fids])
    pref = np.array([know[f]["logp_true"] - know[f]["logp_false"] for f in fids])
    rho = spearmanr(gap, pref)
    # surprisal confound: does the truth projection at the object token just track log p(object)?
    po = np.array(proj["obj"]["tf"])
    surpr = dict(true_rows=spearmanr([po[t_idx[f]] for f in fids], [know[f]["logp_true"] for f in fids]).statistic,
                 false_rows=spearmanr([po[f_idx[f]] for f in fids], [know[f]["logp_false"] for f in fids]).statistic,
                 pooled=spearmanr([po[t_idx[f]] for f in fids] + [po[f_idx[f]] for f in fids],
                                  [know[f]["logp_true"] for f in fids] + [know[f]["logp_false"] for f in fids]).statistic)
    from sklearn.metrics import roc_auc_score
    lab = np.r_[np.ones(len(fids)), np.zeros(len(fids))]
    lpo = np.r_[[know[f]["logp_true"] for f in fids], [know[f]["logp_false"] for f in fids]]
    for p in ("obj", "end"):
        pp = np.array(proj[p]["tf"])
        v = np.r_[[pp[t_idx[f]] for f in fids], [pp[f_idx[f]] for f in fids]]
        A = np.c_[np.ones_like(lpo), lpo]
        resid_v = v - A @ np.linalg.lstsq(A, v, rcond=None)[0]
        surpr[f"auc_{p}_raw"] = roc_auc_score(lab, v)
        surpr[f"auc_{p}_after_logp"] = roc_auc_score(lab, resid_v)
    surpr["auc_logp_only"] = roc_auc_score(lab, lpo)
    print(" surprisal-vs-truth-projection", surpr, flush=True)

    # neurons (MLP hidden) at obj and end, a few layers
    neur = {}
    for p_i, p in [(1, "obj"), (2, "end")]:
        neur[p] = {}
        for l in range(0, L1 - 1, 2):
            neur[p][l] = {}
            for cn in ["true_vs_false", "true_vs_generic", "false_vs_generic"]:
                a, b, _ = CONTRASTS[cn]
                nr, nn, idx = neuron_consistency(mlp[:, p_i, l], meta, a, b)
                neur[p][l][cn] = dict(n=nr, null=nn, idx=idx)
        print(" neurons", p, {l: {k: (v["n"], v["null"]) for k, v in d_.items()} for l, d_ in neur[p].items()}, flush=True)
    # overlap of TG-neurons with FG-neurons (same layers)
    for p in neur:
        for l in neur[p]:
            a_, b_ = set(neur[p][l]["true_vs_generic"]["idx"]), set(neur[p][l]["false_vs_generic"]["idx"])
            neur[p][l]["TG_FG_overlap_top50"] = len(a_ & b_)

    out = dict(model=tag, n_layers=L1 - 1, d_model=d, n_rows=N, pad_err=c["pad_err"],
               known_frac=float(meta["known"][meta["cond"] == "true"].mean()),
               known_by_rel={r: float(meta["known"][(meta["cond"] == "true") & (meta["rel"] == r)].mean()) for r in np.unique(meta["rel"])},
               summary=summary, overlap=overlap, truth_proj_vs_pref_spearman=dict(rho=rho.statistic, p=rho.pvalue), truth_proj_vs_logp_obj_spearman=surpr,
               grid={cn: {p: [{k: v for k, v in g.items() if k not in ("cos_matrix",)} for g in grid[cn][p]] for p in POS} for cn in CONTRASTS},
               cos_matrix_mid={cn: {p: dict(layer=mid, rels=grid[cn][p][mid]["rels"], C=grid[cn][p][mid]["cos_matrix"]) for p in POS} for cn in CONTRASTS},
               neurons=neur)
    (HERE / "results" / tag / "analysis.json").write_text(json.dumps(out, indent=1, default=float))
    np.savez_compressed(HERE / "results" / tag / "projections.npz", cond=meta["cond"], rel=meta["rel"], fid=meta["fid"], known=meta["known"],
                        **{f"{p}_{k}": np.array(proj[p][k]) for p in POS for k in ("tg", "tf")},
                        **{f"{p}_layers": np.array([proj[p]["layer_tg"], proj[p]["layer_tf"]]) for p in POS})
    print(json.dumps({"summary": summary, "rho": out["truth_proj_vs_pref_spearman"], "known": out["known_frac"]}, indent=1, default=float))


if __name__ == "__main__":
    for t in sys.argv[1:]:
        run(t)
