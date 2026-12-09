"""Follow-up A2 (CPU): harder controls for the truth probe on CounterFact.

1. same-target pairs: a true row and a false row whose object string is *identical* (e.g. ' French'
   is the true object of item i and the false object of item j) -> lexical identity of the object
   cannot help. Also restricted to |d log p| < 0.5.
2. PMI covariate: PMI = log p(obj | real subject) - log p(obj | fictional subject) (lp_prior.py).
   AUC of PMI alone; probe AUC within log p + PMI matched pairs; residualised AUC.
3. paired accuracy on items the model gets wrong, split by the size of the model's error.
Writes results/<model>/cf_analysis2.json. Usage: python analyze_cf2.py Qwen3.5-0.8B-Base
"""
from __future__ import annotations

import json
import sys

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from analyze_cf import boot_ci, cv_scores
from cf_common import HERE

rng = np.random.default_rng(1)


def main(tag):
    c = torch.load(HERE / "cache" / f"cf_{tag}.pt", weights_only=False)
    R, meta, items = c["resid"], c["meta"], c["items"]
    L1 = R.shape[2]
    pri = json.loads((HERE / "results" / tag / "lp_prior.json").read_text())
    idx = {(m["item"], m["cond"]): i for i, m in enumerate(meta)}
    ok = [k for k in range(len(items)) if all((k, cnd) in idx for cnd in ("true", "false", "fake"))]
    it_t = np.array([idx[(k, "true")] for k in ok])
    it_f = np.array([idx[(k, "false")] for k in ok])
    rel = np.array([items[k]["rel"] for k in ok])
    lp = np.array([m["lp_sum"] for m in meta])
    n = len(ok)
    lpt, lpf_ = lp[it_t], lp[it_f]
    prt = np.array([pri["prior_true"][k] for k in ok])
    prf = np.array([pri["prior_false"][k] for k in ok])
    pmit, pmif = lpt - prt, lpf_ - prf
    tt = np.array([items[k]["t_true"] for k in ok])
    tf = np.array([items[k]["t_false"] for k in ok])
    margin = lpt - lpf_
    y = np.r_[np.ones(n), np.zeros(n)].astype(int)
    res = dict(auc_logp=float(roc_auc_score(y, np.r_[lpt, lpf_])), auc_pmi=float(roc_auc_score(y, np.r_[pmit, pmif])),
               auc_prior=float(roc_auc_score(y, np.r_[prt, prf])),
               pmi_margin_wrong_frac=float(((pmit - pmif) > 0)[margin < 0].mean()))
    # same-target pairs
    pairs_st = [(i, j) for i in range(n) for j in np.where(tf == tt[i])[0] if j != i]
    pairs_st = np.array(pairs_st)
    close = np.abs(lpt[pairs_st[:, 0]] - lpf_[pairs_st[:, 1]]) < 0.5
    # log p & PMI matched pairs (any target)
    order = rng.permutation(n)
    used = np.zeros(n, bool)
    pm = []
    for i in order:
        okk = (~used) & (np.abs(lpf_ - lpt[i]) < 0.5) & (np.abs(pmif - pmit[i]) < 0.5)
        if okk.any():
            cc = np.where(okk)[0]
            j = cc[np.argmin(np.abs(lpf_[cc] - lpt[i]) + np.abs(pmif[cc] - pmit[i]))]
            used[j] = True
            pm.append((i, j))
    pm = np.array(pm)
    res.update(n_same_target_pairs=len(pairs_st), n_same_target_close=int(close.sum()), n_lp_pmi_matched=len(pm))
    cov = np.c_[np.r_[lpt, lpf_], np.r_[pmit, pmif], np.r_[prt, prf]]
    cov = np.c_[cov, cov ** 2, cov[:, :1] * cov[:, 1:2], np.ones(2 * n)]
    wrong = margin < 0
    big_wrong = margin < -1.0
    rows = np.r_[it_t, it_f]
    grp = np.r_[rel, rel]
    out = {k: [] for k in ["layer", "same_target", "same_target_ci", "same_target_close", "same_target_close_ci", "lp_pmi_matched",
                           "lp_pmi_matched_ci", "auc_resid_pmi", "acc_wrong", "acc_big_wrong", "acc_big_wrong_ci"]}
    res["n_big_wrong"] = int(big_wrong.sum())
    for pos, pi in [("obj", 1), ("end", 2)]:
        o = {k: [] for k in out}
        for l in range(2, L1, 2):
            s = cv_scores(R[rows, pi, l].float().numpy(), y, grp)
            st, sf = s[:n], s[n:]
            w = (st[pairs_st[:, 0]] > sf[pairs_st[:, 1]]).astype(float)
            o["layer"].append(l)
            o["same_target"].append(float(w.mean()))
            o["same_target_ci"].append(boot_ci(w))
            o["same_target_close"].append(float(w[close].mean()))
            o["same_target_close_ci"].append(boot_ci(w[close]))
            w2 = (st[pm[:, 0]] > sf[pm[:, 1]]).astype(float)
            o["lp_pmi_matched"].append(float(w2.mean()))
            o["lp_pmi_matched_ci"].append(boot_ci(w2))
            beta = np.linalg.lstsq(cov, s, rcond=None)[0]
            o["auc_resid_pmi"].append(float(roc_auc_score(y, s - cov @ beta)))
            o["acc_wrong"].append(float((st[wrong] > sf[wrong]).mean()))
            bw = (st[big_wrong] > sf[big_wrong]).astype(float)
            o["acc_big_wrong"].append(float(bw.mean()))
            o["acc_big_wrong_ci"].append(boot_ci(bw))
            print(f"{tag} {pos} L{l}: same-target {w.mean():.3f} (close {w[close].mean():.3f}) lp+pmi-matched {w2.mean():.3f} "
                  f"resid(lp,pmi,prior) {o['auc_resid_pmi'][-1]:.3f} wrong {o['acc_wrong'][-1]:.3f} big-wrong {bw.mean():.3f}", flush=True)
        res[pos] = o
    print({k: v for k, v in res.items() if not isinstance(v, dict)})
    (HERE / "results" / tag / "cf_analysis2.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
