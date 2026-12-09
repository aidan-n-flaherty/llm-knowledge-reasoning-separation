"""Follow-up A (CPU): does a truth signal survive beyond the model's own log p?

Per item (CounterFact): true statement vs. false statement (CounterFact's target_false).
belief = sign(log p(true target) - log p(false target)) under the model.

Probes (LR on standardized residual, grouped CV by *relation*, so test relations are unseen):
  * truth probe at target-last and '.' tokens, every layer
  * metrics: AUC overall; AUC of log p alone; AUC within log-p-matched true/false pairs
    (|dlogp|<0.25 nats, same #target tokens); paired accuracy on items the model gets wrong
    (belief != truth); a probe trained on *belief* labels for comparison; shuffled-label control.
  * subject token: real vs fictional subject; known vs unknown real subject (diagnostic test).
Usage: python analyze_cf.py Qwen3.5-0.8B-Base
"""
from __future__ import annotations

import json
import sys

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from cf_common import HERE

rng = np.random.default_rng(0)


def cv_scores(X, y, groups, C=0.05, n_splits=5):
    s = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits).split(X, y, groups):
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
        clf = LogisticRegression(C=C, max_iter=500).fit((X[tr] - mu) / sd, y[tr])
        s[te] = clf.decision_function((X[te] - mu) / sd)
    return s


def matched_pairs(lp_t, lp_f, nt_t, nt_f, tol=0.25):
    """greedy nearest matching of true rows to false rows (any item) on log p and #tokens"""
    order = rng.permutation(len(lp_t))
    used = np.zeros(len(lp_f), bool)
    pairs = []
    for i in order:
        ok = (~used) & (nt_f == nt_t[i]) & (np.abs(lp_f - lp_t[i]) < tol)
        if ok.any():
            c = np.where(ok)[0]
            j = c[np.argmin(np.abs(lp_f[c] - lp_t[i]))]
            used[j] = True
            pairs.append((i, j))
    return np.array(pairs)


def boot_ci(x, n=1000):
    x = np.asarray(x, float)
    if len(x) == 0:
        return [float("nan")] * 2
    b = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)]
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def within_rel_auc(y, s, rel):
    a = []
    for r in np.unique(rel):
        m = rel == r
        if len(np.unique(y[m])) == 2 and min((y[m] == 0).sum(), (y[m] == 1).sum()) >= 3:
            a.append(roc_auc_score(y[m], s[m]))
    return float(np.mean(a)), len(a)


def main(tag):
    c = torch.load(HERE / "cache" / f"cf_{tag}.pt", weights_only=False)
    R, meta, items = c["resid"].float().numpy(), c["meta"], c["items"]
    L1 = R.shape[2]
    idx = {(m["item"], m["cond"]): i for i, m in enumerate(meta)}
    ok = [k for k in range(len(items)) if all((k, cnd) in idx for cnd in ("true", "false", "fake"))]
    it_t = np.array([idx[(k, "true")] for k in ok])
    it_f = np.array([idx[(k, "false")] for k in ok])
    it_k = np.array([idx[(k, "fake")] for k in ok])
    rel = np.array([items[k]["rel"] for k in ok])
    lp = np.array([m["lp_sum"] for m in meta])
    lpf = np.array([m["lp_first"] for m in meta])
    nt = np.array([m["ntok"] for m in meta])
    margin = lp[it_t] - lp[it_f]
    belief = (margin > 0).astype(int)
    n = len(ok)
    res = dict(n_items=n, frac_prefers_true=float(belief.mean()), n_wrong=int((1 - belief).sum()),
               frac_true_first_tok_lp_gt_m1=float((lpf[it_t] > -1).mean()))
    print(tag, res, flush=True)

    rows = np.concatenate([it_t, it_f])
    y = np.r_[np.ones(n), np.zeros(n)].astype(int)
    grp = np.r_[rel, rel]
    relrows = np.r_[rel, rel]
    lp_rows = lp[rows]
    res["auc_logp_sum"] = float(roc_auc_score(y, lp_rows))
    res["auc_logp_first"] = float(roc_auc_score(y, lpf[rows]))
    pairs = matched_pairs(lp[it_t], lp[it_f], nt[it_t], nt[it_f])
    res["n_matched_pairs"] = len(pairs)
    res["matched_logp_gap"] = float(np.mean(lp[it_t][pairs[:, 0]] - lp[it_f][pairs[:, 1]])) if len(pairs) else None
    wrong = np.where(belief == 0)[0]
    right = np.where(belief == 1)[0]
    # residual log p: covariates basis for partial-out
    cov = np.c_[lp_rows, lpf[rows], nt[rows], lp_rows / nt[rows]]
    cov = np.c_[cov, cov ** 2, np.ones(len(rows))]
    per = {}
    for pos, pi in [("obj", 1), ("end", 2)]:
        out = {k: [] for k in ["auc", "auc_within_rel", "auc_matched", "matched_ci", "acc_wrong", "acc_wrong_ci", "acc_right",
                               "auc_resid", "auc_shuffled", "belief_auc", "belief_acc_wrong"]}
        for l in range(L1):
            X = R[rows, pi, l]
            s = cv_scores(X, y, grp)
            out["auc"].append(float(roc_auc_score(y, s)))
            out["auc_within_rel"].append(within_rel_auc(y, s, relrows)[0])
            st, sf = s[:n], s[n:]
            if len(pairs):
                w = (st[pairs[:, 0]] > sf[pairs[:, 1]]).astype(float)
                out["auc_matched"].append(float(w.mean()))
                out["matched_ci"].append(boot_ci(w))
            pw = (st[wrong] > sf[wrong]).astype(float)
            out["acc_wrong"].append(float(pw.mean()))
            out["acc_wrong_ci"].append(boot_ci(pw))
            out["acc_right"].append(float((st[right] > sf[right]).mean()))
            beta = np.linalg.lstsq(cov, s, rcond=None)[0]
            out["auc_resid"].append(float(roc_auc_score(y, s - cov @ beta)))
            ys = y.copy()
            for r in np.unique(rel):  # shuffle labels within item pairs
                pass
            flip = rng.integers(0, 2, n).astype(bool)
            ys = np.r_[np.where(flip, 0, 1), np.where(flip, 1, 0)]
            out["auc_shuffled"].append(float(roc_auc_score(ys, cv_scores(X, ys, grp))))
            # probe trained on the model's belief instead of the truth
            yb = np.r_[belief, 1 - belief]
            sb = cv_scores(X, yb, grp)
            out["belief_auc"].append(float(roc_auc_score(yb, sb)))
            out["belief_acc_wrong"].append(float((sb[:n][wrong] > sb[n:][wrong]).mean()))
            print(f"{tag} {pos} L{l}: auc={out['auc'][-1]:.3f} matched={out['auc_matched'][-1] if len(pairs) else float('nan'):.3f} "
                  f"wrong={out['acc_wrong'][-1]:.3f} right={out['acc_right'][-1]:.3f} resid={out['auc_resid'][-1]:.3f} "
                  f"shuf={out['auc_shuffled'][-1]:.3f} beliefprobe_wrong={out['belief_acc_wrong'][-1]:.3f}", flush=True)
        per[pos] = out
    res["truth"] = per

    # subject token: known-entity probes
    sub = {k: [] for k in ["real_vs_fake_auc", "known_vs_unknown_auc", "known_vs_unknown_within_rel", "kvu_shuffled"]}
    known_strict = (lpf[it_t] > np.log(0.3)).astype(int)  # model puts >30% on the true first token
    res["frac_known_strict"] = float(known_strict.mean())
    for l in range(L1):
        Xr, Xk = R[it_t, 0, l], R[it_k, 0, l]
        X = np.r_[Xr, Xk]
        yy = np.r_[np.ones(n), np.zeros(n)].astype(int)
        sub["real_vs_fake_auc"].append(float(roc_auc_score(yy, cv_scores(X, yy, np.r_[rel, rel]))))
        s = cv_scores(Xr, known_strict, rel)
        sub["known_vs_unknown_auc"].append(float(roc_auc_score(known_strict, s)))
        sub["known_vs_unknown_within_rel"].append(within_rel_auc(known_strict, s, rel)[0])
        ysh = rng.permutation(known_strict)
        sub["kvu_shuffled"].append(float(roc_auc_score(ysh, cv_scores(Xr, ysh, rel))))
        print(f"{tag} subj L{l}: real/fake={sub['real_vs_fake_auc'][-1]:.3f} known/unknown={sub['known_vs_unknown_auc'][-1]:.3f} "
              f"within-rel={sub['known_vs_unknown_within_rel'][-1]:.3f} shuf={sub['kvu_shuffled'][-1]:.3f}", flush=True)
    res["subject"] = sub
    (HERE / "results" / tag / "cf_analysis.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
