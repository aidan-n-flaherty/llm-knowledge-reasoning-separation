"""CPU analysis: AUROC / AP of every token labeller against generator ground truth, plus plots.
python analyze.py Qwen3.5-0.8B-Base
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

HERE = Path(__file__).parent
tag = sys.argv[1] if len(sys.argv) > 1 else "Qwen3.5-0.8B-Base"
OUT = HERE / "results" / tag
B = torch.load(OUT / "tokens_base.pt", weights_only=False)
meta, tdocs, res = B["meta"], B["tdocs"], B["res"]
LAB = meta["labels"]
LI = {l: i for i, l in enumerate(LAB)}
fit = set(meta["fit_iids"])
kinds = np.array(meta["kinds"])


def flat(docs_idx, R, tdoc_list):
    """token table over the given docs"""
    cols = {k: [] for k in ["doc", "pos", "lab", "first", "cap", "grp"] + list(R)}
    for k, di in enumerate(docs_idx):
        d = tdoc_list[di]
        n = len(d["ids"])
        cols["doc"] += [di] * n; cols["pos"] += list(range(n))
        for c in ["lab", "first", "cap", "grp"]:
            cols[c] += list(d[c])
        for r in R:
            cols[r] += list(R[r][k])
    T = {k: np.array(v) for k, v in cols.items()}
    return T


def scores(T):
    """every labeller as a per-token score (higher = more 'fact-like' unless stated)"""
    S = {}
    s = -T["lp_clean"]
    S["surprisal"] = s
    S["capitalised/number"] = T["cap"].astype(float)
    S["PMI sentence (lp sent − lp null)"] = T["lp_sent"] - T["lp_null"]
    S["PMI doc (lp clean − lp sent)"] = T["lp_clean"] - T["lp_sent"]
    for nm in ["orth:fact", "attr:fact", "orth:ctx_nonce", "attr:arith_add", "random_0"]:
        if "lp_" + nm in T:
            S[f"Δloss {nm}"] = T["lp_clean"] - T["lp_" + nm]
    if "Δloss random_0" in S:
        S["Δloss orth:fact − random"] = S["Δloss orth:fact"] - S["Δloss random_0"]
        S["Δfact − Δreason (orth)"] = S["Δloss orth:fact"] - S["Δloss orth:ctx_nonce"]
    return S


def auc_ap(score, pos, neg):
    m = pos | neg
    y, s = pos[m].astype(int), score[m]
    ok = np.isfinite(s)
    y, s = y[ok], s[ok]
    if y.sum() < 5 or (1 - y).sum() < 5:
        return dict(auc=np.nan, ap=np.nan, n_pos=int(y.sum()), n_neg=int((1 - y).sum()))
    return dict(auc=float(roc_auc_score(y, s)), ap=float(average_precision_score(y, s)), base=float(y.mean()),
                n_pos=int(y.sum()), n_neg=int((1 - y).sum()))


mix = np.where(kinds == "mixed")[0]
gsm = np.where(kinds == "gsm")[0]
R_mix = {k: [v[i] for i in mix] for k, v in res.items()}
T = flat(mix, R_mix, tdocs)
valid = np.isfinite(T["lp_clean"]) & (T["pos"] > 0)
first = T["first"] == 1
lab = T["lab"]
in_fit = np.array([g in fit for g in T["grp"]])
# CounterFact known / unknown: model's own greedy-ish criterion, p(first object token) > 0.3 (pilot-1 convention)
cf_first = first & (lab == LI["CFACT"])
known = cf_first & (np.exp(T["lp_clean"]) > 0.3)
unknown = cf_first & (np.exp(T["lp_clean"]) < 0.05)

SETS = {
    "KFACT": first & (lab == LI["KFACT"]) & ~in_fit,
    "CFACT known (p>.3)": known,
    "CFACT unknown (p<.05)": unknown,
    "NOVEL (bio / nonce first mention)": first & (lab == LI["NOVEL"]),
    "LEXICAL": first & (lab == LI["LEXICAL"]) & ~in_fit,
    "R_ARITH": first & (lab == LI["R_ARITH"]) & ~in_fit,
    "R_CTX": first & (lab == LI["R_CTX"]) & ~in_fit,
}
OTHER = valid & (lab == LI["OTHER"])
REASON = SETS["R_ARITH"] | SETS["R_CTX"]
FACT_KNOWN = SETS["KFACT"] | SETS["CFACT known (p>.3)"]
for k in SETS:
    SETS[k] &= valid
S = scores(T)

# ---------------- supervised probes (pilot-1 style linear probe, CV by item group) ----------------
H = torch.load(HERE / "cache" / f"{tag}_hid_base.pt", weights_only=False)["hid"]
Hm = np.concatenate([H[i] for i in mix], axis=1).astype(np.float32)  # [layers, N, d]
grp_hash = np.array([hash(g) % 5 for g in T["grp"]])


def probe(pos_mask, neg_mask, li, Xpos="tok"):
    """LR probe on residual at the token itself; 5-fold by item group. returns scores for every token (CV)."""
    X = Hm[li]
    m = pos_mask | neg_mask
    y = pos_mask.astype(int)
    out = np.full(len(y), np.nan)
    for f in range(5):
        tr, te = m & (grp_hash != f), grp_hash == f
        # subsample negatives for speed
        tri = np.where(tr)[0]
        rng = np.random.default_rng(f)
        neg = tri[y[tri] == 0]; neg = rng.choice(neg, min(len(neg), 6000), replace=False)
        tri = np.concatenate([tri[y[tri] == 1], neg])
        mu, sd = X[tri].mean(0), X[tri].std(0) + 1e-4
        clf = LogisticRegression(C=0.05, max_iter=1000, class_weight="balanced").fit((X[tri] - mu) / sd, y[tri])
        out[te] = clf.decision_function((X[te] - mu) / sd)
    return out, (mu, sd, clf)


nL = Hm.shape[0]
for li in range(nL):
    lname = meta["hidden_layers"][li]
    s, _ = probe(FACT_KNOWN, OTHER | REASON, li)
    S[f"probe L{lname}: known fact vs rest"] = s
    s2, _ = probe(REASON, OTHER | FACT_KNOWN, li)
    S[f"probe L{lname}: reasoning vs rest"] = s2
# probe trained only on known facts, applied to NOVEL / unknown (transfer: does 'fact-ness' come from the model?)
li_best = 1
X = Hm[li_best]
trm = (FACT_KNOWN | OTHER | REASON)
y = FACT_KNOWN[trm].astype(int)
rng = np.random.default_rng(0)
tri = np.where(trm)[0]
neg = tri[y == 0]; tri = np.concatenate([tri[y == 1], rng.choice(neg, 6000, replace=False)])
mu, sd = X[tri].mean(0), X[tri].std(0) + 1e-4
clf_known = LogisticRegression(C=0.05, max_iter=1000, class_weight="balanced").fit((X[tri] - mu) / sd, FACT_KNOWN[tri].astype(int))
S["probe (known facts) → all, in-sample"] = clf_known.decision_function((X - mu) / sd)

# probe trained on FAMOUS facts only (pilot-2 templates) vs OTHER, CV-free since tested on disjoint CounterFact / bio tokens
KF = SETS["KFACT"]
tri = np.where(KF | OTHER)[0]
neg = tri[~KF[tri]]; tri = np.concatenate([tri[KF[tri]], rng.choice(neg, 6000, replace=False)])
mu_k, sd_k = X[tri].mean(0), X[tri].std(0) + 1e-4
clf_kf = LogisticRegression(C=0.05, max_iter=1000, class_weight="balanced").fit((X[tri] - mu_k) / sd_k, KF[tri].astype(int))
S["probe (famous facts only) → CF / bio"] = clf_kf.decision_function((X - mu_k) / sd_k)

# ---------------- evaluation tasks ----------------
TASKS = {
    "known fact vs other": (FACT_KNOWN, OTHER),
    "known fact vs reasoning": (FACT_KNOWN, REASON),
    "reasoning vs other": (REASON, OTHER),
    "reasoning vs known fact": (REASON, FACT_KNOWN),
    "NOVEL fact vs other": (SETS["NOVEL (bio / nonce first mention)"], OTHER),
    "NOVEL fact vs reasoning": (SETS["NOVEL (bio / nonce first mention)"], REASON),
    "unknown CF fact vs other": (SETS["CFACT unknown (p<.05)"], OTHER),
    "known CF vs other": (SETS["CFACT known (p>.3)"], OTHER),
    "known CF vs unknown CF": (SETS["CFACT known (p>.3)"], SETS["CFACT unknown (p<.05)"]),
    "lexical vs other": (SETS["LEXICAL"], OTHER),
}
table = {}
for sn, sc in S.items():
    table[sn] = {tn: auc_ap(sc, p, n) for tn, (p, n) in TASKS.items()}
# per-class means for the 2-D plot
means = {}
for cls, m in list(SETS.items()) + [("OTHER", OTHER)]:
    means[cls] = {sn: float(np.nanmean(S[sn][m])) for sn in S if not sn.startswith("probe")}
    means[cls]["n"] = int(m.sum())
summary = dict(table=table, class_means=means, n_tokens=int(valid.sum()))

# ---------------- GSM8K: real reasoning text (results after '=') ----------------
R_g = {k: [v[i] for i in gsm] for k, v in res.items()}
Tg = flat(gsm, R_g, tdocs)
vg = np.isfinite(Tg["lp_clean"]) & (Tg["pos"] > 0)
Sg = scores(Tg)
pos_g = vg & (Tg["lab"] == LI["R_GSM"]) & (Tg["first"] == 1)
neg_g = vg & (Tg["lab"] == LI["OTHER"])
summary["gsm"] = {sn: auc_ap(-sc if sn.startswith("Δloss orth:fact") or sn.startswith("Δfact") else sc, pos_g, neg_g) for sn, sc in Sg.items()}
summary["gsm_means"] = {sn: dict(result=float(np.nanmean(sc[pos_g])), other=float(np.nanmean(sc[neg_g]))) for sn, sc in Sg.items()}

# ---------------- stage 2: fine-tuned model ----------------
tp = OUT / "tokens_tuned.pt"
if tp.exists():
    Tu = torch.load(tp, weights_only=False)
    idx, r2 = Tu["idx"], Tu["res"]
    T2 = flat(idx, r2, tdocs)
    assert len(T2["lab"]) == len(T["lab"])
    learn_doc = np.array(meta["learn"])[T2["doc"]] == 1
    nov_bio = first & (lab == LI["NOVEL"]) & np.array([g.startswith("bio:") for g in T["grp"]]) & valid
    S2 = scores(T2)
    S2["Δloss orth:fact (base subspace)"] = T2["lp_clean"] - T2["lp_orth:fact@basesub"]
    S2["Δloss random (base subspace)"] = T2["lp_clean"] - T2["lp_random_0@basesub"]
    st2 = {}
    st2["recall p(first value token) learned"] = float(np.exp(T2["lp_clean"][nov_bio & learn_doc]).mean())
    st2["recall p(first value token) control"] = float(np.exp(T2["lp_clean"][nov_bio & ~learn_doc]).mean())
    st2["base p learned / control"] = [float(np.exp(T["lp_clean"][nov_bio & learn_doc]).mean()), float(np.exp(T["lp_clean"][nov_bio & ~learn_doc]).mean())]
    st2["damage: mean surprisal known facts base / tuned"] = [float(-T["lp_clean"][FACT_KNOWN & valid].mean()), float(-T2["lp_clean"][FACT_KNOWN & valid].mean())]
    st2["damage: mean surprisal OTHER base / tuned"] = [float(-T["lp_clean"][OTHER].mean()), float(-T2["lp_clean"][OTHER].mean())]
    st2["class_means"] = {}
    for cls, m in [("bio value, learned", nov_bio & learn_doc), ("bio value, control", nov_bio & ~learn_doc),
                   ("known fact", FACT_KNOWN & valid), ("reasoning", REASON), ("OTHER", OTHER)]:
        st2["class_means"][cls] = {sn: float(np.nanmean(S2[sn][m])) for sn in S2} | {"n": int(m.sum())}
    st2["learned bio vs other"] = {sn: auc_ap(sc, nov_bio & learn_doc, OTHER) for sn, sc in S2.items()}
    st2["learned bio vs control bio"] = {sn: auc_ap(sc, nov_bio & learn_doc, nov_bio & ~learn_doc) for sn, sc in S2.items()}
    st2["known fact vs other"] = {sn: auc_ap(sc, FACT_KNOWN & valid, OTHER) for sn, sc in S2.items()}
    # probe trained on the tuned model's residuals for real known facts, applied to learned bio values
    H2 = torch.load(HERE / "cache" / f"{tag}_hid_tuned.pt", weights_only=False)["hid"]
    X2 = np.concatenate(H2, axis=1).astype(np.float32)[li_best]
    mu2, sd2 = X2[tri].mean(0), X2[tri].std(0) + 1e-4
    c2 = LogisticRegression(C=0.05, max_iter=1000, class_weight="balanced").fit((X2[tri] - mu2) / sd2, FACT_KNOWN[tri].astype(int))
    pr2 = c2.decision_function((X2 - mu2) / sd2)
    st2["probe(real known facts) learned bio vs control bio"] = auc_ap(pr2, nov_bio & learn_doc, nov_bio & ~learn_doc)
    st2["probe(real known facts) learned bio vs other"] = auc_ap(pr2, nov_bio & learn_doc, OTHER)
    summary["tuned"] = st2
    S2_keep = S2
else:
    S2_keep, T2 = None, None

(OUT / "summary.json").write_text(json.dumps(summary, indent=1))

# ---------------- print ----------------
cols = list(TASKS)
print(f"{'labeller':42s}" + "".join(f"{c[:22]:>24s}" for c in cols))
for sn in S:
    print(f"{sn[:42]:42s}" + "".join(f"{table[sn][c]['auc']:>12.3f}/{table[sn][c]['ap']:<11.3f}" for c in cols))
print("base rates:", {c: round(table['surprisal'][c].get('base', np.nan), 3) for c in cols})
print("n:", {c: (table['surprisal'][c]['n_pos'], table['surprisal'][c]['n_neg']) for c in cols})
print("\nclass means:")
for cls, m in means.items():
    print(f"  {cls:36s} n={m['n']:5d} " + " ".join(f"{k.split('(')[0][:14]}={v:+.2f}" for k, v in m.items() if k in
          ["surprisal", "PMI sentence (lp sent − lp null)", "PMI doc (lp clean − lp sent)", "Δloss orth:fact", "Δloss attr:fact", "Δloss orth:ctx_nonce", "Δloss attr:arith_add", "Δloss random_0"]))
print("\nGSM8K results vs other (AUC):", {k: round(v["auc"], 3) for k, v in summary["gsm"].items()})
if "tuned" in summary:
    st2 = summary["tuned"]
    print("\nTUNED:", {k: v for k, v in st2.items() if "recall" in k or "base p" in k or "damage" in k})
    for cls, m in st2["class_means"].items():
        print(f"  {cls:22s} n={m['n']:5d} " + " ".join(f"{k[:26]}={v:+.2f}" for k, v in m.items() if k.startswith("Δloss") or k == "surprisal"))
    for key in ["learned bio vs other", "learned bio vs control bio", "known fact vs other"]:
        print(" ", key, {k: round(v["auc"], 3) for k, v in st2[key].items()})
    print("  probe:", st2["probe(real known facts) learned bio vs control bio"], st2["probe(real known facts) learned bio vs other"])

np.savez_compressed(OUT / "token_scores.npz", **{k.replace(" ", "_"): v for k, v in S.items() if not k.startswith("probe")},
                    lab=lab, first=first, valid=valid, doc=T["doc"], pos=T["pos"])
