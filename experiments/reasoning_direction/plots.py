"""Plots for the reasoning-vs-facts extension. Usage: python plots.py Qwen3.5-0.8B-Base Qwen3.5-2B-Base ..."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

HERE = Path(__file__).parent
RES = HERE / "results"
S = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
DIV = LinearSegmentedColormap.from_list("div", ["#2a78d6", "#f0efec", "#d43c2c"])
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.6, "legend.frameon": False, "figure.dpi": 130, "savefig.facecolor": SURF,
                     "axes.facecolor": SURF})
LAB = {"fact": "entity facts", "common": "commonsense", "taxonomy": "taxonomy", "defin": "definitions/math axioms",
       "arith_mul": "multiplication", "arith_add": "addition", "ctx_conflict": "in-context (counterfactual)",
       "ctx_nonce": "in-context (nonce)", "syllog": "syllogism (nonce)"}


def load(t):
    return json.loads((RES / t / "analysis.json").read_text())


def short(t):
    return t.replace("Qwen3.5-", "").replace("-Base", "")


def fig_within(tags):
    a0 = load(tags[0])
    doms = a0["doms"]
    fig, axs = plt.subplots(3, 3, figsize=(10, 7.2), sharex=True, sharey=True)
    for k, dm in enumerate(doms):
        ax = axs.flat[k]
        for i, t in enumerate(tags):
            a = load(t)
            g = a["within"]["ans"][dm]
            x = np.arange(len(g)) / (len(g) - 1)
            ax.plot(x, [c["lr_acc"] for c in g], color=S[i], lw=2, label=f"{short(t)}: probe accuracy")
            ax.plot(x, [c["auc_after_logp"] for c in g], color=S[i], lw=1.4, ls="--", label=f"{short(t)}: AUC after removing log p")
            ax.axhline(a["auc_logp_only"][dm], color=S[i], lw=1, ls=":")
        ax.set_title(f"{LAB[dm]}  (model acc {', '.join(f'{load(t)['pair_acc'][dm]:.2f}' for t in tags)})", fontsize=8.5, color=INK)
        ax.set_ylim(0.2, 1.02)
        ax.axhline(0.5, color=INK2, lw=0.6)
    for ax in axs[-1]:
        ax.set_xlabel("relative depth")
    for ax in axs[:, 0]:
        ax.set_ylabel("true vs false (answer token)")
    h, l = axs.flat[0].get_legend_handles_labels()
    h.append(plt.Line2D([], [], color=INK2, ls=":", lw=1))
    l.append("log p(answer) alone (AUC)")
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=8)
    fig.suptitle("Within-domain truth probes (grouped 5-fold CV) and what survives regressing out log p(answer)", color=INK)
    fig.tight_layout(rect=(0, 0.07, 1, 0.97))
    fig.savefig(RES / "within_domain.png")


def best_fact_layer(a):
    g = a["within"]["ans"]["fact"]
    return max(range(len(g)), key=lambda l: g[l]["dom_acc"])


def fig_transfer(tags):
    fig, axs = plt.subplots(2, len(tags), figsize=(4.3 * len(tags), 8.2), squeeze=False)
    for i, t in enumerate(tags):
        a = load(t)
        l = best_fact_layer(a)
        labs = [LAB[d] for d in a["doms"]]
        for r, (key, title, vmin, vmax) in enumerate([("transfer_auc", "transfer AUC (row direction -> column domain)", 0, 1),
                                                       ("cos_half", "cosine of directions (diag = split-half)", -1, 1)]):
            M = np.array(a[key])[l]
            ax = axs[r, i]
            ax.imshow(M, cmap=DIV, vmin=vmin, vmax=vmax)
            ax.grid(False)
            for p in range(M.shape[0]):
                for q in range(M.shape[1]):
                    ax.text(q, p, f"{M[p, q]:.2f}".replace("0.", ".").replace("-.", "-."), ha="center", va="center", fontsize=6.5, color=INK)
            ax.set_xticks(range(len(labs)), labs, rotation=60, ha="right", fontsize=7)
            ax.set_yticks(range(len(labs)), labs if i == 0 else [""] * len(labs), fontsize=7)
            ax.set_title(f"{short(t)}, layer {l}: {title}", fontsize=8, color=INK)
    fig.tight_layout()
    fig.savefig(RES / "transfer.png")


def fig_entity(tags):
    fig, axs = plt.subplots(1, len(tags), figsize=(4.2 * len(tags), 3.6), sharey=True, squeeze=False)
    for i, t in enumerate(tags):
        a = load(t)
        L1 = a["n_layers"] + 1
        key = f"values_{L1 // 3}"
        V = a["known_entity"][key]
        ks = list(V)
        ax = axs[0, i]
        rng = np.random.default_rng(0)
        for j, k in enumerate(ks):
            v = np.array(V[k])
            ax.scatter(rng.uniform(-0.25, 0.25, len(v)) + j, v, s=9, color=S[0] if j > 1 else S[1], alpha=0.5, lw=0)
            ax.plot([j - 0.3, j + 0.3], [np.median(v)] * 2, color=INK, lw=2)
        ax.axhline(0, color=INK2, lw=0.6)
        ax.axhline(1, color=INK2, lw=0.6, ls="--")
        ax.set_xticks(range(len(ks)), [LAB.get(k, k) for k in ks], rotation=60, ha="right", fontsize=7)
        ax.set_title(f"{short(t)}, layer {L1 // 3}: subject token on 'known entity' axis", fontsize=8, color=INK)
        ax.set_ylim(-1.5, 2.5)
    axs[0, 0].set_ylabel("projection (fictional = 0, real = 1)")
    fig.tight_layout()
    fig.savefig(RES / "known_entity.png")


def fig_causal(tags):
    fig, axs = plt.subplots(1, len(tags), figsize=(5 * len(tags), 4.0), squeeze=False)
    for i, t in enumerate(tags):
        a = load(t)
        c = a["causal"]
        doms = a["doms"]
        # layer with the largest damage to facts by the known-entity subspace
        names = c["names"]
        lk = max(c["per_layer"], key=lambda l: -c["per_layer"][l]["fact"]["d_margin"][names.index("known_entity_rank11")])
        P = c["per_layer"][lk]
        show = ["fact_truth@ans", "fact_truth_rank11", "known_entity@subj", "known_entity_rank11"]
        ax = axs[0, i]
        x = np.arange(len(doms))
        w = 0.17
        for j, nm in enumerate(show):
            ax.bar(x + (j - 1.5) * w, [P[d]["d_margin"][names.index(nm)] for d in doms], w * 0.9, color=S[j], label=nm)
        rnd = [k for k, nm in enumerate(names) if nm.startswith("random")]
        lo = [min(P[d]["d_margin"][k] for k in rnd) for d in doms]
        hi = [max(P[d]["d_margin"][k] for k in rnd) for d in doms]
        ax.bar(x, np.array(hi) - np.array(lo), 0.8, bottom=lo, color=INK2, alpha=0.18, label="random rank-1/rank-11 range")
        ax.axhline(0, color=INK2, lw=0.6)
        ax.set_xticks(x, [LAB[d] for d in doms], rotation=60, ha="right", fontsize=7)
        ax.set_title(f"{short(t)}, ablation at layer {lk}", fontsize=8.5, color=INK)
        ax.set_ylabel("Δ margin  log p(true) − log p(false)  [nats]")
    axs[0, 0].legend(fontsize=7, loc="lower left")
    fig.suptitle("Projecting out fact-derived directions:\ndamage to facts vs. other domains", color=INK, fontsize=9)
    fig.tight_layout()
    fig.savefig(RES / "causal.png")


def fig_to_fact(tags):
    fig, axs = plt.subplots(1, len(tags), figsize=(4.2 * len(tags), 3.4), sharey=True, squeeze=False)
    hl = {"arith_add": S[0], "ctx_conflict": S[1], "ctx_nonce": S[2], "syllog": S[3]}
    for i, t in enumerate(tags):
        a = load(t)
        T = np.array(a["transfer_auc"])
        x = np.arange(T.shape[0]) / (T.shape[0] - 1)
        ax = axs[0, i]
        for j, dm in enumerate(a["doms"][1:], 1):
            if dm in hl:
                ax.plot(x, T[:, j, 0], color=hl[dm], lw=2, label=LAB[dm])
            else:
                ax.plot(x, T[:, j, 0], color=INK2, lw=1, alpha=0.5, label="commonsense/taxonomy/defs/mult." if j == 1 else None)
        ax.axhline(0.5, color=INK2, lw=0.6)
        ax.set_title(f"{short(t)}: domain truth direction -> entity facts", fontsize=8.5, color=INK)
        ax.set_xlabel("relative depth")
    axs[0, 0].set_ylabel("AUC on true vs false entity facts")
    axs[0, -1].legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(RES / "to_fact_by_depth.png")


def write_summary(tags):
    out = {}
    for t in tags:
        a = load(t)
        T, C = np.array(a["transfer_auc"]), np.array(a["cos_half"])
        lf = best_fact_layer(a)
        dd = {}
        for j, dm in enumerate(a["doms"]):
            g = a["within"]["ans"][dm]
            lb = max(range(len(g)), key=lambda l: g[l]["lr_acc"])
            dd[dm] = dict(model_pair_acc=a["pair_acc"][dm], best_layer=lb, probe_lr_acc=g[lb]["lr_acc"], probe_dom_acc=g[lb]["dom_acc"],
                          shuffled=g[lb]["lr_shuf"], auc_logp_only=a["auc_logp_only"][dm], auc_after_logp=g[lb]["auc_after_logp"],
                          fact_dir_to_dom_auc=T[lf, 0, j], dom_dir_to_fact_auc_max=float(T[:, j, 0].max()),
                          dom_dir_to_fact_auc_min=float(T[:, j, 0].min()), cos_with_fact=C[lf, 0, j], split_half=C[lf, j, j],
                          known_entity_proj=a["known_entity"][str((a["n_layers"] + 1) // 3)].get(dm if dm != "fact" else "fact (held-out, true)"))
        out[t] = dict(fact_best_layer=lf, domains=dd)
    (RES / "summary.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    tags = sys.argv[1:]
    fig_within(tags)
    fig_transfer(tags)
    fig_entity(tags)
    fig_causal(tags)
    fig_to_fact(tags)
    write_summary(tags)
