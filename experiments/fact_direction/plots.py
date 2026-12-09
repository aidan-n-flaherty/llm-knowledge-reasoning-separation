"""Plots for the fact-direction pilot. Usage: python plots.py Qwen3.5-0.8B-Base Qwen3.5-2B-Base ..."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
RES = HERE / "results"
S = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]  # categorical slots 1-4 (reference palette, light)
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.6, "legend.frameon": False, "figure.dpi": 130, "savefig.facecolor": "#fcfcfb",
                     "axes.facecolor": "#fcfcfb"})
COND = ["true", "false", "fictional", "generic"]


def load(t):
    return json.loads((RES / t / "analysis.json").read_text())


def fig_probes(tags, pos="obj"):
    cons = [("true_vs_false", "true vs false (same tokens)"), ("true_vs_generic", "true vs generic"), ("true_vs_fictional", "true vs fictional")]
    fig, axs = plt.subplots(len(tags), 3, figsize=(10, 2.5 * len(tags)), sharey=True, squeeze=False)
    for i, t in enumerate(tags):
        a = load(t)
        for j, (cn, title) in enumerate(cons):
            g = a["grid"][cn][pos]
            x = np.arange(len(g))
            ax = axs[i, j]
            for k, (key, lab) in enumerate([("in_lr", "in-relation probe (LR)"), ("loro_lr", "held-out relation probe (LR)"),
                                            ("loro_dom", "held-out relation, mean-diff direction"), ("loro_lr_shuffled", "shuffled labels (LR)")]):
                ax.plot(x, [c[key] for c in g], color=S[k], lw=2, label=lab, ls="--" if "shuffled" in key else "-")
            ax.set_ylim(0.35, 1.02)
            ax.axhline(0.5, color=INK2, lw=0.8)
            if i == 0:
                ax.set_title(title, color=INK, fontsize=10)
            if j == 0:
                ax.set_ylabel(f"{t.replace('-Base', '')}\naccuracy")
            if i == len(tags) - 1:
                ax.set_xlabel("layer (residual stream)")
    axs[0, 0].legend(loc="lower right", fontsize=7.5)
    fig.suptitle(f"Linear separability at the last object token: in-relation vs. held-out relation", color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(RES / f"probe_accuracy_{pos}.png")
    plt.close(fig)


def fig_proj(tags, pos="obj"):
    fig, axs = plt.subplots(len(tags), 2, figsize=(9, 2.6 * len(tags)), squeeze=False)
    rng = np.random.default_rng(0)
    for i, t in enumerate(tags):
        z = np.load(RES / t / "projections.npz")
        lt, lf = z[f"{pos}_layers"]
        for j, (key, title) in enumerate([("tg", f"'fact' axis = mean(true) − mean(generic), layer {lt}"),
                                          ("tf", f"truth axis = mean(true) − mean(false), layer {lf}")]):
            ax = axs[i, j]
            v = z[f"{pos}_{key}"]
            for k, c in enumerate(COND):
                m = z["cond"] == c
                vv = v[m]
                y = k + rng.uniform(-0.28, 0.28, len(vv))
                ax.scatter(vv, y, s=9, color=S[k], alpha=0.55, lw=0)
                ax.plot([np.median(vv)] * 2, [k - 0.38, k + 0.38], color=INK, lw=2)
            mu = (z["cond"] == "true") & ~z["known"]
            ax.scatter(v[mu], np.zeros(mu.sum()) + 0.0, s=16, facecolor="none", edgecolor=INK, lw=0.8, label="true but not known by model")
            ax.axvline(0, color=INK2, lw=0.8)
            ax.axvline(1, color=INK2, lw=0.8, ls=":")
            ax.set_yticks(range(4), COND)
            ax.invert_yaxis()
            ax.set_title(title, fontsize=9, color=INK)
            if j == 0:
                ax.set_ylabel(t.replace("-Base", ""))
            ax.set_xlabel("projection (0 = negative-class mean, 1 = true mean)", fontsize=7.5)
    fig.suptitle("Where do the four conditions fall on each direction? Last object token; each direction is fit on the other 10 relations.\n"
                 "Black bar = median; open circle = true fact the model does not know (true object not ranked first)",
                 color=INK, x=0.01, ha="left", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(RES / f"projections_{pos}.png")
    plt.close(fig)


def fig_geometry(tags, pos="obj"):
    fig, axs = plt.subplots(1, 2, figsize=(12, 3.4))
    for i, t in enumerate(tags):
        a = load(t)
        ov = a["overlap"][pos]
        L = sorted(int(k) for k in ov)
        ls = ["-", "--", ":"][i]
        axs[0].plot(L, [ov[str(l)]["TG.FG"] for l in L], color=S[0], lw=2, ls=ls, label=f"cos(true−generic, false−generic) {t[8:-5]}")
        axs[0].plot(L, [ov[str(l)]["TG.TF"] for l in L], color=S[1], lw=2, ls=ls, label=f"cos(true−generic, true−false) {t[8:-5]}")
        g = a["grid"]["true_vs_false"][pos]
        x0 = 4  # below this the true/false means are ~identical (same token multiset), so the direction is pure noise
        xs = range(x0, len(g))
        axs[1].plot(xs, [g[l]["cos_split_half"] for l in xs], color=S[2], lw=2, ls=ls, label=f"same relation, split halves {t[8:-5]}")
        axs[1].plot(xs, [g[l]["cos_cross_half"] for l in xs], color=S[0], lw=2, ls=ls, label=f"different relations {t[8:-5]}")
        axs[1].plot(xs, [g[l]["cos_cross_shuffled"] for l in xs], color=INK2, lw=1, ls=ls, label=f"shuffled labels {t[8:-5]}")
    axs[0].set_title("Is the 'fact vs generic' direction just 'named entity vs generic'?", fontsize=9, color=INK)
    axs[1].set_title("Truth (true−false) directions: cosine across relations", fontsize=9, color=INK)
    axs[1].set_title("Truth (true−false) directions: cosine across relations\n(half-data directions; layers ≥ 4)", fontsize=9, color=INK)
    for ax in axs:
        ax.set_xlabel("layer")
        ax.set_ylabel("cosine")
        ax.legend(fontsize=6.5, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.tight_layout()
    fig.savefig(RES / f"direction_geometry_{pos}.png")
    plt.close(fig)


def fig_causal(tags):
    fig, axs = plt.subplots(1, len(tags), figsize=(4.2 * len(tags), 3.2), sharey=True, squeeze=False)
    for i, t in enumerate(tags):
        c = json.loads((RES / t / "causal.json").read_text())
        names = c["names"]
        nd = sum(not n.startswith("random") for n in names)
        layers = c["layers"]
        ax = axs[0, i]
        w = 0.8 / (nd + 1)
        for k in range(nd):
            ax.bar(np.arange(len(layers)) + k * w, [c["per_layer"][str(l)]["mean_dlogp"][k] for l in layers], w * 0.9, color=S[k], label=names[k])
        rnd = np.array([c["per_layer"][str(l)]["mean_dlogp"][nd:] for l in layers])
        ax.errorbar(np.arange(len(layers)) + nd * w, rnd.mean(1), yerr=[rnd.mean(1) - rnd.min(1), rnd.max(1) - rnd.mean(1)], fmt="s", color=INK2, ms=4,
                    label=f"{rnd.shape[1]} random directions (range)")
        ax.set_xticks(np.arange(len(layers)) + 0.4 - w / 2, [str(l) for l in layers])
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_xlabel("ablated layer (all positions)")
        ax.set_title(f"{t.replace('-Base', '')}  (n={c['n_facts']} known facts)", fontsize=9, color=INK)
    axs[0, 0].set_ylabel("Δ log p(true object) [nats]")
    axs[0, 0].legend(fontsize=6.5, loc="lower left")
    fig.suptitle("Causal check: project out one direction (rank-1, centered) and measure recall of the object", color=INK, x=0.01, ha="left", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(RES / "causal_ablation.png")
    plt.close(fig)


if __name__ == "__main__":
    tags = sys.argv[1:]
    fig_probes(tags, "obj")
    fig_probes(tags, "end")
    fig_proj(tags, "obj")
    fig_geometry(tags, "obj")
    fig_causal(tags)
    print("ok")
