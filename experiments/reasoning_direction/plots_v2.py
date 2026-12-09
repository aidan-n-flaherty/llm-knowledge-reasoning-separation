"""Plots for the follow-up (v2). Usage: python plots_v2.py Qwen3.5-0.8B-Base Qwen3.5-2B-Base Qwen3.5-4B-Base"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

HERE = Path(__file__).parent
OUT = HERE / "results"
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
DIV = LinearSegmentedColormap.from_list("div", ["#a32b2b", "#e34948", "#f0efec", "#2a78d6", "#184f95"])
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.6, "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "lines.linewidth": 2})
FORMATS = ["story", "imagine", "sheet", "speech"]
SHORT = {"fact": "facts", "taxonomy": "taxon.", "defin": "defin.", "common": "common", "arith_mul": "mul",
         "arith_add": "add", "ctx_nonce": "ctx nonce", "ctx_conflict": "ctx cf", "syllog_ctrl": "syl ctrl", "syllog_v1": "syl v1"}
REASON = ["arith_add", "ctx_nonce", "syllog_ctrl"]
REASON_C = ["arith_add", "arith_mul", "ctx_nonce"]  # reasoning domains the models are competent at


def load(tags):
    return {t: json.loads((OUT / t / "analysis_v2.json").read_text()) for t in tags}


def depth(n):
    return np.arange(n) / (n - 1)


def fig_syllog(R):
    fig, axs = plt.subplots(1, len(R), figsize=(4.2 * len(R), 3.2), squeeze=False)
    for ax, (t, r) in zip(axs[0], R.items()):
        s = r["syllog"]
        x = depth(r["L1"])
        for k, (nm, lab) in enumerate((("syllog_v1", "v1 (shallow cue present)"), ("ctrl_hop2", "controlled, 2-hop"),
                                       ("ctrl_hop3", "controlled, 3-hop"))):
            v = s[nm]
            ax.plot(x, v["auc_deconf"], color=C[k], label=f"{lab}; output acc {v['behaviour'][0]:.2f}")
        ax.axhspan(0, s["syllog_ctrl"]["null_max"][0], color=GRID, alpha=0.6, lw=0)
        ax.text(0.02, s["syllog_ctrl"]["null_max"][0] - 0.03, "95% perm. null (max over layers)", color=INK2, fontsize=7, va="top")
        ax.set_ylim(0.35, 1.0)
        ax.set_title(t.replace("-Base", ""), color=INK)
        ax.set_xlabel("relative depth")
        ax.legend(fontsize=7, frameon=False, loc="upper right")
    axs[0, 0].set_ylabel("held-out AUC, log p regressed out")
    fig.suptitle("Syllogism truth signal with the shallow 'repeated middle term' cue removed", color=INK)
    fig.tight_layout()
    fig.savefig(OUT / "syllog_v2.png", dpi=140)


def fig_cross(R):
    fig, axs = plt.subplots(1, len(R), figsize=(4.2 * len(R), 3.2), squeeze=False)
    for ax, (t, r) in zip(axs[0], R.items()):
        cx = r["crossover"]
        x = depth(r["L1"])
        for k, f in enumerate(FORMATS):
            v = cx[f"conflict:{f}"]
            ax.fill_between(x, v["lo"], v["hi"], color=C[k], alpha=0.18, lw=0)
            ax.plot(x, v["to_fact"], color=C[k], label=f"counterfactual, '{f}' (ctx acc {v['behaviour'][0]:.2f})")
        v = cx["nonce:all"]
        ax.plot(x, v["to_fact"], color=INK2, ls="--", lw=1.5, label="nonce in-context (no conflict)")
        ax.axhline(0.5, color=INK2, lw=0.8)
        ax.set_ylim(0, 1)
        ax.set_title(t.replace("-Base", ""), color=INK)
        ax.set_xlabel("relative depth")
        ax.legend(fontsize=6.5, frameon=False, loc="lower right")
    axs[0, 0].set_ylabel("AUC on world facts (true vs false)")
    fig.suptitle("Direction fitted on in-context truth, applied to world facts: <0.5 = 'contradicts memory'", color=INK)
    fig.tight_layout()
    fig.savefig(OUT / "crossover_v2.png", dpi=140)


def best_layer(ab, nm, rank, target):
    vals = [ab["delta"][f"{l}|{nm}|{rank}"][target][0] for l in ab["layers"]]
    return ab["layers"][int(np.argmin(vals))]


def fig_matrix(R, rank=11):
    fig, axs = plt.subplots(1, len(R), figsize=(6.6 * len(R), 5.0), squeeze=False, gridspec_kw=dict(wspace=0.75))
    for ax, (t, r) in zip(axs[0], R.items()):
        ab = r["ablation"]
        doms = [d for d in SHORT if d in ab["doms"]]
        rowsn = ab["names"]
        M = np.zeros((len(rowsn), len(doms)))
        labs = []
        for i, nm in enumerate(rowsn):
            src = nm.split(":")[1] if nm.startswith("attr:") else "fact"
            l = best_layer(ab, nm if not nm.startswith("random") else "known_entity", rank, src)
            for j, dm in enumerate(doms):
                b = ab["base"][dm]["margin"][0]
                M[i, j] = ab["delta"][f"{l}|{nm}|{rank}"][dm][0] / max(abs(b), 1.0)
            labs.append(f"{nm.replace('attr:', 'from ').replace('orth:', '⊥ ').replace('known_entity', 'known-entity')} (L{l})")
        M = np.clip(M, -1.5, 1.5)
        im = ax.imshow(-M, cmap=DIV.reversed(), vmin=-1, vmax=1, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                ax.text(j, i, f"{-M[i, j]:.2f}".replace("0.", ".").replace("-.", "-."), ha="center", va="center", fontsize=6,
                        color=INK if abs(M[i, j]) < 0.6 else "#fcfcfb")
        ax.set_xticks(range(len(doms)), [SHORT[d] + f" ({ab['base'][d]['margin'][0]:.1f}" + (", chance)" if ab['base'][d]['acc'][0] < 0.6 else ")") for d in doms], fontsize=6.5, rotation=60, ha="right")
        ax.set_yticks(range(len(rowsn)), labs, fontsize=7)
        ax.grid(False)
        ax.set_title(f"{t.replace('-Base', '')}: rank-{rank} ablation", color=INK)
    fig.colorbar(im, ax=axs[0].tolist(), shrink=0.7, label="fraction of baseline margin lost (red = hurt)")
    fig.suptitle("Damage matrix: subspace (row, at its source domain's worst layer) x evaluated domain (column; baseline margin below)",
                 color=INK, fontsize=9)
    fig.savefig(OUT / f"damage_matrix_r{rank}.png", dpi=140, bbox_inches="tight")


def fig_rank(R):
    fig, axs = plt.subplots(1, len(R), figsize=(4.4 * len(R), 4.0), squeeze=False)
    for ax, (t, r) in zip(axs[0], R.items()):
        ab = r["ablation"]
        rk = ab["ranks"]

        def worst(nm, dm):
            out, lo, hi = [], [], []
            for k in rk:
                v = min((ab["delta"][f"{l}|{nm}|{k}"][dm] for l in ab["layers"]), key=lambda z: z[0])
                b = max(abs(ab["base"][dm]["margin"][0]), 0.5)
                out.append(v[0] / b); lo.append(v[1] / b); hi.append(v[2] / b)
            return np.array(out), np.array(lo), np.array(hi)
        for k, (nm, lab) in enumerate((("known_entity", "known-entity"), ("attr:fact", "fact attribution"),
                                       ("orth:fact", "fact ⊥ reasoning"), ("attr:arith_add", "addition attribution"),
                                       ("random_0", "random"))):
            for dm, ls in (("fact", "-"), ("arith_add", ":")):
                y, lo, hi = worst(nm, dm)
                ax.plot(rk, -y, color=C[k] if nm != "random_0" else INK2, ls=ls, marker="o", ms=3, label=f"{lab} → {SHORT[dm]}")
        ax.set_xscale("log")
        ax.set_xticks(rk, [str(k) for k in rk])
        ax.set_xlabel("ablation rank (worst layer)")
        ax.set_title(t.replace("-Base", ""), color=INK)
    axs[0, 0].set_ylabel("fraction of baseline margin lost")
    h, lb = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, lb, fontsize=7, frameon=False, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Rank sweep (each point = worst layer for that target): solid = facts, dotted = addition", color=INK)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.savefig(OUT / "rank_sweep_v2.png", dpi=140)


def frac(ab, key, dm):
    return -ab["delta"][key][dm][0] / max(abs(ab["base"][dm]["margin"][0]), 1.0)


def fig_plane(R):
    """each point = one (layer, rank) ablation; x = mean fraction of reasoning margin lost, y = fraction of fact margin lost"""
    fig, axs = plt.subplots(1, len(R), figsize=(4.4 * len(R), 4.6), squeeze=False)
    kinds = [("known_entity", "known-entity (subject token)", C[0]), ("attr:fact", "fact attribution", C[1]),
             ("orth:fact", "fact attribution minus reasoning dirs", C[2]), ("attr:taxonomy", "taxonomy attribution", C[3]),
             ("attr:arith_add", "addition attribution", C[4]), ("attr:ctx_nonce", "in-context attribution", C[6]),
             ("orth:ctx_nonce", "in-context attr. minus fact dirs", C[7]), ("random_0", "random", INK2)]
    for ax, (t, r) in zip(axs[0], R.items()):
        ab = r["ablation"]
        for k, (nm, lab, col) in enumerate(kinds):
            if nm not in ab["names"]:
                continue
            xs, ys, ss = [], [], []
            for l in ab["layers"]:
                for rk in ab["ranks"]:
                    key = f"{l}|{nm}|{rk}"
                    xs.append(np.mean([frac(ab, key, d) for d in REASON_C]))
                    ys.append(frac(ab, key, "fact"))
                    ss.append(6 + 3 * np.log2(rk))
            ax.scatter(np.clip(xs, -0.2, 1.25), ys, s=ss, color=col, alpha=0.75, edgecolors="#fcfcfb", linewidths=0.6,
                       label=lab)
        ax.plot([-0.2, 1.1], [-0.2, 1.1], color=INK2, lw=0.8, ls="--")
        ax.set_xlim(-0.2, 1.3); ax.set_ylim(-0.2, 1.0)
        ax.set_xlabel("reasoning margin lost (mean of add, mul, ctx nonce)")
        ax.set_title(t.replace("-Base", ""), color=INK)
    axs[0, 0].set_ylabel("fact margin lost (fraction)")
    h, lb = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, lb, fontsize=7, frameon=False, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Dissociation plane: every (layer, rank) ablation; marker size = rank. Top-left = removes facts, spares reasoning",
                 color=INK, fontsize=9)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(OUT / "dissociation_plane.png", dpi=140)


def fig_gen(R):
    """all-layer ablation (each ablation layer with its own subspace) vs rank, incl. never-penalised reasoning domains"""
    fig, axs = plt.subplots(1, len(R), figsize=(4.4 * len(R), 3.6), squeeze=False)
    groups = [("fact", ["fact"], C[1]), ("taxonomy", ["taxonomy"], C[3]), ("definitions", ["defin"], C[4]),
              ("penalised reasoning (add, mul, ctx nonce)", ["arith_add", "arith_mul", "ctx_nonce"], C[0]),
              ("unseen reasoning (induction, subtraction, compare)", ["induct", "arith_sub", "compare"], C[2])]
    for ax, (t, r) in zip(axs[0], R.items()):
        g = r["gen"]
        rk = g["ranks"]
        for nm, ls in (("orth:fact", "-"), ("attr:fact", ":")):
            for lab, ds, col in groups:
                y = [np.mean([-g["delta"][f"-1|{nm}|{k}"][d][0] / max(abs(g["base"][d]["margin"][0]), 1.0) for d in ds]) for k in rk]
                ax.plot(rk, y, color=col, ls=ls, marker="o" if ls == "-" else None, ms=3, lw=2 if ls == "-" else 1.5,
                        label=lab if nm == "orth:fact" else None)
            acc = [g["base"]["fact"]["acc"][0] + g["dacc"][f"-1|{nm}|{k}"]["fact"] for k in rk]
            if nm == "orth:fact":
                for k, a in zip(rk, acc):
                    ax.annotate(f"{a:.2f}", (k, -g["delta"][f"-1|orth:fact|{k}"]["fact"][0] / g["base"]["fact"]["margin"][0]),
                                textcoords="offset points", xytext=(0, 6), ha="center", fontsize=6.5, color=INK2)
        ax.set_xscale("log")
        ax.set_xticks(rk, [str(k) for k in rk])
        ax.set_ylim(-0.3, 1.1)
        ax.set_xlabel("rank per layer (ablated at 1/3, 1/2, 2/3 depth at once)")
        ax.set_title(t.replace("-Base", ""), color=INK)
    axs[0, 0].set_ylabel("fraction of baseline margin lost")
    h, lb = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, lb, fontsize=7, frameon=False, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Fact removal at three layers at once: solid = fact attribution minus reasoning dirs, dotted = plain fact attribution;"
                 " numbers = fact pairwise accuracy", color=INK, fontsize=9)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(OUT / "generalisation_all_layers.png", dpi=140)


if __name__ == "__main__":
    R = load(sys.argv[1:])
    fig_syllog(R)
    fig_cross(R)
    RA = {t: r for t, r in R.items() if "ablation" in r}
    if RA:
        fig_matrix(RA, 11)
        fig_matrix(RA, 64)
        fig_rank(RA)
        fig_plane(RA)
    RG = {t: r for t, r in R.items() if "gen" in r}
    if RG:
        fig_gen(RG)
    print("ok")
