"""Plots for the follow-up experiments. Usage: python plots_followup.py [models...]"""
from __future__ import annotations

import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from cf_common import HERE  # noqa: E402

C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, MUTED = "#0b0b0b", "#8a8984"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True, "grid.color": "#e6e5e1", "grid.linewidth": 0.6,
                     "lines.linewidth": 2, "font.size": 9, "legend.frameon": False})
OUT = HERE / "results"
CATS = ["subj_first", "subj_mid", "subj_last", "after_first", "further", "last"]


def confound(models, pos="obj"):
    fig, axs = plt.subplots(1, len(models), figsize=(4.2 * len(models), 3.6), squeeze=False)
    for ax, m in zip(axs[0], models):
        r = json.loads((OUT / m / "cf_analysis.json").read_text())
        r2 = json.loads((OUT / m / "cf_analysis2.json").read_text())
        t, t2 = r["truth"][pos], r2[pos]
        L1 = len(t["auc"])
        x = np.arange(L1) / (L1 - 1)
        x2 = np.array(t2["layer"]) / (L1 - 1)
        for v, lab in [(r2["auc_logp"], "log p alone"), (r2["auc_pmi"], "PMI alone")]:
            ax.axhline(v, color=MUTED, ls="--", lw=1)
            ax.text(0.99, v + 0.008, lab, color=MUTED, fontsize=7, ha="right")
        ax.axhline(0.5, color=MUTED, lw=0.8)
        ax.plot(x, t["auc"], color=C[0], label="truth probe, all items (AUC)")
        ax.plot(x2, t2["same_target"], color=C[6], label="same object string, true vs false")

        def band(key, col, lab):
            ax.plot(x2, t2[key], color=col, label=lab)
            lo, hi = np.array(t2[key + "_ci"]).T
            ax.fill_between(x2, lo, hi, color=col, alpha=0.15, lw=0)
        band("lp_pmi_matched", C[1], f"matched on log p and PMI (n={r2['n_lp_pmi_matched']})")
        band("acc_big_wrong", C[2], f"model prefers false by >1 nat (n={r2['n_big_wrong']})")
        ax.plot(x, t["auc_shuffled"], color=MUTED, lw=1, label="shuffled labels")
        ax.set_title(f"{m.replace('Qwen3.5-', '').replace('-Base', '')}: CounterFact true vs false, object token", color=INK, fontsize=9)
        ax.set_xlabel("relative depth")
        ax.set_ylim(0.25, 1.0)
    axs[0][0].set_ylabel("AUC / pairwise acc. (held-out relations)")
    axs[0][0].legend(loc="lower left", fontsize=6.5)
    fig.tight_layout()
    fig.savefig(OUT / "followup_confound.png", dpi=150)


def trace(models):
    fig, axs = plt.subplots(len(models), 3, figsize=(11, 2.4 * len(models)), squeeze=False)
    for row, m in zip(axs, models):
        r = json.loads((OUT / m / "trace.json").read_text())
        L = r["L"]
        agg = np.zeros((3, len(CATS), L))
        cnt = np.zeros((len(CATS),))
        facts = [f for f in r["facts"] if f["p_clean"] - f["p_corrupt"] > 0.1]
        for f in facts:
            pr = np.array(f["p_restored"])  # kinds, L, T
            ie = (pr - f["p_corrupt"]) / (f["p_clean"] - f["p_corrupt"])
            for ci, c in enumerate(CATS):
                ts = [t for t, cc in enumerate(f["cat"]) if cc == c]
                if ts:
                    agg[:, ci] += ie[:, :, ts].mean(-1)
                    cnt[ci] += 1
        agg /= np.maximum(cnt, 1)[None, :, None]
        for ax, k, name in zip(row, range(3), ["residual (single layer)", "MLP output (window 5)", "token mixer output (window 5)"]):
            im = ax.imshow(agg[k], aspect="auto", cmap="Blues", vmin=0, vmax=max(0.3, agg[k].max()))
            ax.set_yticks(range(len(CATS)), CATS)
            ax.set_xlabel("layer")
            ax.set_title(f"{m.replace('Qwen3.5-', '').replace('-Base', '')} {name}  (n={len(facts)})", fontsize=8, color=INK)
            ax.grid(False)
            fig.colorbar(im, ax=ax, fraction=0.04)
    fig.tight_layout()
    fig.savefig(OUT / "followup_trace.png", dpi=150)


def subspace(models):
    fig, axs = plt.subplots(2, len(models), figsize=(4.2 * len(models), 6), squeeze=False)
    for j, m in enumerate(models):
        r = json.loads((OUT / m / "subspace.json").read_text())
        pl = r["per_layer"]
        # layer with most damage from pca_real-32
        # earliest layer where whole-vector ablation kills recall but leaves in-context copy intact
        fi = pl[next(iter(pl))]["names"].index("full")
        cand = [l for l in pl if pl[l]["recall"]["mean_dlp"][fi] < -2.5 and pl[l]["copy"]["mean_dlp"][fi] > -0.1]
        best = min(cand, key=int) if cand else min(pl, key=lambda l: pl[l]["recall"]["mean_dlp"][fi])
        p = pl[best]
        names = p["names"]
        for i, task in enumerate(["recall", "copy"]):
            ax = axs[i][j]
            full = p[task]["mean_dlp"][names.index("full")]
            ax.axhline(full, color=MUTED, ls="--", lw=1)
            ax.text(1, full + 0.1, f"whole subject vector -> mean ({full:+.2f})", color=MUTED, fontsize=7)
            for c, fam, lab in [(C[0], "pca_real", "PCA of real subjects"), (C[1], "pca_fake", "PCA of fictional subjects"),
                                (C[2], "inlp_rf", "INLP real vs fictional"), (C[4], "inlp_kn", "INLP known vs unknown"),
                                (MUTED, "rand", "random")]:
                ks = [k for k in r["ks"] if f"{fam}-{k}" in names]
                v = [p[task]["mean_dlp"][names.index(f"{fam}-{k}")] for k in ks]
                ax.plot(ks, v, marker="o", ms=4, color=c, label=lab)
            ax.set_xscale("log", base=2)
            ax.set_xlabel("rank k of ablated subspace (subject tokens)")
            ax.set_title(f"{m.replace('Qwen3.5-', '').replace('-Base', '')} layer {best}: {task}", color=INK)
        axs[1][j].set_ylim(axs[0][j].get_ylim())  # same scale: copy is essentially unaffected
        axs[0][j].set_ylabel("Δ log p(true object)")
        axs[1][j].set_ylabel("Δ log p(in-context object)")
    axs[0][0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "followup_subspace.png", dpi=150)


def finetune(tag=""):
    p = OUT / f"finetune{tag}" / "history.json"
    if not p.exists():
        return
    h = json.loads(p.read_text())
    steps = [r["step"] for r in h]
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.2))
    ax = axs[0]
    ax.plot(steps, [r["recall_learn"] for r in h], color=C[0], marker="o", ms=4, label="recall, learned people")
    ax.plot(steps, [r["recall_ctrl"] for r in h], color=MUTED, marker="o", ms=4, label="recall, control people")
    ax.set_xlabel("fine-tuning step"); ax.set_ylabel("top-1 among candidates"); ax.set_title("behaviour", color=INK)
    ax.legend(fontsize=7)
    ax = axs[1]
    for c, k, lab in [(C[0], "behav_auc", "log p(true value) [behavioural]"), (C[1], "sup_probe", "supervised probe, name token"),
                      (C[2], "cf_known", "CounterFact known-entity probe"), (C[4], "cf_kvu", "CounterFact known-vs-unknown probe"),
                      (MUTED, "sup_probe_shuf", "supervised probe, shuffled labels (noise ceiling)")]:
        v = [r[k] if k == "behav_auc" else np.nanmax(r[k]) for r in h]
        ax.plot(steps, v, color=c, marker="o", ms=4, label=lab)
    ax.plot(steps, [max(r["cf_truth_learn"]) for r in h], color=C[3], marker="s", ms=4, label="CF truth probe on learned facts (pair acc)")
    ax.axhline(0.5, color=MUTED, lw=0.8)
    ax.set_xlabel("fine-tuning step"); ax.set_ylabel("AUC learned vs control (best layer)"); ax.set_title("detectors", color=INK)
    ax.set_ylim(0.3, 1.02)
    if "syn_truth_obj_learn" in h[-1]:
        ax.plot(steps, [max(r["syn_truth_obj_learn"]) for r in h], color=C[6], marker="s", ms=4, label="truth probe trained on learned facts (object token, held-out people)")
    ax.legend(fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)
    fig.tight_layout()
    fig.savefig(OUT / f"followup_finetune{tag}.png", dpi=150)


if __name__ == "__main__":
    models = sys.argv[1:] or ["Qwen3.5-0.8B-Base", "Qwen3.5-2B-Base"]
    for f in (confound, trace, subspace):
        try:
            f(models)
        except FileNotFoundError as e:
            print("skip", f.__name__, e)
    finetune()
    trace_ft()


def trace_ft(tag=""):
    """base-model CounterFact facts vs. fine-tuned synthetic facts (0.8B)"""
    p = OUT / f"finetune{tag}" / "trace_finetuned.json"
    if not p.exists():
        return
    from trace_summary import summ
    base = json.loads((OUT / "Qwen3.5-0.8B-Base" / "trace.json").read_text())
    ft = json.loads(p.read_text())
    rows = [("base, real facts", summ(base["facts"], base["L"])), ("tuned, new people", summ(ft["synthetic"], ft["L"]))]
    fig, axs = plt.subplots(2, 3, figsize=(11, 4.6))
    for row, (name, (meta, agg)) in zip(axs, rows):
        for ax, k, kn in zip(row, range(3), ["residual", "MLP (window 5)", "mixer (window 5)"]):
            im = ax.imshow(agg[k], aspect="auto", cmap="Blues", vmin=0, vmax=1.0 if k == 0 else 0.5)
            ax.set_yticks(range(len(CATS)), CATS)
            ax.set_xlabel("layer")
            ax.set_title(f"{name}: {kn} (n={meta['n']})", fontsize=7.5, color=INK)
            ax.grid(False)
            fig.colorbar(im, ax=ax, fraction=0.04)
    fig.tight_layout()
    fig.savefig(OUT / f"followup_trace_finetune{tag}.png", dpi=150)
