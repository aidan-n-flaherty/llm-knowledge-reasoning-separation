"""Plots for the token-labelling pilot.  python plots.py Qwen3.5-0.8B-Base"""
from __future__ import annotations

import json
import sys
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

HERE = Path(__file__).parent
tag = sys.argv[1] if len(sys.argv) > 1 else "Qwen3.5-0.8B-Base"
OUT = HERE / "results" / tag
FIG = HERE / "results"
S = json.loads((OUT / "summary.json").read_text())
INK, INK2, GRID, SURF = "#262624", "#6b6a64", "#e4e3dd", "#fcfcfb"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "figure.facecolor": SURF, "axes.facecolor": SURF, "text.color": INK})
div = LinearSegmentedColormap.from_list("div", ["#e34948", "#f0efec", BLUE])

# ---------------- 1. AUROC matrix ----------------
rows = ["surprisal", "capitalised/number", "PMI sentence (lp sent − lp null)", "PMI doc (lp clean − lp sent)",
        "Δloss orth:fact", "Δloss attr:fact", "Δloss attr:arith_add", "Δloss orth:ctx_nonce", "Δloss random_0",
        "probe L12: known fact vs rest", "probe (famous facts only) → CF / bio"]
nice = {"surprisal": "surprisal −log p", "capitalised/number": "capitalised / number",
        "PMI sentence (lp sent − lp null)": "PMI within sentence", "PMI doc (lp clean − lp sent)": "PMI from earlier context",
        "Δloss orth:fact": "Δloss: fact⊥reasoning subspace", "Δloss attr:fact": "Δloss: fact attribution subspace",
        "Δloss attr:arith_add": "Δloss: arithmetic subspace", "Δloss orth:ctx_nonce": "Δloss: in-context lookup subspace",
        "Δloss random_0": "Δloss: random subspace (control)", "probe L12: known fact vs rest": "LR probe L12 (supervised, CV)",
        "probe (famous facts only) → CF / bio": "LR probe trained on famous facts only"}
cols = ["known fact vs other", "known CF vs other", "known fact vs reasoning", "unknown CF fact vs other",
        "NOVEL fact vs other", "reasoning vs other", "lexical vs other"]
cnice = ["known fact\nvs other", "known CF\nvs other", "known fact\nvs reasoning", "unknown CF\nvs other",
         "novel bio\nfact vs other", "reasoning\nvs other", "lexical\nvs other"]
T = S["table"]
M = np.array([[T[r][c]["auc"] if r in T else np.nan for c in cols] for r in rows])
fig, ax = plt.subplots(figsize=(9.6, 5.6))
ax.imshow(M, cmap=div, vmin=0, vmax=1, aspect="auto")
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        ap, br = T[rows[i]][cols[j]]["ap"], T[rows[i]][cols[j]]["base"]
        ax.text(j, i - 0.12, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=8.5, color=INK)
        ax.text(j, i + 0.25, f"AP {ap:.2f}", ha="center", va="center", fontsize=6.5, color=INK)
ax.set_xticks(range(len(cols)), cnice, fontsize=8)
ax.set_yticks(range(len(rows)), [nice[r] for r in rows])
ax.tick_params(length=0)
for sp in ax.spines.values():
    sp.set_visible(False)
ax.set_xticks(np.arange(-.5, len(cols)), minor=True); ax.set_yticks(np.arange(-.5, len(rows)), minor=True)
ax.grid(which="minor", color=SURF, linewidth=2); ax.tick_params(which="minor", length=0)
ax.set_title(f"{tag}: AUROC of each token labeller (big) and average precision (small); 0.5 = chance",
             fontsize=9, loc="left")
bases = "   ".join(f"{c.split(' vs')[0]}: {T['surprisal'][c]['base']:.3f}" for c in cols)
fig.text(0.01, 0.005, "AP base rates (fraction positive) — " + bases, fontsize=6, color=INK2)
fig.tight_layout(); fig.savefig(FIG / "auroc_matrix.png", dpi=150); plt.close(fig)

# ---------------- 2. per-class mean Δloss under each subspace ----------------
C = S["class_means"]
classes = ["KFACT", "CFACT known (p>.3)", "CFACT unknown (p<.05)", "NOVEL (bio / nonce first mention)", "LEXICAL", "R_ARITH", "R_CTX", "OTHER"]
cn = ["famous fact", "CounterFact, known", "CounterFact, unknown", "novel (bio / nonce)", "lexical", "arithmetic result", "in-context answer", "other tokens"]
ser = [("Δloss orth:fact", "fact⊥reasoning subspace", BLUE), ("Δloss attr:arith_add", "arithmetic subspace", ORANGE),
       ("Δloss orth:ctx_nonce", "in-context lookup subspace", AQUA)]
fig, ax = plt.subplots(figsize=(7.6, 3.6))
w = 0.26
y = np.arange(len(classes))
for k, (key, lab, col) in enumerate(ser):
    v = [C[c][key] for c in classes]
    ax.barh(y + (k - 1) * w, v, height=w - 0.03, color=col, label=lab)
ax.set_yticks(y, [f"{n}  (n={C[c]['n']})" for c, n in zip(classes, cn)])
ax.invert_yaxis(); ax.axvline(0, color=INK2, lw=0.8)
ax.set_xlabel("mean loss increase (nats) when the rank-11 subspace is removed at 3 layers")
ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
for sp in ["top", "right", "left"]:
    ax.spines[sp].set_visible(False)
ax.legend(frameon=False, loc="lower right", fontsize=8)
ax.set_title("Which subspace each token class relies on (first token of each span)", fontsize=9, loc="left")
fig.tight_layout(); fig.savefig(FIG / "class_reliance.png", dpi=150); plt.close(fig)

# ---------------- 3. fine-tuned model: learned vs control bios ----------------
if "tuned" in S:
    t2 = S["tuned"]["class_means"]
    keys = [("surprisal", "surprisal (nats)"), ("Δloss attr:fact", "Δloss fact attribution,\nrecomputed on tuned model"),
            ("Δloss orth:fact", "Δloss fact⊥reasoning,\nrecomputed on tuned model"), ("Δloss orth:fact (base subspace)", "Δloss fact⊥reasoning,\nbase-model subspace")]
    grp = [("known fact", "real known fact", INK2), ("bio value, learned", "bio value, fine-tuned in", BLUE), ("bio value, control", "bio value, never trained", ORANGE)]
    fig, axs = plt.subplots(1, len(keys), figsize=(9, 2.6))
    for ax, (k, kl) in zip(axs, keys):
        v = [t2[g][k] for g, _, _ in grp]
        ax.bar(range(3), v, color=[c for _, _, c in grp], width=0.7)
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_xticks([]); ax.set_title(kl, fontsize=8)
        for sp in ["top", "right"]:
            ax.spines[sp].set_visible(False)
        ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
        for i, x in enumerate(v):
            ax.text(i, x, f"{x:+.2f}", ha="center", va="bottom" if x >= 0 else "top", fontsize=7, color=INK)
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=c, label=l) for _, l, c in grp], loc="lower center", ncol=3, frameon=False, fontsize=8)
    fig.suptitle("After fine-tuning on 200 synthetic people: per-token means, first value token", fontsize=9, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.1, 1, 0.95)); fig.savefig(FIG / "finetune_learned_vs_control.png", dpi=150); plt.close(fig)

# ---------------- 4. token heatmaps on natural text ----------------
from transformers import AutoTokenizer  # noqa: E402
B = torch.load(OUT / "tokens_base.pt", weights_only=False)
tok = AutoTokenizer.from_pretrained(B["meta"]["model"])
kinds = B["meta"]["kinds"]
res = B["res"]
pick = [i for i, k in enumerate(kinds) if k == "wiki"][:3] + [i for i, k in enumerate(kinds) if k == "gsm"][:1]
seq = LinearSegmentedColormap.from_list("seq", ["#fcfcfb", "#86b6ef", "#1c5cab"])
seqo = LinearSegmentedColormap.from_list("seqo", ["#fcfcfb", "#f4a27f", "#b8461b"])


def render(ax, ids, vals, cmap, vmax, title, width=118):
    ax.axis("off"); ax.set_title(title, fontsize=8, loc="left")
    x, y, line = 0.0, 1.0, 0
    toks = [tok.decode([t]).replace("\n", "⏎ ") for t in ids]
    dx, dy = 1.0 / width, 0.085
    for t, v in zip(toks, vals):
        n = len(t)
        if x + n * dx > 1.0:
            x, y = 0.0, y - dy
        if y < 0:
            break
        c = cmap(min(max(v, 0) / vmax, 1.0)) if np.isfinite(v) else (1, 1, 1, 1)
        ax.text(x, y, t, fontsize=6.3, family="monospace", va="top", ha="left",
                bbox=dict(boxstyle="square,pad=0.05", fc=c, ec="none"), color=INK)
        x += n * dx


fig, axs = plt.subplots(len(pick), 2, figsize=(15, 2.25 * len(pick)))
for r, di in enumerate(pick):
    ids = B["tdocs"][di]["ids"]
    lp = res["lp_clean"][di]
    dfact = lp - res["lp_orth:fact"][di] - (lp - res["lp_random_0"][di])
    dreas = np.maximum(lp - res["lp_attr:arith_add"][di], lp - res["lp_orth:ctx_nonce"][di])
    render(axs[r, 0], ids, dfact, seq, 3.0, f"{kinds[di]} #{di}: Δloss when fact⊥reasoning subspace removed (minus random), 0 → 3 nats")
    render(axs[r, 1], ids, dreas, seqo, 3.0, f"{kinds[di]} #{di}: max Δloss when arithmetic or in-context subspace removed, 0 → 3 nats")
fig.tight_layout(); fig.savefig(FIG / "heatmaps_natural.png", dpi=130); plt.close(fig)
print("plots written")
