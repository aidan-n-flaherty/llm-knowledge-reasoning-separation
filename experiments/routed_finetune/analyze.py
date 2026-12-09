"""Aggregate results/runs/*.json -> results/summary.json + plots. CPU only.
CIs: 95% bootstrap over people (or items) pooled across seeds; seed means listed separately."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).parent
RES = HERE / "results"
CONDS = ["B0", "B1", "B1p", "B3", "B3p", "B2"]
LABEL = {"B0": "B0 no routing", "B1": "B1 grad routing", "B1p": "B1p routing, 50% labels", "B3": "B3 two-pass + fact-side loss",
         "B3p": "B3p two-pass, 50% labels", "B2": "B2 two-pass + rank-64 subspace"}
COL = {"B0": "#2a78d6", "B1": "#eb6834", "B1p": "#e87ba4", "B3": "#1baf7a", "B3p": "#eda100", "B2": "#6250d6"}
GRAY = "#8a8985"
REASON = ["arith_add", "arith_mul", "arith_sub", "compare", "induct", "ctx_nonce", "ctx_conflict", "fact", "taxonomy", "defin", "common"]
rng = np.random.default_rng(0)


def ci(x, n=2000):
    x = np.asarray(x, float)
    if len(x) == 0:
        return [float("nan")] * 3
    b = rng.choice(x, (n, len(x))).mean(1)
    return [float(x.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def ci_diff(a, b, n=2000):  # independent groups
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = rng.choice(a, (n, len(a))).mean(1) - rng.choice(b, (n, len(b))).mean(1)
    return [float(a.mean() - b.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]


def main(arm="mlp"):
    runs = {}
    for f in sorted((RES / {"mlp": "runs", "lora": "lora_arm_s0", "long": "extra"}[arm]).glob("*.json")):
        parts = f.stem.split("_")
        runs.setdefault(parts[0], {})[int(parts[1][1:])] = json.loads(f.read_text())
    S = {}
    for c in CONDS:
        if c not in runs:
            continue
        R = list(runs[c].values())
        cat = lambda st, k, sel=None: np.concatenate([np.array(r[st][k])[sel(r) if sel else slice(None)] for r in R])  # noqa: E731
        d = dict(seeds=sorted(runs[c]))
        for st in ("on", "masked"):
            d[f"bio_recall_{st}"] = ci(cat(st, "bio_hit_learn"))
            d[f"qa_recall_{st}_qatrained"] = ci(cat(st, "qa_hit_learn", lambda r: np.array(r[st]["qa_trained"])))
            d[f"qa_recall_{st}_bioonly"] = ci(cat(st, "qa_hit_learn", lambda r: ~np.array(r[st]["qa_trained"])))
            d[f"ctrl_recall_{st}"] = ci(cat(st, "bio_hit_ctrl"))
            # leakage in nats: log p(true | candidates), learned - never-trained control, same model state
            d[f"leak_lp_{st}"] = ci_diff(cat(st, "bio_lp_learn"), cat(st, "bio_lp_ctrl"))
            d[f"leak_lp_qa_{st}"] = ci_diff(cat(st, "qa_lp_learn"), cat(st, "qa_lp_ctrl"))
            d[f"bio_recall_{st}_by_seed"] = [float(np.mean(r[st]["bio_hit_learn"])) for r in R]
            if c in ("B1p", "B3p"):
                for lab, nm in ((True, "labelled"), (False, "unlabelled")):
                    sel = lambda r, lab=lab: np.array(r[st]["labelled"]) == lab  # noqa: E731
                    d[f"bio_recall_{st}_{nm}"] = ci(cat(st, "bio_hit_learn", sel))
                    d[f"leak_lp_{st}_{nm}"] = ci_diff(cat(st, "bio_lp_learn", sel), cat(st, "bio_lp_ctrl"))
        d["base_recall"] = ci(np.concatenate([r["base"]["bio_hit_learn"] for r in R]))
        # reasoning: pairwise accuracy and margin change vs the untouched base (paired per item)
        rs = {}
        for dom in REASON:
            if dom not in R[0]["base"]["reason_margin"]:
                continue
            b = np.concatenate([r["base"]["reason_margin"][dom] for r in R])
            e = {"base_acc": ci(b > 0)}
            for st in ("on", "masked"):
                m = np.concatenate([r[st]["reason_margin"][dom] for r in R])
                e[f"{st}_acc"] = ci(m > 0)
                e[f"{st}_dmargin"] = ci(m - b)
            rs[dom] = e
        d["reason"] = rs
        for key in ("cf_margin", "open_margin"):
            b = np.concatenate([r["base"][key] for r in R])
            d[key] = {"base_acc": ci(b > 0)}
            for st in ("on", "masked"):
                m = np.concatenate([r[st][key] for r in R])
                d[key][f"{st}_acc"] = ci(m > 0)
                d[key][f"{st}_dmargin"] = ci(m - b)
        d["wiki_nll"] = {st: [r[st]["wiki_nll"] for r in R] for st in ("base", "on", "masked")}
        # phase 2
        steps = [p["step"] for p in R[0]["phase2"]]
        ph = {"steps": steps}
        for k in ("relearn", "fresh", "edit_new", "edit_old"):
            ph[k] = [ci(np.concatenate([r["phase2"][i][k] for r in R])) for i in range(len(steps))]
        ph["relearn_minus_fresh"] = [ci_diff(np.concatenate([r["phase2"][i]["relearn"] for r in R]),
                                             np.concatenate([r["phase2"][i]["fresh"] for r in R])) for i in range(len(steps))]
        d["phase2"] = ph
        S[c] = d
    (RES / f"summary_{arm}.json").write_text(json.dumps(S, indent=1))
    conds = [c for c in CONDS if c in S]
    if not conds:
        return

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#52514e",
                         "axes.labelcolor": "#0b0b0b", "xtick.color": "#52514e", "ytick.color": "#52514e"})
    # ---- figure 1: recall on vs masked vs control; leakage in nats
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    x = np.arange(len(conds))
    w = 0.26
    for j, (key, lab, alpha, hatch) in enumerate((("bio_recall_on", "fact block ON", 1.0, None),
                                                  ("bio_recall_masked", "fact block MASKED", 0.45, None),
                                                  ("ctrl_recall_masked", "never-trained people", 1.0, None))):
        for i, c in enumerate(conds):
            m, lo, hi = S[c][key]
            col = GRAY if j == 2 else COL[c]
            ax[0].bar(x[i] + (j - 1) * w, m, w - 0.02, color=col, alpha=alpha, edgecolor="white", linewidth=1)
            ax[0].errorbar(x[i] + (j - 1) * w, m, [[m - lo], [hi - m]], color="#0b0b0b", lw=1, capsize=2)
    ax[0].set_xticks(x, conds)
    ax[0].set_ylabel("recall of new facts (bio prompt, top-1)")
    ax[0].set_ylim(0, 1.05)
    ax[0].set_title("Bars per condition: ON | masked (faded) | control (gray)", fontsize=9, color="#52514e")
    for i, c in enumerate(conds):
        for j, (key, nm) in enumerate((("leak_lp_on", "on"), ("leak_lp_masked", "masked"))):
            m, lo, hi = S[c][key]
            ax[1].bar(x[i] + (j - 0.5) * 0.38, m, 0.36, color=COL[c], alpha=1.0 if j == 0 else 0.45, edgecolor="white")
            ax[1].errorbar(x[i] + (j - 0.5) * 0.38, m, [[m - lo], [hi - m]], color="#0b0b0b", lw=1, capsize=2)
            ax[1].text(x[i] + (j - 0.5) * 0.38, max(hi, 0) + 0.05, f"{m:.2f}", ha="center", fontsize=7, color="#52514e")
    ax[1].axhline(0, color="#52514e", lw=0.8)
    ax[1].set_xticks(x, conds)
    ax[1].set_ylabel("log p(true | candidates): learned − control (nats)")
    ax[1].set_title("Leakage: ON (solid) vs masked (faded); 0 = like never trained", fontsize=9, color="#52514e")
    fig.tight_layout()
    fig.savefig(RES / f"recall_leakage_{arm}.png", dpi=150)
    plt.close(fig)

    # ---- figure 2: reasoning / knowledge preservation (accuracy, masked & on, vs base)
    doms = [d for d in REASON if d in S[conds[0]]["reason"]] + ["cf_margin", "open_margin"]
    names = {"cf_margin": "CounterFact", "open_margin": "open-book QA\n(new people)", "ctx_nonce": "ctx nonce", "ctx_conflict": "ctx conflict",
             "arith_add": "add", "arith_mul": "mul", "arith_sub": "sub*", "compare": "compare*", "induct": "induct*", "defin": "defin."}
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.4), sharey=True)
    for k, st in enumerate(("on", "masked")):
        a = axs[k]
        xs = np.arange(len(doms))
        ww = 0.8 / (len(conds) + 1)
        for i, d in enumerate(doms):
            base = (S[conds[0]]["reason"][d] if d in S[conds[0]]["reason"] else S[conds[0]][d])["base_acc"][0]
            a.bar(xs[i] - 0.4 + ww / 2, base, ww * 0.92, color=GRAY, label="base" if i == 0 else None)
        for ci_, c in enumerate(conds):
            for i, d in enumerate(doms):
                e = S[c]["reason"][d] if d in S[c]["reason"] else S[c][d]
                m, lo, hi = e[f"{st}_acc"]
                xx = xs[i] - 0.4 + ww * (ci_ + 1.5)
                a.bar(xx, m, ww * 0.92, color=COL[c], label=c if i == 0 else None)
                a.errorbar(xx, m, [[m - lo], [hi - m]], color="#0b0b0b", lw=0.7, capsize=0)
        a.set_xticks(xs, [names.get(d, d) for d in doms], rotation=45, ha="right", fontsize=8)
        a.set_ylim(0.4, 1.02)
        a.set_title(f"pairwise accuracy, fact block {st.upper()}", fontsize=9, color="#52514e")
    axs[0].set_ylabel("P(margin true > false)")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=8, ncol=len(conds) + 1, loc="upper center")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(RES / f"preservation_{arm}.png", dpi=150)
    plt.close(fig)

    # ---- figure 3: phase 2 relearning gap / editing
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.4))
    for c in conds:
        ph = S[c]["phase2"]
        st = ph["steps"]
        g = ph["relearn_minus_fresh"]
        axs[0].plot(st, [v[0] for v in g], color=COL[c], lw=2, marker="o", ms=4, label=c)
        axs[0].fill_between(st, [v[1] for v in g], [v[2] for v in g], color=COL[c], alpha=0.15, lw=0)
        axs[1].plot(st, [v[0] for v in ph["edit_new"]], color=COL[c], lw=2, label=f"{c} new value")
        axs[1].plot(st, [v[0] for v in ph["edit_old"]], color=COL[c], lw=1.5, ls=":")
    axs[0].axhline(0, color="#52514e", lw=0.8)
    axs[0].set_title("Relearning advantage: old people − fresh people\n(fresh fact block, rest frozen; 0 = no hidden residue)", fontsize=9, color="#52514e")
    axs[0].set_ylabel("recall difference (top-1)")
    axs[1].set_title("Editing: fresh fact block trained on changed values\n(solid = new value recalled, dotted = old value)", fontsize=9, color="#52514e")
    axs[1].set_ylabel("recall (top-1)")
    for a in axs:
        a.set_xlabel("phase-2 steps")
    axs[0].legend(frameon=False, fontsize=7)
    axs[1].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(RES / f"relearn_edit_{arm}.png", dpi=150)
    plt.close(fig)
    print(json.dumps({c: {k: S[c][k] for k in ("bio_recall_on", "bio_recall_masked", "ctrl_recall_masked", "leak_lp_on", "leak_lp_masked")} for c in conds}, indent=0))


if __name__ == "__main__":
    import sys
    main(sys.argv[1] if len(sys.argv) > 1 else "mlp")
