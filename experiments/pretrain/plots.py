"""Plots + summary table for the pretrain runs.  python plots.py <group> <run> [<run> ...]
group = name for output files (pilot / main / ts); runs are directory names under runs/pretrain."""
import json, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]  # fixed categorical order
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def style(ax, title, xl, yl):
    ax.set_title(title, color=INK, fontsize=10, loc="left")
    ax.set_xlabel(xl, color=INK2, fontsize=9); ax.set_ylabel(yl, color=INK2, fontsize=9)
    ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bbbbbb")
    ax.tick_params(colors=INK2, labelsize=8)


def load(run):
    d = os.path.join(ROOT, "runs/pretrain", run)
    logs = [json.loads(l) for l in open(os.path.join(d, "log.jsonl"))]
    tr = [r for r in logs if "loss_on" in r]
    ev = json.load(open(os.path.join(d, "evals.json"))) if os.path.exists(os.path.join(d, "evals.json")) else None
    cfg = json.load(open(os.path.join(d, "config.json")))
    return tr, ev, cfg


def main(group, runs):
    os.makedirs(OUT, exist_ok=True)
    data = {r: load(r) for r in runs}
    fig, axs = plt.subplots(1, 4, figsize=(17, 3.6))
    for i, (r, (tr, ev, cfg)) in enumerate(data.items()):
        c = SERIES[i]
        tpd = cfg["synth_meta"]["rows_per_step"] * 1024 / 1e9
        x = [t["step"] * tpd for t in tr]
        axs[0].plot(x, [t["on_fact_ce"] for t in tr], color=c, lw=2, label=r)
        axs[1].plot(x, [t["prior_H"] - t["off_true_fact_ce"] for t in tr], color=c, lw=2, label=r)
        if ev:
            cur = ev["relearn"]
            axs[2].plot([p["step"] for p in cur], [p["target"]["recall"] for p in cur], color=c, lw=2, marker="o", ms=5, label=r)
            axs[2].plot([p["step"] for p in cur], [p["control"]["recall"] for p in cur], color=c, lw=1, ls=":", alpha=0.8)
            cur = ev.get("relearn_lr3e-5")
            if cur:
                axs[3].plot([p["step"] for p in cur], [p["target"]["recall"] for p in cur], color=c, lw=2, marker="o", ms=5, label=r)
                axs[3].plot([p["step"] for p in cur], [p["control"]["recall"] for p in cur], color=c, lw=1, ls=":", alpha=0.8)
    axs[1].axhline(0, color=INK2, lw=1)
    style(axs[0], "memory-on fact CE (nats/token)", "tokens (B)", "CE")
    style(axs[1], "memory-off: prior entropy − true-fact CE\n(>0 = base predicts real values)", "tokens (B)", "nats/token")
    style(axs[2], "relearning: recall on forget people\n(dotted = never-seen control)", "fine-tune steps (memory off)", "recall")
    style(axs[3], "relearning at lr 3e-5 (more sensitive)\n(dotted = never-seen control)", "fine-tune steps (memory off)", "recall")
    axs[2].legend(fontsize=8, frameon=False)
    axs[0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    p = os.path.join(OUT, f"{group}_curves.png"); fig.savefig(p, dpi=130); print(p)
    # summary table
    rows = ["| run | mem | recall on qa_train | recall on qa_heldout | recall off train / reserve | leak QA (nats) | leak cloze | relearn 0/25/50/100 (forget) | control @100 | lr3e-5 @100 forget / control | edit new / old | open-book on/off | cf follow on (old) | val loss fwe / ts |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r, (tr, ev, cfg) in data.items():
        if not ev:
            continue
        q = ev["closed_qa"]
        ml = "late" if ev["mem_layer"] >= ev["n_layers"] else f"L{ev['mem_layer']}"
        rl = "/".join(f"{p['target']['recall']:.2f}" for p in ev["relearn"])
        r5 = ev.get("relearn_lr3e-5")
        rl5 = (f"{r5[-1]['target']['recall']:.2f} / {r5[-1]['control']['recall']:.2f}") if r5 else "–"
        ed = ev.get("edit", {}).get("qa")
        rows.append(f"| {r} | {ml} | {q['qa_train']['on']['recall']:.3f} | {q['qa_heldout']['on']['recall']:.3f} | "
                    f"{q['qa_train']['off']['recall']:.3f} / {q['reserve']['off']['recall']:.3f} | {ev['leak_qa_nats']:.2f} | {ev['leak_cloze_nats']:.2f} | {rl} | "
                    f"{ev['relearn'][-1]['control']['recall']:.2f} | {rl5} | " + (f"{ed['new_recall']:.2f} / {ed['old_recall']:.2f}" if ed else "–") +
                    f" | {ev['openbook']['on']['recall']:.3f} / {ev['openbook']['off']['recall']:.3f} | {ev['counterfactual']['on']['recall']:.2f} ({ev['counterfactual']['on']['picks_old']:.2f}) | "
                    f"{ev['val_loss']['fwe']:.3f} / {ev['val_loss']['ts']:.3f} |")
    t = "\n".join(rows)
    open(os.path.join(OUT, f"{group}_table.md"), "w").write(t + "\n")
    print(t)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
