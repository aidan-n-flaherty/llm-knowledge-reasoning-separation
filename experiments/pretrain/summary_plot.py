"""Summary figure: memory-off leak and relearning gap (forget - never-seen control) per run.
python summary_plot.py <out-name> <run> [<run> ...]   (runs under runs/pretrain, need evals.json)"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from plots import ROOT, OUT, SERIES, INK2, style


def main(name, runs):
    ev = {r: json.load(open(os.path.join(ROOT, "runs/pretrain", r, "evals.json"))) for r in runs}
    fig, axs = plt.subplots(1, 3, figsize=(14, 3.6))
    x = np.arange(len(runs))
    leak = [ev[r]["leak_qa_nats"] for r in runs]
    axs[0].bar(x, leak, color=SERIES[0], width=0.6)
    axs[0].axhline(0.2, color=INK2, lw=1, ls="--"); axs[0].text(-0.45, 0.25, "pass: leak ≤ 0.2", color=INK2, fontsize=8, va="bottom", ha="left")
    for i, v in enumerate(leak):
        axs[0].text(i, v, f"{v:+.2f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=8, color=INK2)
    axs[0].set_xticks(x, runs, fontsize=8)
    style(axs[0], "memory-off leak, closed QA (nats/value)\nNLL(never-seen) − NLL(trained)", "", "nats")
    for j, (key, ax) in enumerate((("relearn", axs[1]), ("relearn_lr3e-5", axs[2]))):
        for i, r in enumerate(runs):
            cur = ev[r].get(key)
            if not cur:
                continue
            s = [p["step"] for p in cur]; g = [p["target"]["recall"] - p["control"]["recall"] for p in cur]
            ax.plot(s, g, color=SERIES[i % len(SERIES)], lw=2, marker="o", ms=4, label=r)
        if key == "relearn_lr3e-5":  # positive control: 39M no-memory A, facts unlearned (control_A_relearn.py)
            pc = json.load(open(os.path.join(ROOT, "runs/pretrain/pilot_A_nomem/relearn_extra.json")))["runs"]["A_unlearned@lr3e-05"]
            ax.plot([p["step"] for p in pc], [p["target"] - p["control"] for p in pc], color=INK2, lw=1.5, ls="--", marker="s", ms=3,
                    label="A-unlearned 39M (positive control)")
            ax.legend(fontsize=8, frameon=False)
        ax.axhline(0, color=INK2, lw=1)
        style(ax, f"relearning gap, forget − never-seen recall\n({'lr 3e-4' if key == 'relearn' else 'lr 3e-5'}; ≈ ±0.02 is noise)", "fine-tune steps (memory off)", "recall gap")
    axs[1].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    p = os.path.join(OUT, f"{name}_summary.png"); fig.savefig(p, dpi=130); print(p)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
