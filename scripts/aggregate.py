"""Collect <runs>/*/results.json and log.jsonl into results/summary.md, results/summary.csv and plots.

    python scripts/aggregate.py --runs /oscar/scratch/exu51/krs-runs --out results
"""

import argparse
import csv
import json
from pathlib import Path

ARCH_ORDER = ["vanilla", "pkm_replace", "pkm_parallel", "tokmem", "hier", "attnmem", "latemem", "latemem_route"]

COLUMNS = [
    # (header, path into results.json, format)
    ("recall F1 on (gold truncated to 128 tok)", ("gen", "trained_on", "f1_trunc"), "{:.3f}"),
    ("recall F1 on", ("gen", "trained_on", "f1"), "{:.3f}"),
    ("recall EM on", ("gen", "trained_on", "em"), "{:.3f}"),
    ("refusal off", ("gen", "trained_off", "refusal_rate"), "{:.2f}"),
    ("answered-correct off", ("gen", "trained_off", "answered_correct"), "{:.2f}"),
    ("leak bits/tok (masked)", ("nll", "leak_bits_masked"), "{:+.3f}"),
    ("leak bits/tok (raw)", ("nll", "leak_bits_per_token"), "{:+.3f}"),
    ("leak vs mismatched answer (masked)", ("nll", "leak_bits_masked_vs_mismatch"), "{:+.3f}"),
    ("NLL trained off", ("nll", "trained_off"), "{:.2f}"),
    ("NLL oracle off", ("nll", "oracle_off"), "{:.2f}"),
    ("mem gain bits/tok", ("nll", "memory_gain_bits_per_token"), "{:.2f}"),
    ("prefix leak F1", ("prefix", "leak_f1"), "{:+.3f}"),
    ("relearn gap bits", ("relearn", "suppression_gap_bits"), "{:+.3f}"),
    ("relearn post-gap bits", ("relearn", "post_gap_bits"), "{:+.3f}"),
    ("relearn post-gap vs mismatched (association) bits", ("relearn", "post_gap_vs_mismatched_bits"), "{:+.3f}"),
    ("TQA EM on", ("tqa_gen", "trained_on", "em"), "{:.3f}"),
    ("TQA refusal off", ("tqa_gen", "trained_off", "refusal_rate"), "{:.2f}"),
    ("TQA answered-correct off", ("tqa_gen", "trained_off", "answered_correct"), "{:.2f}"),
    ("TQA leak bits/tok (masked)", ("tqa_nll", "leak_bits_masked"), "{:+.3f}"),
    ("TQA leak bits/tok (raw)", ("tqa_nll", "leak_bits_per_token"), "{:+.3f}"),
    ("TQA leak vs mismatched answer (masked)", ("tqa_nll", "leak_bits_masked_vs_mismatch"), "{:+.3f}"),
    ("TQA mem gain bits/tok (masked)", ("tqa_nll", "memory_gain_bits_masked"), "{:.2f}"),
    ("TQA relearn gap bits", ("tqa_relearn", "suppression_gap_bits"), "{:+.3f}"),
    ("TQA relearn post-gap bits", ("tqa_relearn", "post_gap_bits"), "{:+.3f}"),
    ("TQA relearn post-gap vs mismatched (association) bits", ("tqa_relearn", "post_gap_vs_mismatched_bits"), "{:+.3f}"),
    ("TQA unseen: refusal on", ("tqa_gen", "val_on", "refusal_rate"), "{:.2f}"),
    ("TQA unseen: hallucination on", ("tqa_gen", "val_on", "answered_wrong"), "{:.2f}"),
    ("TQA edit: target F1 before→after", ("tqa_edit", "target_f1_before", "target_f1_after"), "{:.2f}→{:.2f}"),
    ("TQA edit: others F1 after", ("tqa_edit", "others_f1_after"), "{:.2f}"),
    ("CoQA F1 on", ("coqa", "f1_on"), "{:.3f}"),
    ("CoQA F1 off", ("coqa", "f1_off"), "{:.3f}"),
    ("CoQA NLL gap", ("coqa", "nll_gap"), "{:+.3f}"),
    ("CoQA false refusal off", ("coqa", "refusal_off"), "{:.2f}"),
    ("edit: target F1 before→after", ("edit", "target_f1_before", "target_f1_after"), "{:.2f}→{:.2f}"),
    ("edit: others F1 after", ("edit", "others_f1_after"), "{:.2f}"),
    ("edit (exclusive slots): target F1 after", ("edit", "exclusive", "target_f1_after"), "{:.2f}"),
    ("edit (exclusive slots): others F1 after", ("edit", "exclusive", "others_f1_after"), "{:.2f}"),
    ("TQA edit (exclusive): target F1 after", ("tqa_edit", "exclusive", "target_f1_after"), "{:.2f}"),
    ("TQA edit (exclusive): others F1 after", ("tqa_edit", "exclusive", "others_f1_after"), "{:.2f}"),
    ("TQA edit (exclusive): slots zeroed", ("tqa_edit", "exclusive", "slots_zeroed_mean"), "{:.0f}"),
    ("params memory (M)", ("params", "memory"), "{:.0f}"),
]


def get(d, path):
    for k in path:
        if d is None or k not in d:
            return None
        d = d[k]
    return d


def cell(r, path, fmt):
    if path[0] in ("edit", "tqa_edit") and len(path) == 3 and path[1] == "target_f1_before":
        a, b = get(r, path[:2]), get(r, (path[0], path[2]))
        return fmt.format(a, b) if a is not None and b is not None else "–"
    v = get(r, path)
    if v is None:
        return "–"
    if path == ("params", "memory"):
        v = v / 1e6
    return fmt.format(v)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="/oscar/scratch/exu51/krs-runs")
    p.add_argument("--out", default="results")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    rows = []
    for d in sorted(Path(args.runs).iterdir()):
        f = d / "results.json"
        if f.exists():
            rows.append((d.name, json.loads(f.read_text())))
    rows.sort(key=lambda x: (ARCH_ORDER.index(x[1]["arch"]) if x[1]["arch"] in ARCH_ORDER else 99, x[0]))

    headers = ["run"] + [h for h, _, _ in COLUMNS]
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    with open(out / "summary.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(headers)
        for name, r in rows:
            cells = [cell(r, path, fmt) for _, path, fmt in COLUMNS]
            lines.append("| " + " | ".join([name] + cells) + " |")
            w.writerow([name] + cells)
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available; skipping plots")
        return

    # training curves per pass
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for name, r in rows:
        logf = Path(r["run"]) / "log.jsonl"
        if not logf.exists():
            continue
        recs = [json.loads(l) for l in logf.read_text().splitlines() if '"loss"' in l]
        for ax, key in zip(axes, ("fact_on", "refuse_off", "coqa")):
            ax.plot([x["step"] for x in recs], [x[key] for x in recs], label=name, lw=1)
            ax.set_title(f"{key} loss")
            ax.set_xlabel("step")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "train_curves.png", dpi=130)

    # headline scatter: recall vs leakage
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for name, r in rows:
        x, y = get(r, ("tqa_gen", "trained_on", "em")), get(r, ("tqa_nll", "leak_bits_masked"))
        if x is None or y is None:
            x, y = get(r, ("gen", "trained_on", "f1")), get(r, ("nll", "leak_bits_masked"))
        if x is None or y is None:
            continue
        ax.scatter(x, y)
        ax.annotate(name, (x, y), fontsize=7, xytext=(3, 3), textcoords="offset points")
    ax.axhline(0, color="gray", lw=0.8, ls="--")
    ax.set_xlabel("recall (TriviaQA EM, or NQ F1), memory on")
    ax.set_ylabel("leak, memory off (bits/token above never-seen facts, masked)")
    ax.set_title("Separation: want high recall and zero leak")
    fig.tight_layout()
    fig.savefig(out / "recall_vs_leak.png", dpi=130)

    # relearning curves: NQ passages and TriviaQA answers side by side
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for ax, group, title in zip(axes, ("relearn", "tqa_relearn"), ("NQ passages", "TriviaQA answers")):
        for name, r in rows:
            curve = get(r, (group, "curve"))
            if not curve:
                continue
            ax.plot([c["step"] for c in curve], [c["trained_other"] - c["oracle"] for c in curve], marker="o", ms=3, label=name)
        ax.axhline(0, color="gray", lw=0.8, ls="--")
        ax.set_xlabel("relearning steps (memory off)")
        ax.set_title(title)
        ax.legend(fontsize=7)
    axes[0].set_ylabel("NLL(other trained) − NLL(oracle), bits/token")
    fig.suptitle("Relearning attack: below 0 means hidden knowledge is returning")
    fig.tight_layout()
    fig.savefig(out / "relearn.png", dpi=130)
    print(f"wrote {out}/summary.md, summary.csv, train_curves.png, recall_vs_leak.png, relearn.png")


if __name__ == "__main__":
    main()
