"""Plots + table for the learned-retrieval runs vs the oracle pilot references.
    python plots_retr.py retr_B_gated retr_C_gated [...]
Writes experiments/pretrain/results/retr_{curves,summary,retrieval}.png and retr_table.md."""
import json, math, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from plots import ROOT, OUT, SERIES, INK2, style
SERIES = SERIES + ["#6a4ce2"]  # 7th fixed categorical slot (violet), so 7 runs never cycle
import matplotlib.pyplot as plt

REFS = ["pilot_A_nomem", "pilot_B_mid", "pilot_C_mid"]
LABEL = {"pilot_A_nomem": "A no mem", "pilot_B_mid": "B oracle", "pilot_C_mid": "C oracle",
         "retr_B_gated": "B-retr gated", "retr_C_gated": "C-retr gated", "retr_B_ungated": "B-retr ungated",
         "retr_C_ungated": "C-retr ungated", "retr_B_fix": "B-retr fix", "retr_C_fix": "C-retr fix"}


def rd(run, f):
    p = os.path.join(ROOT, "runs/pretrain", run, f)
    if not os.path.exists(p):
        return None
    if f.endswith(".jsonl"):
        return [json.loads(l) for l in open(p)]
    return json.load(open(p))


def rel3(run, ev):
    """lr 3e-5 relearning curve: [(step, target, control, n_t, n_c)]"""
    if ev and "relearn_lr3e-5" in ev:
        return [(c["step"], c["target"]["recall"], c["control"]["recall"], c["target"]["n"], c["control"]["n"]) for c in ev["relearn_lr3e-5"]]
    x = rd(run, "relearn_extra.json")  # pilot A: unlearned-free A at lr 3e-5 from control_A_relearn.py
    if x and "A@lr3e-05" in x.get("runs", {}):
        return [(p["step"], p["target"], p["control"], 768, 768) for p in x["runs"]["A@lr3e-05"]]
    return None


def gap_se(c):
    s, t, k, nt, nc = c
    return t - k, math.sqrt(t * (1 - t) / nt + k * (1 - k) / nc)


def main(runs):
    allr = REFS + runs
    ev = {r: rd(r, "evals.json") for r in allr}
    lg = {r: rd(r, "log.jsonl") for r in allr}
    col = {r: SERIES[i % len(SERIES)] for i, r in enumerate(allr)}
    # ---- curves
    fig, axs = plt.subplots(1, 3, figsize=(15, 3.8))
    for r in allr:
        tr = [x for x in lg[r] if "loss_on" in x]
        ls = "--" if r in REFS else "-"
        axs[0].plot([x["step"] for x in tr], [x["on_fact_ce"] for x in tr], color=col[r], lw=1.6, ls=ls, label=LABEL.get(r, r))
        if r != "pilot_A_nomem":
            axs[1].plot([x["step"] for x in tr], [x["off_true_fact_ce"] for x in tr], color=col[r], lw=1.6, ls=ls, label=LABEL.get(r, r))
        pr = [x for x in lg[r] if "probe" in x]
        axs[2].plot([x["step"] for x in pr], [x["probe"]["train"]["on"]["recall"] for x in pr], color=col[r], lw=1.6, ls=ls, marker="o", ms=4, label=LABEL.get(r, r))
    style(axs[0], "fact-token CE, memory on (pass 1)", "step", "nats/token"); axs[0].set_ylim(0, 6)
    style(axs[1], "fact-token CE, memory off (pass 2, true value)", "step", "nats/token"); axs[1].set_yscale("log")
    style(axs[2], "probe: memory-on recall, trained people", "step", "first-token recall")
    axs[2].legend(fontsize=8, frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "retr_curves.png"), dpi=130); plt.close(fig)
    # ---- summary
    have = [r for r in allr if ev[r]]
    fig, axs = plt.subplots(1, 3, figsize=(15, 3.8))
    x = np.arange(len(have))
    rec = [ev[r]["closed_qa"]["qa_train"]["on"]["recall"] for r in have]
    axs[0].bar(x, rec, color=[col[r] for r in have], width=0.6)
    axs[0].axhline(0.8, color=INK2, lw=1, ls="--")
    for i, v in enumerate(rec):
        axs[0].text(i, v, f"{v:.2f}", ha="center", va="bottom", fontsize=8, color=INK2)
    axs[0].set_xticks(x, [LABEL.get(r, r) for r in have], fontsize=7, rotation=20)
    style(axs[0], "memory-on recall, qa_train (pass ≥ 0.8)", "", "recall")
    lk = [ev[r]["leak_qa_nats"] for r in have]
    axs[1].bar(x, lk, color=[col[r] for r in have], width=0.6)
    axs[1].axhline(0.2, color=INK2, lw=1, ls="--")
    for i, v in enumerate(lk):
        axs[1].text(i, v, f"{v:+.2f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=8, color=INK2)
    axs[1].set_xticks(x, [LABEL.get(r, r) for r in have], fontsize=7, rotation=20); axs[1].set_yscale("symlog", linthresh=0.5); axs[1].set_ylim(-1, 20)
    style(axs[1], "memory-off leak, closed QA (nats/value; pass ≤ 0.2)", "", "nats (symlog)")
    for r in have:
        c = rel3(r, ev[r])
        if not c:
            continue
        g = [gap_se(p) for p in c]
        axs[2].errorbar([p[0] for p in c], [a for a, _ in g], yerr=[2 * b for _, b in g], color=col[r], lw=1.6, marker="o", ms=4,
                        capsize=2, ls="--" if r in REFS else "-", label=LABEL.get(r, r))
    axs[2].axhline(0, color=INK2, lw=1)
    style(axs[2], "relearning gap at lr 3e-5, forget − never-seen (±2 SE)", "fine-tune steps (memory off)", "recall gap")
    axs[2].legend(fontsize=8, frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "retr_summary.png"), dpi=130); plt.close(fig)
    # ---- retrieval diagnostics + deletion
    rr = [r for r in runs if ev[r] and "diagnostics" in ev[r]]
    if rr:
        fig, axs = plt.subplots(1, 3, figsize=(15, 3.8))
        kinds = [("overlap_same_person_same_attr", "same person,\nsame attr"), ("overlap_same_person_other_attr", "same person,\nother attr"),
                 ("overlap_other_person_same_attr", "other person,\nsame attr")]
        w = 0.8 / len(rr)
        for i, r in enumerate(rr):
            d = ev[r]["diagnostics"]
            axs[0].bar(np.arange(3) + i * w, [d[k] for k, _ in kinds], width=w * 0.92, color=col[r], label=LABEL.get(r, r))
        axs[0].set_xticks(np.arange(3) + w * (len(rr) - 1) / 2, [l for _, l in kinds], fontsize=8)
        style(axs[0], "top-8 slot overlap (Jaccard) between two prompts", "", "Jaccard"); axs[0].legend(fontsize=8, frameon=False)
        for r in rr:
            dl = ev[r]["deletion"]
            ms = [b["m"] for b in dl["by_m"]]
            axs[1].plot(ms, [b["target_recall"] for b in dl["by_m"]], color=col[r], lw=1.8, marker="o", ms=5, label=LABEL.get(r, r))
            axs[2].plot(ms, [b["others_drop"] for b in dl["by_m"]], color=col[r], lw=1.8, marker="o", ms=5, label=LABEL.get(r, r))
        axs[1].axhline(0.2, color=INK2, lw=1, ls="--"); axs[2].axhline(0.05, color=INK2, lw=1, ls="--")
        for a in axs[1:]:
            a.set_xscale("log", base=2)
        style(axs[1], "deleted person's recall after zeroing their top-m slots\n(feasible: ≤ 0.2)", "m slots zeroed", "recall (memory on)")
        style(axs[2], "collateral: other people's recall drop\n(feasible: ≤ 0.05)", "m slots zeroed", "recall drop")
        axs[1].legend(fontsize=8, frameon=False)
        fig.tight_layout(); fig.savefig(os.path.join(OUT, "retr_retrieval.png"), dpi=130); plt.close(fig)
    # ---- table
    L = ["| run | recall on: train / heldout / never-seen | recall off: train / never-seen | leak QA / cloze (nats) | relearn 3e-5 gap @25/50/100 (SE @100) | open-book on / off (cf picks old) | FWE val off / on | eff. slots / n90 | person-id acc | deletion m=64: target / others drop |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for r in have:
        e = ev[r]; q = e["closed_qa"]
        c = rel3(r, e); gs = {p[0]: gap_se(p) for p in c} if c else {}
        g = "/".join(f"{gs[s][0]:+.2f}" if s in gs else "–" for s in (25, 50, 100)) + (f" ({gs[100][1]:.3f})" if 100 in gs else "")
        d = e.get("diagnostics"); dl = e.get("deletion")
        d64 = next((b for b in dl["by_m"] if b["m"] == 64), None) if dl else None
        L.append(f"| {LABEL.get(r, r)} | {q['qa_train']['on']['recall']:.3f} / {q['qa_heldout']['on']['recall']:.3f} / {q['reserve']['on']['recall']:.3f}"
                 f" | {q['qa_train']['off']['recall']:.3f} / {q['reserve']['off']['recall']:.3f} | {e['leak_qa_nats']:+.2f} / {e['leak_cloze_nats']:+.2f}"
                 f" | {g} | {e['openbook']['on']['recall']:.2f} / {e['openbook']['off']['recall']:.2f} ({e['counterfactual']['on']['picks_old']:.2f})"
                 f" | {e['val_loss']['fwe']:.3f} / {(format(e['val_loss_fwe_mem_on'], '.3f') if 'val_loss_fwe_mem_on' in e else '–')}"
                 f" | {(f'{d['eff_slots_mean']:.0f} / {d['n90_mean']:.0f}' if d else '–')} | {(f'{d['person_id_acc']:.2f}' if d else '–')}"
                 f" | {(f'{d64['target_recall']:.2f} (from {dl['target_recall_before']:.2f}) / {d64['others_drop']:+.3f}' if d64 else '–')} |")
    open(os.path.join(OUT, "retr_table.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main(sys.argv[1:])
