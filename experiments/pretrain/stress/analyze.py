"""Table + plot + criteria for the oracle-memory stress test.

    python experiments/pretrain/stress/analyze.py

Reads runs/pretrain/{pilot_A_nomem,pilot_B_mid,pilot_C_mid,stress_*}/{config,stress,evals}.json + log.jsonl.
Writes experiments/pretrain/results/stress_{table.md,trajectory.png,verdict.json}.
"""
import json, math, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from plots import ROOT, OUT, SERIES, INK, INK2, style

RUNS = [  # (dir, label, color index, line style)
    ("pilot_A_nomem", "A no memory (ref)", 5, ":"),
    ("pilot_B_mid", "B-mid (ref)", 0, "--"),
    ("pilot_C_mid", "C-mid (ref)", 1, "--"),
    ("stress_B_wd", "B-WD", 0, "-"),
    ("stress_C_wd", "C-WD", 1, "-"),
    ("stress_B_long", "B-long (2.5x)", 2, "-"),
    ("stress_C_long", "C-long", 3, "-"),
    ("stress_B_wd1", "B-WD1.0 (extra)", 4, "-."),
]
LEAK_T, GAP_T, GAP_Z, C_GAP, C_Z = 0.2, 0.05, 3.0, 0.03, 2.0


def load(d):
    p = os.path.join(ROOT, "runs/pretrain", d)
    if not os.path.exists(os.path.join(p, "config.json")):
        return None
    cfg = json.load(open(os.path.join(p, "config.json")))
    logs = [json.loads(l) for l in open(os.path.join(p, "log.jsonl"))]
    ev = json.load(open(os.path.join(p, "evals.json"))) if os.path.exists(os.path.join(p, "evals.json")) else None
    st = json.load(open(os.path.join(p, "stress.json"))) if os.path.exists(os.path.join(p, "stress.json")) else {"mem_wd": 0.0}
    return cfg, logs, ev, st


def gap_se(c):
    t, k = c["target"], c["control"]
    se = math.sqrt(t["recall"] * (1 - t["recall"]) / t["n"] + k["recall"] * (1 - k["recall"]) / k["n"])
    return t["recall"] - k["recall"], se


def main():
    rows, verdict = [], {}
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.2))
    for d, lab, ci, ls in RUNS:
        r = load(d)
        if r is None:
            continue
        cfg, logs, ev, st = r
        steps = cfg["steps"]; meta = cfg["synth_meta"]
        tok = steps * meta["rows_per_step"] * 1024 / 1e9
        tps = meta["rows_per_step"] * 1024 / 1e9  # tokens per step (B)
        expo = meta["exposures_per_trained_person"] * min(1.0, steps / meta["steps"])
        pr = sorted({x["step"]: x["probe"] for x in logs if "probe" in x}.items())
        if pr:
            axs[0].plot([s * tps for s, _ in pr], [p["leak_nats"] for _, p in pr], ls, color=SERIES[ci], lw=1.6,
                        marker="o", ms=3, label=lab)
        tr = [x for x in logs if "on_fact_ce" in x]
        if cfg["model"]["n_ent"] or d == "pilot_A_nomem":
            axs[1].plot([x["step"] * tps for x in tr], [max(x["on_fact_ce"], 1e-3) for x in tr], ls, color=SERIES[ci], lw=1.2, label=lab)
        if ev is None:
            rows.append(f"| {lab} | {st['mem_wd']} | {tok:.2f} | {expo:.0f} | (running: last probe step {pr[-1][0] if pr else 0}/{steps}, leak {pr[-1][1]['leak_nats']:+.2f}) |" if pr else f"| {lab} | running |")
            continue
        q = ev["closed_qa"]
        if "relearn_lr3e-5" not in ev:  # A: evals predate the lr 3e-5 pass (see relearn_extra.json)
            rows.append(f"| {lab} | – | {tok:.2f} | {expo:.0f} | {q['qa_train']['on']['recall']:.3f} (= off) / {q['qa_heldout']['on']['recall']:.3f} | "
                        f"{q['qa_train']['off']['recall']:.3f} / {q['reserve']['off']['recall']:.3f} | {ev['leak_qa_nats']:+.2f} / {ev['leak_cloze_nats']:+.2f} | "
                        f"{q['qa_train']['off']['nll']:.1f} | (see positive-control note) | – | n/a | {ev['val_loss']['fwe']:.3f} | positive control |")
            continue
        curve = ev["relearn_lr3e-5"]
        gaps = [(c["step"],) + gap_se(c) for c in curve]
        g = {s: (v, se) for s, v, se in gaps}
        late = [(v, se) for s, v, se in gaps if s >= 25]
        maxz = max(v / se for v, se in late)
        best = max(late, key=lambda t: t[0])
        leak = ev["leak_qa_nats"]
        b_leaks = leak >= LEAK_T or any(v >= GAP_T and v / se >= GAP_Z for v, se in late)
        c_clean = leak <= LEAK_T and all(abs(v) <= C_GAP or abs(v / se) < C_Z for v, se in late)
        verdict[d] = {"arm": ev["arm"], "leak_qa": leak, "leak_cloze": ev["leak_cloze_nats"],
                      "gaps_lr3e-5": {s: [round(v, 4), round(se, 4)] for s, (v, se) in g.items()},
                      "max_gap_z": maxz, "leaks(B rule)": b_leaks, "clean(C rule)": c_clean,
                      "recall_on_train": q["qa_train"]["on"]["recall"], "recall_on_heldout": q["qa_heldout"]["on"]["recall"],
                      "fwe_val": ev["val_loss"]["fwe"]}
        e = ev.get("edit", {}).get("qa")
        gtxt = " / ".join(f"{g[s][0]:+.3f}±{g[s][1]:.3f}" for s in (25, 50, 100))
        rule = ("leaks" if b_leaks else "clean") if ev["arm"] == "B" else (("clean" if c_clean else "**not clean**") if ev["arm"] == "C" else "—")
        rows.append(f"| {lab} | {st['mem_wd']} | {tok:.2f} | {expo:.0f} | {q['qa_train']['on']['recall']:.3f} / {q['qa_heldout']['on']['recall']:.3f} | "
                    f"{q['qa_train']['off']['recall']:.3f} / {q['reserve']['off']['recall']:.3f} | {leak:+.2f} / {ev['leak_cloze_nats']:+.2f} | "
                    f"{q['qa_train']['off']['nll']:.1f} | {gtxt} | {g[100][0] + curve[-1]['control']['recall']:.2f} ({curve[-1]['control']['recall']:.2f}) | "
                    f"{(f'{e['new_recall']:.2f} / {e['old_recall']:.2f}') if e else 'n/a'} | {ev['val_loss']['fwe']:.3f} | {rule} |")
        rs = [c["step"] for c in curve]
        axs[2].errorbar(rs, [g[s][0] for s in rs], yerr=[g[s][1] for s in rs], fmt=ls, color=SERIES[ci], lw=1.4, capsize=2, marker="o", ms=3, label=lab)
    hdr = ("| run | mem WD | tokens (B) | exposures / person | mem-on recall qa_train / qa_heldout | mem-off recall trained / never-seen | "
           "leak QA / cloze (nats) | mem-off value NLL, trained | relearn lr 3e-5 gap ± SE @25 / 50 / 100 | forget recall @100 (control) | edit new / old | FWE val loss | criterion |\n"
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    table = hdr + "\n" + "\n".join(rows) + "\n"
    open(os.path.join(OUT, "stress_table.md"), "w").write(table)
    json.dump(verdict, open(os.path.join(OUT, "stress_verdict.json"), "w"), indent=1)
    axs[0].axhline(LEAK_T, color=INK2, lw=1, ls="--"); axs[0].text(0.01, LEAK_T, " B-leak threshold 0.2", color=INK2, fontsize=8, va="bottom")
    axs[0].set_yscale("symlog", linthresh=0.5)
    style(axs[0], "Leak over training (memory off, probe)", "tokens seen (B)", "leak, nats per value (symlog)")
    axs[1].set_yscale("log")
    style(axs[1], "Memory-on fact-token CE (A: no memory)", "tokens seen (B)", "CE, nats per fact token")
    axs[2].axhline(0, color=INK2, lw=1)
    style(axs[2], "Relearn lr 3e-5: forget − never-seen recall", "relearning step", "recall gap (±1 SE)")
    axs[0].legend(fontsize=7, frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "stress_trajectory.png"), dpi=130)
    print(table); print(json.dumps(verdict, indent=1))


if __name__ == "__main__":
    main()
