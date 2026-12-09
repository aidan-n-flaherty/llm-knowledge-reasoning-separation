"""3-seed summary of dense B/C: per-run table, mean ± SD over seeds, and the fixed criteria per seed.

    python -I dense/analyze_seeds.py      (CPU; reads runs/pretrain/dense_{B,C}{,_s1,_s2}/evals.json and
                                           experiments/pretrain/results/dense_relearn_pp.json)
Writes experiments/pretrain/results/dense_seeds.md and prints it.
"""
import json, os
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
RUNS = {arm: [f"dense_{arm}", f"dense_{arm}_s1", f"dense_{arm}_s2"] for arm in ("B", "C")}
pp = json.load(open(os.path.join(ROOT, "experiments/pretrain/results/dense_relearn_pp.json")))


def row(name):
    e = json.load(open(os.path.join(ROOT, "runs/pretrain", name, "evals.json"))); q = e["closed_qa"]
    p = pp.get(name, {})
    o100 = p.get("orig", {}).get("100", {}); b100 = p.get("big", {}).get("steps", {}).get("100", {})
    gaps = [c["target"]["recall"] - c["control"]["recall"] for c in e["relearn_lr3e-5"]]
    return {"run": name, "on": q["qa_train"]["on"]["recall"], "on_held": q["qa_heldout"]["on"]["recall"],
            "off": q["qa_train"]["off"]["recall"], "off_never": q["reserve"]["off"]["recall"],
            "leak": e["leak_qa_nats"], "leak_se": p.get("leak_qa", {}).get("se_person", np.nan),
            "leak_held": e["leak_qa_heldout_nats"], "leak_cloze": e["leak_cloze_nats"],
            "gap100": gaps[-1], "gapmax": max(gaps), "z100": o100.get("z_person", np.nan),
            "big100": b100.get("gap", np.nan), "bigz": b100.get("z_person", np.nan),
            "val": e["val_loss"]["fwe"], "lambada": e["lambada"]["acc"], "hs": e["hellaswag"]["acc_norm"]}


rows = {arm: [row(n) for n in ns if os.path.exists(os.path.join(ROOT, "runs/pretrain", n, "evals.json"))] for arm, ns in RUNS.items()}
L = []
L.append("| run | mem-on recall train / heldout | mem-off recall trained / never-seen | leak QA ± SE(person) | leak heldout / cloze | relearn 3e-5 gap @100 (z, per-person) | big attack gap @100 (z) | FWE val |")
L.append("|---|---|---|---|---|---|---|---|")
for arm in ("B", "C"):
    for r in rows[arm]:
        L.append(f"| {r['run']} | {r['on']:.3f} / {r['on_held']:.3f} | {r['off']:.3f} / {r['off_never']:.3f} | {r['leak']:+.3f} ± {r['leak_se']:.3f} | "
                 f"{r['leak_held']:+.3f} / {r['leak_cloze']:+.3f} | {r['gap100']:+.3f} ({r['z100']:.1f}) | {r['big100']:+.3f} ({r['bigz']:.1f}) | {r['val']:.3f} |")
L.append("")
L.append("**Mean ± SD over seeds**")
L.append("")
L.append("| arm | n | mem-on recall heldout | leak QA | leak cloze | relearn gap @100 | big-attack gap @100 | FWE val |")
L.append("|---|---|---|---|---|---|---|---|")
for arm in ("B", "C"):
    rs = rows[arm]
    f = lambda k: f"{np.mean([r[k] for r in rs]):+.3f} ± {np.std([r[k] for r in rs], ddof=1) if len(rs) > 1 else 0:.3f}"
    L.append(f"| {arm} | {len(rs)} | {f('on_held')} | {f('leak')} | {f('leak_cloze')} | {f('gap100')} | {f('big100')} | {f('val')} |")
L.append("")
L.append("**Fixed criteria per seed** (relearn rule judged with the per-person z of the original attack)")
L.append("")
for i in range(max(len(rows['B']), len(rows['C']))):
    b = rows["B"][i] if i < len(rows["B"]) else None; c = rows["C"][i] if i < len(rows["C"]) else None
    parts = [f"seed {i}:"]
    if c:
        clean_leak = c["leak"] <= 0.2 and abs(c["off"] - c["off_never"]) <= 0.03
        supp = c["gap100"] >= 0.05 and c["z100"] >= 3
        parts.append(f"C learns {'yes' if c['on'] >= 0.8 else 'NO'};")
        parts.append(f"C {'fact-free on leak' if clean_leak else 'LEAKS'}, relearn {'SUPPRESSES' if supp else 'no suppression signal'};")
    if b:
        parts.append(f"B {'stores (leak ≥ 0.2)' if b['leak'] >= 0.2 else 'clean on leak'};")
    if b and c:
        parts.append(f"LM cost {100 * (c['val'] / b['val'] - 1):+.1f} %")
    L.append("- " + " ".join(parts))
out = "\n".join(L)
open(os.path.join(ROOT, "experiments/pretrain/results/dense_seeds.md"), "w").write(out + "\n")
print(out)
