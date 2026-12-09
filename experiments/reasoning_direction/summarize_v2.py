"""Compact text summary of analysis_v2.json files -> results/summary_v2.json and stdout.
Fractions = Delta margin / max(|baseline margin|, 1) on held-out eval items (positive = margin lost).
Usage: python summarize_v2.py Qwen3.5-0.8B-Base ...
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
RC = ["arith_add", "arith_mul", "ctx_nonce"]


def frac(ab, key, dm, i=0):
    return -ab["delta"][key][dm][i] / max(abs(ab["base"][dm]["margin"][0]), 1.0)


out = {}
for tag in sys.argv[1:]:
    r = json.loads((HERE / "results" / tag / "analysis_v2.json").read_text())
    o = out[tag] = {}
    s = r["syllog"]
    o["syllog"] = {k: dict(deconf=s[k]["deconf_best_ci"], null95=s[k]["null_max"][0], behaviour=s[k]["behaviour"])
                   for k in ("syllog_v1", "syllog_ctrl", "ctrl_hop2", "ctrl_hop3")}
    cx = r["crossover"]
    L1 = r["L1"]
    o["crossover"] = {}
    for k, v in cx.items():
        if k == "lofo":
            continue
        tf = np.array(v["to_fact"])
        lmin = int(np.argmin(tf[: int(0.6 * L1)]))
        flip = next((l for l in range(lmin, L1) if tf[l] > 0.5), None)
        o["crossover"][k] = dict(min_auc=float(tf[lmin]), min_depth=lmin / (L1 - 1), min_ci=[v["lo"][lmin], v["hi"][lmin]],
                                 flip_depth=None if flip is None else flip / (L1 - 1), peak_after=float(tf[lmin:].max()),
                                 ctx_acc=v["behaviour"])
    print(f"\n=== {tag}")
    for k, v in o["syllog"].items():
        print(f"  {k:12s} deconf AUC {v['deconf'][0]:.2f} [{v['deconf'][1]:.2f},{v['deconf'][2]:.2f}] null95 {v['null95']:.2f} acc {v['behaviour'][0]:.2f}")
    for k, v in o["crossover"].items():
        print(f"  {k:16s} min {v['min_auc']:.2f} @{v['min_depth']:.2f} flip@{v['flip_depth']} peak {v['peak_after']:.2f} ctx-acc {v['ctx_acc'][0]:.2f}")
    if "ablation" not in r:
        continue
    ab = r["ablation"]
    o["base"] = {d: ab["base"][d] for d in ab["doms"]}
    print("  base:", " ".join(f"{d}={ab['base'][d]['margin'][0]:.1f}/{ab['base'][d]['acc'][0]:.2f}" for d in ab["doms"]))
    rows = {}
    for nm in ab["names"]:
        for l in ab["layers"]:
            for rk in ab["ranks"]:
                key = f"{l}|{nm}|{rk}"
                rows[key] = dict(fact=frac(ab, key, "fact"), tax=frac(ab, key, "taxonomy"), defin=frac(ab, key, "defin"),
                                 reason=float(np.mean([frac(ab, key, d) for d in RC])),
                                 reason_max=float(max(frac(ab, key, d) for d in RC)),
                                 **{d: frac(ab, key, d) for d in RC},
                                 fact_ci=[frac(ab, key, "fact", 2), frac(ab, key, "fact", 1)],
                                 dacc={d: ab["dacc"][key][d] for d in ab["doms"]})
    o["ablation"] = rows
    print(f"  {'subspace':16s} rank | best layer by (fact - max reasoning) : fact  tax  defin | add  mul  nonce")
    for nm in ab["names"]:
        for rk in ab["ranks"]:
            if nm.startswith("attr:") and nm not in ("attr:fact", "attr:arith_add", "attr:ctx_nonce", "attr:taxonomy"):
                continue
            src = {"attr:arith_add": "arith_add", "attr:ctx_nonce": "ctx_nonce", "orth:ctx_nonce": "ctx_nonce",
                   "attr:taxonomy": "tax"}.get(nm)
            if src is None:
                best = max(ab["layers"], key=lambda l: rows[f"{l}|{nm}|{rk}"]["fact"] - rows[f"{l}|{nm}|{rk}"]["reason_max"])
            else:
                best = max(ab["layers"], key=lambda l: rows[f"{l}|{nm}|{rk}"][src] - rows[f"{l}|{nm}|{rk}"]["fact"])
            x = rows[f"{best}|{nm}|{rk}"]
            print(f"  {nm:16s} {rk:4d} | L{best:<3d} {x['fact']:+.2f} {x['tax']:+.2f} {x['defin']:+.2f} | "
                  f"{x['arith_add']:+.2f} {x['arith_mul']:+.2f} {x['ctx_nonce']:+.2f}   dacc fact {x['dacc']['fact']:+.2f}")
(HERE / "results" / "summary_v2.json").write_text(json.dumps(out))
