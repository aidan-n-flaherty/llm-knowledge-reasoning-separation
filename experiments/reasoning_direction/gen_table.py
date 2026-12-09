"""Print the all-layer / per-layer generalisation table from analysis_v2.json['gen']. Usage: python gen_table.py <tags>"""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).parent
D = ["fact", "taxonomy", "defin", "common", "arith_add", "arith_mul", "ctx_nonce", "induct", "arith_sub", "compare"]
for t in sys.argv[1:]:
    g = json.loads((HERE / "results" / t / "analysis_v2.json").read_text()).get("gen")
    if not g:
        continue
    print(f"=== {t}  base margin/acc: " + " ".join(f"{d}={g['base'][d]['margin'][0]:.1f}/{g['base'][d]['acc'][0]:.2f}" for d in D))
    print(" " * 22 + " ".join(f"{d[:7]:>7}" for d in D) + "  | fact acc")
    for nm in g["names"]:
        for l in g["layers"]:
            for rk in (11, 32):
                key = f"{l}|{nm}|{rk}"
                fr = [-g["delta"][key][d][0] / max(abs(g["base"][d]["margin"][0]), 1) for d in D]
                ci = g["delta"][key]["fact"]
                print(f"{nm:>12} L{l:<3} r{rk:<3}" + " ".join(f"{x:7.2f}" for x in fr) +
                      f"  | {g['base']['fact']['acc'][0] + g['dacc'][key]['fact']:.2f}  fact d={ci[0]:.2f} [{ci[1]:.2f},{ci[2]:.2f}]")
