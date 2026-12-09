"""Summarise trace.json: peak normalised indirect effect per (kind, token category). Usage: python trace_summary.py <json> [key]"""
import json, sys
import numpy as np
CATS = ["subj_first", "subj_mid", "subj_last", "after_first", "further", "last"]


def summ(facts, L):
    facts = [f for f in facts if f["p_clean"] - f["p_corrupt"] > 0.1]
    agg = np.zeros((3, len(CATS), L)); cnt = np.zeros(len(CATS))
    for f in facts:
        ie = (np.array(f["p_restored"]) - f["p_corrupt"]) / (f["p_clean"] - f["p_corrupt"])
        for ci, c in enumerate(CATS):
            ts = [t for t, cc in enumerate(f["cat"]) if cc == c]
            if ts:
                agg[:, ci] += ie[:, :, ts].mean(-1); cnt[ci] += 1
    agg /= np.maximum(cnt, 1)[None, :, None]
    out = {"n": len(facts)}
    for k, kind in enumerate(["resid", "mlp", "attn"]):
        for ci in (2, 5):
            out[f"{kind}@{CATS[ci]}"] = (round(float(agg[k, ci].max()), 3), int(agg[k, ci].argmax()))
    return out, agg


if __name__ == "__main__":
    r = json.load(open(sys.argv[1]))
    keys = sys.argv[2:] or ["facts"]
    for k in keys:
        print(k, summ(r[k], r["L"])[0])
