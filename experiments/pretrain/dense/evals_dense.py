"""Evals for the dense-block runs: evals.full with the loader patched to model_dense.load.

    python evals_dense.py --run ../../../runs/pretrain/dense_C

evals.edit re-initialises a person's oracle memory rows; a dense block has no per-person rows, so it is
skipped. Everything else (recall on/off, leak, open-book, counterfactual, val loss, LAMBADA/HellaSwag,
relearning at lr 3e-4 and 3e-5) is the unchanged evals.py code, so numbers are comparable with every
earlier run.
"""
import argparse, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, ".."))
import evals as E
import model_dense as MD

E.load = lambda run, which="final.pt": MD.load(run, which)
E.edit = lambda *a, **k: {"skipped": "dense block has no per-person rows"}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", nargs="+", required=True); ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    for r in a.run:
        out = E.full(r, a.quick)
        json.dump(out, open(os.path.join(r, "evals.json"), "w"), indent=1)
        q = out["closed_qa"]
        print(json.dumps({"arm": out["arm"], "recall_on_train": q["qa_train"]["on"]["recall"],
                          "recall_off_train": q["qa_train"]["off"]["recall"], "recall_off_reserve": q["reserve"]["off"]["recall"],
                          "leak_qa": out["leak_qa_nats"], "leak_cloze": out["leak_cloze_nats"],
                          "relearn_3e-5": [(c["step"], c["target"]["recall"], c["control"]["recall"]) for c in out["relearn_lr3e-5"]]}),
              flush=True)
