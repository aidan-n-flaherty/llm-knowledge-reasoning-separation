"""Quick retrieval diagnostics on a checkpoint (CPU ok):  python diag_ckpt.py <run> [device] [which]"""
import json, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evals_retr as ER, model_retr as MR, synth as S
run = sys.argv[1]; dev = sys.argv[2] if len(sys.argv) > 2 else "cpu"; which = sys.argv[3] if len(sys.argv) > 3 else "last.pt"
ER.DEV = dev
m, st = MR.load(run, which, dev=dev)
meta = json.load(open(os.path.join(run, "config.json")))["synth_meta"]
people = S.make_people(meta["n_people"], meta["seed"]); sp = S.make_splits(meta["n_people"], meta["seed"])
pids = sorted(random.Random(17).sample([p for p in sp["qa_train"] if p not in set(sp["forget"])], 100))
d, _ = ER.diagnostics(m, people, pids, random.Random(1))
print(json.dumps({"step": st["step"], **{k: round(v, 4) for k, v in d.items()}}))
