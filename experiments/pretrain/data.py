"""Training streams: packed synthetic rows (built once per config) + 1025-token windows of a web corpus.

    python data.py --name pilot --n-people 5000 --tokens 0.4e9 --rows-per-step 256
    python data.py --name main  --n-people 25000 --tokens 1.8e9 --rows-per-step 512 --ctx

Writes data/pretrain_tok/synth/<name>/{plain,noforget[,ctx]}_{tok,tag,ent,node}.npy and meta.json.
  plain     arms B, C (and pass 2 of B4′)
  noforget  arm D: the same epochs with every example of a `forget` person removed (web fills the gap)
  ctx       arm B4′ pass 1: the same examples, each preceded by a fresh bio paraphrase as context
"""
import argparse, glob, json, os, sys
from multiprocessing import Pool
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import synth as S

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
TOKDIR = os.path.join(ROOT, "data/pretrain_tok")
SYN_SHARE = 0.15


def synth_dir(name):
    return os.path.join(TOKDIR, "synth", name)


def build(name, n_people, tokens, rows_per_step, ctx, seed=0, workers=16):
    out = synth_dir(name); os.makedirs(out, exist_ok=True)
    steps = int(tokens // (rows_per_step * (S.ROW - 1)))
    need = int(round(SYN_SHARE * rows_per_step * steps))
    splits = S.make_splits(n_people, seed)
    forget = frozenset(splits["forget"])
    # rows per epoch, measured on epoch 0
    r0 = S.build_epoch((n_people, seed, 0, frozenset(), False))["plain"][0].shape[0]
    n_ep = int(np.ceil(need / r0 * 1.02)) + 1
    print(f"{name}: {steps} steps, need {need} synthetic rows, ~{r0} rows/epoch -> {n_ep} epochs", flush=True)
    variants = {"plain": frozenset(), "noforget": forget}
    res = {}
    with Pool(workers) as p:
        for v, excl in variants.items():
            parts = p.map(S.build_epoch, [(n_people, seed, e, excl, ctx and v == "plain") for e in range(n_ep)])
            res[v] = [x["plain"] for x in parts]
            if ctx and v == "plain":
                res["ctx"] = [x["ctx"] for x in parts]
    plain_rows = sum(a[0].shape[0] for a in res["plain"])
    assert plain_rows >= need, (plain_rows, need)
    frac = need / plain_rows
    meta = {"name": name, "n_people": n_people, "seed": seed, "steps": steps, "rows_per_step": rows_per_step,
            "tokens": tokens, "epochs_built": n_ep, "frac_used": frac, "rows": {}}
    for v, parts in res.items():
        arrs = [np.concatenate([p[k] for p in parts]) for k in range(4)]
        n = need if v == "plain" else int(round(arrs[0].shape[0] * frac))
        for k, nm in enumerate(["tok", "tag", "ent", "node"]):
            np.save(os.path.join(out, f"{v}_{nm}.npy"), arrs[k][:n])
        tag = arrs[1][:n]
        meta["rows"][v] = n
        meta[f"{v}_loss_tokens"] = int((tag > 0).sum()); meta[f"{v}_fact_tokens"] = int((tag == 2).sum())
        print(f"  {v}: {n} rows, loss tokens {meta[f'{v}_loss_tokens']:,}, fact tokens {meta[f'{v}_fact_tokens']:,}", flush=True)
    meta["exposures_per_trained_person"] = round(n_ep * frac, 1)
    json.dump(meta, open(os.path.join(out, "meta.json"), "w"), indent=1)
    return meta


class Synth:
    def __init__(self, name, variant):
        d = synth_dir(name)
        self.meta = json.load(open(os.path.join(d, "meta.json")))
        self.tok, self.tag, self.ent, self.node = (np.load(os.path.join(d, f"{variant}_{k}.npy"), mmap_mode="r")
                                                   for k in ["tok", "tag", "ent", "node"])
        self.n = self.tok.shape[0]


class Web:
    """Concatenated uint16 shards; row i = tokens [i*1025, (i+1)*1025)."""

    def __init__(self, files):
        self.maps = [np.memmap(f, dtype=np.uint16, mode="r") for f in files]
        self.lens = np.array([len(m) // S.ROW for m in self.maps])
        self.cum = np.concatenate([[0], np.cumsum(self.lens)])
        self.n = int(self.cum[-1])

    def rows(self, start, count):
        out = np.empty((count, S.ROW), np.uint16)
        for j in range(count):
            i = start + j
            assert i < self.n, f"web stream exhausted ({self.n} rows)"
            f = int(np.searchsorted(self.cum, i, side="right") - 1)
            o = (i - self.cum[f]) * S.ROW
            out[j] = self.maps[f][o:o + S.ROW]
        return out


CORPORA = {
    "fwe": (lambda: sorted(glob.glob(os.path.join(TOKDIR, "fwe_train/*.bin"))),
            lambda: sorted(glob.glob(os.path.join(TOKDIR, "fwe_val/*.bin")))),
    "ts": (lambda: sorted(glob.glob(os.path.join(TOKDIR, "tinystories/train-*.bin"))),
           lambda: sorted(glob.glob(os.path.join(TOKDIR, "tinystories/validation-*.bin")))),
}


def web(corpus, split="train"):
    return Web(CORPORA[corpus][0 if split == "train" else 1]())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True); ap.add_argument("--n-people", type=int, required=True)
    ap.add_argument("--tokens", type=float, required=True); ap.add_argument("--rows-per-step", type=int, required=True)
    ap.add_argument("--ctx", action="store_true"); ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    build(a.name, a.n_people, a.tokens, a.rows_per_step, a.ctx, workers=a.workers)
