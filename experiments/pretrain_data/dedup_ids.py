"""Document-id dedup across corpora (FineWeb-Edu 10BT is nested in 100BT).

Step 1, build an index of the ids already covered (e.g. all of 100BT):
  python -I dedup_ids.py build --glob 'data/pretrain/fineweb_edu_100BT/sample/100BT/*.parquet' \
      --out data/pretrain/dedup/fwe100BT_ids.npy [--workers 16]
  -> sorted unique uint64 (blake2b-64 of the `id` string), ~8 bytes per doc (97M docs ~ 0.8 GB).
Step 2, measure overlap of another corpus with it (optional; tokenize_corpus does the filtering):
  python -I dedup_ids.py check --glob 'data/fineweb_edu_10BT/*.parquet' \
      --index data/pretrain/dedup/fwe100BT_ids.npy [--max-files 2]
Step 3, tokenize the other corpus without those docs:
  python -I tokenize_corpus.py --glob '.../10BT/*.parquet' --out data/pretrain/tok/fwe10BT_minus_100BT \
      --exclude-ids data/pretrain/dedup/fwe100BT_ids.npy
Within one corpus, FineWeb-Edu ids are already unique; `build` reports duplicates if any.
"""
import argparse, glob, os, sys, time
from multiprocessing import Pool
import numpy as np
import pyarrow.parquet as pq
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import hash_ids


def file_hashes(job):
    path, col = job
    ids = pq.read_table(path, columns=[col]).column(0).to_pylist()
    return path, hash_ids(ids)


def load_index(path):
    idx = np.load(path, mmap_mode="r")
    assert idx.dtype == np.uint64 and (len(idx) < 2 or idx[0] <= idx[1])
    return idx


def in_index(h, idx):
    pos = np.searchsorted(idx, h)
    pos[pos == len(idx)] = 0
    return idx[pos] == h


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["build", "check"])
    ap.add_argument("--glob", required=True); ap.add_argument("--id-column", default="id")
    ap.add_argument("--out"); ap.add_argument("--index")
    ap.add_argument("--workers", type=int, default=8); ap.add_argument("--max-files", type=int, default=0)
    a = ap.parse_args()
    files = sorted(glob.glob(a.glob))
    if a.max_files: files = files[:a.max_files]
    assert files, a.glob
    t0 = time.time()
    with Pool(a.workers) as p:
        res = p.map(file_hashes, [(f, a.id_column) for f in files])
    if a.mode == "build":
        h = np.concatenate([r for _, r in res])
        u = np.unique(h)
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        np.save(a.out, u)
        print(f"{len(files)} files, {len(h)} ids, {len(u)} unique ({len(h)-len(u)} dup) -> {a.out} "
              f"({time.time()-t0:.0f}s)")
    else:
        idx = load_index(a.index); tot = hit = 0
        for f, h in res:
            m = in_index(h, idx); tot += len(h); hit += int(m.sum())
            print(f"{os.path.basename(f)}: {int(m.sum())}/{len(h)} = {m.mean():.3f} in index")
        print(f"TOTAL {hit}/{tot} = {hit/max(tot,1):.4f} of docs already in index ({time.time()-t0:.0f}s)")
