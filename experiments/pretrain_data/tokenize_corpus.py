"""Tokenize corpus files into flat uint16 .bin shards (default SmolLM2 BPE, 49,152 vocab;
the doc separator <|endoftext|> (id 0 for SmolLM2, 50256 for GPT-2) is written before each doc).

One output shard per input file (<out>/<input-stem>.bin + .json with token/doc counts), so
runs are resumable and parallel over files. Read shards with
    np.memmap(path, dtype=np.uint16, mode="r")

usage:
  python -I tokenize_corpus.py --out data/pretrain/tok/fineweb_edu_100BT \
      --glob 'data/pretrain/fineweb_edu_100BT/sample/100BT/*.parquet' [--column text] \
      [--tokenizer smollm2|gpt2|<hf repo>] [--workers 16] [--max-files 1] [--max-docs N] \
      [--exclude-ids INDEX.npy --id-column id]   # drop docs already in another corpus (dedup_ids.py)
SYNTH: --column synth:en (English rows; doc = query + reasoning + answer, see common.py).
NOT yet run at full scale: test with --max-files 1 --max-docs 10000.
"""
import argparse, glob, json, os, sys, time
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import iter_records, load_tokenizer, eos_id, special_ids, hash_ids, DEFAULT_TOKENIZER
from dedup_ids import load_index, in_index

_tok = None


def work(job):
    global _tok
    src, out, column, max_docs, tokname, excl, id_col = job
    stem = os.path.basename(src).split(".")[0]
    dst = os.path.join(out, stem + ".bin")
    if os.path.exists(dst + ".json"):
        return json.load(open(dst + ".json"))
    if _tok is None:
        _tok = load_tokenizer(tokname)
        assert _tok.get_vocab_size() <= 65536
    eot = eos_id(_tok, tokname)
    idx = load_index(excl) if excl else None
    spec = special_ids(_tok)
    t0 = time.time(); ndoc = ntok = nskip = nspec = 0; batch = []
    with open(dst + ".tmp", "wb") as fh:
        def flush():
            nonlocal ntok, nspec
            for e in _tok.encode_batch(batch, add_special_tokens=False):
                ids = np.asarray(e.ids, dtype=np.int64)
                sp = np.isin(ids, spec)
                if sp.any(): nspec += int(sp.sum()); ids = ids[~sp]
                arr = np.concatenate([[eot], ids]).astype(np.uint16)
                fh.write(arr.tobytes()); ntok += len(arr)
            batch.clear()
        recs = iter_records(src, column, id_col if idx is not None else None)
        while True:
            chunk = [r for _, r in zip(range(1024), recs)]
            if not chunk: break
            if max_docs: chunk = chunk[:max_docs - ndoc - nskip]
            if idx is not None:
                drop = in_index(hash_ids([i for i, _ in chunk]), idx)
                nskip += int(drop.sum())
                chunk = [r for r, d in zip(chunk, drop) if not d]
            batch.extend(t for _, t in chunk); ndoc += len(chunk)
            flush()
            if max_docs and ndoc + nskip >= max_docs: break
        if batch: flush()
    os.replace(dst + ".tmp", dst)
    meta = {"src": src, "bin": dst, "docs": ndoc, "tokens": ntok, "tokenizer": tokname,
            "dtype": "uint16", "eot": eot, "column": column, "excluded_docs": nskip, "special_tokens_dropped": nspec,
            "exclude_index": excl, "seconds": round(time.time() - t0, 1)}
    json.dump(meta, open(dst + ".json", "w"))
    return meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--column", default="text"); ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-files", type=int, default=0); ap.add_argument("--max-docs", type=int, default=0)
    ap.add_argument("--tokenizer", default=DEFAULT_TOKENIZER)
    ap.add_argument("--exclude-ids"); ap.add_argument("--id-column", default="id")
    a = ap.parse_args()
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    files = sorted(glob.glob(a.glob))
    if a.max_files: files = files[:a.max_files]
    os.makedirs(a.out, exist_ok=True)
    jobs = [(f, a.out, a.column, a.max_docs, a.tokenizer, a.exclude_ids, a.id_column) for f in files]
    tot = 0
    with Pool(a.workers) as p:
        for m in p.imap_unordered(work, jobs):
            tot += m["tokens"]; print(f"{m['bin']}: {m['docs']} docs {m['tokens']} tok ({m['seconds']}s)", flush=True)
    print(f"TOTAL {tot} tokens in {len(files)} shards")
