"""Validate downloaded shards and estimate token counts (SmolLM2 by default; several tokenizers
can be scored on the same doc sample, e.g. --tokenizers smollm2,gpt2, to get their ratio).

usage: python -I inspect_corpus.py DIR [--column text|synth:en] [--sample-docs 2000] [--json out.json]
       [--tokenizers smollm2,gpt2] [--glob '*.parquet' (only files matching, relative to DIR)]
Reads every complete file's size; opens up to --check-files files fully enough to count rows
(parquet: metadata; jsonl.zst: streamed) and tokenizes a doc sample to get tokens/char,
then extrapolates tokens = total_chars_est * tokens_per_char.
"""
import argparse, glob, json, os, sys, random
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import iter_texts, load_tokenizer, DEFAULT_TOKENIZER
import pyarrow.parquet as pq

ap = argparse.ArgumentParser()
ap.add_argument("dir"); ap.add_argument("--column", default="text")
ap.add_argument("--sample-docs", type=int, default=2000)
ap.add_argument("--check-files", type=int, default=2)
ap.add_argument("--expected-files", type=int, default=0)
ap.add_argument("--json")
ap.add_argument("--tokenizers", default=f"{DEFAULT_TOKENIZER},gpt2")
ap.add_argument("--glob", default="**/*")
a = ap.parse_args()
tok_names = a.tokenizers.split(",")

files = sorted(f for f in glob.glob(os.path.join(a.dir, a.glob), recursive=True)
               if (f.endswith(".parquet") or f.endswith(".jsonl.zst")) and "/.cache/" not in f)
nbytes = sum(os.path.getsize(f) for f in files)
res = {"dir": a.dir, "files_complete": len(files), "files_expected": a.expected_files,
       "bytes_on_disk": nbytes}
if not files:
    print(json.dumps(res, indent=1)); sys.exit()

rows_chk = chars_chk = bytes_chk = 0
sample = []
for f in files[:a.check_files]:
    n = 0
    for t in iter_texts(f, a.column):
        n += 1; chars_chk += len(t)
        if len(sample) < a.sample_docs: sample.append(t)
    rows_chk += n; bytes_chk += os.path.getsize(f)
    if f.endswith(".parquet") and ":" not in a.column:  # synth:en filters rows
        assert n == pq.ParquetFile(f).metadata.num_rows
nch = sum(len(t) for t in sample)
rows_total = (sum(pq.ParquetFile(f).metadata.num_rows for f in files)
              if files[0].endswith(".parquet") else rows_chk * nbytes / bytes_chk)
chars_total = chars_chk / rows_chk * rows_total
res.update(rows_total_est=int(rows_total), chars_per_doc=chars_chk / rows_chk, sample_docs=len(sample),
           sample_text=sample[0][:300])
for tn in tok_names:
    ntok = sum(len(e.ids) for e in load_tokenizer(tn).encode_batch(sample, add_special_tokens=False))
    tpc = ntok / nch
    res[f"{tn}_tokens_per_char"] = tpc
    res[f"{tn}_tokens_est"] = int(chars_total * tpc)
    res[f"{tn}_tokens_per_disk_byte"] = chars_total * tpc / nbytes
    if a.expected_files and len(files) < a.expected_files:
        res[f"{tn}_tokens_est_when_complete"] = int(res[f"{tn}_tokens_est"] * a.expected_files / len(files))
if len(tok_names) > 1:
    res[f"ratio_{tok_names[0]}_over_{tok_names[1]}"] = res[f"{tok_names[0]}_tokens_est"] / res[f"{tok_names[1]}_tokens_est"]
print(json.dumps(res, indent=1))
if a.json:
    json.dump(res, open(a.json, "w"), indent=1)
