"""Shared readers and tokenizer config for the pretraining corpora (parquet or jsonl.zst).

Tokenizer : SmolLM2's 49,152-vocab BPE. It fits uint16, and
<|endoftext|> = id 0 is its BOS/EOS/UNK. Pass --tokenizer gpt2 to the scripts for the old GPT-2 BPE.
"""
import hashlib, io, json, subprocess
import numpy as np
import pyarrow.parquet as pq

# alias -> (HF repo, pinned revision, document separator token)
TOKENIZERS = {
    "smollm2": ("HuggingFaceTB/SmolLM2-135M", "93efa2f097d58c2a74874c7e644dbc9b0cee75a2", "<|endoftext|>"),
    "gpt2": ("gpt2-large", None, "<|endoftext|>"),  # same BPE as gpt2; present in the local HF cache
}
DEFAULT_TOKENIZER = "smollm2"
GPT2_TOKENIZER = "gpt2"  # backwards-compatible name

# SYNTH (PleIAs/SYNTH) has no single text column: a training document is query + reasoning + answer.
# column "synth" = all languages, "synth:en" = English rows only (~80 %).
SYNTH_FIELDS = ("query", "synthetic_reasoning", "synthetic_answer")


def synth_doc(query, reasoning, answer):
    return f"{query}\n\n{reasoning}\n\n{answer}"


def iter_records(path, column="text", id_column=None, batch_size=2048):
    """Yield (id_or_None, text) from a .parquet or .jsonl.zst file."""
    lang = None
    if column.startswith("synth"):
        lang = column.split(":", 1)[1] if ":" in column else None
        cols = list(SYNTH_FIELDS) + (["language"] if lang else [])
    else:
        cols = [column]
    if id_column:
        cols.append(id_column)
    if path.endswith(".parquet"):
        pf = pq.ParquetFile(path)
        for b in pf.iter_batches(batch_size=batch_size, columns=cols):
            d = b.to_pydict()
            n = b.num_rows
            ids = d[id_column] if id_column else [None] * n
            if column.startswith("synth"):
                for i in range(n):
                    if lang and d["language"][i] != lang:
                        continue
                    yield ids[i], synth_doc(*(d[c][i] or "" for c in SYNTH_FIELDS))
            else:
                yield from zip(ids, d[column])
    elif path.endswith(".jsonl.zst"):
        p = subprocess.Popen(["zstd", "-dc", path], stdout=subprocess.PIPE)
        for line in io.TextIOWrapper(p.stdout, encoding="utf-8"):
            r = json.loads(line)
            yield (r.get(id_column) if id_column else None), r[column]
        p.wait()
    else:
        raise ValueError(path)


def iter_texts(path, column="text", batch_size=2048):
    """Yield document strings from a .parquet or .jsonl.zst file."""
    for _, t in iter_records(path, column, None, batch_size):
        yield t


def resolve_tokenizer(name=DEFAULT_TOKENIZER):
    """alias or HF repo id -> (repo, revision, doc separator token)"""
    return TOKENIZERS.get(name, (name, None, "<|endoftext|>"))


def load_tokenizer(name=DEFAULT_TOKENIZER):
    from tokenizers import Tokenizer
    from huggingface_hub import hf_hub_download
    repo, rev, _ = resolve_tokenizer(name)
    return Tokenizer.from_file(hf_hub_download(repo, "tokenizer.json", revision=rev))


def eos_id(tok, name=DEFAULT_TOKENIZER):
    i = tok.token_to_id(resolve_tokenizer(name)[2])
    assert i is not None, name
    return i


def special_ids(tok):
    """ids of added special tokens (SmolLM2: 0-16). A literal '<|endoftext|>' in web text encodes to
    one of these; tokenize_corpus drops them from document bodies so only real boundaries remain."""
    return np.array(sorted(i for i, t in tok.get_added_tokens_decoder().items() if t.special), dtype=np.int64)


def hash_ids(ids):
    """Doc ids (strings) -> uint64 hashes (blake2b-64). Collision odds for 1e8 ids are ~3e-4 total."""
    return np.fromiter((int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), "little")
                        for s in ids), dtype=np.uint64, count=len(ids))
