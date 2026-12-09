"""Download small QA / reasoning / eval sets into data/pretrain/eval_qa/<name>/ (resumable)."""
import os
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
os.environ.setdefault("HF_HOME", os.path.join(ROOT, "data/pretrain/.hf_home"))
from huggingface_hub import snapshot_download

SETS = [  # name, repo, revision, allow_patterns
    ("nq_open", "google-research-datasets/nq_open", "main", ["*.parquet", "README.md"]),
    ("natural_questions_pairs", "sentence-transformers/natural-questions", "main", ["*.parquet", "README.md"]),
    ("trivia_qa", "mandarjoshi/trivia_qa", "main", ["rc.nocontext/*", "rc.wikipedia.nocontext/*", "README.md"]),
    ("trivia_qa_rc_wikipedia", "mandarjoshi/trivia_qa", "main", ["rc.wikipedia/*"]),
    ("squad", "rajpurkar/squad", "main", ["*.parquet", "README.md"]),
    ("squad_v2", "rajpurkar/squad_v2", "main", ["*.parquet", "README.md"]),
    ("coqa", "stanfordnlp/coqa", "main", ["*.parquet", "README.md"]),
    ("hotpot_qa", "hotpotqa/hotpot_qa", "main", ["*.parquet", "README.md"]),
    ("boolq", "google/boolq", "main", ["*.parquet", "README.md"]),
    ("sciq", "allenai/sciq", "main", ["*.parquet", "README.md"]),
    ("gsm8k", "openai/gsm8k", "main", ["*.parquet", "README.md"]),
    ("ai2_arc", "allenai/ai2_arc", "main", ["*.parquet", "README.md"]),
    ("openbookqa", "allenai/openbookqa", "main", ["*.parquet", "README.md"]),
    ("hellaswag", "Rowan/hellaswag", "main", ["*.parquet", "README.md"]),
    ("lambada_openai", "EleutherAI/lambada_openai", "main", ["data/lambada_test_en.jsonl", "default/*", "README.md"]),
    ("winogrande", "allenai/winogrande", "main", ["winogrande_xl/*", "winogrande_debiased/*", "README.md"]),
    ("piqa", "ybisk/piqa", "refs/convert/parquet", ["*.parquet"]),
    ("mmlu", "cais/mmlu", "main", ["all/*", "auxiliary_train/*", "README.md"]),
]
fails = []
for name, repo, rev, pats in SETS:
    out = os.path.join(ROOT, "data/pretrain/eval_qa", name)
    try:
        snapshot_download(repo_id=repo, repo_type="dataset", revision=rev, allow_patterns=pats,
                          local_dir=out, max_workers=4)
        print("OK", name, flush=True)
    except Exception as e:
        print("FAIL", name, type(e).__name__, str(e)[:200], flush=True); fails.append(name)
print("DONE; failures:", fails)
