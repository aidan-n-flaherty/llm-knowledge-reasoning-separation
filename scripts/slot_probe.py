"""Slot-usage probe on a training checkpoint (CPU-capable): do different facts read different memory slots?
Usage: python scripts/slot_probe.py <run_dir> [n_facts=64]   (uses ckpt.pt, the model state only)"""
import json
import sys
from pathlib import Path

import torch
from datasets import load_dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # project root: evals.py, train.py, model.py
import evals as E  # noqa: E402
import train as T
from model import build_model

run = Path(sys.argv[1])
n = int(sys.argv[2]) if len(sys.argv) > 2 else 64
split = json.loads((run / "split.json").read_text())
arch = split["args"]["arch"]
device = "cuda" if torch.cuda.is_available() else "cpu"
amp = torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == "cuda")
chat = T.ChatFormat(T.build_tokenizer(T.TOKENIZER_PATH))
model = build_model(arch, **T.parse_cfg(split["args"].get("cfg", ""))).to(device)
ck = torch.load(run / "ckpt.pt", map_location=device, mmap=True, weights_only=False)
model.load_state_dict(ck["model"])
model.eval()
print(f"{run}: arch {arch} epoch {ck.get('epoch')} step {ck.get('step')}")
nq = load_dataset("sentence-transformers/natural-questions", split="train")
facts = [nq[i] for i in split["trained"][:n]]
coqa = T.coqa_examples(load_dataset("stanfordnlp/coqa", split="validation"))[:n]
for name, s in zip(("nq",), (E.slot_usage(model, chat, facts, coqa, device, amp, bs=8),)):
    print(name, json.dumps(s, default=str)[:600])
if split.get("trivia_trained"):
    tqa = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="train")
    tfacts = T.trivia_examples(tqa, split["trivia_trained"][:n])
    print("tqa", json.dumps(E.slot_usage(model, chat, tfacts, coqa[:8], device, amp, bs=8), default=str)[:600])
