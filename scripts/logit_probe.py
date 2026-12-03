"""How big is the logit-path memory's contribution? For trained TriviaQA prompts, at the first answer
position: base logits W·h vs memory logits W·mem (memory on), the refusal margin and the gold token.
Usage: python scripts/logit_probe.py <run_dir> [n=32]"""
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from datasets import load_dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import evals as E  # noqa: E402
import train as T  # noqa: E402
from model import build_model  # noqa: E402

run = Path(sys.argv[1]); n = int(sys.argv[2]) if len(sys.argv) > 2 else 32
split = json.loads((run / "split.json").read_text()); arch = split["args"]["arch"]
chat = T.ChatFormat(T.build_tokenizer(T.TOKENIZER_PATH))
model = build_model(arch, **T.parse_cfg(split["args"].get("cfg", "")))
ck = torch.load(run / "ckpt.pt", map_location="cpu", mmap=True, weights_only=False)
model.load_state_dict(ck["model"]); model.eval()
print(f"{run}: arch {arch} epoch {ck.get('epoch')} step {ck.get('step')} cfg {split['args'].get('cfg')}")
tqa = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="train")
exs = T.trivia_examples(tqa, split["trivia_trained"][:n])
ref_ids = set(E.refusal_first_tokens(chat))
W = model.lm_head.weight
stats = {"base_max": [], "base_gold": [], "base_ref": [], "mem_gold": [], "mem_max": [], "mem_min": [], "mem_norm": [], "h_norm": [], "gold_rank_on": [], "gold_rank_off": []}
with torch.no_grad():
    for ex in exs:
        enc = chat.encode_example(ex["query"], ex["answer"])
        x, y = T.collate([enc], chat.pad)
        first = int((y[0] != -100).nonzero()[0]); gold = int(y[0, first])
        # replicate the forward up to the final norm, then split base / memory contributions
        tokens = x
        xx = model.embed_tokens(tokens); h0 = None
        cos, sin = model.cos[: tokens.shape[1]], model.sin[: tokens.shape[1]]
        q_in = None
        for i, layer in enumerate(model.layers):
            xx = layer(xx, cos, sin, True, h0)
            if model.late_query_layer is not None and i == model.late_query_layer:
                q_in = model.late_q_norm(xx)
        h = model.norm(xx)
        mem = model.late_memory(h if q_in is None else q_in, None, gate_in=h)
        base = F.linear(h[0, first], W); ml = F.linear(mem[0, first], W)
        stats["base_max"].append(base.max().item()); stats["base_gold"].append(base[gold].item())
        stats["base_ref"].append(max(base[i].item() for i in ref_ids))
        stats["mem_gold"].append(ml[gold].item()); stats["mem_max"].append(ml.max().item()); stats["mem_min"].append(ml.min().item())
        stats["mem_norm"].append(mem[0, first].norm().item()); stats["h_norm"].append(h[0, first].norm().item())
        stats["gold_rank_on"].append(int(((base + ml) > (base + ml)[gold]).sum())); stats["gold_rank_off"].append(int((base > base[gold]).sum()))
for k, v in stats.items():
    print(f"  {k:14s} mean {sum(v)/len(v):8.3f}  min {min(v):8.3f}  max {max(v):8.3f}")
print(f"  gold is top-1 with memory: {sum(r == 0 for r in stats['gold_rank_on'])}/{n}; without: {sum(r == 0 for r in stats['gold_rank_off'])}/{n}")
