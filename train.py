import argparse
import json
import math
import os
import random
import re
import shutil
import string
import time
from collections import Counter
from pathlib import Path

import tiktoken
import torch
import torch.nn.functional as F
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from tiktoken.load import load_tiktoken_bpe

from model import ARCHS, build_model

TOKENIZER_PATH = "tokenizer.model"
MAX_LEN = 256
BATCH_SIZE = 16
GRAD_ACCUM = 4
EPOCHS = 100
LR = 3e-4
MIN_LR = 3e-5
WARMUP_STEPS = 200
WEIGHT_DECAY = 0.1
GRAD_CLIP = 1.0
LOG_EVERY = 10
EVAL_EXAMPLES = 10
EVAL_PRINT=10
EVAL_MAX_NEW_TOKENS = 128
COQA_STORY_CHARS = 500
SAVE_PATH = "llm_weights.pt"
SEED = 0

REFUSALS = [
    "I don't know.",
    "I don't have that information.",
    "I can't answer that without more information.",
]

SPECIAL_TOKENS = [
    "<|begin_of_text|>",
    "<|end_of_text|>",
    "<|reserved_special_token_0|>",
    "<|reserved_special_token_1|>",
    "<|finetune_right_pad_id|>",
    "<|step_id|>",
    "<|start_header_id|>",
    "<|end_header_id|>",
    "<|eom_id|>",
    "<|eot_id|>",
    "<|python_tag|>",
]
SPECIAL_TOKENS += [f"<|reserved_special_token_{2 + i}|>" for i in range(256 - len(SPECIAL_TOKENS))]


def build_tokenizer(path):
    ranks = load_tiktoken_bpe(path)
    return tiktoken.Encoding(
        name="llama3",
        pat_str=r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
        mergeable_ranks=ranks,
        special_tokens={t: len(ranks) + i for i, t in enumerate(SPECIAL_TOKENS)},
    )


class ChatFormat:
    def __init__(self, enc):
        self.enc = enc
        self.bos = enc.encode_single_token("<|begin_of_text|>")
        self.start_header = enc.encode_single_token("<|start_header_id|>")
        self.end_header = enc.encode_single_token("<|end_header_id|>")
        self.eot = enc.encode_single_token("<|eot_id|>")
        self.pad = enc.encode_single_token("<|finetune_right_pad_id|>")

    def header(self, role):
        return [self.start_header] + self.enc.encode_ordinary(role) + [self.end_header] + self.enc.encode_ordinary("\n\n")

    def encode_prompt(self, query):
        return [self.bos] + self.header("user") + self.enc.encode_ordinary(query) + [self.eot] + self.header("assistant")

    def encode_example(self, query, answer):
        prompt = self.encode_prompt(query)
        target = self.enc.encode_ordinary(answer) + [self.eot]
        ids = (prompt + target)[: MAX_LEN + 1]
        labels = ([-100] * len(prompt) + target)[: MAX_LEN + 1]
        return ids, labels


def collate(batch, pad_id):
    n = max(len(ids) for ids, _ in batch)
    x = torch.full((len(batch), n), pad_id, dtype=torch.long)
    y = torch.full((len(batch), n), -100, dtype=torch.long)
    for i, (ids, labels) in enumerate(batch):
        x[i, : len(ids)] = torch.tensor(ids)
        y[i, : len(labels)] = torch.tensor(labels)
    return x[:, :-1], y[:, 1:]

def gpu_stats():
    if not torch.cuda.is_available():
        return ""
    total = torch.cuda.get_device_properties(0).total_memory
    used, peak = torch.cuda.memory_allocated(), torch.cuda.max_memory_allocated()
    try:
        util = f" | util {torch.cuda.utilization()}%"  # needs pynvml: pip install nvidia-ml-py
    except Exception:
        util = ""
    return f" | mem {used / 2**30:.1f}G (peak {peak / 2**30:.1f}G) / {total / 2**30:.0f}G{util}"

def get_lr(step, total_steps):
    if step < WARMUP_STEPS:
        return LR * (step + 1) / WARMUP_STEPS
    progress = (step - WARMUP_STEPS) / max(1, total_steps - WARMUP_STEPS)
    return MIN_LR + 0.5 * (1 + math.cos(math.pi * progress)) * (LR - MIN_LR)


def normalize_answer(s):
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def f1_score(pred, gold):
    p, g = normalize_answer(pred).split(), normalize_answer(gold).split()
    n = sum((Counter(p) & Counter(g)).values())
    if n == 0:
        return 0.0
    precision, recall = n / len(p), n / len(g)
    return 2 * precision * recall / (precision + recall)


REFUSALS_NORM = {normalize_answer(r) for r in REFUSALS}


def coqa_examples(ds):
    out = []
    for ex in ds:
        story = ex["story"][:COQA_STORY_CHARS]
        for q, a in zip(ex["questions"], ex["answers"]["input_text"]):
            out.append({"query": f"{story}\n\nQuestion: {q}", "answer": a})
    return out


@torch.no_grad()
def generate(model, chat, query, device, amp, use_memory=True):
    ids = torch.tensor([chat.encode_prompt(query)], device=device)
    out = []
    for _ in range(EVAL_MAX_NEW_TOKENS):
        with amp:
            logits = model(ids, use_memory=use_memory)
        next_id = logits[0, -1].argmax().item()
        if next_id == chat.eot:
            break
        out.append(next_id)
        ids = torch.cat([ids, torch.tensor([[next_id]], device=device)], dim=1)
    return chat.enc.decode(out)


@torch.no_grad()
def evaluate(model, chat, val_examples, device, amp, use_memory=True, refusal=False):
    model.eval()
    scores, preds = [], []
    for i, ex in enumerate(val_examples):
        pred = generate(model, chat, ex["query"], device, amp, use_memory)
        preds.append(normalize_answer(pred))
        score = float(preds[-1] in REFUSALS_NORM) if refusal else f1_score(pred, ex["answer"])
        scores.append(score)
        if i < EVAL_PRINT:
            target = "<refusal>" if refusal else ex["answer"]
            print(f"  Q: {ex['query'][-120:]!r}\n  pred: {preds[-1]!r} | target: {target!r} | score {score:.2f}")
    model.train()
    return sum(scores) / len(scores), preds


def report(prefix, model, chat, nq_val, coqa_val, device, amp, unseen_val=None):
    nq_f1, _ = evaluate(model, chat, nq_val, device, amp, True)
    nq_ref, _ = evaluate(model, chat, nq_val, device, amp, False, refusal=True)
    co_mem, p_mem = evaluate(model, chat, coqa_val, device, amp, True)
    co_no, p_no = evaluate(model, chat, coqa_val, device, amp, False)
    agree = sum(a == b for a, b in zip(p_mem, p_no)) / len(p_mem)
    metrics = {"nq_f1_mem": nq_f1, "nq_refusal_nomem": nq_ref, "coqa_f1_mem": co_mem, "coqa_f1_nomem": co_no, "coqa_agree": agree}
    extra = ""
    if unseen_val:  # fourth-pass runs: refusal on never-trained (oracle) questions with memory ON
        metrics["unseen_refusal_mem"], _ = evaluate(model, chat, unseen_val, device, amp, True, refusal=True)
        extra = f" | unseen TQA refusal (memory): {metrics['unseen_refusal_mem']:.3f}"
    print(
        f"{prefix} NQ F1 (memory): {nq_f1:.3f} | NQ refusal (no memory): {nq_ref:.3f} | "
        f"CoQA F1 memory/no memory: {co_mem:.3f}/{co_no:.3f} | CoQA agreement: {agree:.3f}{extra}"
    )
    return metrics


def parse_args():
    p = argparse.ArgumentParser(description="Three-pass memory/refusal training. Defaults reproduce the original script.")
    p.add_argument("--arch", default="pkm_replace", choices=ARCHS)
    p.add_argument("--n_facts", type=int, default=0, help="NQ facts to train on (0 = all, -1 = none: TriviaQA-only run)")
    p.add_argument("--holdout", type=int, default=0, help="NQ facts reserved as a never-trained oracle split")
    p.add_argument("--n_trivia", type=int, default=0, help="TriviaQA (rc.nocontext train) short-answer facts to train on (0 = none)")
    p.add_argument("--trivia_holdout", type=int, default=0, help="TriviaQA facts reserved as a never-trained oracle split")
    p.add_argument("--n_negative", type=int, default=0,
                   help="TriviaQA train questions, disjoint from the trained and oracle slices, for a fourth pass: memory ON -> refusal (0 = the original three passes)")
    p.add_argument("--epochs", type=int, default=EPOCHS)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--out", default=".", help="run directory for checkpoints, split.json and log.jsonl")
    p.add_argument("--eval_examples", type=int, default=EVAL_EXAMPLES)
    p.add_argument("--report_every", type=int, default=1, help="run the generation report every N epochs")
    p.add_argument("--max_steps", type=int, default=0, help="stop after this many optimizer steps (smoke tests)")
    p.add_argument("--max_hours", type=float, default=0, help="checkpoint and exit cleanly before this wall time")
    p.add_argument("--cfg", default="", help="model config overrides, e.g. mem_keys=448,mem_topk=32")
    return p.parse_args()


def parse_cfg(spec):
    out = {}
    for item in filter(None, spec.split(",")):
        k, v = item.split("=")
        if v.lower() in ("true", "false"):
            out[k] = v.lower() == "true"
            continue
        try:
            out[k] = int(v)
        except ValueError:
            try:
                out[k] = float(v)
            except ValueError:
                out[k] = v  # string option, e.g. late_kind=attn
    return out


def make_split(n_total, n_facts, holdout, seed, n_negative=0):
    idx = list(range(n_total))
    random.Random(seed).shuffle(idx)
    oracle = idx[:holdout]
    if n_facts < 0:  # no trained facts from this source (e.g. --n_facts -1 for a TriviaQA-only run); oracle kept
        trained = []
    else:
        trained = idx[holdout:] if n_facts == 0 else idx[holdout : holdout + n_facts]
    rest = holdout + len(trained)  # negative-query slice: after the oracle and trained slices, disjoint from both
    return {"oracle": oracle, "trained": trained, "negative": idx[rest : rest + n_negative]}


def trivia_examples(ds, indices):
    """TriviaQA rc.nocontext rows as {query, answer, aliases}; the canonical answer is the training target."""
    out = []
    for i in indices:
        ex = ds[i]
        out.append({"query": ex["question"], "answer": ex["answer"]["value"], "aliases": ex["answer"]["normalized_aliases"]})
    return out


def load_data(chat, args):
    """Returns the training examples and the fixed evaluation subsets, as the original script built them.
    Each training example is (fact encoding, refusal encoding, source) with source "nq" or "tqa"."""
    train_ds = load_dataset("sentence-transformers/natural-questions", split="train")
    split = make_split(len(train_ds), args.n_facts, args.holdout, args.seed)
    trained = [train_ds[i] for i in split["trained"]]
    examples = [
        (chat.encode_example(ex["query"], ex["answer"]), chat.encode_example(ex["query"], random.choice(REFUSALS)), "nq")
        for ex in trained
    ]
    val_examples = trained[: args.eval_examples]

    split["trivia_trained"], split["trivia_oracle"], split["trivia_negative"] = [], [], []
    neg_examples, unseen_val = [], []
    if args.n_trivia or args.trivia_holdout:
        tqa = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="train")
        tsplit = make_split(len(tqa), args.n_trivia, args.trivia_holdout, args.seed + 1, args.n_negative)
        split["trivia_trained"], split["trivia_oracle"], split["trivia_negative"] = tsplit["trained"], tsplit["oracle"], tsplit["negative"]
        trivia = trivia_examples(tqa, tsplit["trained"])
        examples += [
            (chat.encode_example(ex["query"], ex["answer"]), chat.encode_example(ex["query"], random.choice(REFUSALS)), "tqa")
            for ex in trivia
        ]
        half = max(1, args.eval_examples // 2)
        val_examples = trained[:half] + trivia[:half]
        if tsplit["negative"]:  # fourth pass: never-stored questions with memory on -> refusal; train-time monitor on oracle questions
            neg_examples = [chat.encode_example(ex["query"], random.choice(REFUSALS)) for ex in trivia_examples(tqa, tsplit["negative"])]
            unseen_val = trivia_examples(tqa, tsplit["oracle"][:args.eval_examples])

    coqa_train = coqa_examples(load_dataset("stanfordnlp/coqa", split="train"))
    logic_examples = [chat.encode_example(ex["query"], ex["answer"]) for ex in coqa_train]
    coqa_val = coqa_examples(load_dataset("stanfordnlp/coqa", split="validation"))[: args.eval_examples]
    return split, examples, val_examples, logic_examples, coqa_val, neg_examples, unseen_val


def main():
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = True
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if not Path(TOKENIZER_PATH).exists():
        downloaded = hf_hub_download("meta-llama/Llama-3.2-1B", "original/tokenizer.model")
        shutil.copy(downloaded, TOKENIZER_PATH)

    chat = ChatFormat(build_tokenizer(TOKENIZER_PATH))
    split, examples, val_examples, logic_examples, coqa_val, neg_examples, unseen_val = load_data(chat, args)
    (out / "split.json").write_text(json.dumps({"args": vars(args), **split}))
    print(
        f"arch {args.arch} | trained facts {len(examples)} (nq {len(split['trained'])}, tqa {len(split['trivia_trained'])}) "
        f"| oracle nq {len(split['oracle'])} tqa {len(split['trivia_oracle'])} | coqa {len(logic_examples)}"
        + (f" | negative tqa {len(neg_examples)} (fourth pass, memory on -> refusal)" if neg_examples else "")
    )

    cfg_over = parse_cfg(args.cfg)
    model = build_model(args.arch, **cfg_over).to(device)
    counts = model.param_counts()
    print(f"parameters: {counts['total']:,} (embedding {counts['embedding']:,} | base {counts['base']:,} | memory {counts['memory']:,})")

    # Optional larger learning rate for the memory parameters (`--cfg mem_lr_mult=10`; add
    # `mem_lr_values_only=1` to scale only the value tables). Sparse memory values receive few consistent
    # updates each, which is why product-key memories are usually trained with a separate, faster optimiser
    # for the values (cf. Lample et al. 2019). With the default 1.0 the optimiser is exactly the original
    # two-group AdamW, so existing checkpoints resume unchanged.
    mem_lr_mult = float(cfg_over.get("mem_lr_mult", 1.0))
    if mem_lr_mult != 1.0 and cfg_over.get("mem_lr_values_only", 0):
        mem_ids = {id(getattr(m, "values").weight) for m in model.memory_modules() if hasattr(m, "values")}
    elif mem_lr_mult != 1.0:
        mem_ids = {id(p) for p in model.memory_parameters()}
    else:
        mem_ids = set()
    groups = []
    for params, wd in (([p for p in model.parameters() if p.dim() >= 2], WEIGHT_DECAY), ([p for p in model.parameters() if p.dim() < 2], 0.0)):
        groups.append({"params": [p for p in params if id(p) not in mem_ids], "weight_decay": wd, "lr_mult": 1.0})
        mem_params = [p for p in params if id(p) in mem_ids]
        if mem_params:
            groups.append({"params": mem_params, "weight_decay": wd, "lr_mult": mem_lr_mult})
    if mem_lr_mult != 1.0:
        print(f"memory parameters use lr x{mem_lr_mult:g} ({sum(p.numel() for g in groups if g['lr_mult'] != 1.0 for p in g['params']):,} params)")
    opt = torch.optim.AdamW(groups, lr=LR, betas=(0.9, 0.95))
    # Diagnostic: weight of the refusal pass in the loss (`--cfg refuse_weight=0` switches it off). Default 1.0.
    refuse_weight = float(cfg_over.get("refuse_weight", 1.0))
    if refuse_weight != 1.0:
        print(f"refusal pass weight {refuse_weight:g}")
    # Fourth pass (`--n_negative`): never-stored questions with memory ON -> refusal. It is added on top of the three
    # original passes with weight `neg_weight` (`--cfg neg_weight=...`, default 1.0); the three original passes keep their
    # 1/3 share of the loss, so a fourth-pass run differs from its control only by the extra term.
    neg_weight = float(cfg_over.get("neg_weight", 1.0))

    steps_per_epoch = len(examples) // (BATCH_SIZE * GRAD_ACCUM)
    total_steps = steps_per_epoch * args.epochs
    amp = torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == "cuda")

    step, start_epoch = 0, 0
    ckpt_path = out / "ckpt.pt"
    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["opt"])
        step, start_epoch = ckpt["step"], ckpt["epoch"] + 1
        print(f"resumed from {ckpt_path} at epoch {start_epoch} step {step}")
    else:
        report("before training:", model, chat, val_examples, coqa_val, device, amp, unseen_val)

    log = open(out / "log.jsonl", "a")
    t0 = time.time()
    tokens_seen = 0
    model.train()
    for epoch in range(start_epoch, args.epochs):
        random.shuffle(examples)
        examples.sort(key=lambda e: e[2])  # stable: batches stay source-pure, so short TriviaQA batches stay cheap
        batches = [examples[i * BATCH_SIZE : (i + 1) * BATCH_SIZE] for i in range(steps_per_epoch * GRAD_ACCUM)]
        random.shuffle(batches)
        for s in range(steps_per_epoch):
            for g in opt.param_groups:
                g["lr"] = get_lr(step, total_steps) * g.get("lr_mult", 1.0)

            loss_sum = 0.0
            pass_loss = {"fact_on": 0.0, "refuse_off": 0.0, "coqa": 0.0}
            if neg_examples:
                pass_loss["neg_on"] = 0.0
            for a in range(GRAD_ACCUM):
                batch = batches[s * GRAD_ACCUM + a]
                passes = [
                    ("fact_on", [b[0] for b in batch], True),
                    ("refuse_off", [b[1] for b in batch], False),
                    ("coqa", random.sample(logic_examples, BATCH_SIZE), random.random() < 0.5),
                ]
                scale = GRAD_ACCUM * len(passes)  # fixed by the three original passes; the negative pass is extra
                if neg_examples:
                    passes.append(("neg_on", random.sample(neg_examples, BATCH_SIZE), True))
                for name, pass_batch, use_memory in passes:
                    x, y = collate(pass_batch, chat.pad)
                    x, y = x.to(device), y.to(device)
                    tokens_seen += x.numel()
                    with amp:
                        logits = model(x, use_memory=use_memory, fact_pass=(name in ("fact_on", "neg_on")))  # routed designs: memory-only gradient on both memory-on fact passes
                    loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), y.reshape(-1), ignore_index=-100)
                    weight = refuse_weight if name == "refuse_off" else neg_weight if name == "neg_on" else 1.0
                    if weight:
                        (loss * weight / scale if weight != 1.0 else loss / scale).backward()
                    loss_sum += loss.item() / scale
                    pass_loss[name] += loss.item() / GRAD_ACCUM

            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1

            if step % LOG_EVERY == 0:
                elapsed = time.time() - t0
                print(
                    f"epoch {epoch} step {step}/{total_steps} loss {loss_sum:.4f} "
                    f"(fact {pass_loss['fact_on']:.3f} refuse {pass_loss['refuse_off']:.3f} coqa {pass_loss['coqa']:.3f}"
                    + (f" neg {pass_loss['neg_on']:.3f}" if neg_examples else "") + ") "
                    f"lr {get_lr(step, total_steps):.2e} | {tokens_seen / elapsed:,.0f} tok/s{gpu_stats()}",
                    flush=True,
                )
                log.write(json.dumps({"epoch": epoch, "step": step, "loss": loss_sum, **pass_loss, "lr": get_lr(step, total_steps), "elapsed": elapsed}) + "\n")
                log.flush()

            out_of_time = args.max_hours and (time.time() - t0) > args.max_hours * 3600
            if (args.max_steps and step >= args.max_steps) or out_of_time:
                break

        if (epoch + 1) % args.report_every == 0 or epoch + 1 == args.epochs:
            metrics = report(f"epoch {epoch}", model, chat, val_examples, coqa_val, device, amp, unseen_val)
            log.write(json.dumps({"epoch": epoch, "step": step, "report": metrics}) + "\n")
            log.flush()
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "epoch": epoch, "arch": args.arch}, ckpt_path)
        if (args.max_steps and step >= args.max_steps) or out_of_time:
            print(f"stopping early at step {step} (max_steps/max_hours); checkpoint saved, rerun to resume")
            break

    torch.save(model.state_dict(), out / SAVE_PATH)
    print(f"saved {out / SAVE_PATH} | {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
