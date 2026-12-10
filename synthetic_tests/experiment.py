"""Train and evaluate the existing model.

Copied from origin/adi (synthetic_tests, commit 034d1e1) and adapted to run every architecture of this
branch: --arch selects model.py architectures (build_config), the fact pass sets fact_pass=True so that
`latemem_route` routes its gradient as in train.py, memory modules come from model.memory_modules(), and
retrieval consistency reads each module's last_idx. With the defaults (--arch pkm_replace) it is Adi's
experiment unchanged in substance."""

import argparse
import csv
import json
import random
from contextlib import contextmanager
from pathlib import Path

import torch
import torch.nn.functional as F

from model import ARCHS, Llama3Model, build_config
from .data import Tokenizer, make_data, serialize


PRESETS = {
    "pilot": dict(entities=128, reasoning_count=1000, steps=1200, edit_steps=200,
                  batch=32, emb_dim=128, n_layers=4, n_heads=4, n_kv_groups=2,
                  hidden_dim=256, mem_layers=[1, 3], mem_keys=32, mem_key_dim=32,
                  mem_heads=2, mem_topk=8),
    "full": dict(entities=336, reasoning_count=1400, steps=4000, edit_steps=500,
                 batch=32, emb_dim=256, n_layers=6, n_heads=8, n_kv_groups=4,
                 hidden_dim=512, mem_layers=[1, 3, 5], mem_keys=64, mem_key_dim=64,
                 mem_heads=4, mem_topk=8),
}


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def batchify(examples, tokenizer, device, refusal=False):
    sequences = [tokenizer.encode(ex.question) for ex in examples]
    lengths = torch.tensor([len(s) - 1 for s in sequences], device=device)
    width = max(map(len, sequences))
    tokens = torch.tensor([s + [tokenizer.pad] * (width - len(s)) for s in sequences],
                          device=device)
    targets = torch.tensor([tokenizer.refusal if refusal else tokenizer.ids[ex.answer]
                            for ex in examples], device=device)
    return tokens, lengths, targets


def answer_logits(model, tokens, lengths, memory, fact_pass=False):
    logits = model(tokens, use_memory=memory, fact_pass=fact_pass)
    return logits[torch.arange(tokens.size(0), device=tokens.device), lengths]


def loss_for(model, examples, tokenizer, device, memory, refusal=False, fact_pass=False):
    tokens, lengths, targets = batchify(examples, tokenizer, device, refusal)
    return F.cross_entropy(answer_logits(model, tokens, lengths, memory, fact_pass).float(), targets)


def sample(rng, examples, size):
    return rng.choices(examples, k=size)


def train(model, data, tokenizer, device, settings, variant, seed, output, name=None):
    name = name or variant
    rng = random.Random(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["lr"])
    batch = settings["batch"]
    steps = settings["steps"]
    weight = settings["refusal_weight"] if variant == "proposed" else 0.0
    model.train()
    with output.open("w") as log:
        for step in range(1, steps + 1):
            facts = sample(rng, data["facts"], batch)
            reasoning = sample(rng, data["reasoning_train"], batch)
            memory = rng.random() < 0.5
            optimizer.zero_grad(set_to_none=True)
            losses = {}
            # (pass, examples, memory on, refusal target, weight, fact pass): the fact pass is the memory-on pass
            # over fact targets, which `latemem_route` routes (fact_pass=True); other architectures ignore the flag
            passes = [("fact", facts, True, False, 1.0, True),
                      ("reasoning", reasoning, memory, False, 1.0, False)]
            if weight:
                passes.append(("refusal", facts, False, True, weight, False))
            for pname, examples, enabled, refusal, scale, fact_pass in passes:
                loss = loss_for(model, examples, tokenizer, device, enabled, refusal, fact_pass)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite loss at step {step}: {pname}")
                (loss * scale / (2 + weight)).backward()
                losses[pname] = loss.item()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            if step == 1 or step % settings["log_every"] == 0 or step == steps:
                record = dict(step=step, **losses)
                log.write(json.dumps(record) + "\n")
                log.flush()
                print(f"{name}: {record}", flush=True)


@torch.no_grad()
def evaluate(model, examples, tokenizer, device, memory, batch):
    model.eval()
    correct = refusals = 0
    for start in range(0, len(examples), batch):
        tokens, lengths, targets = batchify(examples[start:start + batch], tokenizer, device)
        pred = answer_logits(model, tokens, lengths, memory).argmax(-1)
        correct += (pred == targets).sum().item()
        refusals += (pred == tokenizer.refusal).sum().item()
    n = len(examples)
    return dict(n=n, accuracy=correct / n if n else None,
                refusal_rate=refusals / n if n else None)


def memory_modules(model):
    """Every memory module of the architecture (all keep `values`, `last_idx`, `last_w`)."""
    return model.memory_modules()


@contextmanager
def intervene(model, kind, seed):
    """Change only value tables, then restore them exactly."""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    saved = []
    try:
        with torch.no_grad():
            for module in memory_modules(model):
                weight = module.values.weight
                original = weight.detach().clone()
                saved.append((weight, original))
                if kind == "zero":
                    weight.zero_()
                elif kind == "shuffle":
                    perm = torch.randperm(weight.size(0), generator=generator).to(weight.device)
                    weight.copy_(original[perm])
                else:
                    raise ValueError(kind)
        yield
    finally:
        with torch.no_grad():
            for weight, original in saved:
                weight.copy_(original)


@torch.no_grad()
def retrieval_consistency(model, data, tokenizer, device, batch):
    """Compare retrieved slots at the answer position across paraphrases."""
    model.eval()
    modules = memory_modules(model)
    if not modules:
        return None
    by_id = {ex.fact_id: ex for ex in data["facts"]}
    pairs = [(by_id[ex.fact_id], ex) for ex in data["paraphrases"]]
    if not pairs:
        return None

    def capture(examples):
        tokens, lengths, _ = batchify(examples, tokenizer, device)
        model(tokens, use_memory=True)
        rows = torch.arange(tokens.size(0), device=device)
        captured = []
        for module in modules:
            idx = module.last_idx
            if idx is None:
                continue
            captured.append(idx[rows, lengths].reshape(tokens.size(0), -1).cpu().tolist())
        return [list(map(set, layer)) for layer in captured]

    same, different = [], []
    def jaccard(a, b):
        return len(a & b) / len(a | b) if a or b else 0.0

    # Rotate the held-out facts globally for an unrelated-question control.
    for start in range(0, len(pairs), batch):
        chunk = pairs[start:start + batch]
        left = capture([a for a, _ in chunk])
        right = capture([b for _, b in chunk])
        other = capture([pairs[(start + i + 1) % len(pairs)][1] for i in range(len(chunk))])
        for l, r, o in zip(left, right, other):
            same.extend(jaccard(a, b) for a, b in zip(l, r))
            different.extend(jaccard(a, b) for a, b in zip(l, o))
    return dict(pairs=len(pairs), layers=len(modules),
                same_fact_jaccard=sum(same) / len(same),
                different_fact_jaccard=sum(different) / len(different))


def run_edit(model, examples, tokenizer, device, settings, seed):
    """Update memory value embeddings only; all other weights are frozen."""
    rng = random.Random(seed)
    original_flags = [p.requires_grad for p in model.parameters()]
    values = [module.values.weight for module in memory_modules(model)]
    for p in model.parameters():
        p.requires_grad_(False)
    for p in values:
        p.requires_grad_(True)
    try:
        optimizer = torch.optim.AdamW(values, lr=settings["edit_lr"], weight_decay=0.0)
        model.train()
        for _ in range(settings["edit_steps"]):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_for(model, sample(rng, examples, settings["batch"]), tokenizer, device, True)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite edit loss")
            loss.backward()
            optimizer.step()
    finally:
        for p, flag in zip(model.parameters(), original_flags):
            p.requires_grad_(flag)


def evaluate_suite(model, data, tokenizer, device, settings, variant, out, skip_edits, name=None):
    name_ = name or variant
    rows = []
    def measure(stage, names, memory=True):
        for name in names:
            result = evaluate(model, data[name], tokenizer, device, memory, settings["batch"])
            row = dict(model=name_, stage=stage, dataset=name, memory=memory, **result)
            rows.append(row)
            print(row, flush=True)

    names = ["facts", "paraphrases", "reasoning_test", "unknown", "new_test", "edit_test", "old_edit_test", "retention"]
    measure("initial", names)
    if memory_modules(model):
        measure("initial", names, False)
        for kind in ("zero", "shuffle"):
            with intervene(model, kind, settings["seed"]):
                measure(kind, ["paraphrases", "reasoning_test"])
        write_json(out / "retrieval.json", retrieval_consistency(model, data, tokenizer, device, settings["batch"]))
        if not skip_edits:
            # Run new-knowledge and changed-knowledge interventions independently.
            original = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            for stage, training_name in [("new_knowledge", "new_facts"), ("changed_knowledge", "edits")]:
                model.load_state_dict(original)
                run_edit(model, data[training_name], tokenizer, device, settings, settings["seed"])
                measure(stage, ["new_test", "edit_test", "old_edit_test", "retention", "paraphrases", "reasoning_test", "unknown"])
                measure(stage, ["new_test", "edit_test", "old_edit_test", "retention", "reasoning_test"], False)
                torch.save(model.state_dict(), out / f"{stage}.pt")
            model.load_state_dict(original)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=PRESETS, default="pilot")
    parser.add_argument("--models", nargs="+", choices=["proposed", "pkm", "standard"], default=["proposed", "pkm", "standard"],
                        help="objective: proposed = fact + reasoning + refusal passes, pkm = no refusal pass, standard = no memory")
    parser.add_argument("--arch", nargs="+", choices=ARCHS, default=["pkm_replace"],
                        help="model.py architectures to run (standard is always the memory-free `vanilla` and runs once)")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--edit-steps", type=int)
    parser.add_argument("--batch", type=int)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--edit-lr", type=float, default=0.003)
    parser.add_argument("--refusal-weight", type=float, default=1.0)
    parser.add_argument("--out", type=Path, default=Path("runs/synthetic"))
    parser.add_argument("--skip-edits", action="store_true")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    settings = dict(PRESETS[args.preset])
    for name in ("steps", "edit_steps", "batch"):
        value = getattr(args, name)
        if value is not None:
            settings[name] = value
    settings.update(seed=args.seed, lr=args.lr, edit_lr=args.edit_lr,
                    refusal_weight=args.refusal_weight, log_every=max(1, settings["steps"] // 20))
    if min(settings["steps"], settings["edit_steps"], settings["batch"], args.threads) < 1 or min(args.lr, args.edit_lr) <= 0 or args.refusal_weight < 0:
        parser.error("Steps, batch, threads and learning rates must be positive; refusal weight must be nonnegative.")
    if len(set(args.models)) != len(args.models):
        parser.error("Model variants must not be repeated.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(args.threads)
    args.out.mkdir(parents=True, exist_ok=False)
    data = make_data(args.seed, settings["entities"], settings["reasoning_count"])
    tokenizer = Tokenizer.create(settings["entities"])
    write_json(args.out / "dataset.json", serialize(data))
    write_json(args.out / "vocabulary.json", tokenizer.words)
    write_json(args.out / "settings.json", dict(settings, device=str(device), models=args.models, preset=args.preset, skip_edits=args.skip_edits))
    print("Dataset sizes:", {k: len(v) for k, v in data.items()}, flush=True)
    all_rows = []
    jobs = []
    for arch in args.arch:
        for variant in args.models:
            if variant == "standard":
                if arch == args.arch[0]:
                    jobs.append(("vanilla", variant, "vanilla-standard"))
                continue
            jobs.append((arch, variant, f"{arch}-{variant}"))
    for arch, variant, name in jobs:
        torch.manual_seed(args.seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(args.seed)
        cfg = build_config(arch)
        cfg.update({k: v for k, v in settings.items() if k in cfg})
        # the other memory designs read their slot counts from separate keys: give them the same budget
        cfg.update(hier_clusters=settings["mem_keys"], hier_slots=settings["mem_keys"], hier_topc=2,
                   attn_mem_slots=settings["mem_keys"] ** 2)
        cfg.update(vocab_size=len(tokenizer.words), context_length=64)
        if variant == "standard":
            cfg["mem_layers"] = []
        out = args.out / name
        out.mkdir()
        model = Llama3Model(cfg).to(device)
        write_json(out / "config.json", dict(cfg, parameters=sum(p.numel() for p in model.parameters()), arch=arch, objective=variant))
        print(f"== {name}: {sum(p.numel() for p in model.parameters()):,} parameters", flush=True)
        train(model, data, tokenizer, device, settings, variant, args.seed, out / "training.jsonl", name)
        torch.save(model.state_dict(), out / "model.pt")
        rows = evaluate_suite(model, data, tokenizer, device, settings, variant, out, args.skip_edits, name)
        write_json(out / "metrics.json", rows)
        all_rows.extend(rows)
        del model
    with (args.out / "metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"Results saved to {args.out}", flush=True)
