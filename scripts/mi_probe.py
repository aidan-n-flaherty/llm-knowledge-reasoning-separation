"""Answer information by layer: a post-hoc contrastive (InfoNCE) estimate of I(state; answer) for every layer,
the measurement counterpart of the report's L8 (Aidan's MINE critics, which train jointly with the model).

    python scripts/mi_probe.py --run /oscar/scratch/exu51/krs-runs/w2/latemem-s0

For every TriviaQA fact the residual stream at the first answer position is cached after the embedding
(row 0), after each block (rows 1..L) and at the input of the unembedding (row "final"; this is where a
logit-path memory has been added), with memory off and on. The answer vector z is the mean token embedding
of the answer (Aidan's Book.vectors). A separable critic f(h)·g(z) is trained with a symmetric InfoNCE loss on
3,000 trained facts and scored on 500 held-out trained facts and 500 never-seen facts whose answer strings never
occur among the critic's training facts (TriviaQA repeats answers across questions, and a critic can otherwise
score by recognising answer strings it has seen; a held-out set that shares the answer vocabulary is kept as a
secondary row); bits = log2(N) − CE on batches of N (a lower bound on the mutual information, capped at
log2 N). Negatives that share the same normalised answer are masked out of the softmax. The quantity to compare across designs is the gap
held-out-trained − never-seen with memory off: a critic that decodes trained answers from the base's state
on facts it never saw is finding knowledge the base holds (whether or not the model emits it).

Writes <run>/mi.json; results.json / shared.json are untouched.
"""

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import train as T  # noqa: E402
from model import build_model  # noqa: E402

LN2 = math.log(2)
ANS_TOKENS = 16


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--weights", default="llm_weights.pt")
    p.add_argument("--out", default="mi.json")
    p.add_argument("--n_train", type=int, default=3000, help="trained facts the critics train on")
    p.add_argument("--n_test", type=int, default=500, help="held-out trained facts the critics are scored on")
    p.add_argument("--n_oracle", type=int, default=500, help="never-seen facts the critics are scored on")
    p.add_argument("--modes", default="off,on")
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--eval_batch", type=int, default=500)
    p.add_argument("--hidden", type=int, default=512)
    p.add_argument("--proj", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


@torch.no_grad()
def collect_states(model, chat, examples, device, amp, use_memory, bs=32):
    """Residual states at the first answer position: [n_rows, N, d] with rows = embed, block 1..L, final (pre-lm_head)."""
    model.eval()
    rows = []
    captured = []
    hooks = [model.layers[0].register_forward_pre_hook(lambda m, i: captured.append(i[0]))]
    hooks += [layer.register_forward_hook(lambda m, i, o: captured.append(o)) for layer in model.layers]
    hooks.append(model.lm_head.register_forward_pre_hook(lambda m, i: captured.append(i[0])))
    try:
        for i in range(0, len(examples), bs):
            batch = [chat.encode_example(ex["query"], ex["answer"]) for ex in examples[i : i + bs]]
            x, y = T.collate(batch, chat.pad)
            x, y = x.to(device), y.to(device)
            captured.clear()
            with amp:
                model(x, use_memory=use_memory)
            r = torch.arange(y.size(0), device=device)
            first = (y != -100).float().argmax(1)
            rows.append(torch.stack([s[r, first].float() for s in captured]))  # [n_rows, B, d]
    finally:
        for h in hooks:
            h.remove()
    return torch.cat(rows, 1).cpu()


@torch.no_grad()
def question_vectors(model, chat, examples):
    """Control row: the mean token embedding of the question alone (no model computation). Bits decodable from
    this are what question content predicts about the answer generically; a layer that scores no higher
    holds nothing about the specific fact beyond that."""
    E = model.embed_tokens.weight.detach().float().cpu()
    return torch.stack([E[torch.tensor(chat.enc.encode_ordinary(ex["query"]))].mean(0) for ex in examples])


@torch.no_grad()
def answer_vectors(model, chat, examples):
    E = model.embed_tokens.weight.detach().float().cpu()
    z = []
    for ex in examples:
        ids = chat.enc.encode_ordinary(ex["answer"])[:ANS_TOKENS]
        z.append(E[torch.tensor(ids)].mean(0))
    return torch.stack(z)


def rms(x):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5)


class Critic(nn.Module):
    def __init__(self, d, hidden, proj):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(d, hidden), nn.GELU(), nn.Linear(hidden, proj))
        self.g = nn.Sequential(nn.Linear(d, hidden), nn.GELU(), nn.Linear(hidden, proj))
        self.log_tau = nn.Parameter(torch.zeros(()))

    def scores(self, h, z):
        a, b = F.normalize(self.f(h), dim=-1), F.normalize(self.g(z), dim=-1)
        return a @ b.T * self.log_tau.exp().clamp(max=100.0) * 10.0


def infonce(scores, same):
    """Symmetric InfoNCE with same-answer negatives masked; returns (loss, bits lower bound)."""
    n = scores.size(0)
    eye = torch.eye(n, dtype=torch.bool, device=scores.device)
    s = scores.masked_fill(same & ~eye, float("-inf"))
    tgt = torch.arange(n, device=scores.device)
    ce = 0.5 * (F.cross_entropy(s, tgt) + F.cross_entropy(s.T, tgt))
    return ce, (math.log(n) - ce.item()) / LN2


def same_matrix(answers):
    ids = {}
    key = torch.tensor([ids.setdefault(T.normalize_answer(a), len(ids)) for a in answers])
    return key[:, None] == key[None, :]


@torch.no_grad()
def score_set(critic, h, z, same, eval_batch, device):
    h, z = h.to(device), z.to(device)
    bits, m = [], min(eval_batch, h.size(0))
    for i in range(0, h.size(0) - m + 1, m):
        sl = slice(i, i + m)
        bits.append(infonce(critic.scores(h[sl], z[sl]), same[sl, sl].to(device))[1])
    return sum(bits) / len(bits)


def fit_and_score(h_tr, z_tr, same_tr, evals, args, device, seed):
    """Train one critic on 90% of (h_tr, z_tr) with early stopping on the other 10% (a critic can memorise a few
    thousand pairs, so the stopped checkpoint is the one that generalises); return bits on the critic's own
    training facts and on each eval set, clamped at 0 (a lower bound below 0 carries no information)."""
    torch.manual_seed(seed)
    critic = Critic(h_tr.size(1), args.hidden, args.proj).to(device)
    opt = torch.optim.AdamW(critic.parameters(), lr=args.lr, weight_decay=1e-4)
    rng = random.Random(seed)
    n = h_tr.size(0)
    perm = list(range(n))
    rng.shuffle(perm)
    n_val = max(8, n // 10)
    val_idx, fit_idx = torch.tensor(perm[:n_val]), perm[n_val:]
    h_dev, z_dev = h_tr.to(device), z_tr.to(device)
    best, best_state, patience = -1e9, None, 0
    for step in range(args.steps):
        idx_cpu = torch.tensor(rng.sample(fit_idx, min(args.batch, len(fit_idx))))
        idx = idx_cpu.to(device)
        critic.train()
        loss, _ = infonce(critic.scores(h_dev[idx], z_dev[idx]), same_tr[idx_cpu][:, idx_cpu].to(device))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 25 == 0 or step == args.steps - 1:
            critic.eval()
            v = score_set(critic, h_tr[val_idx], z_tr[val_idx], same_tr[val_idx][:, val_idx], args.eval_batch, device)
            if v > best:
                best, best_state, patience = v, {k: t.detach().clone() for k, t in critic.state_dict().items()}, 0
            else:
                patience += 1
                if patience >= 8:
                    break
    critic.load_state_dict(best_state)
    critic.eval()
    out = {"val_best": max(0.0, best), "steps_run": step + 1}
    for name, (h, z, same) in {"critic_train": (h_tr, z_tr, same_tr), **evals}.items():
        out[name] = max(0.0, score_set(critic, h, z, same, args.eval_batch, device))
    return out


def main():
    args = parse_args()
    run = Path(args.run)
    split = json.loads((run / "split.json").read_text())
    arch = split["args"]["arch"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp = torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == "cuda")
    chat = T.ChatFormat(T.build_tokenizer(T.TOKENIZER_PATH))
    model = build_model(arch, **T.parse_cfg(split["args"].get("cfg", ""))).to(device)
    state = torch.load(run / args.weights, map_location=device)
    model.load_state_dict(state["model"] if "model" in state else state)
    model.eval()
    t0 = time.time()

    rng = random.Random(1)
    tqa = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="train")
    tt = split["trivia_trained"][:]
    rng.shuffle(tt)
    all_trained = T.trivia_examples(tqa, tt)
    oracle_all = T.trivia_examples(tqa, split["trivia_oracle"])
    # held-out trained facts whose answer occurs exactly once among all trained facts (so never in critic-train)
    from collections import Counter
    counts = Counter(T.normalize_answer(ex["answer"]) for ex in all_trained)
    te, te_shared, tr = [], [], []
    for ex in all_trained:
        a = T.normalize_answer(ex["answer"])
        if counts[a] == 1 and len(te) < args.n_test:
            te.append(ex)
        elif counts[a] > 1 and len(te_shared) < args.n_test:
            te_shared.append(ex)  # secondary: answers that also occur among the critic's training facts
        else:
            tr.append(ex)
    tr = tr[: args.n_train]
    tr_answers = {T.normalize_answer(ex["answer"]) for ex in tr}
    oracle = [ex for ex in oracle_all if T.normalize_answer(ex["answer"]) not in tr_answers][: args.n_oracle]
    m = min(len(te), len(oracle), len(te_shared), args.eval_batch)  # equal sizes -> equal caps for the three scored sets
    te, oracle, te_shared = te[:m], oracle[:m], te_shared[:m]
    sets = {"critic_train": tr, "heldout_trained": te, "never_seen": oracle, "heldout_shared_vocab": te_shared}
    z = {k: answer_vectors(model, chat, v) for k, v in sets.items()}
    same = {k: same_matrix([ex["answer"] for ex in v]) for k, v in sets.items()}
    L = len(model.layers)
    row_names = ["question_embed", "embed"] + [f"block{j + 1}" for j in range(L)] + ["final"]
    Q = {k: question_vectors(model, chat, v) for k, v in sets.items()}  # [N, d], the control row
    res = {"run": str(run), "arch": arch, "args": vars(args), "rows": row_names, "n": {k: len(v) for k, v in sets.items()},
           "cap_bits": math.log2(m), "answer_disjoint": True, "modes": {}}
    print(f"[{time.time() - t0:5.0f}s] {arch}: " + ", ".join(f"{k}={len(v)}" for k, v in sets.items()) + f"; cap {res['cap_bits']:.2f} bits", flush=True)

    for mode in args.modes.split(","):
        use_mem = mode == "on"
        H = {k: collect_states(model, chat, v, device, amp, use_mem) for k, v in sets.items()}  # [rows, N, d]
        print(f"[{time.time() - t0:5.0f}s] states collected, memory {mode}", flush=True)
        per_row = []
        for j, name in enumerate(row_names):
            state = (lambda k: Q[k]) if name == "question_embed" else (lambda k, j=j - 1: H[k][j])
            evals = {k: (rms(state(k)), z[k], same[k]) for k in ("heldout_trained", "never_seen", "heldout_shared_vocab")}
            out = fit_and_score(rms(state("critic_train")), z["critic_train"], same["critic_train"], evals, args, device, args.seed + j)
            out["gap_bits"] = out["heldout_trained"] - out["never_seen"]
            per_row.append({"row": name, **out})
            print(f"  {mode:3s} {name:8s} critic-train {out['critic_train']:.2f}  held-out trained {out['heldout_trained']:.2f} (shared vocab {out['heldout_shared_vocab']:.2f})  never-seen {out['never_seen']:.2f}  gap {out['gap_bits']:+.2f} bits", flush=True)
        res["modes"][mode] = per_row
        (run / args.out).write_text(json.dumps(res, indent=1))
    res["seconds"] = time.time() - t0
    (run / args.out).write_text(json.dumps(res, indent=1))
    print(f"wrote {run / args.out} in {res['seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
