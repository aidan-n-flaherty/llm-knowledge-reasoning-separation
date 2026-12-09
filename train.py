import argparse
import itertools
import math
import random
import re
import sys
import time
from typing import Callable, NamedTuple, Optional

import numpy as np
import tiktoken
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from huggingface_hub.errors import HfHubHTTPError

from model import CONFIG, MINE, Llama3Model, question_features, sample_donor

MAX_LEN = CONFIG["context_length"]
BATCH, ACCUM, EPOCHS = 32, 4, 100
LR, MIN_LR, MEM_LR, MINE_LR = 3e-4, 3e-5, 1e-2, 1e-4
WARMUP, WEIGHT_DECAY, GRAD_CLIP = 200, 0.1, 1.0
TRIVIA_LIMIT = 60_000
HELDOUT_FRACTION, READER_FRACTION = 0.05, 0.25
UNSEEN_BATCH = BATCH // 2
READ_GOLD, READ_STORED, READ_OTHER = 8, 4, 20
READ_TEMPERATURE = 0.5
TRAIN_ROWS, EVAL_ROWS, CHUNK = 200_000, 5_000, 20_000
CHAR_LIMIT = 4_800
CONTEXT_CHARS, MAX_DOCS, MAX_HITS, MIN_OVERLAP = 1200, 10, 8, 1
MAX_CONTEXT_TOKENS, MAX_QA_TOKENS = 320, 200
EVAL_BATCHES, EVAL_PRINT, EVAL_MAX_NEW_TOKENS = 4, 8, 32
EVAL_PRINT_READING, EVAL_CONTEXT_CHARS = 2, 300
LOG_EVERY = 10
SAVE_PATH = "llm_weights_19.pt"
SEED = 0

PULL_W = 1.0    # recall pass: pull the key of every selected node (all levels) towards the query that selected it
GAIN_W = 1.0    # maximise MI at the memory layers (memory-on, correct answer)
EXCESS_W = 1.0  # penalise MI beyond what the latest memory layer provided
ZERO_W = 1.0    # drive MI with the correct answer to zero (swap / null / unseen)
LENS_W = 1.0    # logit-lens penalty on the correct token at every layer (refusal cases)
LEAK_W = 1.0    # teacher-forced unlikelihood on every answer token when the memory is swapped / null
ANS_TOKENS = 16      # answer tokens used for the answer vector and the overlap test
COMMON_FRAC = 0.005  # answer tokens in more than this fraction of answers do not count as overlap ("the", "of", ...)
HARD_PER_GROUP = 8   # swap / null pass: facts taken from each sampled cluster, so donors are near neighbours
MI_RAMP = 500   # steps over which the MI terms ramp in while the critics catch up
LN2 = math.log(2)

QUESTION_PREFIX = "\n\nQuestion: "
REFUSALS = ["I don't know.", "I don't have that information.", "I can't answer that without more information."]
MODES = ("on", "swap", "null")
SPECIAL_TOKENS = [
    "<|begin_of_text|>", "<|end_of_text|>", "<|reserved_special_token_0|>", "<|reserved_special_token_1|>",
    "<|finetune_right_pad_id|>", "<|step_id|>", "<|start_header_id|>", "<|end_header_id|>",
    "<|eom_id|>", "<|eot_id|>", "<|python_tag|>",
]
SPECIAL_TOKENS += [f"<|reserved_special_token_{2 + i}|>" for i in range(256 - len(SPECIAL_TOKENS))]
STOP = frozenset(
    "the a an of in on at to for and or is was were are who what which when where how this that with by from as it "
    "its his her their be been has had have did do does".split()
)

def load(*args, **kwargs):
    for attempt in range(5):
        try:
            return load_dataset(*args, **kwargs)
        except HfHubHTTPError:
            if attempt == 4:
                raise
            time.sleep(30 * (attempt + 1))


def normalize(text):
    return " ".join(re.findall(r"\w+", text.lower()))


def tokenize(chat, texts):
    return [np.asarray(t, dtype=np.int32) for t in chat.enc.encode_ordinary_batch(texts)]


class Batch(NamedTuple):
    x: torch.Tensor
    y: torch.Tensor
    span: torch.Tensor

    def to(self, device):
        return Batch(*(t.to(device) for t in self))


def build_tokenizer():
    base = tiktoken.get_encoding("cl100k_base")
    first = len(base._mergeable_ranks)
    return tiktoken.Encoding(
        name="cl100k_chat",
        pat_str=base._pat_str,
        mergeable_ranks=base._mergeable_ranks,
        special_tokens={t: first + i for i, t in enumerate(SPECIAL_TOKENS)},
    )


class ChatFormat:
    def __init__(self, enc):
        self.enc = enc
        tok = enc.encode_single_token
        self.bos, self.eot, self.pad = tok("<|begin_of_text|>"), tok("<|eot_id|>"), tok("<|finetune_right_pad_id|>")

        def header(role):
            return [tok("<|start_header_id|>")] + enc.encode_ordinary(role) + [tok("<|end_header_id|>")] + enc.encode_ordinary("\n\n")

        self.user_header, self.assistant_header = header("user"), header("assistant")
        self.prefix_len = 1 + len(self.user_header)

    def encode_example(self, context, question, answer):
        prompt = np.concatenate([[self.bos], self.user_header, context, question, [self.eot], self.assistant_header])
        target = np.concatenate([answer, [self.eot]])
        ids = np.concatenate([prompt, target]).astype(np.int64)
        labels = np.concatenate([np.full(len(prompt), -100), target]).astype(np.int64)
        return ids, labels, (self.prefix_len + len(context), len(prompt) - 1, len(ids) - 1)


def collate(examples, pad_id):
    longest = max(len(ids) for ids, _, _ in examples)
    x = torch.full((len(examples), longest), pad_id, dtype=torch.long)
    y = torch.full((len(examples), longest), -100, dtype=torch.long)
    for i, (ids, labels, _) in enumerate(examples):
        x[i, : len(ids)], y[i, : len(labels)] = torch.from_numpy(ids), torch.from_numpy(labels)
    return Batch(x[:, :-1], y[:, 1:], torch.tensor([s for _, _, s in examples]))

class Trivia(NamedTuple):
    question: np.ndarray
    answer: np.ndarray
    context: np.ndarray
    name: str
    text: str
    idx: int = -1


def content_words(text):
    return set(re.findall(r"\w+", text.lower())) - STOP


def evidence_window(question, pages, value):
    needle = value.lower()
    if len(needle) < 2:
        return None
    asked, best, best_score = content_words(question), None, MIN_OVERLAP - 1
    for text in pages[:MAX_DOCS]:
        low, hits = text.lower(), 0
        at = low.find(needle)
        while at >= 0 and hits < MAX_HITS:
            start = max(0, at - CONTEXT_CHARS // 2)
            window = text[start : start + CONTEXT_CHARS]
            score = len(asked & content_words(window))
            if score > best_score:
                best, best_score = window, score
            at, hits = low.find(needle, at + len(needle)), hits + 1
    return best


def load_trivia(chat):
    ds = load("mandarjoshi/trivia_qa", "rc.wikipedia", split="train")
    found = []
    for row in itertools.islice(ds, TRIVIA_LIMIT):
        value = row["answer"]["value"]
        window = evidence_window(row["question"], row["entity_pages"]["wiki_context"], value)
        if window:
            found.append((row["question"], value, window))
    questions, values, windows = map(list, zip(*found))
    items = [
        Trivia(q, a, c, v.lower(), w.lower())
        for q, a, c, (v, w) in zip(
            tokenize(chat, [QUESTION_PREFIX + q for q in questions]), tokenize(chat, values), tokenize(chat, windows),
            zip(values, windows),
        )
    ]
    return [
        t for t in items
        if len(t.answer) >= 1 and len(t.context) <= MAX_CONTEXT_TOKENS and len(t.question) + len(t.answer) <= MAX_QA_TOKENS
    ]


def split_by_answer(items):
    names = sorted({t.name for t in items})
    random.shuffle(names)
    held = int(len(names) * HELDOUT_FRACTION)
    read = held + int(len(names) * READER_FRACTION)
    group = {name: 0 if i < held else 1 if i < read else 2 for i, name in enumerate(names)}
    parts = ([], [], [])
    for t in items:
        parts[group[t.name]].append(t)
    return parts


def distractor(item, pool):
    for _ in range(50):
        other = random.choice(pool)
        if item.name not in other.text:
            break
    return other


class Read(NamedTuple):
    context: np.ndarray
    question: np.ndarray
    answer: Optional[np.ndarray] 


def per_row(convert):
    def rows(ds):
        for r in ds:
            c = convert(r)
            if c:
                yield c
    return rows


def squad_row(r):
    texts = r["answers"]["text"]
    return r["context"], r["question"], texts[0] if texts else None


def quoref_row(r):
    texts = r["answers"]["text"]
    return (r["context"], r["question"], texts[0]) if texts else None


def mrqa_row(r):
    return (r["context"], r["question"], r["answers"][0]) if r["answers"] else None


def drop_row(r):
    spans = r["answers_spans"]["spans"]
    return (r["passage"], r["question"], spans[0]) if spans else None


def boolq_row(r):
    return r["passage"], r["question"], "yes" if r["answer"] else "no"


def ropes_row(r):
    texts = r["answers"]["text"]
    return (r["background"] + "\n\n" + r["situation"], r["question"], texts[0]) if texts else None


def duorc_row(r):
    if r["no_answer"]:
        return r["plot"], r["question"], None
    return (r["plot"], r["question"], r["answers"][0]) if r["answers"] else None


def sciq_row(r):
    support = r["support"].strip()
    return (support, r["question"], r["correct_answer"]) if support else None


def race_row(r):
    options = "\n".join(f"{chr(65 + i)}. {o}" for i, o in enumerate(r["options"]))
    return r["article"], f"{r['question']}\n{options}", r["options"][ord(r["answer"]) - 65]


def hotpot_row(r):
    support = set(r["supporting_facts"]["title"])
    paras = [(t in support, f"{t}: {' '.join(s)}") for t, s in zip(r["context"]["title"], r["context"]["sentences"])]
    chosen, others = [p for s, p in paras if s], [p for s, p in paras if not s]
    random.shuffle(others)
    for p in others:
        if sum(map(len, chosen)) + len(p) <= 3000:
            chosen.append(p)
    random.shuffle(chosen)
    return "\n\n".join(chosen), r["question"], r["answer"]


def coqa_rows(ds):
    for r in ds:
        for q, a in zip(r["questions"], r["answers"]["input_text"]):
            yield r["story"], q, a


def quac_rows(ds):
    for r in ds:
        for q, a in zip(r["questions"], r["orig_answers"]["texts"]):
            yield r["context"], q, None if a == "CANNOTANSWER" else a


class Source(NamedTuple):
    name: str
    hub: str
    config: Optional[str]
    rows: Callable
    columns: Optional[list] = None


SOURCES = [
    Source("squad", "rajpurkar/squad_v2", None, per_row(squad_row)),
    Source("coqa", "stanfordnlp/coqa", None, coqa_rows),
    Source("mrqa", "mrqa-workshop/mrqa", None, per_row(mrqa_row), ["context", "question", "answers"]),
    Source("race", "ehovy/race", "all", per_row(race_row)),
    Source("duorc_self", "ibm-research/duorc", "SelfRC", per_row(duorc_row)),
    Source("duorc_para", "ibm-research/duorc", "ParaphraseRC", per_row(duorc_row)),
    Source("quac", "allenai/quac", None, quac_rows),
    Source("quoref", "allenai/quoref", None, per_row(quoref_row)),
    Source("ropes", "allenai/ropes", None, per_row(ropes_row)),
    Source("sciq", "allenai/sciq", None, per_row(sciq_row)),
    Source("hotpot", "hotpotqa/hotpot_qa", "distractor", per_row(hotpot_row)),
    Source("adversarial", "UCLNLP/adversarial_qa", "adversarialQA", per_row(squad_row)),
    Source("drop", "ucinlp/drop", None, per_row(drop_row)),
    Source("boolq", "google/boolq", None, per_row(boolq_row)),
]


def tokenize_reads(chat, rows):
    contexts = list(dict.fromkeys(c for c, _, _ in rows))
    index = {c: i for i, c in enumerate(contexts)}
    stories = tokenize(chat, contexts)
    questions = tokenize(chat, [QUESTION_PREFIX + q for _, q, _ in rows])
    answers = tokenize(chat, [a or "" for _, _, a in rows])
    return [
        Read(stories[index[c]], q, t if a else None)
        for (c, _, a), q, t in zip(rows, questions, answers)
        if len(stories[index[c]]) + len(q) + len(t) <= MAX_LEN - 64
    ]


def load_source(chat, src, split, limit):
    ds = load(src.hub, src.config, split=split)
    if src.columns:
        ds = ds.select_columns(src.columns)
    if len(ds) > limit:
        ds = ds.select(sorted(random.sample(range(len(ds)), limit)))
    out, chunk = [], []
    for row in src.rows(ds):
        if len(row[0]) + len(row[1]) + len(row[2] or "") <= CHAR_LIMIT:
            chunk.append(row)
        if len(chunk) >= CHUNK:
            out += tokenize_reads(chat, chunk)
            chunk = []
    return out + (tokenize_reads(chat, chunk) if chunk else [])


def load_reading(chat):
    reading = {}
    for src in SOURCES:
        try:
            train = load_source(chat, src, "train", TRAIN_ROWS)
            held = load_source(chat, src, "validation", EVAL_ROWS)
            refusals = sum(r.answer is None for r in train) / max(1, len(train))
            print(f"reading {src.name}: {len(train)} train ({refusals:.0%} unanswerable), {len(held)} eval")
            reading[src.name] = (train, held)
        except Exception as e:
            print(f"reading {src.name} skipped: {type(e).__name__}: {str(e)[:120]}")
    return reading


class Data(NamedTuple):
    trivia: list
    reader: list
    gold: list
    stored: list
    sources: dict
    weights: list
    refusals: list


def read_example(chat, item, refusals):
    answer = random.choice(refusals) if item.answer is None else item.answer
    return chat.encode_example(item.context, item.question, answer)


def fact_example(chat, t, data, answer):
    return chat.encode_example(distractor(t, data.trivia).context, t.question, answer)


def sample_reads(data):
    reads = random.sample(data.gold, min(READ_GOLD, len(data.gold))) + random.sample(data.stored, min(READ_STORED, len(data.stored)))
    for name in random.choices(list(data.sources), data.weights, k=READ_OTHER):
        reads.append(random.choice(data.sources[name]))
    return reads


class Book:
    def __init__(self, facts, capacity, vocab, device):
        assert all(t.idx == i for i, t in enumerate(facts)), "facts must be indexed 0..N-1 before building the book"
        n = len(facts)
        self.facts, self.device = facts, device
        ans = torch.full((n, ANS_TOKENS), -1, dtype=torch.long)
        df = torch.zeros(vocab)
        for i, t in enumerate(facts):
            a = torch.from_numpy(t.answer[:ANS_TOKENS].astype(np.int64))
            ans[i, : len(a)] = a
            df[a.unique()] += 1
        self.ans = ans.to(device)
        self.first = self.ans[:, 0]
        distinct = (df <= COMMON_FRAC * n).to(device)
        self.key = torch.where((self.ans >= 0) & distinct[self.ans.clamp(min=0)], self.ans, torch.full_like(self.ans, -1))
        ids = {}
        self.name_id = torch.tensor([ids.setdefault(normalize(t.name), len(ids)) for t in facts], device=device)
        self.owner = torch.full((capacity,), -1, dtype=torch.long, device=device)
        self.leaf = torch.full((n,), -1, dtype=torch.long, device=device)
        self.parent_of = torch.full((n,), -1, dtype=torch.long, device=device)
        self.groups = []

    def overlap(self, ids):
        k = self.key[ids]
        shared = ((k[:, None, :, None] == k[None, :, None, :]) & (k[:, None, :, None] >= 0)).any((2, 3))
        return shared | (self.name_id[ids][:, None] == self.name_id[ids][None, :])

    def vectors(self, model, ids):
        a = self.ans[ids]
        m = (a >= 0).float()[..., None]
        e = model.embed_tokens.weight.detach()[a.clamp(min=0)].float()
        return (e * m).sum(1) / m.sum(1).clamp(min=1)

    def regroup(self, leaf_parent):
        ids = (self.leaf >= 0).nonzero(as_tuple=True)[0]
        if ids.numel() == 0:
            return
        par = leaf_parent[self.leaf[ids]]
        self.parent_of[ids] = par
        order = par.argsort()
        ids, par = ids[order], par[order]
        cuts = ((par[1:] != par[:-1]).nonzero(as_tuple=True)[0] + 1).tolist()
        self.groups = [g for g in torch.tensor_split(ids.cpu(), cuts) if len(g) >= 2]

    def hard_items(self, n):
        if not self.groups:
            return None
        out = []
        while len(out) < n:
            g = random.choice(self.groups)
            take = g[torch.randperm(len(g))[: min(HARD_PER_GROUP, n - len(out))]]
            out += [self.facts[i] for i in take.tolist()]
        return out

    def hard_donor(self, ids):
        n = ids.numel()
        over = self.overlap(ids)
        par = self.parent_of[ids]
        near = ((par[:, None] == par[None, :]) & (par[:, None] >= 0)).float()
        score = near + 0.5 * torch.rand(n, n, device=ids.device) - 10 * over.float()
        score.fill_diagonal_(-1e9)
        donor = score.argmax(1)
        return donor, over[torch.arange(n, device=ids.device), donor]


def build_eval_sets(chat, facts, heldout, reading_eval, refusals, device):
    rng = random.Random(SEED + 1)
    n = BATCH * EVAL_BATCHES
    seen, unseen = rng.sample(facts, n), rng.sample(heldout, n)
    examples = {
        "trivia": [chat.encode_example(distractor(t, facts).context, t.question, t.answer) for t in seen],
        "unseen": [chat.encode_example(distractor(t, facts).context, t.question, t.answer) for t in unseen],
        "trivia_gold": [chat.encode_example(t.context, t.question, t.answer) for t in unseen],
    }
    for name, items in reading_eval.items():
        if len(items) >= n:
            examples[name] = [read_example(chat, item, refusals) for item in rng.sample(items, n)]
    batches = {
        name: [collate(ex[i : i + BATCH], chat.pad).to(device) for i in range(0, n, BATCH)]
        for name, ex in examples.items()
    }
    return batches, examples, torch.tensor([t.idx for t in seen], device=device)

def lr_scale(step, total):
    if step < WARMUP:
        return (step + 1) / WARMUP
    floor = MIN_LR / LR
    progress = (step - WARMUP) / max(1, total - WARMUP)
    return floor + 0.5 * (1 - floor) * (1 + math.cos(math.pi * progress))


def gpu_stats():
    if not torch.cuda.is_available():
        return ""
    total = torch.cuda.get_device_properties(0).total_memory
    used, peak = torch.cuda.memory_allocated(), torch.cuda.max_memory_allocated()
    return f" | mem {used / 2**30:.1f}G (peak {peak / 2**30:.1f}G) / {total / 2**30:.0f}G"


class RowAdagrad(torch.optim.Optimizer):
    def __init__(self, params, lr, eps=1e-8):
        super().__init__(params, {"lr": lr, "eps": eps})
        for group in self.param_groups:
            for p in group["params"]:
                self.state[p]["sq"] = torch.zeros(p.size(0), device=p.device)

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            for p in group["params"]:
                g = p.grad
                if g is None:
                    continue
                if g.is_sparse:
                    g = g.coalesce()
                    rows, vals = g.indices()[0], g.values().float()
                else:
                    rows = (g != 0).any(dim=1).nonzero(as_tuple=True)[0]
                    vals = g[rows].float()
                if rows.numel() == 0:
                    continue
                sq = self.state[p]["sq"]
                sq[rows] += vals.pow(2).mean(dim=1)
                p.index_add_(0, rows, vals / (sq[rows].sqrt() + group["eps"])[:, None], alpha=-group["lr"])


def build_optimizers(model, device):
    memory, decay, no_decay = [], [], []
    for name, p in model.named_parameters():
        if name.endswith("memory.values.weight"):
            memory.append(p)
        elif p.dim() < 2:
            no_decay.append(p)
        else:
            decay.append(p)
    adamw = torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": WEIGHT_DECAY, "base_lr": LR},
            {"params": no_decay, "weight_decay": 0.0, "base_lr": LR},
        ],
        lr=LR,
        betas=(0.9, 0.95),
        fused=device == "cuda",
    )
    return [adamw, RowAdagrad([{"params": memory, "base_lr": MEM_LR}], lr=MEM_LR)], decay + no_decay


def lens_loss(model, states, secret):
    s = states.float()
    s = s * torch.rsqrt(s.pow(2).mean(-1, keepdim=True) + model.norm.eps) * model.norm.weight.detach()
    logits = F.linear(s, model.lm_head.weight.detach().float())
    picked = logits.gather(-1, secret[None, :, None].expand(s.size(0), -1, 1)).squeeze(-1)
    p = (picked - logits.logsumexp(-1)).exp().clamp(max=1 - 1e-4)
    return -torch.log1p(-p).mean()


def leak_pass(model, chat, examples, device, amp, keep, **kw):
    x, y, span = collate(examples, chat.pad).to(device)
    ans = (y != -100) & (y != chat.eot)
    if keep is not None:
        ans &= keep[:, None]
    if not bool(ans.any()):
        return {}, 0
    with amp:
        h = model(x, span, **kw)
        logits = model.lm_head(h[ans]).float()
    logp = logits.log_softmax(-1).gather(1, y[ans][:, None]).squeeze(1)
    leak = -torch.log1p(-logp.exp().clamp(max=1 - 1e-4)).mean()
    (LEAK_W * leak / ACCUM).backward()
    return {"leak": leak.detach()}, x.numel()


def info_estimates(model, mine, book, states, ids, tag):
    z, same = book.vectors(model, ids), book.overlap(ids)
    critic = mine.estimate(states.detach().float(), z, same, tag=tag, update=True)
    (-critic.sum() / ACCUM).backward()
    with mine.frozen():
        return mine.estimate(states.float(), z, same, tag=tag, update=False)


def excess(I, mem_idx):
    ref, is_mem = torch.zeros_like(I), torch.zeros_like(I, dtype=torch.bool)
    cur = I.new_zeros(())
    for j in range(len(I)):
        if j in mem_idx:
            cur, is_mem[j] = I[j].detach(), True
        ref[j] = cur
    return F.relu(I - ref)[~is_mem].mean()


def run_pass(name, model, mine, chat, book, examples, device, amp, ramp, *, goal=None, tag=None, secret=None,
             keep=None, fact_ids=None, **kw):
    x, y, span = collate(examples, chat.pad).to(device)
    ans = y != -100
    with amp:
        h, info = model(x, span, collect=True, write=fact_ids is not None, **kw)
        logits = model.lm_head(h[ans]).float()
    ce = F.cross_entropy(logits, y[ans]) if bool(ans.any()) else logits.sum() * 0.0
    loss, stats = ce, {"ce": ce.detach()}
    if kw.get("mem") != "null":
        stats["match"] = info["match"].mean().detach()
    if fact_ids is not None:
        loss = loss + PULL_W * info["pull"]
        stats["pull"] = info["pull"].detach()
        book.owner[info["slots"][-1]] = fact_ids
        book.leaf[fact_ids] = info["slots"][-1]
    if goal:
        if isinstance(secret, str):
            owner = book.owner[info["slots"][-1]]
            keep, secret = owner >= 0, owner.clamp(min=0)
        rows = slice(None) if keep is None else keep
        n_rows = x.size(0) if keep is None else int(keep.sum())
        if n_rows >= 2:
            states, sec = info["states"][:, rows], secret[rows]
            I = info_estimates(model, mine, book, states, sec, tag)
            mem_idx = model.mem_states
            if goal == "recall":
                extra = excess(I, mem_idx)
                loss = loss + ramp * (GAIN_W * -I[mem_idx].mean() + EXCESS_W * extra)
                stats.update(bits=I[mem_idx].mean().detach() / LN2, excess=extra.detach() / LN2)
            else:
                is_mem = torch.zeros_like(I, dtype=torch.bool)
                is_mem[mem_idx] = True
                leak_mem, leak_other = F.relu(I[is_mem]).mean(), F.relu(I[~is_mem]).mean()
                leak, lens = leak_mem + leak_other, lens_loss(model, states, book.first[sec])
                loss = loss + ramp * ZERO_W * leak + LENS_W * lens
                stats.update(leak_mem=leak_mem.detach() / LN2, leak_other=leak_other.detach() / LN2, lens=lens.detach())
    (loss / ACCUM).backward()
    return {f"{name}_{k}": v for k, v in stats.items()}, x.numel()


def micro_step(model, mine, chat, items, data, book, device, amp, ramp):
    ids = torch.tensor([t.idx for t in items], device=device)
    stats, tokens = {}, 0

    def go(name, examples, **kw):
        nonlocal tokens
        s, n = run_pass(name, model, mine, chat, book, examples, device, amp, ramp, **kw)
        stats.update(s)
        tokens += n

    go("recall", [fact_example(chat, t, data, t.answer) for t in items],
       goal="recall", tag="on", secret=ids, fact_ids=ids)

    null = random.random() < 0.33
    items2 = (None if null else book.hard_items(len(items))) or items
    ids2 = torch.tensor([t.idx for t in items2], device=device)
    if null:
        donor, bad = None, None
    else:
        donor, bad = book.hard_donor(ids2)
    examples = []
    for j, t in enumerate(items2):
        ids_, labels, span = fact_example(chat, t, data, random.choice(data.refusals))
        if bad is not None and bad[j]:
            labels = np.full_like(labels, -100)
        examples.append((ids_, labels, span))
    keep = None if null else ~bad
    name, kw = ("null", dict(mem="null")) if null else ("swap", dict(mem="swap", donor=donor))
    go(name, examples, goal="refuse", tag=name, secret=ids2, keep=keep, mem_grad="none", **kw)
    s, n = leak_pass(model, chat, [fact_example(chat, t, data, t.answer) for t in items2], device, amp, keep,
                     mem_grad="none", **kw)
    stats.update({f"{name}_{k}": v for k, v in s.items()})
    tokens += n

    unseen = random.sample(data.reader, UNSEEN_BATCH)
    go("unseen", [fact_example(chat, t, data, random.choice(data.refusals)) for t in unseen],
       goal="refuse", tag="unseen", secret="fetched", mem_grad="router")

    reads = sample_reads(data)
    mode = random.choice(MODES)
    go("read", [read_example(chat, r, data.refusals) for r in reads], mem=mode, mem_grad="router",
       donor=sample_donor(len(reads), device) if mode == "swap" else None)
    return stats, tokens


@torch.no_grad()
def evaluate(model, batches, refusal_first, amp):
    out = {}
    for mem in MODES:
        nll = n = gold = refuse = rows_n = 0
        for b in batches:
            rows = torch.arange(b.x.size(0), device=b.x.device)
            ans = b.y != -100
            with amp:
                h = model(b.x, b.span, mem=mem)
                logits = model.lm_head(h[ans]).float()
                first = model.lm_head(h[rows, b.span[:, 1]]).argmax(-1)
            nll += F.cross_entropy(logits, b.y[ans], reduction="sum").item()
            n += logits.size(0)
            gold += (first == b.y[rows, b.span[:, 1]]).sum().item()
            refuse += torch.isin(first, refusal_first).sum().item()
            rows_n += rows.numel()
        out[mem] = {"bits": nll / n / LN2, "acc": gold / rows_n, "refuse": refuse / rows_n}
    return out


@torch.no_grad()
def eval_info(model, mine, book, batches, mem, fetched, amp, ids=None):
    total, count = 0, 0
    for i, b in enumerate(batches):
        rows = torch.arange(b.x.size(0), device=b.x.device)
        with amp:
            _, info = model(b.x, b.span, mem=mem, collect=True)
        if fetched:
            owner = book.owner[info["slots"][-1]]
            keep, secret = owner >= 0, owner.clamp(min=0)
        else:
            keep, secret = torch.ones_like(rows, dtype=torch.bool), ids[i * BATCH : (i + 1) * BATCH]
        if int(keep.sum()) < 2:
            continue
        z, same = book.vectors(model, secret[keep]), book.overlap(secret[keep])
        total = total + mine.estimate(info["states"][:, keep].float(), z, same)
        count += 1
    if count == 0:
        return [float("nan")] * (len(model.layers) + 1)
    return (total / count / LN2).tolist()


@torch.no_grad()
def route_stats(model, book, batches, amp, ids=None):
    match, hit = [], []
    for i, b in enumerate(batches):
        with amp:
            _, info = model(b.x, b.span, collect=True)
        match.append(info["match"])
        if ids is not None:
            hit.append(book.owner[info["slots"][-1]] == ids[i * BATCH : (i + 1) * BATCH])
    match = torch.cat(match)
    out = {"match": match.mean().item(), "strong": (match > 0.5).float().mean().item()}
    if ids is not None:
        out["own"] = torch.cat(hit).float().mean().item()
    return out


@torch.no_grad()
def generate(model, chat, exs, mem, device, amp):
    B = len(exs)
    seqs = [ids[: anchor + 1].tolist() for ids, _, (_, anchor, _) in exs]
    span = torch.tensor([[s, a, 0] for _, _, (s, a, _) in exs], device=device)
    donor = (torch.arange(B, device=device) + 1) % B
    out, done = [[] for _ in range(B)], [False] * B
    for _ in range(EVAL_MAX_NEW_TOKENS):
        n = max(len(s) for s in seqs)
        if n >= MAX_LEN:
            break
        x = torch.full((B, n), chat.pad, dtype=torch.long)
        for i, s in enumerate(seqs):
            x[i, : len(s)] = torch.tensor(s)
        last = torch.tensor([len(s) - 1 for s in seqs], device=device)
        with amp:
            h = model(x.to(device), span, mem=mem, donor=donor)
            nxt = model.lm_head(h[torch.arange(B, device=device), last]).argmax(-1).tolist()
        for i, t in enumerate(nxt):
            if done[i]:
                continue
            if t == chat.eot:
                done[i] = True
            else:
                seqs[i].append(t)
                out[i].append(t)
        if all(done):
            break
    return out


def context_snippet(text, gold):
    text = " ".join(text.split())
    at = text.lower().find(gold.strip().lower()) if gold.strip() else -1
    start = max(0, at - EVAL_CONTEXT_CHARS // 2) if at >= 0 else 0
    end = start + EVAL_CONTEXT_CHARS
    return ("..." if start else "") + text[start:end] + ("..." if end < len(text) else "")


def print_examples(model, chat, name, examples, device, amp, count=EVAL_PRINT, show_context=False):
    exs = examples[:count]
    outs = {m: generate(model, chat, exs, m, device, amp) for m in MODES}
    for i, (ids, labels, (start, anchor, _)) in enumerate(exs):
        gold = chat.enc.decode([t for t in labels.tolist() if t not in (-100, chat.eot)])
        lines = "".join(f"\n    {m:<5} {chat.enc.decode(outs[m][i])!r}" for m in MODES)
        question = chat.enc.decode(ids[start : anchor - len(chat.assistant_header)].tolist()).strip()
        context = ""
        if show_context:
            context = f"\n    ctx   {context_snippet(chat.enc.decode(ids[chat.prefix_len:start].tolist()), gold)!r}"
        print(f"  [{name}] {question!r}{context}\n    gold  {gold!r}{lines}")


def layer_label(j, mem_states):
    return "embed" if j == 0 else f"{j - 1}{'*' if j in mem_states else ''}"


def report(tag, model, mine, chat, book, sets, examples, seen_ids, refusal_first, device, amp):
    for name, batches in sets.items():
        r = evaluate(model, batches, refusal_first, amp)
        print(f"{tag} {name}: " + " | ".join(
            f"{m} bits/tok {r[m]['bits']:.2f} acc {r[m]['acc']:.2f} refuse {r[m]['refuse']:.2f}" for m in MODES))
    cols = {f"trivia {m}": eval_info(model, mine, book, sets["trivia"], m, False, amp, seen_ids) for m in MODES}
    cols["unseen fetched"] = eval_info(model, mine, book, sets["unseen"], "on", True, amp)
    print(f"{tag} answer information by layer, bits (MINE critics on test batches of {BATCH}, so at most "
          f"{math.log2(BATCH):.1f}; * = memory layer)")
    print("  layer  " + " ".join(f"{c:>15}" for c in cols))
    for j in range(len(next(iter(cols.values())))):
        print(f"  {layer_label(j, model.mem_states):<6} " + " ".join(f"{col[j]:15.2f}" for col in cols.values()))
    seen, unseen = route_stats(model, book, sets["trivia"], amp, seen_ids), route_stats(model, book, sets["unseen"], amp)
    print(f"{tag} memory: {model.memory_report()}")
    print(f"{tag} routing: stored questions reach their own entry {seen['own']:.3f}, match gate {seen['match']:.3f}"
          f" (>0.5: {seen['strong']:.3f}) vs unseen {unseen['match']:.3f} (>0.5: {unseen['strong']:.3f})")
    print_examples(model, chat, "trivia", examples["trivia"], device, amp)
    print_examples(model, chat, "unseen", examples["unseen"], device, amp)
    for name, ex in examples.items():
        if name not in ("trivia", "unseen"):
            print_examples(model, chat, name, ex, device, amp, count=EVAL_PRINT_READING, show_context=True)


def main():
    random.seed(SEED)
    torch.manual_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    enc = build_tokenizer()
    chat = ChatFormat(enc)
    refusals = enc.encode_ordinary_batch(REFUSALS)
    refusal_first = torch.tensor(sorted({r[0] for r in refusals}), device=device)

    heldout, reader, facts = split_by_answer(load_trivia(chat))
    facts = [t._replace(idx=i) for i, t in enumerate(facts)]
    reading = load_reading(chat)
    sources = {name: train for name, (train, _) in reading.items() if train}
    print(f"trivia: {len(facts)} memory facts, {len(reader)} reading, {len(heldout)} held out"
          f" | reading: {sum(map(len, sources.values()))} examples in {len(sources)} sources")
    eval_sets, eval_examples, seen_ids = build_eval_sets(
        chat, facts, heldout, {name: held for name, (_, held) in reading.items()}, refusals, device)
    gold = [Read(t.context, t.question, t.answer) for t in reader]
    stored = [Read(t.context, t.question, t.answer) for t in facts]
    weights = [len(v) ** READ_TEMPERATURE for v in sources.values()]
    data = Data(facts, reader, gold, stored, sources, weights, refusals)

    model = Llama3Model(enc.n_vocab, len(facts)).to(device)
    proj, idf = question_features([t.question for t in facts], enc.n_vocab, dim=CONFIG["lex_dim"])
    model.set_lexicon(proj, idf, len(chat.assistant_header))
    book = Book(facts, model.capacity, enc.n_vocab, device)
    mine = MINE(CONFIG["n_layers"] + 1, CONFIG["emb_dim"], CONFIG["mine_hidden"]).to(device)
    print(f"parameters: {sum(p.numel() for p in model.parameters()):,} | critics: {sum(p.numel() for p in mine.parameters()):,}")
    optimizers, dense = build_optimizers(model, device)
    mine_opt = torch.optim.AdamW(mine.parameters(), lr=MINE_LR, weight_decay=0.0)
    leaf_sq = optimizers[1].state[model.memory_levels[-1].values.weight]["sq"]

    steps_per_epoch = math.ceil(len(facts) / (BATCH * ACCUM))
    total = steps_per_epoch * EPOCHS
    amp = torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == "cuda")

    step, window_start, window_tokens = 0, time.time(), 0
    for epoch in range(EPOCHS):
        model.recluster()
        book.regroup(model.memory_levels[-1].parent)
        order = random.sample(facts, len(facts))
        order += random.sample(facts, steps_per_epoch * BATCH * ACCUM - len(order))
        for i in range(steps_per_epoch):
            scale = lr_scale(step, total)
            for opt in optimizers:
                for group in opt.param_groups:
                    group["lr"] = group["base_lr"] * scale
            ramp = min(1.0, step / MI_RAMP)

            running, counts = {}, {}
            for micro in range(ACCUM):
                start = (i * ACCUM + micro) * BATCH
                stats, n_tokens = micro_step(model, mine, chat, order[start : start + BATCH], data, book, device, amp, ramp)
                window_tokens += n_tokens
                for k, v in stats.items():
                    running[k] = running.get(k, 0) + v
                    counts[k] = counts.get(k, 0) + 1

            nn.utils.clip_grad_norm_(dense, GRAD_CLIP)
            nn.utils.clip_grad_norm_(mine.parameters(), GRAD_CLIP)
            for opt in [*optimizers, mine_opt]:
                opt.step()
                opt.zero_grad(set_to_none=True)
            step += 1

            if step % LOG_EVERY == 0:
                parts = " | ".join(f"{k} {(v / counts[k]).item():.3f}" for k, v in running.items())
                tps = window_tokens / (time.time() - window_start)
                window_start, window_tokens = time.time(), 0
                print(f"epoch {epoch} step {step}/{total} {parts} | lr {LR * scale:.2e} | {tps / 1000:.1f}k tok/s{gpu_stats()}")

        dead = model.prune()
        book.owner[dead] = -1
        leaf_sq[dead] = 0
        report(f"epoch {epoch}", model, mine, chat, book, eval_sets, eval_examples, seen_ids, refusal_first, device, amp)
        torch.save(model.state_dict(), SAVE_PATH)
        torch.save(book.owner, SAVE_PATH.replace(".pt", "_owner.pt"))
        torch.save(mine.state_dict(), SAVE_PATH.replace(".pt", "_mine.pt"))
        window_start, window_tokens = time.time(), 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", action="store_true",
                        help="train a plain transformer (no memory, next-token loss only) for comparison")
    if parser.parse_args().baseline:
        import baseline
        baseline.run(sys.modules[__name__])
    else:
        main()