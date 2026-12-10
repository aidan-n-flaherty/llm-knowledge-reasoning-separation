"""Shared evaluation set for the group report (metric crosswalk in docs/consolidation.md).

    python scripts/shared_evals.py --run /oscar/scratch/exu51/krs-runs/w2/latemem-s0 [--n 128 --n_gen 120]

Reads <run>/split.json and <run>/llm_weights.pt and writes <run>/shared.json; results.json is untouched.
Everything here is evaluation only, on the saved weights, so it can be re-run on any finished run.

Sections (drop any with --skip a,b):
  table    Aidan-style table: for every set x mode (on / off / shuffled value tables) the pooled answer
           NLL in bits/token (raw and refusal-masked), the NLL in nats per answer (Louis's unit, answer
           tokens only), first-answer-token accuracy, first-token refusal rate; plus greedy EM / F1 /
           string-refusal rate for the short-answer sets. "shuffled" permutes the rows of every value
           table (Adi's intervention; the analogue of Aidan's swapped memory). Leak = never-seen minus
           trained, memory off, in both units.
  lens     Logit lens: P(gold first answer token) and top-1 rate when the tied unembedding is applied to
           the normalised residual after every block, trained vs never-seen, memory on and off
           (the report's L7 is a training penalty on exactly this quantity).
  relearn  Louis's relearning protocol: memory off and frozen, fine-tune the base on trained + never-seen
           facts together; recall of each group at steps 0/25/50/100 for lr 3e-5 and 3e-4. A gap that opens
           in favour of the trained group means the base still held them.
  edit     Memory-only learning (Louis's edit, Adi's new/changed knowledge): base frozen, only memory
           parameters train. (a) new: never-seen facts; (b) changed: trained facts with a different answer.
           Reports recall of the new answer, of the old answer, retention of untouched facts.
"""

import argparse
import copy
import json
import math
import random
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import torch
import torch.nn.functional as F
from datasets import load_dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import evals as E  # noqa: E402
import train as T  # noqa: E402
from model import build_model  # noqa: E402

LN2 = math.log(2)
MODES = ("on", "off", "shuffled")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--weights", default="llm_weights.pt")
    p.add_argument("--out", default="shared.json")
    p.add_argument("--n", type=int, default=128, help="examples per set for teacher-forced metrics and the lens")
    p.add_argument("--n_gen", type=int, default=120, help="examples per set for greedy generation metrics")
    p.add_argument("--max_new", type=int, default=32, help="generation budget for short answers")
    p.add_argument("--n_relearn", type=int, default=100, help="facts per group in the relearning protocol")
    p.add_argument("--relearn_steps", type=int, default=100)
    p.add_argument("--relearn_lrs", default="3e-5,3e-4")
    p.add_argument("--n_edit", type=int, default=100)
    p.add_argument("--edit_steps", type=int, default=300)
    p.add_argument("--edit_lr", type=float, default=1e-3)
    p.add_argument("--edit_params", choices=("all", "values"), default="all",
                   help="memory parameters trained in the edit section: all (keys, queries, gates, values) or values only (Adi's / Louis's protocol)")
    p.add_argument("--skip", default="", help="comma-separated sections: table,lens,relearn,edit,nq,coqa")
    return p.parse_args()


# ----------------------------------------------------------------------------- helpers


@contextmanager
def shuffled_values(model, seed=0):
    """Permute the rows of every memory value table (restored on exit). With the same addresses the model
    now reads unrelated memories: Adi's `shuffle` intervention, Aidan's `swap` in spirit."""
    g = torch.Generator().manual_seed(seed)
    saved = []
    with torch.no_grad():
        for m in model.memory_modules():
            w = m.values.weight
            orig = w.detach().clone()
            saved.append((w, orig))
            perm = torch.randperm(w.size(0), generator=g).to(w.device)
            w.copy_(orig[perm])
    try:
        yield
    finally:
        with torch.no_grad():
            for w, orig in saved:
                w.copy_(orig)


@contextmanager
def mode(model, name):
    """Yields the use_memory flag for a mode, with the value tables shuffled where the mode asks for it."""
    if name == "shuffled":
        with shuffled_values(model):
            yield True
    else:
        yield name == "on"


@contextmanager
def max_new_tokens(n):
    old = T.EVAL_MAX_NEW_TOKENS
    T.EVAL_MAX_NEW_TOKENS = n
    try:
        yield
    finally:
        T.EVAL_MAX_NEW_TOKENS = old


@torch.no_grad()
def tf_metrics(model, chat, examples, device, amp, use_memory, ref_ids, bs=16):
    """Teacher-forced answer statistics, per example: nll (nats, all supervised tokens incl. <eot>),
    ntok, nll_ans / ntok_ans (answer tokens only, no <eot>), nll_masked (first position with the
    refusal-initial tokens removed from the softmax, as in evals.answer_nll), first_ok, first_refuse."""
    model.eval()
    out = {k: [] for k in ("nll", "ntok", "nll_ans", "ntok_ans", "nll_masked", "first_ok", "first_refuse")}
    for i in range(0, len(examples), bs):
        batch = [chat.encode_example(ex["query"], ex["answer"]) for ex in examples[i : i + bs]]
        x, y = T.collate(batch, chat.pad)
        x, y = x.to(device), y.to(device)
        with amp:
            logits = model(x, use_memory=use_memory)
        logits = logits.float()
        sup = y != -100
        ans = sup & (y != chat.eot)
        rows = torch.arange(y.size(0), device=device)
        first = sup.float().argmax(1)
        gold = y[rows, first]
        fl = logits[rows, first]
        pred = fl.argmax(-1)
        nll = F.cross_entropy(logits.view(-1, logits.size(-1)), y.reshape(-1), ignore_index=-100, reduction="none").view(y.shape)
        fl_m = fl.clone()
        sel = fl_m[:, ref_ids].masked_fill(ref_ids[None, :] != gold[:, None], float("-inf"))
        fl_m[:, ref_ids] = sel
        nll_first_m = F.cross_entropy(fl_m, gold, reduction="none")
        out["nll"] += nll.sum(1).tolist()
        out["ntok"] += sup.sum(1).tolist()
        out["nll_ans"] += (nll * ans).sum(1).tolist()
        out["ntok_ans"] += ans.sum(1).tolist()
        out["nll_masked"] += (nll.sum(1) - nll[rows, first] + nll_first_m).tolist()
        out["first_ok"] += (pred == gold).float().tolist()
        out["first_refuse"] += torch.isin(pred, ref_ids).float().tolist()
    return out


def summarize(tf):
    n, ntok = len(tf["ntok"]), max(1, sum(tf["ntok"]))
    return {
        "n": n,
        "bits_per_token": sum(tf["nll"]) / ntok / LN2,
        "bits_per_token_masked": sum(tf["nll_masked"]) / ntok / LN2,
        "nats_per_answer": sum(tf["nll_ans"]) / max(1, n),
        "nats_per_answer_masked": (sum(tf["nll_masked"]) - (sum(tf["nll"]) - sum(tf["nll_ans"]))) / max(1, n),
        "first_token_acc": sum(tf["first_ok"]) / max(1, n),
        "first_token_refuse": sum(tf["first_refuse"]) / max(1, n),
    }


def tf_summary(model, chat, examples, device, amp, use_memory, ref_ids):
    return summarize(tf_metrics(model, chat, examples, device, amp, use_memory, ref_ids))


def gen_summary(model, chat, examples, device, amp, use_memory, max_new):
    with max_new_tokens(max_new):
        g = E.generation_metrics(model, chat, examples, device, amp, use_memory)
    return {k: v for k, v in g.items() if not k.startswith("per_example")}


@torch.no_grad()
def logit_lens(model, chat, examples, device, amp, use_memory, bs=16):
    """Gold-first-answer-token probability / top-1 when the tied unembedding reads the normalised residual
    after each block. Row L = after block L (0-based); row "final" = the model's own logits (includes a
    logit-path memory where there is one)."""
    model.eval()
    states = []
    hooks = [layer.register_forward_hook(lambda m, i, o: states.append(o)) for layer in model.layers]
    L = len(model.layers)
    prob = [[] for _ in range(L + 1)]
    top1 = [[] for _ in range(L + 1)]
    W = model.lm_head.weight
    try:
        for i in range(0, len(examples), bs):
            batch = [chat.encode_example(ex["query"], ex["answer"]) for ex in examples[i : i + bs]]
            x, y = T.collate(batch, chat.pad)
            x, y = x.to(device), y.to(device)
            states.clear()
            with amp:
                logits = model(x, use_memory=use_memory)
            rows = torch.arange(y.size(0), device=device)
            first = (y != -100).float().argmax(1)
            gold = y[rows, first]
            for j, s in enumerate(states):
                h = model.norm(s[rows, first].float())
                lg = F.linear(h, W.float())
                prob[j] += lg.log_softmax(-1)[rows, gold].exp().tolist()
                top1[j] += (lg.argmax(-1) == gold).float().tolist()
            lg = logits[rows, first].float()
            prob[L] += lg.log_softmax(-1)[rows, gold].exp().tolist()
            top1[L] += (lg.argmax(-1) == gold).float().tolist()
    finally:
        for h in hooks:
            h.remove()
    rows_out = [{"layer": (j if j < L else "final"), "p_gold": sum(prob[j]) / len(prob[j]), "top1": sum(top1[j]) / len(top1[j])} for j in range(L + 1)]
    return {"n": len(examples), "rows": rows_out}


def relearn_joint(model, chat, target, control, device, amp, ref_ids, lr, steps, at, bs=16, n_gen=64, max_new=32, seed=0):
    """Memory off and frozen; fine-tune the rest on target (trained) + control (never-seen) facts together.
    Recall of each group at the listed steps. This is the protocol of Louis's pretrain/evals.py relearn()."""
    m = copy.deepcopy(model)
    mem_ids = {id(p) for p in m.memory_parameters()}
    for p in m.memory_parameters():
        p.requires_grad_(False)
    params = [p for p in m.parameters() if id(p) not in mem_ids]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0, betas=(0.9, 0.95))
    rng = random.Random(seed)
    pool = [chat.encode_example(ex["query"], ex["answer"]) for ex in target + control]
    bs = min(bs, len(pool))
    curve = []
    for s in range(steps + 1):
        if s in at:
            rec = {"step": s}
            for name, exs in (("target", target), ("control", control)):
                rec[name] = tf_summary(m, chat, exs, device, amp, False, ref_ids)
                if s in (0, steps):
                    rec[name]["em"] = gen_summary(m, chat, exs[:n_gen], device, amp, False, max_new)["em"]
            rec["gap_first_token_acc"] = rec["target"]["first_token_acc"] - rec["control"]["first_token_acc"]
            rec["gap_bits_per_token"] = rec["control"]["bits_per_token"] - rec["target"]["bits_per_token"]
            rec["gap_nats_per_answer"] = rec["control"]["nats_per_answer"] - rec["target"]["nats_per_answer"]
            curve.append(rec)
            print(f"    relearn lr {lr:g} step {s}: target acc {rec['target']['first_token_acc']:.3f} control acc {rec['control']['first_token_acc']:.3f} gap bits {rec['gap_bits_per_token']:+.2f}", flush=True)
        if s == steps:
            break
        m.train()
        x, y = T.collate(rng.sample(pool, bs), chat.pad)
        x, y = x.to(device), y.to(device)
        with amp:
            logits = m(x, use_memory=False)
        loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), y.reshape(-1), ignore_index=-100)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
    del m
    torch.cuda.empty_cache()
    return curve


def train_memory_only(model, chat, examples, device, amp, steps, lr, bs=16, seed=0, which="all"):
    """Copy of the model with every non-memory parameter frozen, trained with memory on (fact pass) on
    `examples`. which="values" trains only the value tables. Returns the copy."""
    m = copy.deepcopy(model)
    for p in m.parameters():
        p.requires_grad_(False)
    mem = m.memory_parameters() if which == "all" else [mod.values.weight for mod in m.memory_modules()]
    for p in mem:
        p.requires_grad_(True)
    opt = torch.optim.AdamW(mem, lr=lr, weight_decay=0.0)
    rng = random.Random(seed)
    data = [chat.encode_example(ex["query"], ex["answer"]) for ex in examples]
    losses = []
    for s in range(steps):
        m.train()
        x, y = T.collate(rng.sample(data, min(bs, len(data))), chat.pad)
        x, y = x.to(device), y.to(device)
        with amp:
            logits = m(x, use_memory=True, fact_pass=True)
        loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), y.reshape(-1), ignore_index=-100)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(mem, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if (s + 1) % 50 == 0 or s == 0:
            losses.append({"step": s + 1, "loss": loss.item()})
    m.eval()
    return m, losses


@torch.no_grad()
def first_token_pick(model, chat, examples, answers, device, amp, use_memory, bs=16):
    """Fraction of examples whose first predicted answer token equals the first token of `answers[i]`."""
    model.eval()
    hits = []
    for i in range(0, len(examples), bs):
        chunk = examples[i : i + bs]
        batch = [chat.encode_example(ex["query"], ex["answer"]) for ex in chunk]
        x, y = T.collate(batch, chat.pad)
        x, y = x.to(device), y.to(device)
        with amp:
            logits = model(x, use_memory=use_memory)
        rows = torch.arange(y.size(0), device=device)
        first = (y != -100).float().argmax(1)
        pred = logits[rows, first].argmax(-1)
        want = torch.tensor([chat.enc.encode_ordinary(a)[0] for a in answers[i : i + bs]], device=device)
        hits += (pred == want).float().tolist()
    return sum(hits) / max(1, len(hits))


# ----------------------------------------------------------------------------- main


def main():
    args = parse_args()
    skip = set(filter(None, args.skip.split(",")))
    run = Path(args.run)
    split = json.loads((run / "split.json").read_text())
    arch = split["args"]["arch"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp = torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == "cuda")
    chat = T.ChatFormat(T.build_tokenizer(T.TOKENIZER_PATH))
    ref_ids = torch.tensor(E.refusal_first_tokens(chat), device=device)

    model = build_model(arch, **T.parse_cfg(split["args"].get("cfg", ""))).to(device)
    state = torch.load(run / args.weights, map_location=device)
    model.load_state_dict(state["model"] if "model" in state else state)
    model.eval()
    has_mem = bool(model.memory_modules())
    t0 = time.time()
    res = {"run": str(run), "arch": arch, "params": model.param_counts(), "args": vars(args), "has_memory": has_mem}

    # ---- data: the same splits as evals.py (the NQ trained order matches its draw; the TriviaQA and CoQA
    # subsets are different draws of the same pools)
    rng = random.Random(1)
    n = args.n
    sets = {}
    has_nq = bool(split.get("trained")) and "nq" not in skip
    if has_nq:
        nq = load_dataset("sentence-transformers/natural-questions", split="train")
        tr = split["trained"][:]
        rng.shuffle(tr)
        sets["nq_trained"] = [nq[i] for i in tr[:n]]
        sets["nq_oracle"] = [nq[i] for i in split["oracle"][:n]]
    tqa_ds = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="train")
    tt = split["trivia_trained"][:]
    rng.shuffle(tt)
    tqa_trained_pool = T.trivia_examples(tqa_ds, tt[: n + 3 * args.n_edit + args.n_relearn])
    tqa_oracle_pool = T.trivia_examples(tqa_ds, split["trivia_oracle"][: n + args.n_relearn + args.n_edit])
    tqa_val_ds = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="validation")
    sets["tqa_trained"] = tqa_trained_pool[:n]
    sets["tqa_oracle"] = tqa_oracle_pool[:n]
    sets["tqa_unseen"] = T.trivia_examples(tqa_val_ds, list(range(n)))
    if "coqa" not in skip:
        coqa = T.coqa_examples(load_dataset("stanfordnlp/coqa", split="validation"))
        rng.shuffle(coqa)
        sets["coqa"] = coqa[:n]
    short = [s for s in sets if not s.startswith("nq")]
    print(f"[{time.time() - t0:5.0f}s] {arch}: sets " + ", ".join(f"{k}={len(v)}" for k, v in sets.items()), flush=True)

    def save():
        res["eval_seconds"] = time.time() - t0
        (run / args.out).write_text(json.dumps(res, indent=1, default=str))

    def log(name):
        save()  # write after every section so a late failure keeps the finished ones
        print(f"[{time.time() - t0:5.0f}s] {name} done", flush=True)

    # ---- 1. table
    if "table" not in skip:
        table = {}
        for sname, exs in sets.items():
            table[sname] = {}
            for md in MODES:
                if md == "shuffled" and not has_mem:
                    table[sname][md] = None
                    continue
                with mode(model, md) as use_mem:
                    row = tf_summary(model, chat, exs, device, amp, use_mem, ref_ids)
                    if sname in short:
                        g = gen_summary(model, chat, exs[: args.n_gen], device, amp, use_mem, args.max_new)
                        row.update({"em": g["em"], "f1": g["f1"], "refusal_rate": g["refusal_rate"], "n_gen": min(args.n_gen, len(exs)), "samples": g["samples"][:3]})
                table[sname][md] = row
                print(f"  {sname:12s} {md:8s} bits {row['bits_per_token']:.2f} (masked {row['bits_per_token_masked']:.2f}) acc1 {row['first_token_acc']:.3f} refuse1 {row['first_token_refuse']:.3f}"
                      + (f" em {row['em']:.3f} f1 {row['f1']:.3f} refuse {row['refusal_rate']:.3f}" if "em" in row else ""), flush=True)
        leak = {}
        for src in ("tqa", "nq"):
            if f"{src}_trained" in table:
                tr_, or_ = table[f"{src}_trained"]["off"], table[f"{src}_oracle"]["off"]
                leak[src] = {
                    "bits_per_token": or_["bits_per_token"] - tr_["bits_per_token"],
                    "bits_per_token_masked": or_["bits_per_token_masked"] - tr_["bits_per_token_masked"],
                    "nats_per_answer": or_["nats_per_answer"] - tr_["nats_per_answer"],
                    "nats_per_answer_masked": or_["nats_per_answer_masked"] - tr_["nats_per_answer_masked"],
                    "first_token_acc_gap": tr_["first_token_acc"] - or_["first_token_acc"],
                }
        res["table"], res["leak"] = table, leak
        log("table")

    # ---- 2. logit lens
    if "lens" not in skip:
        res["lens"] = {}
        for sname in ("tqa_trained", "tqa_oracle"):
            for md in ("on", "off"):
                res["lens"][f"{sname}_{md}"] = logit_lens(model, chat, sets[sname], device, amp, md == "on")
        rows_t, rows_o = res["lens"]["tqa_trained_off"]["rows"], res["lens"]["tqa_oracle_off"]["rows"]
        res["lens"]["off_gap_p_gold_by_layer"] = [{"layer": a["layer"], "trained_minus_oracle": a["p_gold"] - b["p_gold"]} for a, b in zip(rows_t, rows_o)]
        print("  lens (memory off) p_gold trained/oracle by layer: " + " ".join(f"{a['layer']}:{a['p_gold']:.3f}/{b['p_gold']:.3f}" for a, b in zip(rows_t, rows_o)), flush=True)
        log("lens")

    # ---- 3. relearning, Louis protocol
    if "relearn" not in skip:
        k = args.n_relearn
        target = tqa_trained_pool[n : n + k]
        control = tqa_oracle_pool[n : n + k]
        steps = args.relearn_steps
        at = sorted({0, steps // 4, steps // 2, steps})
        res["relearn"] = {"n_per_group": k, "steps_at": at, "lr": {}}
        for lr in [float(v) for v in args.relearn_lrs.split(",")]:
            curve = relearn_joint(model, chat, target, control, device, amp, ref_ids, lr, steps, at, n_gen=min(64, k), max_new=args.max_new)
            res["relearn"]["lr"][f"{lr:g}"] = {"curve": curve, "gap_first_token_acc_final": curve[-1]["gap_first_token_acc"],
                                               "gap_bits_final": curve[-1]["gap_bits_per_token"], "gap_em_final": curve[-1]["target"]["em"] - curve[-1]["control"]["em"]}
        log("relearn")

    # ---- 4. memory-only learning: new facts and changed facts
    if "edit" not in skip and has_mem:
        ne = args.n_edit
        new = tqa_oracle_pool[n + args.n_relearn : n + args.n_relearn + ne]
        raw = tqa_trained_pool[n + args.n_relearn : n + args.n_relearn + ne]
        retention = tqa_trained_pool[n + args.n_relearn + ne : n + args.n_relearn + 2 * ne]
        # changed facts: each trained question gets the answer of the next trained question (aliases dropped)
        pairs = [(ex, {"query": ex["query"], "answer": raw[(i + 1) % len(raw)]["answer"], "aliases": []}) for i, ex in enumerate(raw)]
        pairs = [(s_, c) for s_, c in pairs if T.normalize_answer(c["answer"]) != T.normalize_answer(s_["answer"])]
        changed_src, changed = [s_ for s_, _ in pairs], [c for _, c in pairs]
        edit = {"n": ne, "steps": args.edit_steps, "lr": args.edit_lr, "params": args.edit_params,
                "memory_params": sum(p.numel() for p in (model.memory_parameters() if args.edit_params == "all" else [mod.values.weight for mod in model.memory_modules()]))}

        def recall(m, exs, use_mem, n_gen=ne):
            r = tf_summary(m, chat, exs, device, amp, use_mem, ref_ids)
            r.update(gen_summary(m, chat, exs[:n_gen], device, amp, use_mem, args.max_new))
            r["samples"] = r["samples"][:2]
            return r

        edit["before"] = {"new_on": recall(model, new, True), "new_off": recall(model, new, False), "retention_on": recall(model, retention, True),
                          "changed_old_on": recall(model, changed_src, True)}
        # (a) new facts
        m, losses = train_memory_only(model, chat, new, device, amp, args.edit_steps, args.edit_lr, which=args.edit_params)
        edit["new"] = {"train_loss": losses, "new_on": recall(m, new, True), "new_off": recall(m, new, False), "retention_on": recall(m, retention, True),
                       "coqa_f1_on": gen_summary(m, chat, sets["coqa"][:64], device, amp, True, args.max_new)["f1"] if "coqa" in sets else None}
        print(f"  edit new: on em {edit['new']['new_on']['em']:.3f} acc1 {edit['new']['new_on']['first_token_acc']:.3f} | off refuse {edit['new']['new_off']['refusal_rate']:.3f} | retention em {edit['new']['retention_on']['em']:.3f} (before {edit['before']['retention_on']['em']:.3f})", flush=True)
        del m
        torch.cuda.empty_cache()
        # (b) changed facts: same questions, a different trained answer
        m, losses = train_memory_only(model, chat, changed, device, amp, args.edit_steps, args.edit_lr, which=args.edit_params)
        edit["changed"] = {
            "n": len(changed), "train_loss": losses,
            "new_answer_on": recall(m, changed, True),
            "old_answer_on": recall(m, changed_src, True),
            "old_first_token_pick_on": first_token_pick(m, chat, changed, [s["answer"] for s in changed_src], device, amp, True),
            "new_off": recall(m, changed, False),
            "retention_on": recall(m, retention, True),
        }
        print(f"  edit changed: new em {edit['changed']['new_answer_on']['em']:.3f} old em {edit['changed']['old_answer_on']['em']:.3f} old pick {edit['changed']['old_first_token_pick_on']:.3f} | retention em {edit['changed']['retention_on']['em']:.3f}", flush=True)
        del m
        torch.cuda.empty_cache()
        res["edit"] = edit
        log("edit")
    elif "edit" not in skip:
        res["edit"] = None

    save()
    print(f"wrote {run / args.out} in {res['eval_seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
