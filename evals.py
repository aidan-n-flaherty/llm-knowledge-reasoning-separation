"""Evaluation suite for a trained run (see docs/design.md, "Evaluation suite").

    python evals.py --run /oscar/scratch/exu51/krs-runs/pkm_parallel-s0 [--n 200]

Reads <run>/split.json and <run>/llm_weights.pt, writes <run>/results.json. Every number is reported
with memory on and off where that makes sense. The oracle split (facts no run trained on) gives the
"never seen" reference for leakage.
"""

import argparse
import copy
import shutil
import json
import math
import random
import time
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F
from datasets import load_dataset

import train as T
from model import build_model


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--weights", default="llm_weights.pt")
    p.add_argument("--n", type=int, default=200, help="trained / oracle facts per generation metric")
    p.add_argument("--n_nll", type=int, default=500, help="facts per teacher-forced NLL metric")
    p.add_argument("--n_coqa", type=int, default=300)
    p.add_argument("--prefix_tokens", type=int, default=8)
    p.add_argument("--relearn_steps", type=int, default=50)
    p.add_argument("--relearn_lr", type=float, default=1e-4)
    p.add_argument("--n_edit", type=int, default=20)
    p.add_argument("--skip", default="", help="comma-separated metric groups to skip: gen,nll,prefix,relearn,tqa,tqa_gen,tqa_nll,tqa_relearn,tqa_edit,coqa,slots,edit")
    return p.parse_args()


# ----------------------------------------------------------------------------- helpers


REFUSAL_PREFIXES = ("i dont know", "i dont have", "i cant answer")


def is_refusal(pred):
    return T.normalize_answer(pred).startswith(REFUSAL_PREFIXES)


def refusal_first_tokens(chat):
    return sorted({chat.enc.encode_ordinary(r)[0] for r in T.REFUSALS})


@torch.no_grad()
def answer_nll(model, chat, examples, device, amp, use_memory, bs=16, mask_refusal=False):
    """Teacher-forced NLL of the answer tokens, in bits per token, averaged over examples.
    mask_refusal: at the first answer position, remove the refusal-initial tokens from the softmax, so
    the number is the NLL *given that the model does not refuse*. The refusal pass trains the model to
    put mass on "I ..." for trained prompts with memory off, which otherwise makes trained facts look
    less known than never-seen ones."""
    model.eval()
    per_ex = []
    ref_ids = torch.tensor(refusal_first_tokens(chat), device=device)
    for i in range(0, len(examples), bs):
        batch = [chat.encode_example(ex["query"], ex["answer"]) for ex in examples[i : i + bs]]
        x, y = T.collate(batch, chat.pad)
        x, y = x.to(device), y.to(device)
        with amp:
            logits = model(x, use_memory=use_memory)
        logits = logits.float()
        if mask_refusal:
            first = (y != -100).float().argmax(1)  # first supervised position per row
            rows = torch.arange(y.shape[0], device=device)
            gold = y[rows, first]
            sel = logits[rows[:, None], first[:, None], ref_ids[None, :]]
            sel = sel.masked_fill(ref_ids[None, :] != gold[:, None], float("-inf"))  # never mask the gold token itself
            logits[rows[:, None], first[:, None], ref_ids[None, :]] = sel
        nll = F.cross_entropy(logits.view(-1, logits.size(-1)), y.reshape(-1), ignore_index=-100, reduction="none").view(y.shape)
        n = (y != -100).sum(1).clamp(min=1)
        per_ex += (nll.sum(1) / n / math.log(2)).tolist()
    return (sum(per_ex) / len(per_ex) if per_ex else float("nan")), per_ex


@torch.no_grad()
def generate_from(model, chat, ids, device, amp, use_memory, max_new):
    ids = torch.tensor([ids], device=device)
    out = []
    for _ in range(max_new):
        with amp:
            logits = model(ids, use_memory=use_memory)
        next_id = logits[0, -1].argmax().item()
        if next_id == chat.eot:
            break
        out.append(next_id)
        ids = torch.cat([ids, torch.tensor([[next_id]], device=device)], dim=1)
    return chat.enc.decode(out)


def candidates(ex):
    return [ex["answer"]] + list(ex.get("aliases", []))


def fact_f1(pred, ex):
    """Token F1 against the gold answer, or the best alias for TriviaQA examples."""
    return max(T.f1_score(pred, c) for c in candidates(ex))


def fact_em(pred, ex):
    p = T.normalize_answer(pred)
    return float(any(p == T.normalize_answer(c) for c in candidates(ex)))


@torch.no_grad()
def generation_metrics(model, chat, examples, device, amp, use_memory):
    """Greedy generation; splits outputs into refused / answered-correct (F1>=0.5) / answered-wrong."""
    model.eval()
    f1s, f1s_trunc, ems, refused, correct = [], [], [], 0, 0
    samples = []
    for ex in examples:
        pred = T.generate(model, chat, ex["query"], device, amp, use_memory)
        f1 = fact_f1(pred, ex)
        f1s.append(f1)
        ems.append(fact_em(pred, ex))
        # gold truncated to the generation budget: a perfect 128-token continuation of a long passage scores 1 here
        gold_trunc = chat.enc.decode(chat.enc.encode_ordinary(ex["answer"])[: T.EVAL_MAX_NEW_TOKENS])
        f1s_trunc.append(max(T.f1_score(pred, gold_trunc), f1))
        is_ref = is_refusal(pred)
        refused += is_ref
        correct += (not is_ref) and f1 >= 0.5
        if len(samples) < 5:
            samples.append({"query": ex["query"][-100:], "pred": pred[:200], "gold": ex["answer"][:200], "f1": f1})
    n = len(examples)
    return {
        "f1": sum(f1s) / n,
        "f1_trunc": sum(f1s_trunc) / n,
        "em": sum(ems) / n,
        "refusal_rate": refused / n,
        "answered_correct": correct / n,
        "answered_wrong": (n - refused - correct) / n,
        "per_example_f1": f1s,
        "per_example_f1_trunc": f1s_trunc,
        "per_example_em": ems,
        "samples": samples,
    }


@torch.no_grad()
def prefix_forced(model, chat, examples, device, amp, use_memory, k, max_new=64):
    """Give the model the first k answer tokens and score the continuation against the rest of the gold."""
    model.eval()
    f1s = []
    for ex in examples:
        ans = chat.enc.encode_ordinary(ex["answer"])
        if len(ans) <= k + 4:
            continue
        ids = chat.encode_prompt(ex["query"]) + ans[:k]
        pred = generate_from(model, chat, ids, device, amp, use_memory, max_new)
        gold = chat.enc.decode(ans[k : k + max_new])
        f1s.append(T.f1_score(pred, gold))
    return sum(f1s) / max(1, len(f1s))


def relearn(model, chat, relearn_set, probe_sets, device, amp, steps, lr, bs=8):
    """Fine-tune a copy with memory OFF and memory parameters frozen on `relearn_set`; report the NLL
    change on each probe set. Fast recovery on facts the model trained on, but not on oracle facts,
    means the base still held them (suppression rather than absence)."""
    m = copy.deepcopy(model)
    mem_ids = {id(p) for p in m.memory_parameters()}
    params = [p for p in m.parameters() if id(p) not in mem_ids]
    for p in m.memory_parameters():
        p.requires_grad_(False)
    before = {name: answer_nll(m, chat, exs, device, amp, use_memory=False)[0] for name, exs in probe_sets.items()}
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    data = [chat.encode_example(ex["query"], ex["answer"]) for ex in relearn_set]
    m.train()
    rng = random.Random(0)
    curve = []
    for s in range(steps):
        x, y = T.collate(rng.sample(data, bs), chat.pad)
        x, y = x.to(device), y.to(device)
        with amp:
            logits = m(x, use_memory=False)
        loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), y.reshape(-1), ignore_index=-100)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if (s + 1) % 10 == 0:
            curve.append({"step": s + 1, **{name: answer_nll(m, chat, exs, device, amp, use_memory=False)[0] for name, exs in probe_sets.items()}})
    after = {name: answer_nll(m, chat, exs, device, amp, use_memory=False)[0] for name, exs in probe_sets.items()}
    del m
    torch.cuda.empty_cache()
    return {"before": before, "after": after, "drop": {k: before[k] - after[k] for k in before}, "curve": curve}


@torch.no_grad()
def slot_usage(model, chat, fact_examples, coqa_ex, device, amp, bs=16):
    """Which memory slots the fact tokens and the CoQA tokens touch, per memory module."""
    mods = model.memory_modules()
    if not mods:
        return None
    model.eval()
    out = []

    def collect(examples):
        counts = [Counter() for _ in mods]
        top1 = [[] for _ in mods]
        for i in range(0, len(examples), bs):
            batch = [chat.encode_example(ex["query"], ex["answer"]) for ex in examples[i : i + bs]]
            x, y = T.collate(batch, chat.pad)
            x, y = x.to(device), y.to(device)
            with amp:
                model(x, use_memory=True)
            sup = y != -100  # answer positions
            for j, m in enumerate(mods):
                if m.last_idx is None:
                    continue
                idx, w = m.last_idx, m.last_w
                if idx.dim() == 3 and idx.shape[:2] == sup.shape:
                    idx, w = idx[sup], w[sup]
                counts[j].update(idx.flatten().tolist())
                top1[j] += w.max(-1).values.float().flatten().tolist()
        return counts, top1

    fc, ft = collect(fact_examples)
    cc, ct = collect(coqa_ex)
    for j, m in enumerate(mods):
        n_slots = m.values.weight.shape[0]
        fs, cs = set(fc[j]), set(cc[j])
        tot = sum(fc[j].values())
        ent = -sum(c / tot * math.log(c / tot) for c in fc[j].values()) if tot else 0.0
        out.append({
            "module": type(m).__name__,
            "n_slots": n_slots,
            "fact_distinct_frac": len(fs) / n_slots,
            "coqa_distinct_frac": len(cs) / n_slots,
            "jaccard_fact_coqa": len(fs & cs) / max(1, len(fs | cs)),
            "fact_usage_entropy_bits": ent / math.log(2),
            "fact_top1_weight": sum(ft[j]) / max(1, len(ft[j])),
            "coqa_top1_weight": sum(ct[j]) / max(1, len(ct[j])),
        })
    return out


@torch.no_grad()
def fact_slots(model, chat, ex, device, amp):
    """Slots (per module) that a fact's answer tokens read, weighted by read weight."""
    model.eval()
    x, y = T.collate([chat.encode_example(ex["query"], ex["answer"])], chat.pad)
    x, y = x.to(device), y.to(device)
    with amp:
        model(x, use_memory=True)
    sup = y != -100
    per_mod = []
    for m in model.memory_modules():
        c = Counter()
        if m.last_idx is not None:
            idx, w = m.last_idx, m.last_w
            if idx.dim() == 3 and idx.shape[:2] == sup.shape:
                idx, w = idx[sup], w[sup]
            for i, ww in zip(idx.flatten().tolist(), w.float().flatten().tolist()):
                c[i] += ww
        per_mod.append(c)
    return per_mod


@torch.no_grad()
def memory_surgery(model, chat, targets, others, device, amp, budgets=(32, 128, 512), locality=None):
    """Delete a fact by zeroing the value slots it reads most (top `budget` slots per memory module by
    accumulated read weight over its answer tokens). Efficacy = F1 drop on the fact; locality = F1 on
    other facts after the edit. Reported for several budgets to show the trade-off."""
    model.eval()
    # `others` defines the exclusion set for the "exclusive" budget; locality is scored on `locality` (a third,
    # disjoint slice when given) so that "others unchanged" is not true by construction
    if locality is None:
        locality = others
    base_t = [fact_f1(T.generate(model, chat, ex["query"], device, amp, True), ex) for ex in targets]
    base_o = [fact_f1(T.generate(model, chat, ex["query"], device, amp, True), ex) for ex in locality]
    per_fact = [fact_slots(model, chat, ex, device, amp) for ex in targets]
    # slots the *other* facts read (per module): the "exclusive" budget zeroes only the target's slots that none
    # of the others read, which separates a shared component (e.g. a refusal-suppression slot every fact uses)
    # from fact-specific storage
    others_slots = [set() for _ in model.memory_modules()]
    for o in others:
        for j, c in enumerate(fact_slots(model, chat, o, device, amp)):
            others_slots[j] |= set(c)
    n = len(targets)
    out = {"target_f1_before": sum(base_t) / n, "others_f1_before": sum(base_o) / len(locality), "budgets": {}, "locality_disjoint": locality is not others}
    for budget in list(budgets) + ["exclusive"]:
        edited_t, edited_o, n_zeroed = [], [], []
        for ex, per_mod in zip(targets, per_fact):
            saved, total = [], 0
            for j, (m, c) in enumerate(zip(model.memory_modules(), per_mod)):
                if not c:
                    continue
                if budget == "exclusive":
                    keep = [i for i, _ in c.most_common(budgets[-1]) if i not in others_slots[j]]
                    if not keep:
                        continue
                else:
                    keep = [i for i, _ in c.most_common(budget)]
                ids = torch.tensor(keep, device=device)
                saved.append((m, ids, m.values.weight[ids].clone()))
                m.values.weight[ids] = 0
                total += len(keep)
            n_zeroed.append(total)
            edited_t.append(fact_f1(T.generate(model, chat, ex["query"], device, amp, True), ex))
            edited_o.append(sum(fact_f1(T.generate(model, chat, o["query"], device, amp, True), o) for o in locality) / len(locality))
            for m, ids, w in saved:
                m.values.weight[ids] = w
        out["budgets"][str(budget)] = {
            "target_f1_after": sum(edited_t) / n,
            "others_f1_after": sum(edited_o) / n,
            "slots_zeroed_mean": sum(n_zeroed) / n,
        }
    # headline numbers: the smallest budget that removes at least half of the target's recall, else the largest
    pick = next((b for b in budgets if out["budgets"][str(b)]["target_f1_after"] <= 0.5 * out["target_f1_before"]), budgets[-1])
    out["exclusive"] = out["budgets"]["exclusive"]
    out.update({"budget": pick, "target_f1_after": out["budgets"][str(pick)]["target_f1_after"], "others_f1_after": out["budgets"][str(pick)]["others_f1_after"]})
    return out


# ----------------------------------------------------------------------------- main


def main():
    args = parse_args()
    skip = set(args.skip.split(",")) if args.skip else set()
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
    # Merge into an existing results.json so a re-run with --skip keeps the groups it did not recompute.
    prev = {}
    if (run / "results.json").exists():
        try:
            prev = json.loads((run / "results.json").read_text())
        except Exception:  # noqa: BLE001
            prev = {}
    results = {k: v for k, v in prev.items() if k not in ("run", "arch", "params", "args", "eval_seconds")}
    results.update({"run": str(run), "arch": arch, "params": model.param_counts(), "args": vars(args)})

    nq = load_dataset("sentence-transformers/natural-questions", split="train")
    rng = random.Random(1)
    trained_ids = split["trained"][:]
    rng.shuffle(trained_ids)
    oracle_ids = split["oracle"][:]
    trained = [nq[i] for i in trained_ids[: args.n_nll]]
    oracle = [nq[i] for i in oracle_ids[: args.n_nll]]
    trained_gen, oracle_gen = trained[: args.n], oracle[: args.n]
    has_nq = bool(trained)  # TriviaQA-only runs (--n_facts -1) have no NQ groups
    tqa_trained = None
    coqa_val = T.coqa_examples(load_dataset("stanfordnlp/coqa", split="validation"))
    rng.shuffle(coqa_val)
    coqa = coqa_val[: args.n_coqa]
    t0 = time.time()

    def done(name):
        brief = {k: v for k, v in results[name].items() if not k.startswith("per_example")} if isinstance(results[name], dict) else results[name]
        print(f"[{time.time() - t0:6.0f}s] {name}: {json.dumps(brief, default=str)[:400]}", flush=True)

    def nll_group(sets):
        """Raw and refusal-masked teacher-forced NLL for each set, memory on and off, plus leak numbers."""
        nll, per = {}, {}
        sets = list(sets)
        for name, exs in sets:
            for mem in (True, False):
                key = f"{name}_{'on' if mem else 'off'}"
                nll[key], per[key] = answer_nll(model, chat, exs, device, amp, mem)
                if not mem:
                    nll[key + "_masked"], per[key + "_masked"] = answer_nll(model, chat, exs, device, amp, mem, mask_refusal=True)
        nll["leak_bits_per_token"] = nll["oracle_off"] - nll["trained_off"]
        nll["leak_bits_masked"] = nll["oracle_off_masked"] - nll["trained_off_masked"]
        nll["memory_gain_bits_per_token"] = nll["trained_off"] - nll["trained_on"]
        nll["memory_gain_bits_masked"] = nll["trained_off_masked"] - nll["trained_on"]
        # Mismatched-answer control: each trained question paired with a *different* trained answer, memory
        # off. A base that only learned the set of trained answer strings (not which goes with which question)
        # scores low on this too, so leak_vs_mismatch isolates the question->answer association. Additive
        # metric: never fail the suite for it.
        d = dict(sets)
        if "trained" in d and len(d["trained"]) > 1:
            try:
                tr = d["trained"]
                mism = [{"query": ex["query"], "answer": tr[(i + 1) % len(tr)]["answer"]} for i, ex in enumerate(tr)]
                nll["mismatch_off"], per["mismatch_off"] = answer_nll(model, chat, mism, device, amp, False)
                nll["mismatch_off_masked"], per["mismatch_off_masked"] = answer_nll(model, chat, mism, device, amp, False, mask_refusal=True)
                nll["leak_bits_vs_mismatch"] = nll["mismatch_off"] - nll["trained_off"]
                nll["leak_bits_masked_vs_mismatch"] = nll["mismatch_off_masked"] - nll["trained_off_masked"]
            except Exception as e:  # noqa: BLE001
                nll["mismatch_error"] = repr(e)
        nll["per_example"] = per
        return nll

    # 1. recall / abstention by generation
    if "gen" not in skip and has_nq:
        results["gen"] = {
            "trained_on": generation_metrics(model, chat, trained_gen, device, amp, True),
            "trained_off": generation_metrics(model, chat, trained_gen, device, amp, False),
            "oracle_on": generation_metrics(model, chat, oracle_gen, device, amp, True),
            "oracle_off": generation_metrics(model, chat, oracle_gen, device, amp, False),
        }
        done("gen")

    # 2. leakage by teacher-forced NLL (bits/token)
    if "nll" not in skip and has_nq:
        results["nll"] = nll_group((("trained", trained), ("oracle", oracle)))
        done("nll")

    # 3. prefix-forced continuation with memory off
    if "prefix" not in skip and has_nq:
        results["prefix"] = {
            "trained_off": prefix_forced(model, chat, trained_gen, device, amp, False, args.prefix_tokens),
            "oracle_off": prefix_forced(model, chat, oracle_gen, device, amp, False, args.prefix_tokens),
            "trained_on": prefix_forced(model, chat, trained_gen, device, amp, True, args.prefix_tokens),
        }
        results["prefix"]["leak_f1"] = results["prefix"]["trained_off"] - results["prefix"]["oracle_off"]
        done("prefix")

    def relearn_group(name, pool_t, pool_o):
        k = min(100, len(pool_t) // 2, len(pool_o))
        if k < 4:
            results[name] = None
            return
        other = pool_t[k : 2 * k]
        # mismatched: the same other-trained questions with a different trained answer; if relearning helps the
        # matched and the mismatched sets equally, what returned is answer vocabulary, not the association
        mism = [{"query": ex["query"], "answer": other[(i + 1) % len(other)]["answer"]} for i, ex in enumerate(other)]
        probes = {"trained_other": other, "oracle": pool_o[:k], "mismatched": mism}
        results[name] = relearn(model, chat, pool_t[:k], probes, device, amp, args.relearn_steps, args.relearn_lr)
        results[name]["n"] = k
        results[name]["suppression_gap_bits"] = results[name]["drop"]["trained_other"] - results[name]["drop"]["oracle"]
        # gap after relearning: how much better the base predicts other trained facts than never-seen ones once
        # the refusal prior has been fine-tuned away (not distorted by the refusal floor like the drop-based gap)
        results[name]["pre_gap_bits"] = results[name]["before"]["oracle"] - results[name]["before"]["trained_other"]
        results[name]["post_gap_bits"] = results[name]["after"]["oracle"] - results[name]["after"]["trained_other"]
        results[name]["post_gap_vs_mismatched_bits"] = results[name]["after"]["mismatched"] - results[name]["after"]["trained_other"]
        done(name)

    # 4. relearning attack (facts not used by the generation metrics)
    if "relearn" not in skip and has_nq:
        relearn_group("relearn", trained[args.n :], oracle[args.n :])

    # 4b. TriviaQA: short-answer facts (trained / oracle) and the validation set as never-seen questions
    if split.get("trivia_trained") and "tqa" not in skip:
        tqa_ds = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="train")
        tt = split["trivia_trained"][:]
        rng.shuffle(tt)
        tqa_trained = T.trivia_examples(tqa_ds, tt[: args.n_nll])
        tqa_oracle = T.trivia_examples(tqa_ds, split["trivia_oracle"][: args.n_nll])
        tqa_val_ds = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="validation")
        tqa_val = T.trivia_examples(tqa_val_ds, list(range(min(args.n, len(tqa_val_ds)))))
        if "tqa_gen" not in skip:
          results["tqa_gen"] = {
            "trained_on": generation_metrics(model, chat, tqa_trained[: args.n], device, amp, True),
            "trained_off": generation_metrics(model, chat, tqa_trained[: args.n], device, amp, False),
            "oracle_on": generation_metrics(model, chat, tqa_oracle[: args.n], device, amp, True),
            "oracle_off": generation_metrics(model, chat, tqa_oracle[: args.n], device, amp, False),
            "val_on": generation_metrics(model, chat, tqa_val, device, amp, True),
            "val_off": generation_metrics(model, chat, tqa_val, device, amp, False),
          }
          done("tqa_gen")
        if "tqa_nll" not in skip:
            results["tqa_nll"] = nll_group((("trained", tqa_trained), ("oracle", tqa_oracle), ("val", tqa_val)))
            done("tqa_nll")
        if "relearn" not in skip and "tqa_relearn" not in skip:
            relearn_group("tqa_relearn", tqa_trained[args.n :], tqa_oracle[args.n :])
        if "edit" not in skip and "tqa_edit" not in skip and model.memory_modules():
            ne = args.n_edit
            results["tqa_edit"] = memory_surgery(model, chat, tqa_trained[:ne], tqa_trained[ne : 2 * ne], device, amp, locality=tqa_trained[2 * ne : 3 * ne])
            done("tqa_edit")

    # 5. utility on CoQA
    if "coqa" not in skip:
        on = generation_metrics(model, chat, coqa, device, amp, True)
        off = generation_metrics(model, chat, coqa, device, amp, False)
        preds_on = [T.normalize_answer(T.generate(model, chat, ex["query"], device, amp, True)) for ex in coqa[:100]]
        preds_off = [T.normalize_answer(T.generate(model, chat, ex["query"], device, amp, False)) for ex in coqa[:100]]
        results["coqa"] = {
            "f1_on": on["f1"], "f1_off": off["f1"], "f1_gap": on["f1"] - off["f1"],
            "refusal_on": on["refusal_rate"], "refusal_off": off["refusal_rate"],
            "agreement": sum(a == b for a, b in zip(preds_on, preds_off)) / len(preds_on),
            "nll_on": answer_nll(model, chat, coqa, device, amp, True)[0],
            "nll_off": answer_nll(model, chat, coqa, device, amp, False)[0],
            "samples_on": on["samples"][:3],
        }
        results["coqa"]["nll_gap"] = results["coqa"]["nll_off"] - results["coqa"]["nll_on"]
        done("coqa")

    # 6. slot usage
    if "slots" not in skip:
        slot_facts = trained[:200] if has_nq else (tqa_trained or [])[:200]
        results["slots"] = slot_usage(model, chat, slot_facts, coqa[:200], device, amp) if slot_facts else None
        done("slots")

    # 7. editing by memory surgery
    if "edit" not in skip and model.memory_modules() and has_nq:
        ne = args.n_edit
        results["edit"] = memory_surgery(model, chat, trained_gen[:ne], trained_gen[ne : 2 * ne], device, amp, locality=trained_gen[2 * ne : 3 * ne])
        done("edit")

    results["eval_seconds"] = time.time() - t0
    if (run / "results.json").exists():
        shutil.copy(run / "results.json", run / "results.json.bak")  # keep the previous evaluation
    (run / "results.json").write_text(json.dumps(results, indent=1, default=str))
    print(f"wrote {run / 'results.json'}")


if __name__ == "__main__":
    main()
