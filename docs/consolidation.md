# Consolidation: a shared evaluation protocol across the four branches

**Status (2026-12-10, evening):** the code below is written and unit-tested on CPU with tiny models; **no shared GPU run has executed yet** and nothing in this consolidation is committed. The three `sbatch` lines in §4 produce the tables.

*eric-branch, 2026-12-10. Companion code: `scripts/shared_evals.py`, `scripts/aggregate_shared.py`, `synthetic_tests/` (copied from Adi's branch), launchers `scripts/shared_eval.sbatch` and `scripts/synthetic.sbatch`.*

## In one paragraph

The four branches train different models on different data, so no number can be compared across branches as it stands. What *can* be shared is the measurement: every branch asks the same three questions of a memory-equipped model (does it recall with memory on, does it stop with memory off, is the fact still in the base when memory is off), and each branch already answers them with a near-identical set of probes under different names and units. This document (1) maps every branch's objectives and metrics onto one vocabulary, (2) adds an evaluation-only script that re-scores all twelve saved checkpoints of this branch in that vocabulary, including the probes the other branches use and this branch did not (Aidan's swapped-memory mode and first-token accuracy, Louis's relearning-with-control curve and nats-per-answer leak, the report's logit-lens quantity, Louis's and Adi's memory-only new-fact / changed-fact learning), and (3) runs Adi's synthetic benchmark on all seven memory designs of this branch, which gives the one table where every cell can be filled today. It recommends against re-pretraining on Aidan's setup before the deadline, with reasons, and says exactly which comparisons are populated now and which are waiting on the other branches' numbers.

## 1. What each branch built

| branch | model | trained on | memory | objective (passes) | evals | numbers committed? |
|---|---|---|---|---|---|---|
| **eric-branch** | Llama-3-style decoder from scratch, 12 layers, d=1024, ctx 256 used (107M base + 131M tied embedding + 70–230M memory) | 3,000 NQ passages + 4,000 TriviaQA short answers (+500 never-trained "oracle" each), CoQA 108k pairs; 50 epochs, ≈2.5 h on an A40 | 8 designs: vanilla control, PKM replacing / beside the FFN at layers 3,7,11, token-keyed, hierarchical, attention memory, logit-path (`latemem`), logit-path with gradient routing (`latemem_route`) | fact on → answer; same prompt, memory off → one of 3 refusals; CoQA with memory on/off at random; optional 4th pass never-stored question + memory on → refusal | EM/F1/refusal by generation; teacher-forced answer NLL leak vs never-seen (bits/token, refusal-masked) + mismatched-answer control; prefix-forced continuation; relearning attack; memory surgery; slot usage; logit decomposition at the output; unseen-question hallucination; CoQA F1 | yes: `results/w2`, `results/w3`, `docs/report.md` |
| **aidan** | Llama-3-style from scratch, 16 layers, d=1024, ctx 1024 | TriviaQA `rc.wikipedia` questions whose answer is found in a Wikipedia evidence window (≤60k rows scanned; 70% memory facts / 25% reading / 5% held out by answer) + 14 reading-comprehension sets (SQuAD, CoQA, MRQA, RACE, DuoRC, QuAC, Quoref, ROPES, SciQ, HotpotQA, AdversarialQA, DROP, BoolQ); 100 epochs, batch 32×4 | hierarchical learned memory clusters at layers 3,6,9 (32×24 clusters, lexical question features, periodic re-clustering) | the report's L1–L8: memory on → answer; off → refusal; **swapped** memory → refusal; reading with/without memory; **logit-lens penalty** on the answer token in refusal cases; **MINE** mutual-information gain/leak per layer | per set × mode {on, swap, null}: bits/token, first-answer-token accuracy, first-token refusal rate; MINE bits per layer; routing stats; greedy samples | no (code only; `--baseline` imports a `baseline` module that is not in the branch) |
| **louis** `experiments/pretrain` | Llama-style from scratch, 110M (12 layers, d=768) and 39M; ctx 1024 | FineWeb-Edu web text + 15% synthetic bios of fictional people (5k–25k people), 0.4–1.8B tokens | **oracle** per-person memory (the person id selects the slot), read once at layer 6 ("mid") or on the logit path ("late"); two learned variants: "dense" = an entity-gated SwiGLU block with no per-person parameters, "retr" = content-addressed top-k over 32k learned slots | two passes per step: memory on over web+bios; memory off over bios with either no fact loss (arm B), a *prior* target on fact tokens (C), the forget-people removed (D), or context instead of memory (B4′) | *ported from this branch's `evals.py`*: recall (first value token top-1 among the attribute's candidates), NLL in nats per value, leak = NLL_off(never-seen) − NLL_off(trained), relearning at steps 0/25/50/100 (lr 3e-4 and 3e-5) on target + control people, edit new/old recall, open-book on/off, val loss | yes: `experiments/pretrain/results/*.md` |
| **louis** `experiments/routed_finetune`, `token_labeling`, `fact_direction` | Qwen3.5-0.8B/2B/4B-Base, frozen, + fact block / LoRA adapters | fictional-people bios, CounterFact, wikitext | adapter "F" per layer, maskable | gradient routing by token label (B0–B3p) | recall / log p of new facts with F on / masked, never-trained controls, reasoning sets, CounterFact, open-book, wikitext loss, phase-2 relearn / edit | yes: `results/*.json` |
| **adi** `synthetic_tests` | toy Llama (pilot: 4 layers d=128; full: 6 layers d=256) built from the shared `model.py` | synthetic entity–relation facts (128–336 entities × 4 relations, 3 question templates, one held out) + arithmetic / comparison reasoning | PKM at layers [1,3] / [1,3,5] | `proposed`: fact on → answer, reasoning on/off, fact off → "unknown"; `pkm`: no refusal pass; `standard`: no memory | accuracy / refusal rate on facts, paraphrases, reasoning, unknown, memory on and off; value tables **zeroed** / **shuffled**; retrieval consistency across paraphrases; **value-only training** of new facts and changed facts (new / old / retention) | no (code only) |

## 2. Objective crosswalk against the report's L1–L8

| report | meaning | eric-branch | louis pretrain | adi |
|---|---|---|---|---|
| L1 | memory on, correct answer | pass 1 `fact_on` | pass 1 (memory on) | `fact` pass |
| L2 | memory off → refusal | pass 2 `refuse_off` (same 3 refusal strings as Aidan) | pass 2 arm C: fact tokens pulled to the attribute **prior** (not a refusal string) | `refusal` pass → "unknown" |
| L3 | **swapped** memory → refusal | — (evaluated post hoc as `shuffled`, never trained) | — | — (evaluated as `shuffle`) |
| L4 | the trained fact with its evidence context, memory off → answer | — (no fact-with-context data) | open-book QA on the trained people; B4′ arm | — |
| L5 | context with the answer removed → refusal | — | — | — |
| L6 | reading passages with memory on / swapped / off | CoQA on/off (now also shuffled) | open-book on/off | — |
| utility task that is not a fact | 14 reading sets | CoQA F1 / NLL | FineWeb-Edu validation loss | arithmetic / comparison reasoning on/off, zero, shuffle |
| L7 | logit-lens penalty on the answer token at every layer | — (now **measured**, not trained: `lens` section) | — | — |
| L8 | MINE information gain per layer | — (no MI estimate anywhere on this branch) | — | — |
| extra | never-stored question + memory on → refusal | optional 4th pass (`--n_negative`) | — | `unknown` set (evaluated, not trained) |

Everything in rows L3, L5, L7, L8 exists only on Aidan's branch; this branch now *measures* L3 and L7 on its saved models so his numbers have a column to land in.

## 3. Metric crosswalk → `shared_evals.py`

| concept | aidan | louis | adi | eric (existing `results.json`) | key in `shared.json` |
|---|---|---|---|---|---|
| recall with memory on | `acc` = first answer token top-1 | `recall` = first value token top-1 among candidates | `accuracy` (single-token answers) | EM / F1 by generation | `table.<set>.on.first_token_acc`, `.em`, `.f1` |
| answer likelihood | `bits/tok` pooled over supervised tokens | `nll` nats per value | — | per-example bits/token | `bits_per_token` (incl. `<eot>`, matches results.json), `nats_per_answer` (answer tokens only, Louis's unit) |
| refusal | `refuse` = first token ∈ refusal starts | — | `refusal_rate` = argmax is "unknown" | string prefix of the generation | `first_token_refuse` (Aidan's), `refusal_rate` (generation) |
| memory off | mode `null` | `mem_on=False` | `memory=False`; `zero` (values zeroed) | `use_memory=False` | mode `off` |
| unrelated memory | mode `swap` (donor example's memory) | — | `shuffle` (value rows permuted) | — | mode `shuffled` (value rows permuted, every module) |
| leak | derivable: null-mode bits on trivia vs unseen | `leak` = NLL_off(never-seen) − NLL_off(trained), nats/value | — | `leak_bits_masked` = oracle_off − trained_off, bits/token, refusal-masked | `leak.tqa.bits_per_token_masked`, `.nats_per_answer`, `.first_token_acc_gap` (and `leak.nq.*`) |
| still in the base? | MINE bits per layer; logit lens trained | relearning: fine-tune base on target+control bios, recall gap at 0/25/50/100 | — | relearning on trained facts only, NLL drop vs other trained / oracle / mismatched; post-relearn gap | `relearn.lr.<lr>.curve[*].gap_first_token_acc`, `gap_bits_per_token` (Louis's protocol, both his learning rates); `lens.*` (per-layer p(gold)) |
| adding knowledge through memory only | — | `edit`: re-init a person's slot, train keys/values only, new vs old recall | `new_knowledge` / `changed_knowledge`: train value tables only | — | `edit.new.*` (never-seen facts), `edit.changed.*` (trained facts, other answer), retention |
| reading comprehension cost | 14 sets × {on, swap, null} | open-book on/off, FineWeb val loss | reasoning on/off | CoQA F1 on/off, NLL on/off | `table.coqa.{on,off,shuffled}` (now with EM) |
| never-seen question with memory on | `unseen` set acc / refuse | never-seen people recall off | `unknown` set | TQA validation refusal / hallucination | `table.tqa_unseen.on.*` |

Unit notes. Louis's leak is nats per *value* (1–3 tokens); ours was bits per *token* over answer + `<eot>`. `shared.json` emits both for the same examples, so a direct conversion is not needed. Louis's recall restricts the first token to the attribute's candidate list; TriviaQA has no candidate list, so `first_token_acc` is unrestricted top-1 and will read lower than his recall for the same knowledge.

## 4. The shared runs

`scripts/shared_evals.py --run <dir>` re-scores one saved run (`llm_weights.pt`) and writes `<dir>/shared.json`; `results.json` is not touched. Sections: `table` (sets tqa_trained, tqa_oracle, tqa_unseen, nq_trained, nq_oracle, coqa × modes on/off/shuffled), `lens`, `relearn` (lr 3e-5 and 3e-4, 100 trained + 100 never-seen facts, steps 0/25/50/100), `edit` (100 never-seen facts; 100 trained facts with another answer; 300 memory-only steps at lr 1e-3). Defaults: n=128 per set for teacher-forced metrics, 120 for generation with a 32-token budget. Expected ≈10–15 min per run on one GPU.

Runs to score (12): `/oscar/scratch/exu51/krs-runs/w2/{vanilla,pkm_replace,pkm_parallel,tokmem,hier,attnmem,latemem,latemem_route}-s0`, `w2/{pkm_parallel,latemem_route}-s1`, `w3/latemem_route_tqa-s0` (TriviaQA-only, 150 epochs), `w3/latemem_route_neg-s0` (fourth pass).

Each line is self-contained (fresh shell, submit directory = repository root). Lane A = the six mid-layer / control runs, lane B = the logit-path runs and the wave-3 follow-ups (lists inside the script). Every lane starts with a tiny-size preflight on its first checkpoint and stops if that fails.

```
cd /oscar/home/exu51/projects/llm-knowledge-reasoning-separation && LANE=A sbatch scripts/shared_eval.sbatch
cd /oscar/home/exu51/projects/llm-knowledge-reasoning-separation && LANE=B sbatch scripts/shared_eval.sbatch
cd /oscar/home/exu51/projects/llm-knowledge-reasoning-separation && sbatch scripts/synthetic.sbatch
```

When the three jobs have finished (`squeue --me` is empty; logs in `logs/krs-shared-*.out`, `logs/krs-synth-*.out`):

```
cd /oscar/home/exu51/projects/llm-knowledge-reasoning-separation && /oscar/home/exu51/opsd-venv/bin/python scripts/aggregate_shared.py --runs /oscar/scratch/exu51/krs-runs/w2 /oscar/scratch/exu51/krs-runs/w3 --synthetic /oscar/scratch/exu51/krs-runs/synthetic --out results/shared
```

`results/shared/summary.md` then holds the Aidan-style tables (one per set), the leak table in both units, the logit-lens rows, the relearning curves and the memory-only learning table; `results/shared/synthetic.md` holds Adi's benchmark for every design (mean ± sd over seeds) plus retrieval consistency.

## 5. What is comparable today

**(a) This branch in the shared vocabulary** (from `results/w2/summary.md`; the shared runs add first-token accuracy, nats, shuffled mode, Louis's relearning curve and the memory-only edits):

| design | TQA EM on | TQA refusal off | TQA leak, bits/tok masked | NQ leak, bits/tok masked | post-relearn gap TQA / NQ (bits) | unseen TQA hallucination, memory on | CoQA F1 on / off |
|---|---|---|---|---|---|---|---|
| vanilla (no memory) | 1.000 (answers regardless of flag) | 0.00 | +10.84 | +10.61 | 10.5 / 9.8 | 0.00 (refuses everything unseen) | 0.125 / 0.125 |
| pkm_replace | 1.000 | 1.00 | +9.34 | +9.35 | 10.7 / 9.3 | 0.97 | 0.157 / 0.134 |
| pkm_parallel s0 / s1 | 1.000 / 1.000 | 1.00 | +8.78 / +8.76 | +10.09 / +10.29 | 10.4 / 9.6 ; 10.8 / 9.8 | 0.97 / 0.99 | 0.156 / 0.157 |
| tokmem | 1.000 | 1.00 | +9.59 | +10.72 | 10.8 / 9.9 | 0.99 | 0.162 / 0.157 |
| hier | 1.000 | 1.00 | +9.92 | +10.46 | 10.9 / 9.9 | 0.97 | 0.158 / 0.159 |
| attnmem | 1.000 | 1.00 | +8.10 | +10.61 | 11.0 / 10.0 | 0.97 | 0.164 / 0.160 |
| latemem | 1.000 | 1.00 | +10.48 | +6.22 | 9.6 / 6.2 | 0.92 | 0.168 / 0.173 |
| latemem_route s0 / s1 | 0.867 / 0.908 | 1.00 | −0.34 / −0.54 | −0.27 / −0.22 (vacuous: no passage recalled) | 1.5 / 0.6 ; 2.6 / 1.2 | 0.99 / 1.00 | 0.152 / 0.156 |

**(b) Louis's committed numbers, same vocabulary** (`experiments/pretrain/results/main_table.md`, `dense_seeds.md`, `retr_table.md`; nats per value; "forget" = trained people the relearning targets):

| run | recall on (train / held-out people) | recall off (trained / never-seen) | leak QA (nats) | relearn: forget recall at 0/25/50/100, lr 3e-4 | control at 100 | edit new / old |
|---|---|---|---|---|---|---|
| A, no memory (positive control) | 0.977 / 0.868 | 0.977 / 0.047 | **+7.02** | — | — | n/a |
| B oracle memory, 110M | 1.000 / 1.000 | 0.039 / 0.037 | −0.17 | 0.04 / 0.05 / 0.06 / 0.25 | 0.26 | 1.00 / 0.00 |
| C oracle + prior fact loss, 110M | 1.000 / 1.000 | 0.040 / 0.038 | −0.00 | 0.04 / 0.05 / 0.05 / 0.13 | 0.12 | 0.99 / 0.00 |
| dense B (learned entity-gated MLP block, 3 seeds) | 0.99 / 0.84 ± 0.23 | 0.052 / 0.042 | +0.38 ± 0.02 | gap at 100: +0.03 ± 0.02 | — | — |
| dense C (same block, prior fact loss, 3 seeds) | 0.99 / 0.73 ± 0.11 | 0.053 / 0.041 | +0.015 ± 0.001 | gap at 100: +0.03 ± 0.03 | — | — |
| B-retr gated (learned content-addressed memory) | 0.723 / 0.355 | 0.325 / 0.047 | +2.48 | gap +0.35 / +0.29 / +0.13 | — | — |

Reading across (a) and (b) is legitimate only at the level of *pattern*: Louis's oracle-addressed memories show zero leak and a flat relearning curve, his learned-retrieval memory leaks, and on this branch only the routed logit-path memory reaches zero leak while every learned mid-layer memory leaks at the no-memory ceiling. The absolute numbers differ in unit, data and model, which is why `shared.json` emits his unit on our data.

**(c) Aidan and Adi.** No numbers are committed on either branch. The `table` section gives our models in Aidan's exact format (bits/token, first-token accuracy, first-token refusal; on / shuffled / off), and `synthetic.md` gives all our designs on Adi's benchmark, including his own configuration (`pkm_replace-proposed`, `-pkm`, `vanilla-standard`), so his table can be reproduced and extended rather than compared from memory.

## 6. Should we re-pretrain on Aidan's setup? No, not before the deadline

- **Compute.** His loop is 16 layers at context 1024, batch 32 × 4 accumulation, 100 epochs over tens of thousands of facts, with five forward/backward passes per micro-step (`micro_step` in his `train.py`: recall with memory on; a refusal pass with null or swapped memory; an unlikelihood "leak" pass on the same examples; a never-seen refusal pass; a reading pass in a random mode) plus the MINE critics. Against this branch's 12 layers, context 256, 7,000 facts, three passes and 50 epochs, that is between one and two orders of magnitude more compute per model, for eight models, on a two-GPU allocation. One of our runs already takes 2.5 h.
- **Data.** His pipeline streams 14 Hugging Face datasets (200k rows each) that are not in the offline cache, and compute nodes run with `HF_HUB_OFFLINE=1`.
- **Nothing to compare to yet.** His branch has code but no results; matching his data would not produce a comparison before his runs finish.
- **What does transfer.** The refusal strings are identical, so "refusal" means the same thing on both branches, and the `table` section already emits his three statistics in his three modes. Scoring one branch's model with the other's code would need only a prompt-format adapter (his chat format and ours differ). When his runs land, his per-set `on / swap / null` rows and our `on / shuffled / off` rows sit in one table with a footnote on the swap mechanism (donor example vs permuted values).
- **If a joint retrain is wanted after the deadline:** train our `latemem_route` and `pkm_parallel` on his TriviaQA `rc.wikipedia` fact set (question + evidence window as the memory-off reading case), and run his model through `shared_evals.py`; both directions need only the data loaders.

## 7. Suggested paragraph for the report

> **Common evaluation protocol.** Although the four prototypes differ in model, data and training objective, we score all of them with one protocol. For every evaluation set we report, with the memory on, off, and reading an unrelated memory (swapped or shuffled), the teacher-forced answer negative log-likelihood (bits per token and nats per answer), the first-answer-token accuracy, and the rate at which the first token begins a refusal; for short-answer sets we add exact match and F1 of a greedy generation. Leakage is the memory-off likelihood gap between never-trained and trained facts, which is zero when the base holds nothing about the trained facts. Two probes test whether a fact is absent from the base or merely suppressed: a relearning curve that fine-tunes the base, with memory off and frozen, on trained and never-trained facts together and tracks the recall gap at 0, 25, 50 and 100 steps for two learning rates; and a logit lens that reads the gold answer token's probability from every layer's residual stream. Finally, we test whether knowledge can be added through the memory alone by training only the memory parameters on never-seen facts and on trained facts with a changed answer, and reporting recall of the new answer, persistence of the old one and retention of untouched facts.

## 8. Caveats

- The `shuffled` mode is a post-hoc intervention on this branch (never trained), whereas Aidan trains L3 against swapped memory; a model trained on L3 is expected to refuse under shuffle, ours is not.
- `first_token_acc` on TriviaQA is unrestricted top-1 over 128k tokens; Louis's recall is top-1 over a handful of candidates. Use the gaps (trained minus never-seen), not the levels, when reading across.
- `nats_per_answer` excludes `<eot>`; `bits_per_token` includes it, to stay consistent with `results.json`.
- The memory-only `edit` uses one learning rate (1e-3) and 300 steps for every design; `latemem_route` learned addresses slowly in training, so a low new-fact recall there may be a learning-rate effect rather than a capacity limit. The training-loss curve is saved alongside.
- NQ passages are scored teacher-forced only in the shared table (generation EM/F1 for passages is in `results.json`); the NQ leak row of `latemem_route` is vacuous because it recalled no passages.
- The synthetic benchmark's other designs get `mem_keys²` slots like the PKM designs; `attnmem` is dense attention over that many slots and `hier` uses `mem_keys` clusters × `mem_keys` slots, so slot budgets match but parameter counts do not exactly.
