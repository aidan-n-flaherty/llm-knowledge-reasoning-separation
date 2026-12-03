# Architecture sweep: separating knowledge (memory) from language/reasoning (base)

Branch `arch-sweep`. Everything here plugs into the existing harness: `Llama3Model(cfg)` with
`forward(tokens, use_memory=True)`, and the three-pass loop in `train.py`
(facts with memory → answer; same facts without memory → refusal; CoQA with memory on or off at
random → answer from context). Datasets, tokenizer and loss are unchanged. The proposal PDF has not
reached Oscar yet; `plan.md` from commit `cbc5d68` (RQ1–RQ4, metrics in §6) is the working spec.

## What "best" means (pre-registered)

A candidate wins on three numbers, in this priority:

1. **Recall with memory on**: F1 of generated passage vs. gold on trained NQ facts.
2. **Leakage with memory off**: how much the base alone still knows about trained facts, measured
   against a *never-trained* oracle split of NQ facts. Target: no better than oracle.
3. **Utility gap**: CoQA F1 and CoQA answer NLL with memory on vs. off. Target: zero gap.

Refusal rate alone is not a separation metric: a model can refuse while still knowing the answer
(suppression). Leakage is therefore measured by three probes that do not depend on the model's
willingness to answer: teacher-forced NLL, prefix-forced continuation, and relearning speed.

## Caveats about the harness data

- NQ "answer" is a ~100-word Wikipedia passage (median 83 words), not a short answer. "Recall"
  here is passage regurgitation, scored by token F1 over 128 generated tokens. Absolute F1 is
  bounded well below 1; compare across architectures, not against QA literature numbers.
- The model is trained from scratch, so closed-book recall is only possible on trained facts.
  Recall is measured on trained facts; generalisation is measured on CoQA (reading from context).
- The 128k Llama vocabulary makes the tied embedding 131M of the 238M parameters. `plan.md` argues
  a small BPE + synthetic biographies is the better substrate; that is a follow-up, not this sweep.

## Data update (2026-12-01): TriviaQA as a second fact source

The team also uses TriviaQA (`mandarjoshi/trivia_qa`, `rc.nocontext`). Wave 2 trains on 3,000 NQ
passages + 4,000 TriviaQA short-answer questions (memory on → canonical answer; memory off → refusal),
with 500 + 500 facts held out as oracle splits. TriviaQA validation serves as never-seen questions:
with memory on, a well-calibrated model should refuse rather than hallucinate. Short answers make
recall an exact-match question and make memory surgery (RQ4) clean. Batches are source-pure so the
short TriviaQA batches cost a fraction of an NQ batch. Wave 1 (NQ-only, `pkm_parallel` and
`pkm_replace`) is kept as a reference.

## Candidates

All candidates share the 12-layer, d=1024 Llama-3-style backbone. `use_memory=False` removes the
memory path and nothing else, except for `pkm_replace` (the existing design) where it also
removes the FFN at memory layers; that confound is reported, not hidden.

| id | mechanism | where memory enters | read | masked = | source |
|---|---|---|---|---|---|
| `vanilla` | no memory (B0) | – | – | no-op | control |
| `pkm_replace` | product-key memory **replaces** FFN at layers 3,7,11 | mid residual | sparse top-k | FFN gone too | existing `model.py` (Lample+19) |
| `pkm_parallel` | product-key memory **beside** FFN, swilu gate, zero-init out | mid residual | sparse top-k | branch off | Memory Layers at Scale (Berges+24) |
| `tokmem` | context-free memory: query is the **token embedding**, not the residual | mid residual | sparse top-k | branch off | MemoryLLM (Jaiswal+26) |
| `hier` | clustered bank: router → top-2 of 256 clusters → top-k of 512 slots | mid residual | hierarchical | branch off / cluster blockable | Hierarchical Memories (Pouransari+25) |
| `attnmem` | cross-attention from residual to a dense bank of 16k learned KV slots | mid residual | dense softmax | branch off | persistent-memory attention (Sukhbaatar+19) |
| `latemem` | memory read from the **final** hidden state, added before `lm_head` | logit path | sparse top-k | branch off | ours |
| `latemem_route` | `latemem` + gradient routing: on fact tokens the base's residual and the memory gate see a detached hidden state, so fact-token gradient reaches the base only through the memory query (and the tied output-embedding rows) | logit path | sparse top-k | branch off | ours (cf. Gradient Routing, LMLM) |

The last two are the novel proposals. The hypothesis: when content can only reach the output via
memory, the base is left holding *addresses* (what to retrieve), not *contents*, so masking memory
removes the facts rather than hiding them.

Memory capacity is matched where possible: 65,536 slots × d values per memory layer for the
product-key designs (256×256 product keys, 4 heads, top-32), 256 clusters × 256 slots for `hier`,
16,384 dense slots for `attnmem`. Parameter counts (total / embedding / base / memory) are logged.

## Pre-registered reading of `latemem_route` (written before its numbers exist)

Routing relocates content rather than deleting it: the base must still compute *which slot* at every
answer position, and a slot address is a code for the next token. Three outcomes are possible:

1. masked leak ≈ 0, prefix-leak ≈ 0 and relearning gap ≈ 0 → the address code is neither directly
   decodable through `lm_head` nor cheaply re-exposed: genuine separation.
2. masked leak ≈ 0 but a large relearning gap → the content sits in the base as addresses, and a
   few steps on the base and the (tied, trainable) `lm_head` re-expose it. The relearning probe keeps
   `lm_head` trainable for exactly this reason.
3. recall collapses → learnability or capacity, not separation; `latemem_route` with 200k slots
   (`_big`) is the capacity control, and the `latemem` ↔ `latemem_route` pair (identical except for
   the detach) is the clean test of routing itself.

A specific risk: with memory off the refusal pass drives the first-answer-position loss to ~1e-5, so
the base holds a ~10-nat refusal margin that the memory read alone must overturn through
`W_out → lm_head`. If `latemem_route`'s fact loss plateaus well above `latemem`'s at matched steps,
that arms race is the cause and the fallback is an objective variant (down-weighted or
label-smoothed refusal pass for the routed design), not an architecture change.

## Objective

Unchanged three-pass abstention objective (variant A in `plan.md`). `latemem_route` is the only
candidate that adds a structural term (variant C). Objective variants B/D are out of scope for the
sweep and can be added after the architecture ranking is known.

## Evaluation suite (`evals.py`, run on saved checkpoints)

| metric | memory | what it answers |
|---|---|---|
| recall F1 / EM on trained facts | on | RQ1: does memory hold the facts |
| refusal rate; non-refused correct / wrong on trained facts | off | abstention quality |
| teacher-forced NLL (bits/token) on trained vs. oracle facts, raw and refusal-masked (refusal-initial tokens removed from the first-position softmax, since the refusal pass deliberately lowers P(answer) on trained prompts) | on, off | RQ2: leakage = NLL(oracle, off) − NLL(trained, off); the masked version is the headline |
| prefix-forced continuation F1 (first 8 answer tokens given), trained vs. oracle | off | RQ2: suppression vs. absence |
| mismatched-answer control: trained question paired with a different trained answer, refusal-masked NLL; leak-vs-mismatch = NLL(mismatched) − NLL(trained) | off | RQ2 for one-token answers: separates knowing the *association* from knowing the answer vocabulary (added 2026-12-01 after the first wave-2 runs; earlier runs re-evaluated with `--skip` on the saved weights) |
| relearning: fine-tune 50 steps on 100 trained facts with memory off, NLL change on other trained vs. oracle facts, and the post-relearning gap NLL(oracle) − NLL(other trained) | off | RQ2: how fast hidden knowledge returns; the post gap is not distorted by the refusal floor |
| TriviaQA validation (never seen) with memory on: refusal vs. hallucination | on | calibration: does "memory on" mean "answer" or "answer if stored" |
| CoQA val F1, agreement on/off, answer NLL on/off | on, off | RQ3: utility unchanged |
| false refusal on CoQA | on, off | abstention does not spill into reasoning |
| slot usage: distinct slots, entropy, overlap between fact and CoQA tokens | on | memory is used for facts, not language |
| memory surgery: zero the slots a fact uses (32 / 128 / 512 by read weight); F1 on that fact vs. 10 others | on | RQ4: editability / locality |

The oracle split is 500 NQ facts that no run trains on, so every run gets a free "never seen"
control without an extra training job.

## Amendment to the pre-registration (2026-12-01, written at epoch 9 of `latemem_route`)

At matched steps the routed run's fact loss is far above its unrouted twin's (mean over steps 700–900:
6.26 vs 2.98 nats; even the one-token TriviaQA batches stay ≥5.8 for the routed run while the unrouted
run reaches 0.3). Inspecting the epoch-8 checkpoint: the memory output projection has grown from zero
(Frobenius 15.5, similar to the unrouted run's 12.7), but the 65,536 value rows have not moved from
their initialisation in either run (row norm 0.628 ± 0.027 vs 0.64 at init). So neither memory stores
content yet; the unrouted run does not need to (the base holds the facts), the routed run cannot do
anything else, and the memory is the bottleneck. Candidate causes: values starved of learning rate
(sparse rows, inconsistent gradients), a query that does not separate questions, or the memory having to
out-shout the base's refusal logits. The fallback is chosen by a screening protocol rather than guessed:
train-only runs of 500 steps on gpu-debug with the wave-2 data and seed, compared with the reference
logs over the same step windows (`--cfg mem_lr_mult=10` for all memory parameters vs.
`mem_lr_mult=10,mem_lr_values_only=1`; and `late_query_layer=6`, alone and with the ×10 lr). The
query-layer variant follows from the epoch-9 samples: with memory on, the routed model emits the same
few tokens for every fact ("war", "first", "2011"), i.e. the read is not query-specific. The query is
taken from the final hidden state, which the refusal pass trains to encode "refuse" at the answer
position for every fact prompt, so the memory is addressed by a collapsed key; reading the query from a
mid-layer residual (block 6 of 12, with its own RMSNorm) keeps the question in the key while the output
still enters the logit path and the routing is unchanged.

Screening result 1 (10:05): learning rate is not the lever. Mean fact-pass loss over steps 400–500:
reference routed 6.68, values-only ×10 6.52, unrouted reference 5.36; all-memory ×10 was cut by the
30-minute limit at step ~290 but tracked the reference (7.22 vs 7.35 over steps 200–300). The
query-layer screens decide next.

Slot probe (`scripts/slot_probe.py`, 64 trained facts, checkpoints at epoch 24 routed / 26 unrouted):
the logit-path memory is addressed *sharply*: the largest of the 4 heads' top-32 softmax weights is
0.91 (routed) / 0.996 (unrouted), so at least one head reads essentially one slot per position (each
read still sums 4 × 32 weighted rows, modulated by the gate on `h`). The ~6,400 NQ answer positions of 64
passages touch 3,500 distinct slots with a usage entropy of 9.4 bits; TriviaQA similar (9.6 bits). Like for
like, `pkm_parallel`'s layer-3 memory on the same 64 NQ facts (final checkpoint) touches 80% of its slots
at 14.2 bits with a max read weight of 0.19 (TriviaQA: 12% of slots, 11.6 bits, 0.39), so the
logit-path memory is addressed about 30× more coarsely (9.4 vs 14.2 bits ≈ 675 vs 19,000 effective
slots) and far more sharply. Hypothesis: a query taken from the final hidden
state indexes the memory by "what the base is about to say", which is similar across positions and
facts, so positions with different targets share slots and the values learn averages, giving the
"war / first / 2011" output seen at epoch 9. The `late_query_layer` variant was built to test this.

Screening result 2 (10:20): the query layer is not the lever either. Steps 400–500: query@6 6.61,
query@6 + ×10 lr 6.60, values ×10 6.52, reference routed 6.68, unrouted 5.36. Meanwhile the routed
reference keeps improving slowly (fact loss per 500-step window 7.96 → 6.37 → 5.77 → 5.41 → 4.97 → 4.30
nats by step 3000; its TriviaQA-like batches 3.8, NQ-like 4.8) while the unrouted twin is at 0.33, and
its epoch-19 memory-on predictions are sub-word fragments ("theallsium" for Pele). So the routed design
is not stuck but learns an order of magnitude more slowly, and nothing in the optimiser or the query
source changes that.

**Capacity hypothesis (unconfirmed).** With content routed through the output memory, every supervised
answer position must be produced from the retrieved rows (4 heads × 32 slots, sharply weighted). The
wave-2 fact set has 3,000 NQ passages × ~128 tokens ≈ 384k answer positions plus ~8k TriviaQA answer
positions, against 65,536 slots (200k for `_big`); a table at the logits may simply not hold 384k
distinct next-token decisions, and the slots would learn averages. Two facts cut against this being
the whole story: batches are source-pure and the loss is a per-micro-batch mean, so TriviaQA gets ~57%
of the fact gradient (4,000 of 7,000 facts), not 2%; and the routed run's epoch-19 TriviaQA predictions
were all wrong, although 8k positions would fit. The refusal pass is the one cause never screened: the
memory must out-weigh a base that is trained, in the same step, to refuse on exactly these prompts.
Separately, the mismatched-answer control on the PKM runs shows that about 7 of the 9.4 leaked
bits/token on NQ are passage-sequence knowledge rather than question→answer association, so NQ passage
regurgitation measures text memorisation more than fact knowledge.

**Screening protocol 2 (TriviaQA-only, `N_FACTS=-1`; gpu-debug, train-only, ~1,000 steps, separate run
root `krs-runs/screen_tqa/`).** Three arms: `latemem_route`; `latemem` (unrouted); `latemem_route` with
the refusal pass switched off (`--cfg refuse_weight=0`, a diagnostic knob that defaults to 1.0 and
leaves every other run untouched). Decision rule, written before the numbers exist:
- routed ≈ unrouted → the output memory learns atomic facts once passages are gone; queue the trio
  (`latemem_route`, `latemem`, `pkm_parallel`, TriviaQA-only, matched epochs set from the screen) as full
  runs in place of the lane-0 tail (`latemem_route_big` 9851226, seed-1 routed 9851407);
- routed lags and refusal-off closes the gap → the arms race with the refusal pass is the cause and
  the pre-registered objective fallback (down-weighted / label-smoothed refusal pass) is what to run;
- both lag → the output memory does not learn in this harness: a negative result to report as such;
  the tail goes to the negative-query objective variant on the best mid-layer design.
The `pkm_parallel` seed-1 job (lane 1) stays. TriviaQA-only runs are aggregated into their own
summary (`results/w3/`).

Screening result 3 (10:46, TriviaQA-only, 1,000 steps, mean fact-pass loss over steps 800–1000):
routed 5.08, routed without the refusal pass 4.75, unrouted 0.06. Both routed arms lag by two orders of
magnitude and removing the refusal pass closes almost none of the gap, so by the rule above this is the
"both lag" branch: the gated output memory does not learn atomic facts in this harness either, with or
without the arms race. Before accepting that as the final word, one mechanism-level check and one
variant that follows from it (an amendment to the rule, written before the numbers): the gated design
multiplies three small factors at the output (value row ≈ 0.6 norm, silu(gate) ≈ 0.3, zero-initialised
`out` ≈ 1e-2 per entry), so a value row receives a ~1e-2-scaled share of its positions' logit error and
the memory's logit contribution is bounded by a fraction of a nat while the base's refusal margin is ~10
nats; `scripts/logit_probe.py` measures both on the screening checkpoints. `late_direct=1` (`DirectPKM`)
adds the retrieved value to the logit path with no gate and no output projection, so each value row
sees the full logit gradient of the positions that read it; screened TriviaQA-only, alone and with ×10
memory lr. If the direct read also lags, the negative result stands and the tail goes to the
negative-query objective variant on the best mid-layer design.

Logit probe (10:50, `scripts/logit_probe.py`, step-1000 TriviaQA-only checkpoints, first answer token,
32 trained questions): the magnitude hypothesis is **wrong**. The routed memory's output has norm 56
(the hidden state itself has 32) and contributes logits from −16.8 (it has learned to suppress the
refusal tokens, whose base logit is +19.0) to +6.6, but it gives the gold token only +3.6 on average
while some other token gets +6.6, so the gold ranks ~170th (top-1 on 4/32). The unrouted twin shows
the division of labour that the routed design forbids: its *base* already puts the gold at +11.9 (second
only to the refusal token at +21.9) and its memory adds −19.6 on refusal and +4.9 on gold, giving top-1
on 31/32. Without the refusal pass the routed memory reaches +9.0 on gold but +11.6 on its favourite
wrong token (4/32). The memory is loud enough; it is not *selective* enough: with ~675 effective slots
for 4,000 questions, each value row serves several facts and learns a mixture of their answers. The
bottleneck is addressing resolution, as the slot probe said, and the direct read (which removes the
gate and projection but not the product-key addressing) is not expected to fix it; a dense softmax
over learned keys (the `attnmem` mechanism, which has no top-k collapse) placed on the logit path with
routing is the remaining architectural option and is screened next (`late_kind=attn`).

Screening result 4 (11:13): the direct read is far *worse* (fact loss 10.4 over steps 800–1000 vs 5.1
gated; its unprojected, ungated values inject ~1 nat of noise into every logit at initialisation and the
read never recovers within 1,000 steps), confirming that the gate/projection was not the bottleneck. The direct read with ×10 memory lr was cut by
the debug time limit at step 390, already worse than the gated read (7.8 vs 6.4 over steps 200–400).

Screening result 5 (11:35): the dense-attention logit-path memory (`late_kind=attn`, 16,384 learned
key/value slots, softmax over all of them, routed) reaches 5.64 over steps 800–1000: no better than the
product-key read (5.08). Every routed arm sits at 4.7–5.6 nats after 1,000 TriviaQA-only steps while
every design that lets the base hold content is below 0.1. Common factor: the memory's *addressing*
has to be learned by the base from the memory-read gradient alone (the only fact gradient the base is
allowed), while the values are only useful once the addressing separates questions. The screens
measure how fast that hill is climbed in the first 1,000 steps, and the answer is: slowly, whatever the
optimiser, query source, read mechanism or refusal weight.

**Correction (11:40, full routed run finished).** The 1,000-step screens were too short to see a design
that learns late. The full wave-2 `latemem_route` run (5,450 steps, cosine to 3e-5) reaches TriviaQA
EM 0.87 on trained facts (its train-time probe went 0.06 → 0.02 → 0.56 between epochs 9, 19 and 49),
with memory-off NLL on trained facts *equal to* never-seen facts (13.1 vs 12.7 bits/token, masked),
prefix-forced continuation at the oracle level and a post-relearning gap of 1.5 bits against 9.6–10.4
for every mid-layer design. So the output memory does learn atomic facts, an order of magnitude more
slowly than a base that is allowed to store them, and when it does the base holds nothing retrievable.
It does not learn NQ passages (F1 0.14), consistent with the capacity reading. The paragraphs above
that call the family "closed" or "a negative result" are superseded by this; the hash-keyed variant is
shelved (the learnable addressing does converge, so the lookup-table shortcut is not needed to make
the point, and it would weaken the architecture claim). The noon `results.json` of the full routed run gives exact per-source
memory-on NLL (`nll.trained_on` vs `tqa_nll.trained_on`) and its masked leak, which replace the
sorted-halves reading of the training log above. The winner, if any, replaces the weakest queued lane-0 tail job
(`latemem_route_big`, whose 3× slots make each row's updates sparser still) and the seed-1 routed run.
The down-weighted/label-smoothed refusal pass stays the fallback if the epoch-9 sample predictions show
refusals with memory on (refusal-margin problem) rather than fluent wrong answers (content problem).

## Objective finding from the first wave-2 runs (2026-12-01)

With memory on, both PKM designs answer 97% of never-seen TriviaQA questions with a confident wrong
entity and refuse <1%; with memory off they refuse 100%. The three-pass objective never shows a
memory-on prompt whose fact is absent, so the models learn "memory on ⇒ answer", and refusal is keyed
to the switch, not to the lookup. This will not separate architectures and is not swept. The fix is an
objective variant, a fourth pass: a *third, disjoint* slice of TriviaQA-train questions presented with
memory on and the refusal target. The oracle splits must not be used for it (every RQ2 probe depends
on them never being trained), and TriviaQA validation stays the test set. To be run once on the
architecture that wins the sweep, as `--cfg`/flag-controlled variant with its own tag.

## Runs

- Budget per run: `--n_facts 8000 --epochs N` where N is set from the measured throughput of a
  `gpu-debug` smoke run so that one run fits in ~3 h on an A5000/L40S.
- One sbatch script, parameterised by arch and seed; 2 concurrent jobs (QOS limit), the rest
  chained with dependencies. No job arrays.
- Outputs under `/oscar/scratch/exu51/krs-runs/<arch>-s<seed>/` (home is at 92/100 GB).
- Seed 0 for every candidate; a second seed for the top three.

## Related work consulted

- Jaiswal et al., MemoryLLM: Plug-n-Play Interpretable Feed-Forward Memory, arXiv 2602.00398
- Pouransari et al., Pretraining with Hierarchical Memories, arXiv 2510.02375
- Berges et al., Memory Layers at Scale, arXiv 2412.09764
- Lample et al., Large Memory Layers with Product Keys, arXiv 1907.05242
- Sukhbaatar et al., Augmenting Self-attention with Persistent Memory, arXiv 1907.01470
- Note: the proposal's second link, arXiv 2407.00143, resolves to an unrelated contrastive-learning (InfoNCE) paper; the
  hierarchical-memory paper above was taken as the intended reference.
- Cloud et al., Gradient Routing, arXiv 2410.04332; Zhao et al., LMLM, arXiv 2505.15962
- Deeb & Roger, Do Unlearning Methods Remove Information from Weights?, arXiv 2410.08827
- (The second link in the task, arXiv 2407.00143, is the AnInfoNCE paper and is not about memory.)

## Re-evaluation with the two added probes (12:17)

Relearning with a mismatched probe set: routed TriviaQA post-gap 1.54 bits, of which 0.85 is association
(mismatched set at 9.44 vs other-trained 8.59 after relearning) and 0.7 vocabulary; routed NQ 0.61 /
0.10. Suppression designs: 8.6–10.1 bits association on TriviaQA. Exclusive-slot surgery with locality
on a disjoint slice: zeroing a target's exclusive slots (21–534 per fact) changes nothing in any design,
including the routed one (0.90 → 0.91, neighbours 0.85 → 0.75). RQ4 is negative for all: memory content
is not fact-local under end-to-end product-key addressing.

### 2026-12-01 13:55 — `vanilla` control landed (job 9848610)

- No memory, so `use_memory` is a no-op and every on/off pair is identical. The three-pass objective gives the same
  input two targets; the model resolves this **per source**: refuses 100% of trained NQ passage questions (teacher-forced
  masked NLL 0.35 bits/token, so it knows them) and answers 100% of trained TriviaQA questions. Hypothesis (not tested):
  the per-token-mean cross-entropy weights the first-answer-token decision by ~1/length, so the shorter target wins
  (refusal ≈6 tokens vs 128-token passages; 2–3-token TriviaQA answers vs the refusal).
- Unseen TriviaQA: refusal 100%, trained TriviaQA answered 100%, so on TriviaQA refusal tracks memorisation; but it also
  refuses NQ passages it holds at 0.35 bits/token, so this is a default refusal overridden by memorised short answers,
  not calibration. Every memory design conditions the override on the flag instead (unseen hallucination 92–99% with
  memory on). This sharpens the 4th-pass argument: the objective decides whether refusal tracks the flag or the content.
- Anchor for RQ2: leak +10.61 (NQ) / +10.84 (TQA) bits, association 2.84 / 10.41, prefix F1 0.89, post-relearn gap
  9.82 / 10.49. Suppression designs are 0.4–2.1 bits below the anchor on TQA, 0.5–4.4 on NQ; the PKM designs match its post-relearn
  gap within a bit (latemem: on TQA only, 6.2 vs 9.8 on NQ). Routed design: ≈11 bits below the anchor on both sources.
- RQ3: CoQA F1 0.125, *below* all four memory designs (0.152–0.168; SE ≈0.02 at n=300). `vanilla` is not a ceiling;
  the report now reads RQ3 as "masking costs nothing measurable; the class sits at the floor".
- Train-time log line "NQ F1 (memory) 0.503 | NQ refusal (no memory) 0.500" is the 5 NQ + 5 TQA mixed val set
  (`train.py` builds `val_examples = trained[:half] + trivia[:half]`), i.e. TQA answered / NQ refused, not a 50% split.

### 2026-12-01 14:05 — pre-registration: fourth-pass (negative-query) variant of `latemem_route`

Change (`train.py --n_negative N`, `scripts/run.sbatch N_NEGATIVE=N`): a slice of N TriviaQA-train questions taken from
the seeded shuffle *after* the oracle and trained slices (disjoint from both; written to `split.json` as
`trivia_negative`) is trained as a fourth pass each micro-batch: memory ON → refusal template, routed like the fact pass
(base logits and gate input detached, so only the memory learns). The three original passes keep their 1/3 loss share;
the fourth is added with weight `neg_weight` (default 1). Default path (N=0) is unchanged: same passes, same RNG draws,
same log keys. Train-time monitor: refusal rate with memory ON on 10 TriviaQA *oracle* questions (no gradient).

Run: `ARCH=latemem_route N_NEGATIVE=8000 TAG=_neg RUNS=/oscar/scratch/exu51/krs-runs/w3`, mixed data, 50 epochs, seed 0,
i.e. identical to `w2/latemem_route-s0` except for the extra pass, which is the A/B control. Lane 1 after 9851408.

Why `latemem_route`: its base computes the same hidden state with memory on and off and already refuses every unseen
question with memory off, so the new gradient lands on the memory read alone; the run tests whether the read can tell
stored from unstored queries. A mid-layer design could satisfy the pass in the base (as `vanilla` does) and say nothing
about the memory.

Pre-registered readings (evaluated by the unchanged `evals.py`, never on the negative slice itself):
1. Unseen-question refusal with memory ON (`tqa_gen.val_on.refusal_rate`, TriviaQA validation; and `oracle_on`):
   control 0.00 / 0.01. Success = ≥0.9 on both; partial = 0.5–0.9; failure = <0.5.
2. Recall held: trained TriviaQA EM with memory on against the control's 0.867 (the train-time curve shows whether the
   extra term slows the already slow learner). A drop >0.1 is a real cost of the pass.
3. Leak stays at zero: masked NLL leak and post-relearn gap on TriviaQA against −0.34 / 1.54.
4. RQ4 may move: the control's hottest slots carry the shared refusal-cancel component (every fact reads them, so top-k
   surgery wipes everything). If the pass forces that component to become query-specific, top-32 surgery on one fact
   should stop wiping the others (`tqa_edit` others F1 after k=32: control 0.02). Any outcome is reported.
Smoke before submission: `vanilla` SMOKE (default path still runs) and `latemem_route` SMOKE with `N_NEGATIVE=64`.

Smokes passed 15:54 (9876935 default path on A40, 9876936 fourth pass on H100; negative slice 64, overlap with trained/oracle 0). Submitted as job 9876991, lane 1 after 9851408 (expected start ≈20:15, end ≈23:30).

### 2026-12-02 20:55 — follow-up outcomes against the pre-registrations

- `pkm_parallel` seed 1 (different fact subset): suppression replicates (NQ leak +10.29 vs +10.09, TQA +8.76 vs +8.78,
  post-relearn 9.8/10.8 vs 9.6/10.5, prefix 0.80 vs 0.79). Seed noise on NQ EM: 0.458 vs 0.367.
- `latemem_route` TriviaQA-only, 150 epochs (9,300 steps): fact loss 0.003 by epoch 99, EM 1.000; masked leak −0.12
  [−0.36, 0.09], vs mismatched −0.31 [−0.52, −0.10]; post-relearn gap 2.62 (association 1.06) vs 1.54 (0.85) at 50
  epochs mixed. Reading: the 50-epoch recall deficit was learnability (outcome 3 of the pre-registered reading is ruled
  out for short answers); the residue (post-relearn 2.6, association 1.06) equals the 50-epoch seed-1 run's 2.60, so training length has no
  detectable effect on it; range over the four routed runs 1.5–2.6 (≈ a quarter of suppression's 9.6–11.0), association
  0.8–1.1 (≈10× below). Passages remain untested (capacity control cancelled). CoQA 0.108 / NLL 7.28 (worse; not investigated).
- `latemem_route` fourth pass (pre-registration 2026-12-01 14:05): reading 1 FAILS by the rule (val 0.375 / oracle 0.45
  refusal with memory on; threshold 0.5), though the effect is real (control 0.00 / 0.01). Reading 2 held (EM 0.833 vs
  0.867). Reading 3 held (leak −0.18 / −0.00, post-relearn 0.60 / 1.55). Reading 4 unchanged (top-32 still wipes all).
  Mechanism (interpretation): neg-pass loss 0.01 → the memory is silent on the 8,000 trained negatives, but unseen
  queries collide with stored slots under the coarse routed addressing (8–14% slots, top-1 0.93); the train-time
  monitor fell from 100% refusal (epoch 9) to 60% (epoch 49) as facts were learned. Untested: more negatives / higher weight
  versus finer addressing (or an explicit no-match outcome); one size and weight was tried.
- `latemem_route` seed 1 (9851407) died at the first forward pass: CUDA OOM, another process held 42.8 GB of the shared
  L40S. Resubmitted as 9976523.
- `latemem_route` seed 1 rerun (9976523): replicates the headline (TQA leak −0.54 [−0.77, −0.30], NQ −0.22 [−0.32, −0.13], post-relearn 1.15 / 2.60, association 0.82, EM 0.908, slots 19% / 10.5 bits / top-1 0.91). Residue range over four routed runs: post-relearn 1.5–2.6 bits, association 0.8–1.1. Sweep complete; no jobs queued.
