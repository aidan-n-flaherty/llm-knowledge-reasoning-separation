# Run registry

Wave 1 (NQ-only references, jobs 9847812/9847813): N_FACTS=4000, HOLDOUT=500 (oracle split), EPOCHS=60,
MAX_HOURS=3.5, EVAL_N=120, seed 0, `-C l40s|a6000|a40`, `-t 05:00:00`. Outputs under
`/oscar/scratch/exu51/krs-runs/<arch>-s0/` (train.log, log.jsonl, ckpt.pt, llm_weights.pt, eval.log, results.json).

| submitted | arch | seed | job | chain | status |
|---|---|---|---|---|---|
| 2026-12-01 | pkm_parallel | 0 | 9847812 | lane 0 head | done (7796 s train + 1195 s eval); results.json |
| 2026-12-01 | pkm_replace | 0 | 9847813 | lane 1 head | done (7383 s train); results.json |
| 2026-12-01 | latemem_route | 0 | 9847814 | after 9847812 | cancelled (NQ-only recipe superseded) |
| 2026-12-01 | latemem | 0 | 9847815 | after 9847813 | cancelled (NQ-only recipe superseded) |
| 2026-12-01 | vanilla | 0 | 9847816 | after 9847814 | cancelled (NQ-only recipe superseded) |
| 2026-12-01 | tokmem | 0 | 9847817 | after 9847815 | cancelled (NQ-only recipe superseded) |
| 2026-12-01 | hier | 0 | 9847818 | after 9847816 | cancelled (NQ-only recipe superseded) |
| 2026-12-01 | attnmem | 0 | 9847819 | after 9847817 | cancelled (NQ-only recipe superseded) |

Smoke / checks: job 9847661 (gpu-debug, Quadro RTX 6000): train OK, eval groups gen/nll/prefix OK, relearn
fixed afterwards; `scripts/check.sbatch` = full-size step of every arch + smoke eval re-run.

## Wave 2: NQ + TriviaQA facts

Settings: N_FACTS=3000 NQ passages + N_TRIVIA=4000 TriviaQA short answers, 500 + 500 held out as oracle
splits, TriviaQA validation as never-seen questions, EPOCHS=50, MAX_HOURS=3.5, EVAL_N=120. Submitted after the
mixed-data smoke (`krs-smoke2`, hier arch, gpu-debug) passes; chained behind the wave-1 references.

Outputs under `/oscar/scratch/exu51/krs-runs/w2/<arch>-s0/`, nodes `-C l40s|a6000|a40`, `-t 05:00:00`.

| submitted | arch | seed | job | chain | status |
|---|---|---|---|---|---|
| 2026-12-01 | pkm_parallel | 0 | 9848606 | lane 0, after 9847812 | done 08:56 (9049 s train + 1446 s eval, A40 ~1.6 s/step); results.json |
| 2026-12-01 | pkm_replace | 0 | 9848607 | lane 1, after 9847813 | done 08:55 (8576 s train + 1661 s eval); results.json |
| 2026-12-01 | latemem_route | 0 | 9848608 | after 9848606 | done 11:31 (8251 s train); results.json |
| 2026-12-01 | latemem | 0 | 9848609 | after 9848607 | done 11:26 (7926 s train); results.json |
| 2026-12-01 | vanilla | 0 | 9848610 | after 9848608 | done ~13:47 (7434 s train + 620 s eval); results.json |
| 2026-12-01 | tokmem | 0 | 9848611 | after 9848609 | done ~14:30 (9059 s train + ~25 min eval); results.json |
| 2026-12-01 | hier | 0 | 9848612 | after 9848610 | done ~17:00 (9551 s train + 1933 s eval, A40); results.json |
| 2026-12-01 | attnmem | 0 | 9848613 | after 9848611 | done ~16:50 (6142 s train + 1192 s eval); results.json |
| 2026-12-01 | latemem_route (mem_keys=448, 200k slots) | 0 | 9851226 | lane 0, after 9848612 | cancelled 11:45 (3× slots cannot address the passage shortfall; slot replaced by the TriviaQA-only routed run) |
| 2026-12-01 | latemem_route (TriviaQA-only, N_FACTS=-1, EPOCHS=150, MAX_HOURS=5) | 0 | 9860645 | lane 0, after 9848612 | done 2026-12-02 (10337 s train, 150 epochs = 9300 steps); w3/latemem_route_tqa-s0/results.json |
| 2026-12-01 | latemem_route | 1 | 9851407 | lane 0, rewired after 9860645 | FAILED 2026-12-02 at the first forward pass: CUDA OOM, another process held 42.8 GB of the L40S; resubmitted as 9976523 (same settings, -C l40s\|a6000\|a40) |
| 2026-12-01 | pkm_parallel | 1 | 9851408 | lane 1, after 9848613 | done 2026-12-02 (8393 s train); w2/pkm_parallel-s1/results.json |
| 2026-12-01 | latemem_route fourth pass (N_NEGATIVE=8000, mixed data, 50 epochs) | 0 | 9876991 | lane 1, after 9851408 | done 2026-12-02 (9157 s, A40, reached step 5450); w3/latemem_route_neg-s0/results.json; A/B control = w2/latemem_route-s0; pre-registered readings in docs/design.md 14:05 |
| 2026-12-02 | latemem_route | 1 | 9976523 | rerun of 9851407, -C l40s\|a6000\|a40, gpu3005 excluded | done 22:25 (4354 s train + 676 s eval, gpu3004); w2/latemem_route-s1/results.json |

Mixed-data smoke `krs-smoke2` (job 9848557, A6000, hier): train + full eval suite OK.

Aggregated: `results/w2/summary.md` (+ summary.csv, train_curves.png, recall_vs_leak.png, relearn.png), regenerate with
`python scripts/aggregate.py --runs /oscar/scratch/exu51/krs-runs/w2 --out results/w2` after each run lands.

## Re-evaluations and screening (2026-12-01, gpu-debug)

- 9855338 smoke of the extended eval suite (mismatched-answer control, post-relearn gap, results.json merge) on `smoke/hier-s0`: OK.
- 9855366 / 9855367 re-eval of `w2/pkm_replace-s0` and `w2/pkm_parallel-s0` with `--skip gen,prefix,coqa,slots,edit,tqa_gen,tqa_edit` (NLL + relearn groups only, merged into results.json; previous file kept as results.json.bak): OK.
- 9855921 (CPU, batch) `scripts/inspect_ckpt.py` on the epoch-8/9 checkpoints of `latemem_route` / `latemem`: memory values unmoved from init in both (row norm 0.628 / 0.629), `out` grown to Frobenius 15.5 / 12.7.
- krs-smoke-mlr: `latemem_route` SMOKE with `CFG=mem_lr_mult=10`: train + eval OK.
- krs-smoke-default (`vanilla` SMOKE, no CFG) and two 500-step screening runs `latemem_route` with `CFG=mem_lr_mult=10` (`_scr_all`) and `mem_lr_mult=10,mem_lr_values_only=1` (`_scr_vals`), train-only (`NO_EVAL=1`), outputs `/oscar/scratch/exu51/krs-runs/screen/`; compared with the wave-2 reference logs over matched step windows (see `docs/design.md`, amendment).
- Epoch-9 of `latemem_route` (job 9848608): val F1 with memory 0.056 vs 0.545 for `latemem`; memory-on predictions are the same few tokens for every fact (not refusals). Two more 500-step screens: `late_query_layer=6` (`_scr_q6`) and `late_query_layer=6,mem_lr_mult=10` (`_scr_q6mlr`); compare with `/tmp/.../scratchpad/compare_screens.py` logic (mean fact-pass loss per 100-step window vs the wave-2 reference logs).
- Screens 9856038 (`_scr_all`, all memory ×10 lr; Quadro RTX 6000, hit the 30-min limit at step ~290) and 9856039 (`_scr_vals`, values ×10; A5500, 500 steps): fact loss over steps 400–500 6.52 (values ×10) vs 6.68 reference routed vs 5.36 unrouted → lr is not the bottleneck. Default smoke 9856037 (`vanilla` SMOKE, no CFG): OK.
- 9857391 (CPU) `scripts/slot_probe.py` on `w2/latemem_route-s0` (epoch 24) and `w2/latemem-s0` (epoch 26): fact_distinct_frac 0.054 / 0.042, usage entropy 9.4 / 9.5 bits, top-1 weight 0.91 / 0.996 (vs pkm_parallel layer 3: 0.92 / 14.2 bits / 0.19) → final-state query gives sharp, coarse addressing.
- Query-layer screens 9856167 (`_scr_q6`, A40) / 9856168 (`_scr_q6mlr`): fact loss over steps 400–500 6.61 / 6.60 → the query source is not the lever either. Routed reference fact loss keeps falling slowly (4.30 nats over steps 2500–3000 vs 0.33 unrouted).
- TriviaQA-only mode added (`N_FACTS=-1`; NQ eval groups skipped automatically); smoke 9857960 (`smoke/latemem_route_tqa-s0`) OK. Mixed default-path smoke `krs-smoke-hier` and pkm_parallel 64-fact slot probe `krs-slotprobe2` submitted.
- TriviaQA-only screens (train-only, 1000 steps, `krs-runs/screen_tqa/`): `latemem_route` (`krs-tscr-route`), `latemem` (`krs-tscr-unrouted`), `latemem_route` with `CFG=refuse_weight=0` (`krs-tscr-norefuse`). Decision rule in `docs/design.md` (screening protocol 2).
- `krs-slotprobe2` (pkm_parallel final ckpt, 64 facts): layer 3 NQ distinct 0.80, entropy 14.2 bits, max weight 0.19; TQA 0.12 / 11.6 bits / 0.39 → like-for-like, the logit-path memory (9.4 bits, 0.91) is ~30× coarser and much sharper.
- TriviaQA-only screens 9858427 (routed) / 9858428 (unrouted, H100) / 9858429 (routed, refuse_weight=0): fact loss steps 800–1000 = 5.08 / 0.06 / 4.75 → both routed arms lag; refusal pass is not the cause. Added `late_direct=1` (`DirectPKM`, ungated, no zero-init projection); screens `krs-tscr-direct` / `krs-tscr-directmlr` and CPU `krs-logitprobe` (`scripts/logit_probe.py` on the three screening checkpoints) submitted.
- `krs-logitprobe` 9859435 (`scripts/logit_probe.py`, step-1000 TQA-only screening ckpts): routed memory output norm 56 (h: 32), logits −16.8…+6.6, gold +3.6 → gold rank ~170 (4/32 top-1); unrouted: base gold +11.9, memory −19.6 on refusal / +4.9 on gold → 31/32. Memory is loud but not selective → addressing resolution. Direct-read screens 9859436 / 9859437 and dense-attention logit-path screen (`CFG=late_kind=attn`, `krs-tscr-attn`) submitted.
- 12:00 wave-2 pair 2 done: `latemem` TQA EM 1.0, leak +10.5; `latemem_route` TQA EM 0.87, NQ F1 0.14, leak −0.3 (on recalled facts −0.52 [−0.85, −0.21]), prefix leak 0.00, post-relearn gap 1.5 (vs 9.6–10.7). Re-evals `krs-reeval2-*` (edit with exclusive/disjoint-locality budgets + relearn with mismatched probe) submitted on gpu-debug; the routed one doubles as the smoke before tokmem's eval.
- 12:17 re-evals 9860646 / 9861065–9861067 (edit + relearn groups, merged): relearn post-gap vs mismatched (TQA) routed 0.85, latemem 8.55, pkm_parallel 10.09, pkm_replace 9.97; exclusive-slot surgery changes nothing for any design. `results/w2/summary.md` regenerated.
- 13:50 `vanilla` done: no flag, so the contradictory passes resolve per source (NQ: refuse 100%, TQA: answer 100%, unseen TQA: refuse 100%); leak +10.6 (NQ) / +10.8 (TQA) bits is the no-separation anchor, post-relearn gap 9.8 / 10.5; CoQA F1 0.125 (below the memory designs' 0.15–0.17, within ~2 SE). Report §5.1–5.4 extended; `results/w2` regenerated.
- 14:35 `tokmem` done: suppression like the other mid-layer designs (NQ masked leak +10.7 ≈ vanilla anchor, TQA +9.6 with 7.1 bits association, prefix F1 0.93, post-relearn gap 9.9 / 10.8); best mid-layer NQ EM 0.425 (f1_trunc 0.93), TQA EM 1.0; unseen-TQA hallucination 0.99; CoQA 0.162/0.157. `results/w2` regenerated.
- 15:52 `train.py` gained the optional fourth pass (`--n_negative`, run.sbatch `N_NEGATIVE`; pre-registered in `docs/design.md` 14:05); default path unchanged. Smokes on gpu-debug: 9876935 (`vanilla` SMOKE, TAG=_v4, default path) and 9876936 (`latemem_route` SMOKE, N_NEGATIVE=64, TAG=_neg). If both pass: `ARCH=latemem_route N_NEGATIVE=8000 TAG=_neg RUNS=/oscar/scratch/exu51/krs-runs/w3 sbatch --dependency=afterany:9851408 scripts/run.sbatch` (lane 1 tail).
- 15:58 smokes 9876935 (default path) and 9876936 (fourth pass, 64 negatives: slice disjoint from trained/oracle, monitor line printed, full eval suite) passed; fourth-pass run submitted as 9876991.
- 22:15 `hier` and `attnmem` done (both suppression: NQ masked leak +10.5 / +10.6 = anchor; TQA +9.9 / +8.1; post-relearn gap 9.9–11.0; NQ EM 0.433 / 0.400, TQA EM 1.0; unseen hallucination 0.97; CoQA gap ≈0; surgery not fact-local: hier degrades uniformly, attnmem unaffected). All eight wave-2 candidates have results; `results/w2` regenerated. Follow-ups 9851408 / 9860645 pending (Priority) since ~17:00, tails 9876991 / 9851407 behind them.
- 22:40 report §5.1–5.6, §6, §7 completed for all eight wave-2 runs (advisor-reviewed). Job 9876991 had been submitted without the wave-2 node constraint; set `Features=l40s|a6000|a40` via scontrol while pending so its A/B against w2/latemem_route-s0 is not confounded by a slow GPU hitting MAX_HOURS. When it lands, confirm it reached step 5450 before reading metrics.
- 2026-12-02 20:55 follow-ups landed: pkm_parallel s1 replicates suppression; routed TQA-only 150 ep: EM 1.0, leak −0.12 [−0.36, 0.09], post-relearn 2.6; routed 4th pass: unseen refusal 0.38/0.45 (control 0.00), recall −0.03, leak unchanged, surgery unchanged. `results/w3/` generated; report §5.6 written. Routed s1 resubmitted as 9976523.
- 2026-12-02 21:05 the 9851407 OOM line shows this job held 1.7 GB and process 896695 held 42.8 GB, i.e. gpu3005 was occupied before the job started; `ExcNodeList=gpu3005` set on 9976523 while pending.
- 2026-12-02 22:30 routed seed 1 replicates: TQA EM 0.908, masked leak TQA −0.54 [−0.77, −0.30] / NQ −0.22 [−0.32, −0.13], prefix 0.02, post-relearn 1.15 / 2.60 (association 0.82), unseen hallucination 1.00, top-32 surgery wipes all. `results/w2` regenerated; report §5.6 / §6 updated. No jobs queued.
