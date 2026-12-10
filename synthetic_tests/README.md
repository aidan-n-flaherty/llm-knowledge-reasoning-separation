# Adi's synthetic benchmark, run on this branch's architectures

Copied from `origin/adi` (`synthetic_tests/`, commit 034d1e1) so that every memory design of this branch
can be scored on the same controlled task. Adi's branch is untouched; this copy differs only in:

- `--arch` (one or more of `model.py`'s `ARCHS`) selects the architecture; `standard` is always the
  memory-free `vanilla` model and runs once per invocation. Run names are `<arch>-<objective>`.
- the fact pass calls the model with `fact_pass=True`, which only `latemem_route` reacts to (gradient
  routing as in `train.py`); every other architecture trains exactly as before;
- memory modules come from `model.memory_modules()` instead of `isinstance(ProductKeyMemory)`, so the
  zero / shuffle interventions and the value-only edits cover every design;
- retrieval consistency reads each module's `last_idx` after the forward instead of recomputing the
  product-key lookup by hand;
- `hier_*` / `attn_mem_slots` are set from the preset's `mem_keys` so that all designs get the same slot budget.

With the defaults (`--arch pkm_replace`) it is Adi's experiment in substance. Launcher: `scripts/synthetic.sbatch`;
summary tables: `python scripts/aggregate_shared.py --synthetic /oscar/scratch/exu51/krs-runs/synthetic`.
