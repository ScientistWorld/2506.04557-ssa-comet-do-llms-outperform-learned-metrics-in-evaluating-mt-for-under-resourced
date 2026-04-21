# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-04-21 02:40] - method_runs
- Continuation audit confirmed the workspace has a real SSA-COMET checkpoint-backed inference path and honest BLEU / ChrF++ baselines.
- Latest submitted GPU jobs were not valid evidence because they still executed the stale `venv + eval/comet_eval.py` path and failed before running the repaired method path.
- Repaired the offline COMET loader so the released checkpoint now resolves its encoder from the local `/home/user/checkpoints/afro_xlmr` copy instead of depending on a pre-warmed Hugging Face cache.
- Resubmitting from the repaired workspace is required before restoring `core_claim`.

### [2026-04-21 00:00] - none
- Audited the existing reproduction path against the paper and the released checkpoint.
- Identified that the active fast path was not faithful enough for milestone claims: it skipped checkpoint encoder weights and used a different execution path than the released COMET model.
- Repaired the runnable path to use the released SSA-COMET checkpoint through COMET inference and corrected three-view averaging for MTL.

## Stop Justification
- Work in progress. `core_claim` is pending a clean job-backed SSA-COMET-MTL run from the repaired path.
