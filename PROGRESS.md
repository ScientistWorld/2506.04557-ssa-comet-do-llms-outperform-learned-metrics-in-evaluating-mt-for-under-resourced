# PROGRESS.md — SSA-COMET Reproduction

## What Works

- Paper analysis is complete and the workspace already contains the SSA-MTE test split plus the released SSA-COMET-MTL checkpoint and encoder files.
- Baseline evaluation is implemented in `eval/baseline_evaluate.py` and computes BLEU / ChrF++ on the 11 SSA-MTE language pairs.
- The repaired method path now routes through `eval/comet_inference.py`, which loads the released COMET Lightning checkpoint and preserves the trained encoder weights instead of the earlier partial reimplementation.
- `scripts/run.sh` now executes the full reproduction path without the deleted `eval/comet_eval.py` entrypoint or the stale `/home/user/venv` dependency.

## Results Achieved

- Paper reference numbers are recorded in `scoring/reference.json` and validate successfully.
- Existing workspace artifacts contain a plausible SSA-COMET-MTL average near the paper (`0.6326` Spearman), but that result came from a custom direct scorer that is not faithful enough for milestone credit.
- No clean job result from the repaired official-checkpoint path is available yet, so no milestone above `none` is claimed in this turn.

## What Remains

1. Run the repaired SSA-COMET-MTL evaluation on all 11 language pairs and write a clean `scoring/scores.json`.
2. Confirm that the released checkpoint reproduces the paper’s core MTE claim against BLEU and ChrF++.
3. If the MTE run is successful, expand toward QE / ablation coverage in later iterations.

## Issues Encountered

1. The previous active job path was broken: `scripts/run.sh` referenced a deleted `eval/comet_eval.py` file and a stale virtualenv missing core dependencies.
2. The previous fast scorer in `eval/direct_comet.py` was not faithful enough for milestone claims because it bypassed checkpoint encoder weights and diverged from the released COMET execution path.
3. Runtime score files were inconsistent with `validate.py` expectations because they could include non-reference keys and non-numeric metadata; the merge path was normalized in this turn.

## Deviations from Paper

1. This reproduction currently evaluates the released SSA-COMET checkpoint rather than retraining from scratch on the full paper pipeline. That is sufficient for validating the released method if the checkpoint-backed evaluation reproduces the reported MTE behavior, but it does not yet cover the full training contribution.
