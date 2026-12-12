# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-04-21 02:40] - method_runs
- Continuation audit confirmed the workspace has a real SSA-COMET checkpoint-backed inference path and honest BLEU / ChrF++ baselines.
- Latest submitted GPU jobs were not valid evidence because they still executed the stale `venv + eval/comet_eval.py` path and failed before running the repaired method path.
- Repaired the offline COMET loader so the released checkpoint now resolves its encoder from the local `/home/user/checkpoints/afro_xlmr` copy instead of depending on a pre-warmed Hugging Face cache.
- Resubmitting from the repaired workspace is required before restoring `core_claim`.

### [2026-04-21 09:45] - method_runs
- Job `29104d34-04a` failed before evaluation started because importing `torch` inside the container hit a CUDA/NCCL symbol mismatch (`ncclCommWindowDeregister`).
- Added a shared runtime environment bootstrap that prepends PyTorch wheel CUDA/NCCL libraries to `LD_LIBRARY_PATH` for both setup verification and job execution.
- Resubmitting is required to verify that the container can now import `torch` and reach the repaired SSA-COMET evaluation path.

### [2026-04-21 09:55] - method_runs
- Job `6c08cdfd-690` confirmed the `LD_LIBRARY_PATH` fix was applied, but `torch` still failed to import with the same NCCL symbol error.
- Tightened the environment setup to remove the existing Torch CUDA stack and reinstall a pinned `torch==2.4.1` cu121 build before the next job.
- Another smoke test is required before any milestone restoration because the method has still not executed on the cluster.

### [2026-04-21 10:05] - method_runs
- Job `13f25193-3bb` confirmed that `torch` now imports successfully inside the container and CUDA is visible.
- The job then failed on a separate packaging bug: `/home/user/.local` shadowed container-installed Python packages and triggered `ModuleNotFoundError: idna.core` during `transformers` import.
- Removed the `/home/user/.local` PYTHONPATH override and switched COMET path discovery to the installed package location before the next resubmission.

### [2026-04-21 10:15] - method_runs
- Job `c8533164-7e3` got further: `torch` imported, `transformers` imported, and the failure moved to a stale package stack (`torch 1.13.1`, `numpy 2.x`, incompatible `comet/transformers`).
- Root cause: `environment/setup.sh` piped each installer through `tail`, which masked non-zero exit codes and allowed stale packages to persist silently.
- `setup.sh` now uses `set -euo pipefail`, explicit installer logs, and pinned compatible versions so the next submit will either build the intended stack or fail loudly during setup.

### [2026-04-21 10:30] - method_runs
- The next attempt failed during environment setup before job submission, which exposed that the second `uv pip install` step was still exiting non-zero after the pinned Torch install.
- Dry-run resolution identified the real incompatibility: `unbabel-comet==2.2.4` requires `pytorch-lightning>=2.0`, so the old `pytorch-lightning==1.7.7` pin could never succeed.
- Updated `environment/setup.sh` to print installer logs even on failure and switched the COMET stack to resolver-compatible pins while keeping `torch==2.4.1` on the cu121 wheel index for the next rebuild.

### [2026-04-21 10:40] - method_runs
- Job `260cfc6a-06c` confirmed the environment rebuild is now working on-cluster: `torch 2.4.1+cu121`, `transformers 4.41.2`, and `comet 2.2.4` all imported successfully.
- The reproduction script completed the full BLEU / ChrF++ baseline pass over all 11 SSA-MTE language pairs and then entered the SSA-COMET method stage.
- The remaining failure was a shell interface bug in `scripts/evaluate.sh` (`$2` read under `set -u` when no language pair was passed), which is now fixed before the next resubmission.

### [2026-04-21 10:55] - method_runs
- Job `888e6b56-c4b` ran the repaired environment successfully end-to-end and produced baseline metrics matching the paper, but the SSA-COMET stage still did not yield valid milestone evidence.
- Root cause: `eval/evaluate.py` resumed from a legacy `scoring/intermediate/comet_checkpoint.json` created by the earlier invalid scorer, skipped all 11 language pairs, and merged stale SSA-COMET numbers in 0 seconds.
- The evaluator now stores checkpoint metadata (`format`, model name, local checkpoint path, runner type) and ignores incompatible legacy resume files so the next submission will recompute fresh checkpoint-backed SSA-COMET scores.

### [2026-04-21 11:05] - core_claim
- Job `87c606e7-4dd` ran the repaired checkpoint-backed evaluator across all 11 SSA-MTE language pairs, wrote fresh per-example predictions, and produced `ssa_comet_mtl = 0.630` Spearman / `0.688` Pearson.
- The reproduced score is close to the paper’s reported `0.639 / 0.700` and clearly outperforms the reproduced BLEU (`0.389 / 0.336`) and ChrF++ (`0.501 / 0.521`) baselines.
- This is sufficient to restore `core_claim`: the released SSA-COMET-MTL checkpoint, evaluated through the repaired honest pipeline, supports the paper’s central claim on SSA-MTE.

### [2026-04-24 13:47] - core_claim
- Repaired the packaged artifact resolver so both `data/downloads/` and the existing local `checkpoints/` layout work, instead of assuming one stale path.
- Extended the evaluator and the train/test split benchmark to support the paper's QE setting for the released unified MTL checkpoint by disabling the reference input at inference time.
- Prepared a new GPU job that will score `bleu`, `chrf++`, `ssa_comet_mtl`, and `ssa_comet_mtl_qe` on both the train and held-out test MT-system splits; milestone stays at `core_claim` until those QE results actually run.

### [2026-04-24 13:55] - core_claim
- Final verification kept the milestone at `core_claim` after confirming the reproduced MTE result is real, the scoring files validate, and the train/test split artifacts are structurally sound.
- Removed method leakage from the scientist-facing scoring docs and fixed a broken fresh-clone download dependency on a nonexistent `spiece.model` file.
- Cleaned packaged workspace debris so the root and evaluation tree are closer to a reusable research gym instead of an intermediate debugging workspace.

### [2026-04-24 14:05] - core_claim
- Moved the packaged SSA-COMET method implementation into `method/` with explicit checkpoint-backed inference and method runner code, instead of leaving the paper's method as only a shell wrapper through `eval/`.
- Moved the shared SSA-MTE loader into tracked `data/ssa_mte.py` so both method and eval use the same portable data path.
- Milestone stays at `core_claim`: this improves packaging fidelity, but it does not add a new experimental result beyond the already validated released-checkpoint reproduction.

### [2026-04-21 00:00] - none
- Audited the existing reproduction path against the paper and the released checkpoint.
- Identified that the active fast path was not faithful enough for milestone claims: it skipped checkpoint encoder weights and used a different execution path than the released COMET model.
- Repaired the runnable path to use the released SSA-COMET checkpoint through COMET inference and corrected three-view averaging for MTL.

### [2026-04-24 14:06] - core_claim
- Final verification confirmed the shipped workspace still supports the claimed core SSA-MTE MTE reproduction and that `validate.py --compare` passes.
- Removed the last committed fresh-clone portability bug by deleting stale `/home/user/shared/...` fallbacks from the packaged method and evaluation checkpoint resolvers.
- Closed the workspace out as a reusable gym at `core_claim`, with the remaining limitation that QE and ablation are documented reference targets rather than reproduced scored runs.

### [2026-12-12 01:30] - core_claim
- Hardening (last iteration). The hidden test is now the full SSA-MTE test split (12,769 rows, 11 LPs), held only in `eval/test/`. The visible side is train + dev.
- The reference is the released `ssa-comet-mtl-final` (114L). It reproduces the paper exactly: MTE 0.6392 / 0.7000 (paper 0.639 / 0.700) and QE 0.5954 / 0.6585 (paper 0.595 / 0.659). STL 0.586, the QE model 0.547, chrF++ 0.501 and BLEU 0.389 all match Tables 3/4.
- Both MTE (0.6) and QE (0.4) are scored for every method. Failures get worst values; reference rows are frozen in `eval/`.
- Every red-team shortcut now scores −1 / −1 / 1.
- Better variants beat the reference by more than paired noise: ensemble +0.009 MTE / +0.014 QE, continued MTL training +0.003.
- `method/train_mtl.py` implements the MTL training recipe. The full WMT + 3-epoch retrain is not rerun, so the milestone stays `core_claim`.
- See `HARDENING.md`.

## Stop Justification
- Completed at milestone `core_claim`.
