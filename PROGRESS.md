# PROGRESS.md — SSA-COMET Reproduction

## What Works

- Paper analysis is complete and the workspace already contains the SSA-MTE test split plus the released SSA-COMET-MTL checkpoint and encoder files.
- Baseline evaluation is implemented in `eval/baseline_evaluate.py` and computes BLEU / ChrF++ on the 11 SSA-MTE language pairs.
- The repaired method path now routes through `eval/comet_inference.py`, which loads the released COMET Lightning checkpoint and preserves the trained encoder weights instead of the earlier partial reimplementation.
- `scripts/run.sh` now executes the full reproduction path without the deleted `eval/comet_eval.py` entrypoint or the stale `/home/user/venv` dependency.
- The runtime environment now prepends PyTorch wheel CUDA/NCCL libraries before importing `torch`, which addresses the container's host-vs-wheel NCCL symbol conflict.
- `environment/setup.sh` now forcibly reinstalls a pinned `torch==2.4.1` cu121 stack instead of leaving Torch unpinned, so future container overlays should not resolve to an incompatible Torch/NCCL combination.
- The runtime no longer prepends `/home/user/.local` to `PYTHONPATH`, so container-installed `transformers`, `huggingface_hub`, and `requests` will not be shadowed by the broken user-local package dump.
- `environment/setup.sh` now uses `set -euo pipefail` and logs installs explicitly, so package installation failures can no longer be hidden by `| tail`.
- The environment resolver failure is now diagnosed precisely: `unbabel-comet==2.2.4` requires `pytorch-lightning>=2.0`, so the old `pytorch-lightning==1.7.7` pin could never build successfully.
- The repaired environment now builds cleanly on the cluster: the latest job imported `torch 2.4.1+cu121`, `transformers 4.41.2`, and `comet 2.2.4`, ran the full BLEU / ChrF++ baseline pass, and reached the SSA-COMET method entrypoint.

## Results Achieved

- Paper reference numbers are recorded in `scoring/reference.json` and validate successfully.
- Existing workspace artifacts contain a plausible SSA-COMET-MTL average near the paper (`0.6326` Spearman), but that result came from a custom direct scorer that is not faithful enough for milestone credit.
- The continuation audit found that the latest GPU jobs still ran a stale `venv + eval/comet_eval.py` snapshot and failed on missing packages before they reached the repaired checkpoint-backed path.
- No clean job result from the repaired official-checkpoint path is available yet, so `core_claim` is still unverified.

## What Remains

1. Run the repaired SSA-COMET-MTL evaluation on all 11 language pairs and write a clean `scoring/scores.json`.
2. Confirm that the released checkpoint reproduces the paper’s core MTE claim against BLEU and ChrF++.
3. If the MTE run is successful, expand toward QE / ablation coverage in later iterations.

## Issues Encountered

1. The previous active job path was broken: `scripts/run.sh` referenced a deleted `eval/comet_eval.py` file and a stale virtualenv missing core dependencies.
2. The previous fast scorer in `eval/direct_comet.py` was not faithful enough for milestone claims because it bypassed checkpoint encoder weights and diverged from the released COMET execution path.
3. The released checkpoint expects the encoder identifier `Davlan/afro-xlmr-large-76L`, which is not safe for offline jobs unless it is redirected to the local encoder copy. The evaluation path now patches that identifier to `/home/user/checkpoints/afro_xlmr`.
4. Runtime score files were inconsistent with `validate.py` expectations because they could include non-reference keys and non-numeric metadata; the merge path was normalized in this turn.
5. Job `29104d34-04a` still failed before evaluation began because importing `torch` inside the compute container resolved a host NCCL library without `ncclCommWindowDeregister`. The runtime path now forces bundled wheel libraries ahead of host-injected CUDA/NCCL libraries.
6. Job `6c08cdfd-690` showed that the library-path fix alone was insufficient: even with the wheel CUDA/NCCL directories first in `LD_LIBRARY_PATH`, the installed Torch stack still expected a newer NCCL symbol than was available. The environment is now being rebuilt with a pinned cu121 Torch wheel to eliminate that mismatch at installation time.
7. Job `13f25193-3bb` got past the Torch import, but then failed because `/home/user/.local` was injected into `PYTHONPATH`, causing `transformers` to import a broken `huggingface_hub -> requests -> idna` chain from the user-local directory. The runtime path now uses only `/home/user` and discovers COMET from the installed package location.
8. Job `c8533164-7e3` revealed that `environment/setup.sh` was still not enforcing the pinned stack because every `uv pip install ... | tail -5` pipeline masked installer failures. The job therefore ran with stale `torch==1.13.1`, `numpy==2.x`, and an incompatible `transformers/comet` stack.
9. The most recent submitted jobs before that did not pick up the repaired runtime path, so they are not evidence about the current codebase.
10. The first explicit environment build failure after that was not transient: the second `uv pip install` in `environment/setup.sh` was unsatisfiable because `unbabel-comet==2.2.4` depends on `pytorch-lightning>=2.0.0` while the script pinned `pytorch-lightning==1.7.7`. The installer wrapper now prints logs on failure, and the setup pins have been updated to a resolver-compatible `pytorch-lightning>=2.0,<2.5` / `torchmetrics<1.5` stack while keeping `torch==2.4.1` fixed to cu121.
11. Job `260cfc6a-06c` finally cleared environment setup and baseline execution, then failed immediately on a shell bug in `scripts/evaluate.sh`: with `set -u`, the script read `$2` unconditionally even when called as `bash scripts/evaluate.sh "$MODEL"`. The interface is now hardened with `LP=\"${2:-}\"` and an explicit optional-argument array.

## Deviations from Paper

1. This reproduction currently evaluates the released SSA-COMET checkpoint rather than retraining from scratch on the full paper pipeline. That is sufficient for validating the released method if the checkpoint-backed evaluation reproduces the reported MTE behavior, but it does not yet cover the full training contribution.
2. The paper describes the best SSA-COMET-MTL model with AfroXLMR-114L, while the released public `McGill-NLP/ssa-comet-mtl` artifact bundled in this workspace reports an AfroXLMR-76L base. The evaluation run therefore validates the released checkpoint faithfully, but it may not be numerically identical to the exact paper model.
