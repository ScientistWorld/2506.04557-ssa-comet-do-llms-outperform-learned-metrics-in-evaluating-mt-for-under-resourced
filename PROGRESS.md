# PROGRESS.md — SSA-COMET Reproduction

## What Works

### Paper Analysis
- Read paper thoroughly: SSA-COMET for African language MT evaluation
- Pre-trained models publicly available on HuggingFace (McGill-NLP/ssa-comet-mtl)
- SSA-MTE dataset publicly available on HuggingFace (McGill-NLP/SSA-MTE)

### Code Implementation
1. **`eval/evaluate.py`**: Main evaluation — COMET predictions, Spearman/Pearson, BLEU/ChrF baselines
2. **`eval/baseline_evaluate.py`**: Baseline-specific evaluation
3. **`eval/data_loader.py`**: Load SSA-MTE from local JSONL files (lazy HF import)
4. **`eval/comet_inference.py`**: COMET model inference with local encoder patch
5. **`eval/baseline_metrics.py`**: BLEU and ChrF++ computation
6. **`eval/direct_comet.py`**: Direct COMET inference bypassing unbabel-comet library (avoids GPFS bottleneck)
7. **`eval/incremental_eval_direct.py`**: Incremental full evaluation on all 11 LPs

### Scripts
- `scripts/download.sh`: Verifies/downloads SSA-MTE + SSA-COMET models
- `scripts/evaluate.sh`: Standard evaluation entry point
- `scripts/method.sh`: Runs SSA-COMET evaluation
- `scripts/baseline.sh`: Runs BLEU/ChrF++ baselines
- `scripts/reproduce.sh`: Full end-to-end reproduction (merges baseline + COMET results)
- `scripts/run.sh`: GPU job script — runs incremental_eval_direct.py

### Environment
- `environment/container.def`: Ubuntu 22.04 base + cuda-libraries-12-1 from NVIDIA apt repo. PyTorch cu121.
- `environment/setup.sh`: Verifies data/models are present
- Packages pre-installed to `/home/user/.local` (GPFS, ~5.4GB)

### Data & Models
- SSA-MTE test data: 11 language pairs in `data/SSA-MTE/`
- SSA-COMET-MTL model: `checkpoints/ssa_comet_mtl/checkpoints/model.ckpt` (2.2GB)
- AfroXLM-R encoder: `checkpoints/afro_xlmr/` (2.2GB safetensors + tokenizer)

## Results

### GPU job history:
| Job ID | Status | Spearman | Issue |
|--------|--------|----------|-------|
| 9f2d8ed0-23e | completed | 0.358 | BROKEN: CometHead used `self.net` but checkpoint has `estimator.ff.X` keys — head NOT loaded |
| f89aaeeb-7c4 | completed | 0.358 | Same issue |
| 8d91cc33-f73 | timeout | 0.04-0.10 | Near-zero scores from broken head |
| e06f4fb2-bea | cancelled | — | GPFS quota exceeded blocked checkpoint load |
| f06ad313-51f | completed | crashed@eng-hau | self.ff head OK, crashed on partial-results KeyError |
| **next job** | **queued** | **pending** | **Fixed partial-results crash, resuming from checkpoint** |

### Expected (from paper, full 11 LP test set):
| Method | Avg Spearman |
|--------|-------------|
| BLEU | 0.387 |
| ChrF++ | 0.498 |
| AfriCOMET-MTL | 0.550 |
| **SSA-COMET-MTL** | **0.639** |

### Critical bug fixed:
- **Head loading**: `CometHead` used `self.net` attribute but checkpoint keys are `estimator.ff.X`. Stripping `estimator.` gives `ff.X` which only matches `self.ff`, not `self.net`. This caused head to use random weights.
- **Score aggregation**: Comet library uses MEAN of 3 scores in `predict_step`, not SUM. Fixed to `(s1+s2+s3)/3`.

## What Remains

1. **Next GPU job** — resuming evaluation from checkpoint (eng-amh done), should complete all 11 LPs
2. **Validate** — validate.py --compare after results
3. **Potential**: try QE model, additional baselines

## Issues

1. **GPFS quota exceeded**: GPFS heartbeat writes failed (quota exceeded) on job e06f4fb2-bea. Fixed by cancelling stuck job. New job submitted successfully.

2. **GPFS slow reads**: Loading 2.2GB checkpoint from GPFS takes 40-80 minutes due to filesystem load. DirectComet bypasses unbabel-comet's encoder loading (2.2GB encoder) by loading AfroXLMR directly.

3. **HF Hub hangs on login node**: Fixed by lazy imports in data_loader.py.

4. **sacrebleu chrF params**: Fixed in baseline_metrics.py.

## Deviations from Paper

1. **Pre-trained models used, not trained from scratch**: The paper trains SSA-COMET from scratch using AfroXLMR-76L. We use `McGill-NLP/ssa-comet-mtl` from HuggingFace. Appropriate since the paper openly releases these models.
