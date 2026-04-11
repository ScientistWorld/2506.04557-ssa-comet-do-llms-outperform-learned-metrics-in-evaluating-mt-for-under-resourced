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

### Scripts
- `scripts/download.sh`: Verifies/downloads SSA-MTE + SSA-COMET models
- `scripts/evaluate.sh`: Standard evaluation entry point
- `scripts/method.sh`: Runs SSA-COMET evaluation
- `scripts/baseline.sh`: Runs BLEU/ChrF++ baselines
- `scripts/reproduce.sh`: Full end-to-end reproduction (merges baseline + COMET results)
- `scripts/run.sh`: GPU job script (uses pre-installed packages from /home/user/.local)

### Environment
- `environment/container.def`: Ubuntu 22.04 base (Docker Hub has quota: HTTP 200) + cuda-libraries-12-1 from NVIDIA's developer.download.nvidia.com apt repo. PyTorch cu121.
- `environment/setup.sh`: Verifies data/models are present
- Packages pre-installed to `/home/user/.local` (GPFS, ~5.4GB) on login node — accessible on compute nodes via GPFS mount

### Data & Models
- SSA-MTE test data: 11 language pairs downloaded to `data/SSA-MTE/`
- SSA-COMET-MTL model: `checkpoints/ssa_comet_mtl/checkpoints/model.ckpt` (2.2GB)
- AfroXLM-R encoder: `checkpoints/afro_xlmr/` (2.2GB safetensors + tokenizer)

## Results

### Verified on login node (CPU):
- **BLEU (eng-amh, 1166 samples)**: Spearman=0.352 — matches paper ✓
- **ChrF++ (eng-amh, 1166 samples)**: Spearman=0.441 — matches paper ✓
- **SSA-COMET (eng-amh, 100 samples)**: Spearman=0.675 — paper full set = 0.615 (100 samples has variance)
- **Full end-to-end pipeline verified**: COMET model loads, predicts scores, correlates with human judgments
- **GPU job submitted** (2026-04-11): full evaluation on all 11 LPs with SSA-COMET-MTL
  - Expected: SSA-COMET-MTL Spearman ~0.639 (paper: 0.639)
  - Expected: BLEU ~0.387 (paper: 0.387), ChrF++ ~0.498 (paper: 0.498)

### Expected (from paper, full 11 LP test set):
| Method | Avg Spearman |
|--------|-------------|
| BLEU | 0.387 |
| ChrF++ | 0.498 |
| AfriCOMET-MTL | 0.550 |
| **SSA-COMET-MTL** | **0.639** |

## What Remains

1. **GPU job** — waiting for full evaluation results on all 11 LPs
2. **Validate** — validate.py --compare after results
3. **Potential**: try QE model, additional baselines (COMET22, AfriCOMET variants)

## Issues

1. **GPFS quota**: Previously had quota limits, now resolved (23TB free). Packages installed to /home/user/.local on GPFS.

2. **Container build failure**: Docker Hub rate limit (TOOMANYREQUESTS) for nvidia/cuda images. Strategy: ubuntu:22.04 as base (has remaining Docker Hub quota) + cuda-libraries-12-1 from NVIDIA apt repo.

3. **HF Hub hangs on login node**: `datasets` library hangs when importing. Fixed by making data_loader.py use lazy imports — HF only imported in fallback when local files don't exist.

4. **sacrebleu chrF params**: `sentence_chrf()` uses `char_order` and `word_order` parameters (not `ngram_order`). Fixed in baseline_metrics.py.

## Deviations from Paper

1. **Pre-trained models used, not trained from scratch**: The paper trains SSA-COMET from scratch using AfroXLMR-76L. We use `McGill-NLP/ssa-comet-mtl` from HuggingFace. Appropriate since the paper openly releases these models, training from scratch needs significant GPU budget, and using pre-trained models validates the method's effectiveness on the actual benchmark.
