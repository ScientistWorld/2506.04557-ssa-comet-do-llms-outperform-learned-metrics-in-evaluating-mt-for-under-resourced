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
- `scripts/reproduce.sh`: Full end-to-end reproduction
- `scripts/run.sh`: GPU job script (installs packages to /dev/shm/pkgs on compute node)

### Environment
- `environment/container.def`: Ubuntu 22.04 base (Docker Hub has quota: HTTP 200) + cuda-libraries-12-1 from NVIDIA's developer.download.nvidia.com apt repo (separate from Docker Hub). PyTorch cu121.
- `environment/setup.sh`: Verifies data/models (packages installed by run.sh)
- Packages installed to `/dev/shm/pkgs` on compute nodes (504GB node-local tmpfs)

### Data & Models
- SSA-MTE test data: 11 language pairs downloaded to `data/SSA-MTE/`
- SSA-COMET-MTL model: `checkpoints/ssa_comet_mtl/checkpoints/model.ckpt` (2.2GB)
- AfroXLM-R encoder: `checkpoints/afro_xlmr/` (5.3GB)

## Results

Not yet evaluated — GPU job pending.

Expected (from paper):
| Method | Avg Spearman |
|--------|-------------|
| BLEU | 0.387 |
| ChrF++ | 0.498 |
| AfriCOMET-MTL | 0.550 |
| **SSA-COMET-MTL** | **0.639** |

## What Remains

1. **Submit GPU job** — action.yaml set to submit
2. **Run evaluation** — will happen in GPU job
3. **Validate** — validate.py --compare after results
4. **Potential**: try STL/QE variants, additional LPs

## Issues

1. **GPFS quota exhausted**: /home/user has only ~8MB free, preventing package installation to workspace. Solved by installing packages to /dev/shm/pkgs (504GB node-local tmpfs) on compute nodes via run.sh.

2. **Container build failure**: Docker Hub rate limit (TOOMANYREQUESTS). All nvidia/cuda:* images exhausted (429). Strategy: use ubuntu:22.04 as base (has remaining quota) and install cuda-libraries-12-1 from NVIDIA's developer.download.nvidia.com apt repository (separate from Docker Hub).

3. **HF Hub hangs on login node**: The `datasets` library hangs when importing. Fixed by making data_loader.py use lazy imports — HF only imported in fallback when local files don't exist. Data already downloaded locally.

4. **sacrebleu chrF params**: `sentence_chrf()` uses `char_order` and `word_order` parameters (not `ngram_order`). Fixed in baseline_metrics.py.

5. **Corrupted packages from previous attempt**: Old .pkgs/ (2.1GB) removed to free GPFS quota. STL/QE models removed (4.4GB). Only MTL model kept for core claim evaluation.

## Deviations from Paper

1. **Pre-trained models used, not trained from scratch**: The paper trains SSA-COMET from scratch using AfroXLMR-76L. We use `McGill-NLP/ssa-comet-mtl` from HuggingFace. Appropriate since the paper openly releases these models, training from scratch needs significant GPU budget, and using pre-trained models validates the method's effectiveness on the actual benchmark.
