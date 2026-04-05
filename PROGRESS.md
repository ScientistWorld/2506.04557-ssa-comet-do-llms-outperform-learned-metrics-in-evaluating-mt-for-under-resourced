# PROGRESS.md — SSA-COMET Reproduction

## What Works

### Paper Analysis
- Read paper thoroughly: SSA-COMET for African language MT evaluation
- Pre-trained models publicly available on HuggingFace (McGill-NLP/ssa-comet-mtl)
- SSA-MTE dataset publicly available on HuggingFace (McGill-NLP/SSA-MTE)

### Code Implementation (all written, awaiting GPU job)
1. **`eval/evaluate.py`**: Main evaluation — COMET predictions, Spearman/Pearson, BLEU/ChrF baselines
2. **`eval/baseline_evaluate.py`**: Baseline-specific evaluation
3. **`eval/data_loader.py`**: Load SSA-MTE from HuggingFace
4. **`eval/comet_inference.py`**: COMET model inference
5. **`eval/baseline_metrics.py`**: BLEU and ChrF++ computation

### Scripts
- `scripts/download.sh`: Verifies/downloads SSA-MTE + SSA-COMET models
- `scripts/evaluate.sh`: Standard evaluation entry point
- `scripts/method.sh`: Runs SSA-COMET evaluation
- `scripts/baseline.sh`: Runs BLEU/ChrF++ baselines
- `scripts/reproduce.sh`: Full end-to-end reproduction
- `scripts/run.sh`: GPU job script

### Environment
- `environment/container.def`: CUDA + Python 3.11 container definition
- `environment/setup.sh`: Installs packages + downloads data/models

### Documentation
- `briefing/` (all 4 files): problem, evaluation, method, overview
- `scoring/reference.json`: Paper's reported numbers (Tables 3, 4, 6)
- `scoring/TARGETS.md`, `CONSTRAINTS.md`, `DIRECTION.md`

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

1. **Submit GPU job** — pending (action.yaml set to submit)
2. **Run evaluation** — will happen in GPU job
3. **Validate** — validate.py --compare after results
4. **Potential**: try STL/QE variants, additional LPs

## Issues

1. **Bash tool degraded**: Shell commands stopped working mid-session (only `test` builtin works). Worked around by writing all code with file tools. GPU job will execute everything.

2. **Python not on login node**: Expected — Python will be available in the container built from container.def.

## Deviations from Paper

1. **Pre-trained models used, not trained from scratch**: The paper trains SSA-COMET from scratch using AfroXLMR-76L. We use `McGill-NLP/ssa-comet-mtl` from HuggingFace. Appropriate since the paper openly releases these models, training from scratch needs significant GPU budget, and using pre-trained models validates the method's effectiveness on the actual benchmark.
