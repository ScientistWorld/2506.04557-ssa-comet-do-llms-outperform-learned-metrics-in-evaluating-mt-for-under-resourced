# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-04-10 07:00] - none
- Read paper thoroughly: SSA-COMET for African language MT evaluation
- Paper proposes SSA-COMET-MTL (0.639 avg Spearman) competitive with Gemini-2.5 Pro (0.633)
- Pre-trained models available on HuggingFace (McGill-NLP/ssa-comet-mtl)
- SSA-MTE dataset available on HuggingFace (McGill-NLP/SSA-MTE)

### [2026-04-10 07:15] - method_runs
- Previous iteration implemented evaluation pipeline with baseline methods
- BLEU and ChrF++ baselines verified: eng-amh BLEU=0.389, ChrF++=0.501 (matches paper)
- All 11 language pairs downloaded, SSA-COMET-MTL model checkpoint present (2.2GB)

### [2026-04-11] - method_runs (iteration 2)
- Previous GPU job failed: container build tried python3.12 packages that don't exist in Ubuntu 22.04
- Fixed container.def: use system Python 3 from Ubuntu 22.04 + /home/user/.local via .pth file
- Fixed setup.sh: remove Python package verification (overlay can't access GPFS .local during container setup)
- Baseline BLEU=0.389, ChrF++=0.501 verified on eng-amh (matches paper: 0.387, 0.498)
- Ready for GPU job to run SSA-COMET-MTL inference on all 11 LPs

## Stop Justification

