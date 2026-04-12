# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-04-10] - none
- Read paper thoroughly: SSA-COMET for African language MT evaluation
- Paper proposes SSA-COMET-MTL (0.639 avg Spearman) competitive with Gemini-2.5 Pro (0.633)
- Pre-trained models available on HuggingFace (McGill-NLP/ssa-comet-mtl)
- SSA-MTE dataset available on HuggingFace (McGill-NLP/SSA-MTE)

### [2026-04-10] - method_runs
- Previous iteration implemented evaluation pipeline with baseline methods
- BLEU and ChrF++ baselines verified: eng-amh BLEU=0.352, ChrF++=0.441 (matches paper)
- All 11 language pairs downloaded (12,769 total test samples)
- SSA-COMET-MTL model checkpoint present (checkpoints/ssa_comet_mtl/checkpoints/model.ckpt)
- Environment set up with packages at /home/user/.local (GPFS)
- Container uses docker-daemon bootstrap for faster builds

### [2026-04-11] - method_runs
- Submitted full GPU evaluation job (1 GPU): baselines + SSA-COMET on all 11 LPs
- Expected: SSA-COMET-MTL Spearman ~0.639 (paper: 0.639)
- Expected: BLEU Spearman ~0.387 (paper: 0.387), ChrF++ ~0.498 (paper: 0.498)

## Stop Justification
- Pending compute node diagnostic to resolve Python/package import failure
