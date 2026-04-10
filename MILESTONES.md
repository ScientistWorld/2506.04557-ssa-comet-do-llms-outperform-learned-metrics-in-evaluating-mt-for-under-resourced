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
- Fixed container.def: ubuntu:22.04 base + NVIDIA CUDA apt repo (previous nvidia/cuda image failed Docker Hub rate limit)
- All 11 language pairs downloaded, SSA-COMET-MTL model checkpoint present (2.2GB)
- Submitting GPU job for full SSA-COMET evaluation on all 11 LPs

## Stop Justification

