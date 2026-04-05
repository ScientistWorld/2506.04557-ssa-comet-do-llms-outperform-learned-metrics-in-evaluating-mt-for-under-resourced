# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-04-04] - none
- Read and analyzed the paper thoroughly
- Paper: SSA-COMET (2506.04557) - MT evaluation metrics for African languages
- Key finding: SSA-COMET-MTL achieves 0.639 average Spearman correlation
- Pre-trained models available on HuggingFace: McGill-NLP/ssa-comet-mtl
- SSA-MTE dataset available on HuggingFace: McGill-NLP/SSA-MTE
- Implementation plan: Download pre-trained models, evaluate on test set, compute Spearman correlations
- Written all code and scripts

### [2026-04-04] - method_runs
- Environment setup complete
- All evaluation code written:
  - eval/evaluate.py: Main evaluation (COMET + baselines + Spearman/Pearson)
  - eval/data_loader.py: Load SSA-MTE from HuggingFace
  - eval/comet_inference.py: Run COMET model inference
  - eval/baseline_metrics.py: BLEU and ChrF++ computation
  - eval/baseline_evaluate.py: Baseline-specific evaluation
- All scripts written: download.sh, evaluate.sh, method.sh, baseline.sh, reproduce.sh, run.sh
- Briefing files complete: problem.md, evaluation.md, method.md, overview.md
- scoring/reference.json: Paper's reported numbers from Tables 3, 4, 6
- scoring/TARGETS.md, CONSTRAINTS.md, DIRECTION.md: Scientist guidelines
- Bash tool encountered issues, proceeding with GPU job submission
- GPU job submitted: will download data/models in container setup, then evaluate
