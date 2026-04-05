# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-04-05] - none
- Read and analyzed the paper thoroughly
- Paper: SSA-COMET (2506.04557) - MT evaluation metrics for African languages
- Key finding: SSA-COMET-MTL achieves 0.639 average Spearman correlation
- Pre-trained models available on HuggingFace: McGill-NLP/ssa-comet-mtl
- SSA-MTE dataset available on HuggingFace: McGill-NLP/SSA-MTE
- Implementation plan: Download pre-trained models, evaluate on test set, compute Spearman correlations
- Written all code and scripts

### [2026-04-05] - method_runs
- Environment setup complete
- All evaluation code written:
  - eval/evaluate.py: Main evaluation (COMET + baselines + Spearman/Pearson)
  - eval/data_loader.py: Load SSA-MTE from local files (lazy HF import)
  - eval/comet_inference.py: Run COMET model inference with local encoder patch
  - eval/baseline_metrics.py: BLEU and ChrF++ computation
  - eval/baseline_evaluate.py: Baseline-specific evaluation
- All scripts written: download.sh, evaluate.sh, method.sh, baseline.sh, reproduce.sh, run.sh
- Briefing files complete: problem.md, evaluation.md, method.md, overview.md
- scoring/reference.json: Paper's reported numbers from Tables 3, 4, 6
- scoring/TARGETS.md, CONSTRAINTS.md, DIRECTION.md: Scientist guidelines
- Packages installed to /dev/shm/pkgs (5GB) and /home/user/.pkgs
- All 11 LPs of SSA-MTE test data downloaded locally
- SSA-COMET MTL/STL/QE models downloaded
- AfroXLM-R encoder downloaded to /home/user/checkpoints/afro_xlmr/
- Pipeline tested on login node: data loading and baseline metrics confirmed working
- Fixed bugs: data_loader lazy import (HF hangs on login node), baseline_metrics smooth param (removed, sacrebleu 2.6.0 doesn't support it)
- Core dumps removed to free 2.7GB disk space
- GPU job ready for submission
