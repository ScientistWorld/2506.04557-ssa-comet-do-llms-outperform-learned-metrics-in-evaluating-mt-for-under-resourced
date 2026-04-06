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
- All evaluation code written
- All scripts written
- Briefing files complete
- scoring/reference.json written
- Pipeline tested on login node: data loading and baseline metrics confirmed working
- GPU job ready for submission

### [2026-04-06] - method_runs (iteration 2)
- Fixed: GPFS quota exhausted → packages now installed to /dev/shm/pkgs on compute nodes
- Fixed: sacrebleu chrF params (char_order/word_order instead of ngram_order)
- Fixed: baseline.sh PYTHONPATH for /dev/shm/pkgs
- Updated container.def to CUDA 12.6.2
- Updated setup.sh to skip package install (quota constraint)
- Cleaned up: removed .pkgs (2.1GB corrupted), removed STL/QE models (4.4GB)
- GPU job submitted
