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

### [2026-04-08] - method_runs (iteration 3)
- Container build failed: Docker Hub rate limit (TOOMANYREQUESTS)
- Switched to nvidia/cuda:12.1.0-runtime-ubi8 (UBI8 base avoids Ubuntu rate-limit contention)
- Updated container.def: Python 3.9 via dnf module, pip3 for packages
- Updated run.sh: pip→pip3 (UBI8 compatibility)
- Explicitly added sacrebleu to pip install list
- GPU job ready for resubmission

### [2026-04-08] - method_runs (iteration 4)
- Container build still failing: Docker Hub rate limits persist across all nvidia/cuda:* tags (429)
- UBI8 approach also rate-limited, AWS ECR requires auth
- Key finding: nvidia/cuda:11.8.0-runtime-ubuntu22.04 returns HTTP 200
- Switched to nvidia/cuda:11.8.0-runtime-ubuntu22.04 with CUDA 11.8 runtime
- Updated run.sh: PyTorch cu118 to match CUDA 11.8
- GPU job ready for resubmission

### [2026-04-08] - method_runs (iteration 5)
- Container build still failing: Docker Hub rate limits completely exhausted for nvidia/cuda repo
- NEW STRATEGY: ubuntu:22.04 base (Docker Hub has quota: HTTP 200) + cuda-libraries-12-1 from NVIDIA's developer.download.nvidia.com apt repo
- This bypasses Docker Hub entirely for CUDA runtime
- System auto-corrected container.def to this approach
- PyTorch cu121 (for CUDA 12.1)
- GPU job submitted
