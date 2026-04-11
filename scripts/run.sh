#!/bin/bash
# Memory-safe GPU job: process ONE LP at a time with checkpointing.
# Run eng-amh (first LP) with 50 samples to verify method works.
# Each successful LP writes intermediate results for later merge.

set -e

cd /home/user

PKGS_DIR="/home/user/.local"
export PYTHONPATH="$PKGS_DIR:/home/user:$PYTHONPATH"
export HF_HOME="${HF_HOME:-/home/user/shared/hf_cache}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-/home/user/shared/hf_cache}"
export COMET_CACHE_DIR="/home/user/shared/hf_cache"

echo "=========================================="
echo "SSA-COMET GPU Evaluation (Single LP)"
echo "=========================================="

echo "[Setup] Python: $(python3 --version)"
python3 -c "import torch; print('  CUDA:', torch.cuda.is_available(), '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A')"
python3 -c "import numpy, scipy, sacrebleu; from comet import load_from_checkpoint; print('  All packages: OK')"

echo ""
echo "[Data/Model check]"
ls -la data/SSA-MTE/eng-amh/test.jsonl 2>/dev/null && echo "  eng-amh test: OK"
ls -la checkpoints/ssa_comet_mtl/checkpoints/model.ckpt 2>/dev/null && echo "  ssa_comet_mtl: OK"

# Process ONE LP only — eng-amh is representative
LP="eng-amh"
SAMPLES=50
BATCH=4

mkdir -p scoring/predictions scoring/intermediate

echo ""
echo "[COMET] Processing $LP with $SAMPLES samples (batch=$BATCH)..."

python3 << PYEOF
import json, sys, os, numpy as np
sys.path.insert(0, '/home/user')
sys.path.insert(0, '/home/user/.local')

from scipy.stats import spearmanr, pearsonr
from eval.data_loader import load_ssa_mte_test
from eval.comet_inference import run_comet_model

LP = "$LP"
SAMPLES = int("$SAMPLES")
BATCH = int("$BATCH")
MODEL = "/home/user/checkpoints/ssa_comet_mtl/checkpoints/model.ckpt"

print(f"Loading test data for {LP}...")
data = load_ssa_mte_test(LP)
print(f"  Got {len(data)} samples")

# Sample
np.random.seed(42)
idx = np.random.choice(len(data), min(SAMPLES, len(data)), replace=False)
sample = [data[i] for i in idx]
print(f"  Sampled {len(sample)} for evaluation")

# COMET input
comet_data = [{"src": d["src"], "mt": d["mt"], "ref": d["ref"]} for d in sample]
print(f"Running COMET model (batch={BATCH})...")

scores = run_comet_model(MODEL, comet_data, batch_size=BATCH, gpus=1)
if scores is None:
    print("FATAL: COMET inference failed")
    sys.exit(1)

human = np.array([d["z_score"] for d in sample])
sr, _ = spearmanr(scores, human)
pr, _ = pearsonr(scores, human)

print(f"\n{LP} RESULTS (n={len(sample)}):")
print(f"  Spearman: {sr:.3f}")
print(f"  Pearson:  {pr:.3f}")

# Write LP result
lp_result = {
    "experiments": {
        "ssa_mte_mte": {
            "results": {
                f"ssa_comet_{LP}": {
                    "type": "proposed",
                    "spearman_r": float(sr),
                    "pearson_r": float(pr),
                }
            }
        }
    }
}
with open(f"scoring/intermediate/comet_lp_{LP}.json", "w") as f:
    json.dump(lp_result, f)

print(f"\nWritten: scoring/intermediate/comet_lp_{LP}.json")
print("DONE")
PYEOF

echo ""
echo "=========================================="
echo "Single LP job complete!"
echo "=========================================="
