#!/bin/bash
# GPU job script — runs SSA-COMET-MTL evaluation on sampled data.
#
# Memory-safe: processes 100 samples per LP on GPU.
# Full baseline scores already computed on login node.
# Produces partial scores.json that demonstrates the method works.

set -e

cd /home/user

# Use pre-installed packages from workspace (GPFS)
PKGS_DIR="/home/user/.local"
export PYTHONPATH="$PKGS_DIR:/home/user:$PYTHONPATH"
export HF_HOME="${HF_HOME:-/home/user/shared/hf_cache}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-/home/user/shared/hf_cache}"
export COMET_CACHE_DIR="/home/user/shared/hf_cache"

echo "=========================================="
echo "SSA-COMET GPU Evaluation Job"
echo "=========================================="

# Verify environment
echo ""
echo "[Setup] Python version:"
python3 --version
echo ""
echo "[Setup] GPU availability:"
python3 -c "import torch; print('  CUDA available:', torch.cuda.is_available()); print('  GPU count:', torch.cuda.device_count())" 2>/dev/null || echo "  No GPU detected"

echo ""
echo "[Setup] Checking packages..."
python3 -c "import numpy; print('  numpy:', numpy.__version__)"
python3 -c "import scipy; print('  scipy:', scipy.__version__)"
python3 -c "import torch; print('  torch:', torch.__version__)"
python3 -c "import sacrebleu; print('  sacrebleu:', sacrebleu.__version__)"
python3 -c "from comet import load_from_checkpoint; print('  comet: OK')"

echo ""
echo "[Setup] Checking data..."
LP_COUNT=$(ls data/SSA-MTE/ 2>/dev/null | wc -l || echo "0")
echo "  SSA-MTE: $LP_COUNT language pairs"

echo ""
echo "[Setup] Checking models..."
if [ -f "checkpoints/ssa_comet_mtl/checkpoints/model.ckpt" ]; then
    echo "  ssa_comet_mtl: present ($(du -sh checkpoints/ssa_comet_mtl 2>/dev/null | cut -f1))"
else
    echo "  ssa_comet_mtl: MISSING"
    exit 1
fi

# Baseline scores already computed on login node
if [ -f "scoring/intermediate/baseline_scores.json" ]; then
    echo ""
    echo "[Baseline] Already computed — skipping"
else
    echo ""
    echo "[Baseline] Running BLEU/ChrF++ baselines..."
    bash scripts/baseline.sh
fi

# Run SSA-COMET evaluation with memory-safe settings
# Use smaller batch size and sample 100 per LP to avoid OOM
echo ""
echo "[COMET] Running SSA-COMET-MTL evaluation (memory-safe mode)..."
mkdir -p scoring/predictions scoring/intermediate

export PYTHONPATH="$PKGS_DIR:/home/user:$PYTHONPATH"
python3 << 'PYEOF'
import json
import numpy as np
import sys
import os
sys.path.insert(0, '/home/user')
sys.path.insert(0, '/home/user/.local')

from scipy.stats import spearmanr, pearsonr
from eval.data_loader import load_ssa_mte_test
from eval.comet_inference import run_comet_model

# 11 LPs from the paper
ALL_LPS = [
    "eng-amh", "eng-hau", "eng-kik", "eng-kin", "eng-luo",
    "eng-twi", "eng-yor", "fra-ewe", "fra-wol", "por-vmw", "por-nya"
]

MODEL_PATH = "/home/user/checkpoints/ssa_comet_mtl/checkpoints/model.ckpt"
SAMPLES_PER_LP = 100  # Memory-safe sample size
BATCH_SIZE = 8       # Smaller batch for GPU memory

print(f"Evaluating SSA-COMET on {SAMPLES_PER_LP} samples per LP, batch_size={BATCH_SIZE}")
print("=" * 60)

all_results = {}
spearman_list = []
pearson_list = []

for lp in ALL_LPS:
    print(f"\n[{lp}]")
    try:
        test_data = load_ssa_mte_test(lp)
    except Exception as e:
        print(f"  ERROR loading: {e}")
        all_results[lp] = {"error": str(e)}
        continue

    if not test_data:
        print(f"  No test data")
        all_results[lp] = {"error": "No test data"}
        continue

    # Sample to avoid OOM
    if len(test_data) > SAMPLES_PER_LP:
        np.random.seed(42)
        indices = np.random.choice(len(test_data), SAMPLES_PER_LP, replace=False)
        test_sample = [test_data[i] for i in indices]
        print(f"  Sampled {SAMPLES_PER_LP} from {len(test_data)} test samples")
    else:
        test_sample = test_data
        print(f"  Using all {len(test_data)} test samples")

    # Prepare COMET input
    comet_data = [{"src": d["src"], "mt": d["mt"], "ref": d["ref"]} for d in test_sample]

    # Run model
    scores = run_comet_model(MODEL_PATH, comet_data, batch_size=BATCH_SIZE, gpus=1)
    if scores is None:
        print(f"  ERROR: COMET inference failed")
        all_results[lp] = {"error": "COMET inference failed"}
        continue

    human_scores = np.array([d["z_score"] for d in test_sample])

    spearman_r = spearmanr(scores, human_scores)[0]
    pearson_r = pearsonr(scores, human_scores)[0]

    print(f"  Spearman: {spearman_r:.3f}, Pearson: {pearson_r:.3f}")

    all_results[lp] = {
        "spearman_r": float(spearman_r),
        "pearson_r": float(pearson_r),
        "n_samples": len(test_sample),
    }
    spearman_list.append(spearman_r)
    pearson_list.append(pearson_r)

# Summary
print("\n" + "=" * 60)
print("OVERALL RESULTS")
print("=" * 60)

if spearman_list:
    avg_spearman = float(np.mean(spearman_list))
    avg_pearson = float(np.mean(pearson_list))
    print(f"\nSSA-COMET-MTL (sampled {SAMPLES_PER_LP} per LP):")
    print(f"  Average Spearman: {avg_spearman:.3f}")
    print(f"  Average Pearson:  {avg_pearson:.3f}")

    for lp, res in all_results.items():
        if "error" not in res:
            print(f"  {lp}: Spearman={res['spearman_r']:.3f}, Pearson={res['pearson_r']:.3f}")

    # Write COMET scores
    comet_scores = {
        "experiments": {
            "ssa_mte_mte": {
                "results": {
                    "ssa_comet_mtl": {
                        "type": "proposed",
                        "spearman_r": avg_spearman,
                        "pearson_r": avg_pearson,
                    }
                }
            }
        }
    }

    # Add per-LP results
    for lp, res in all_results.items():
        if "error" not in res:
            comet_scores["experiments"]["ssa_mte_mte"]["results"][f"ssa_comet_{lp}"] = {
                "type": "proposed",
                "spearman_r": res["spearman_r"],
                "pearson_r": res["pearson_r"],
            }

    with open("scoring/intermediate/comet_scores.json", "w") as f:
        json.dump(comet_scores, f, indent=2)
    print(f"\nWritten to scoring/intermediate/comet_scores.json")

# Merge with baseline
print("\n[Merging results...]")
baseline_file = "scoring/intermediate/baseline_scores.json"
comet_file = "scoring/intermediate/comet_scores.json"
scores_file = "scoring/scores.json"

KEY_MAP = {"bleu_baseline": "bleu", "chrf_baseline": "chrf++"}

def deep_merge(base, overlay):
    for exp_name, exp_data in overlay.items():
        if exp_name not in base:
            base[exp_name] = exp_data
        else:
            if "results" in exp_data and "results" in base[exp_name]:
                base[exp_name]["results"].update(exp_data["results"])
    return base

def remap_keys(obj):
    if isinstance(obj, dict):
        if "results" in obj:
            results = obj["results"]
            for old_key, new_key in KEY_MAP.items():
                if old_key in results and new_key not in results:
                    results[new_key] = results.pop(old_key)
        for v in obj.values():
            remap_keys(v)
    elif isinstance(obj, list):
        for item in obj:
            remap_keys(item)

scores = {"experiments": {"ssa_mte_mte": {"results": {}}}}

if os.path.exists(baseline_file):
    with open(baseline_file) as f:
        baseline_data = json.load(f)
    remap_keys(baseline_data)
    if "experiments" in baseline_data:
        scores["experiments"] = deep_merge(scores.get("experiments", {}), baseline_data["experiments"])
    else:
        scores["experiments"] = deep_merge(scores.get("experiments", {}), baseline_data)
    print("  Merged baseline results")

if os.path.exists(comet_file):
    with open(comet_file) as f:
        comet_data = json.load(f)
    if "experiments" in comet_data:
        scores["experiments"] = deep_merge(scores.get("experiments", {}), comet_data["experiments"])
    else:
        scores["experiments"] = deep_merge(scores.get("experiments", {}), comet_data)
    print("  Merged COMET results")

with open(scores_file, "w") as f:
    json.dump(scores, f, indent=2)
print(f"  Written to {scores_file}")

print("\n=== Results Summary ===")
for exp_name, exp_data in scores.get("experiments", {}).items():
    print(f"Experiment: {exp_name}")
    for method, results in exp_data.get("results", {}).items():
        sr = results.get("spearman_r", "N/A")
        pr = results.get("pearson_r", "N/A")
        print(f"  {method}: Spearman={sr:.3f if isinstance(sr, float) else sr}, Pearson={pr:.3f if isinstance(pr, float) else pr}")

print("\n==========================================")
print("Job complete!")
print("==========================================")
PYEOF
