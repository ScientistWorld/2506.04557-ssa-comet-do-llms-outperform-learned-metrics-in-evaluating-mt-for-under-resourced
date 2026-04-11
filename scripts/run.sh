#!/bin/bash
# GPU job script — runs SSA-COMET-MTL evaluation on all 11 LPs.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access (data already downloaded)
#
# Python packages are pre-installed at /home/user/.local (on GPFS, ~5.4GB).
# We set PYTHONPATH to find them directly. No installation needed.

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
echo "[Setup] Verifying packages..."
python3 -c "import numpy; print('  numpy:', numpy.__version__)"
python3 -c "import scipy; print('  scipy:', scipy.__version__)"
python3 -c "import torch; print('  torch:', torch.__version__); print('  CUDA:', torch.cuda.is_available())"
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

if [ -d "checkpoints/afro_xlmr" ]; then
    echo "  afro_xlmr: present ($(du -sh checkpoints/afro_xlmr 2>/dev/null | cut -f1))"
else
    echo "  afro_xlmr: MISSING"
    exit 1
fi

# Baseline scores already computed on login node — skip if already exists
if [ -f "scoring/intermediate/baseline_scores.json" ]; then
    echo ""
    echo "[Baseline] Already computed — skipping (baseline_scores.json exists)"
else
    echo ""
    echo "[Baseline] Running BLEU/ChrF++ baselines..."
    bash scripts/baseline.sh
fi

# Run SSA-COMET evaluation on all 11 LPs
echo ""
echo "[COMET] Running SSA-COMET-MTL evaluation..."
bash scripts/method.sh McGill-NLP/ssa-comet-mtl

# Merge into final scores.json
echo ""
echo "[Merge] Creating final scores.json..."
python3 << 'PYEOF'
import json
import os

KEY_MAP = {
    'bleu_baseline': 'bleu',
    'chrf_baseline': 'chrf++',
}

def deep_merge(base, overlay):
    for exp_name, exp_data in overlay.items():
        if exp_name not in base:
            base[exp_name] = exp_data
        else:
            if 'results' in exp_data and 'results' in base[exp_name]:
                base[exp_name]['results'].update(exp_data['results'])
    return base

def remap_keys(obj):
    if isinstance(obj, dict):
        if 'results' in obj:
            results = obj['results']
            for old_key, new_key in KEY_MAP.items():
                if old_key in results and new_key not in results:
                    results[new_key] = results.pop(old_key)
        for v in obj.values():
            remap_keys(v)
    elif isinstance(obj, list):
        for item in obj:
            remap_keys(item)

scores = {'experiments': {'ssa_mte_mte': {'results': {}}}}

baseline_file = 'scoring/intermediate/baseline_scores.json'
comet_file = 'scoring/intermediate/comet_scores.json'
scores_file = 'scoring/scores.json'

if os.path.exists(baseline_file):
    with open(baseline_file) as f:
        baseline_data = json.load(f)
    remap_keys(baseline_data)
    if 'experiments' in baseline_data:
        scores['experiments'] = deep_merge(scores.get('experiments', {}), baseline_data['experiments'])
    else:
        scores['experiments'] = deep_merge(scores.get('experiments', {}), baseline_data)
    print('  Merged baseline results')

if os.path.exists(comet_file):
    with open(comet_file) as f:
        comet_data = json.load(f)
    if 'experiments' in comet_data:
        scores['experiments'] = deep_merge(scores.get('experiments', {}), comet_data['experiments'])
    else:
        scores['experiments'] = deep_merge(scores.get('experiments', {}), comet_data)
    print('  Merged COMET results')
else:
    print('  WARNING: comet_scores.json not found')

with open(scores_file, 'w') as f:
    json.dump(scores, f, indent=2)

print(f'  Written to {scores_file}')

# Print summary
print()
print('=== Results Summary ===')
for exp_name, exp_data in scores.get('experiments', {}).items():
    print(f'Experiment: {exp_name}')
    for method, results in exp_data.get('results', {}).items():
        sr = results.get('spearman_r', 'N/A')
        pr = results.get('pearson_r', 'N/A')
        print(f'  {method}: Spearman={sr:.3f if isinstance(sr, float) else sr}, Pearson={pr:.3f if isinstance(pr, float) else pr}')
PYEOF

echo ""
echo "=========================================="
echo "Job complete!"
echo "Results: scoring/scores.json"
echo "=========================================="
