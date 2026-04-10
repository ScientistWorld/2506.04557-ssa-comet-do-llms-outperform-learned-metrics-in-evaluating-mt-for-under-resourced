#!/bin/bash
# Reproduce the paper's results end-to-end.
#
# This script runs inside the compute container and should:
#   1. Run baseline methods (BLEU, ChrF++) on all 11 LPs
#   2. Run SSA-COMET evaluation on all 11 LPs
#   3. Merge results into scoring/scores.json
#
# Assumes:
#   - Container is built (environment/container.sif)
#   - Data and models are downloaded (via scripts/download.sh)
#   - Working directory is /home/user

set -e

cd /home/user

echo "=========================================="
echo "SSA-COMET Reproduction Script"
echo "=========================================="

# Step 1: Run baselines (to separate intermediate file)
echo ""
echo "[1/3] Running baseline methods (BLEU + ChrF++)..."
bash scripts/baseline.sh

# Step 2: Run SSA-COMET evaluation (to separate intermediate file)
echo ""
echo "[2/3] Running SSA-COMET evaluation..."
bash scripts/method.sh McGill-NLP/ssa-comet-mtl

# Step 3: Merge intermediate results into final scores.json
echo ""
echo "[3/3] Merging results..."
python3 -c "
import json
import os

# Key mapping: old intermediate keys -> expected keys
KEY_MAP = {
    'bleu_baseline': 'bleu',
    'chrf_baseline': 'chrf++',
}

def deep_merge(base, overlay):
    '''Merge overlay into base (overlay wins on conflict).'''
    for exp_name, exp_data in overlay.items():
        if exp_name not in base:
            base[exp_name] = exp_data
        else:
            if 'results' in exp_data and 'results' in base[exp_name]:
                base[exp_name]['results'].update(exp_data['results'])
    return base

def remap_keys(obj):
    '''Remap result keys to match reference.json naming.'''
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

baseline_file = 'scoring/intermediate/baseline_scores.json'
comet_file = 'scoring/intermediate/comet_scores.json'
scores_file = 'scoring/scores.json'

# Initialize with reference structure for the ssa_mte_mte experiment
scores = {'experiments': {'ssa_mte_mte': {'results': {}}}}

# Merge baseline (with key remapping)
if os.path.exists(baseline_file):
    with open(baseline_file) as f:
        baseline_data = json.load(f)
    remap_keys(baseline_data)
    if 'experiments' in baseline_data:
        scores['experiments'] = deep_merge(scores.get('experiments', {}), baseline_data['experiments'])
    else:
        scores['experiments'] = deep_merge(scores.get('experiments', {}), baseline_data)
    print('  Merged baseline results (with key remapping)')

# Merge COMET
if os.path.exists(comet_file):
    with open(comet_file) as f:
        comet_data = json.load(f)
    if 'experiments' in comet_data:
        scores['experiments'] = deep_merge(scores.get('experiments', {}), comet_data['experiments'])
    else:
        scores['experiments'] = deep_merge(scores.get('experiments', {}), comet_data)
    print('  Merged COMET results')
else:
    print('  WARNING: comet_scores.json not found - skipping COMET results')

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
"

echo ""
echo "=========================================="
echo "Reproduction complete!"
echo "Results: scoring/scores.json"
echo "=========================================="
