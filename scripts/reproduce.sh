#!/bin/bash
# Reproduce the paper's results end-to-end.
#
# This script runs inside the compute container and should:
#   1. Run baseline methods (BLEU, ChrF++)
#   2. Run SSA-COMET evaluation
#   3. Merge results into scoring/scores.json
#
# Assumes:
#   - Container is built (environment/container.sif)
#   - Data and models are downloaded (via scripts/download.sh)
#   - Working directory is /home/user
#
# This is the "gold standard" reproduction.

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

def deep_merge(base, overlay):
    '''Merge overlay into base (overlay wins on conflict).'''
    for exp_name, exp_data in overlay.items():
        if exp_name not in base:
            base[exp_name] = exp_data
        else:
            if 'results' in exp_data and 'results' in base[exp_name]:
                base[exp_name]['results'].update(exp_data['results'])
    return base

baseline_file = 'scoring/intermediate/baseline_scores.json'
comet_file = 'scoring/intermediate/comet_scores.json'
scores_file = 'scoring/scores.json'

# Start with reference structure
scores = {'experiments': {'ssa_mte_mte': {'results': {}}}}

# Merge baseline
if os.path.exists(baseline_file):
    with open(baseline_file) as f:
        baseline_data = json.load(f)
    # Handle both formats
    if 'experiments' in baseline_data:
        scores['experiments'] = deep_merge(scores.get('experiments', {}), baseline_data['experiments'])
    else:
        scores['experiments'] = deep_merge(scores.get('experiments', {}), baseline_data)
    print('  Merged baseline results')

# Merge COMET
if os.path.exists(comet_file):
    with open(comet_file) as f:
        comet_data = json.load(f)
    if 'experiments' in comet_data:
        scores['experiments'] = deep_merge(scores.get('experiments', {}), comet_data['experiments'])
    else:
        scores['experiments'] = deep_merge(scores.get('experiments', {}), comet_data)
    print('  Merged COMET results')

with open(scores_file, 'w') as f:
    json.dump(scores, f, indent=2)

print(f'  Written to {scores_file}')
"

# Step 4: Show summary
echo ""
echo "=========================================="
echo "Reproduction complete!"
echo "Results: scoring/scores.json"
echo "=========================================="
