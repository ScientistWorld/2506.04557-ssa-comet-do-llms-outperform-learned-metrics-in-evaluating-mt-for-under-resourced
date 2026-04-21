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

ALLOWED_METHODS = {'bleu', 'chrf++', 'ssa_comet_mtl'}

def extract_results(path):
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        payload = json.load(f)
    experiments = payload.get('experiments', payload)
    results = experiments.get('ssa_mte_mte', {}).get('results', {})
    cleaned = {}
    for method, metrics in results.items():
        if method not in ALLOWED_METHODS or not isinstance(metrics, dict):
            continue
        cleaned[method] = {
            key: value for key, value in metrics.items()
            if isinstance(value, (int, float))
        }
    return cleaned

baseline_file = 'scoring/intermediate/baseline_scores.json'
comet_file = 'scoring/intermediate/comet_scores.json'
scores_file = 'scoring/scores.json'

scores = {'experiments': {'ssa_mte_mte': {'results': {}}}}
scores['experiments']['ssa_mte_mte']['results'].update(extract_results(baseline_file))
scores['experiments']['ssa_mte_mte']['results'].update(extract_results(comet_file))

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
        sr_text = f'{sr:.3f}' if isinstance(sr, (int, float)) else str(sr)
        pr_text = f'{pr:.3f}' if isinstance(pr, (int, float)) else str(pr)
        print(f'  {method}: Spearman={sr_text}, Pearson={pr_text}')
"

echo ""
echo "=========================================="
echo "Reproduction complete!"
echo "Results: scoring/scores.json"
echo "=========================================="
