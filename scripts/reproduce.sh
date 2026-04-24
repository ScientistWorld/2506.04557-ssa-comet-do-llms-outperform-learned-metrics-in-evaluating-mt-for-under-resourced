#!/bin/bash
# Reproduce the paper's results end-to-end.
#
# This script runs inside the compute container and should:
#   1. Run baseline methods (BLEU, ChrF++) on all 11 LPs
#   2. Run SSA-COMET MTE on all 11 LPs
#   3. Run SSA-COMET QE on all 11 LPs
#   4. Merge results into scoring/scores.json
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

# Step 2: Run SSA-COMET MTE evaluation (to separate intermediate file)
echo ""
echo "[2/4] Running SSA-COMET MTE evaluation..."
bash scripts/method.sh McGill-NLP/ssa-comet-mtl

# Step 3: Run SSA-COMET QE evaluation
echo ""
echo "[3/4] Running SSA-COMET QE evaluation..."
SSA_COMET_SCORES_OUTPUT="scoring/intermediate/comet_qe_scores.json" \
    bash scripts/evaluate.sh McGill-NLP/ssa-comet-qe --experiment qe

# Step 4: Merge intermediate results into final scores.json
echo ""
echo "[4/4] Merging results..."
python3 -c "
import json
import os

def extract_results(path):
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        payload = json.load(f)
    return payload.get('experiments', {})

baseline_file = 'scoring/intermediate/baseline_scores.json'
comet_file = 'scoring/intermediate/comet_scores.json'
qe_file = 'scoring/intermediate/comet_qe_scores.json'
scores_file = 'scoring/scores.json'

scores = {'experiments': {}}
for source in [baseline_file, comet_file, qe_file]:
    for exp_name, exp_payload in extract_results(source).items():
        scores['experiments'].setdefault(exp_name, {'results': {}})
        scores['experiments'][exp_name]['results'].update(exp_payload.get('results', {}))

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
