#!/bin/bash
# Run COMET evaluation only (baselines already exist)
set -e
cd /home/user

echo "=== SSA-COMET Reproduction ==="

# Run COMET evaluation (baselines already exist, skip)
echo "[Running COMET via evaluate.py...]"
bash /home/user/scripts/evaluate.sh 2>&1

# Merge results
echo ""
echo "[Merging results...]"
python3 -c "
import json, os

def deep_merge(base, overlay):
    for exp_name, exp_data in overlay.items():
        if exp_name not in base:
            base[exp_name] = exp_data
        else:
            if 'results' in exp_data and 'results' in base[exp_name]:
                base[exp_name]['results'].update(exp_data['results'])
    return base

scores = {'experiments': {'ssa_mte_mte': {'results': {}}}}

bf = 'scoring/intermediate/baseline_scores.json'
if os.path.exists(bf):
    with open(bf) as f:
        d = json.load(f)
    scores['experiments'] = deep_merge(scores.get('experiments', {}), d.get('experiments', d))

cf = 'scoring/intermediate/comet_scores.json'
if os.path.exists(cf):
    with open(cf) as f:
        d = json.load(f)
    scores['experiments'] = deep_merge(scores.get('experiments', {}), d.get('experiments', d))

with open('scoring/scores.json', 'w') as f:
    json.dump(scores, f, indent=2)

for exp_name, exp_data in scores.get('experiments', {}).items():
    for method, results in exp_data.get('results', {}).items():
        sr = results.get('spearman_r', 'N/A')
        print(f'  {method}: Spearman={sr:.3f if isinstance(sr, float) else sr}')
"

echo "Done."