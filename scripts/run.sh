#!/bin/bash
# Full reproduction run: baselines + COMET + merge
set -e
cd /home/user

echo "=== Full SSA-COMET Reproduction ==="
echo "GPFS workspace: $(pwd)"
echo ""

# Step 1: Run baselines
echo "[1/3] Running baseline methods..."
bash /home/user/scripts/baseline.sh

# Step 2: Run COMET evaluation
echo ""
echo "[2/3] Running SSA-COMET evaluation..."
bash /home/user/scripts/evaluate.sh

# Step 3: Merge results
echo ""
echo "[3/3] Merging results into scores.json..."
python3 -c "
import json
import os

def deep_merge(base, overlay):
    for exp_name, exp_data in overlay.items():
        if exp_name not in base:
            base[exp_name] = exp_data
        else:
            if 'results' in exp_data and 'results' in base[exp_name]:
                base[exp_name]['results'].update(exp_data['results'])
    return base

scores = {'experiments': {'ssa_mte_mte': {'results': {}}}}
merged_any = False

# Merge baseline
bf = 'scoring/intermediate/baseline_scores.json'
if os.path.exists(bf):
    with open(bf) as f:
        d = json.load(f)
    scores['experiments'] = deep_merge(scores.get('experiments', {}), d.get('experiments', d))
    print('  Merged baselines')
    merged_any = True

# Merge COMET
cf = 'scoring/intermediate/comet_scores.json'
if os.path.exists(cf):
    with open(cf) as f:
        d = json.load(f)
    scores['experiments'] = deep_merge(scores.get('experiments', {}), d.get('experiments', d))
    print('  Merged COMET')
    merged_any = True

if merged_any:
    with open('scoring/scores.json', 'w') as f:
        json.dump(scores, f, indent=2)
    print('  Written scoring/scores.json')
else:
    print('  WARNING: No results to merge')

# Print summary
print()
print('=== Results Summary ===')
for exp_name, exp_data in scores.get('experiments', {}).items():
    for method, results in exp_data.get('results', {}).items():
        sr = results.get('spearman_r', 'N/A')
        pr = results.get('pearson_r', 'N/A')
        print(f'  {method}: Spearman={sr:.3f if isinstance(sr, float) else sr}, Pearson={pr:.3f if isinstance(pr, float) else pr}')
"

echo ""
echo "=== Reproduction complete ==="