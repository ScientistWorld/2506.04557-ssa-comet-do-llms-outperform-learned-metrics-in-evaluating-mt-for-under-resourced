#!/bin/bash
# Full SSA-COMET evaluation job — runs on GPU.
#
# This script runs the complete evaluation:
#   1. Baseline methods (BLEU, ChrF++) on all 11 LPs
#   2. SSA-COMET-MTL on all 11 LPs (GPU inference)
#   3. Merge into scoring/scores.json
#   4. Validate results

set -e

cd /home/user

echo "=========================================="
echo "SSA-COMET Full Evaluation (GPU)"
echo "=========================================="

# Setup environment (packages pre-installed at /home/user/.local on GPFS)
export PYTHONPATH="/home/user/.local:/home/user:$PYTHONPATH"
export HF_HOME="${HF_HOME:-/home/user/shared/hf_cache}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-/home/user/shared/hf_cache}"
export COMET_CACHE_DIR="/home/user/shared/hf_cache"
export PYTHONUNBUFFERED=1

echo "Python: $(python3 --version)"
echo "CUDA: $(python3 -c 'import torch; print(torch.cuda.is_available())')"

mkdir -p scoring/predictions scoring/intermediate

# ── Step 1: Baseline methods ──────────────────────────────────────────────────
echo ""
echo "[1/3] Running baseline methods (BLEU + ChrF++)..."
python3 -c "
import sys
sys.path.insert(0, '/home/user/.local')
sys.path.insert(0, '/home/user')

import numpy as np
from scipy.stats import spearmanr, pearsonr
from eval.data_loader import load_ssa_mte_test
from eval.baseline_metrics import compute_bleu, compute_chrf

ALL_LPS = [
    'eng-amh', 'eng-hau', 'eng-kik', 'eng-kin', 'eng-luo',
    'eng-twi', 'eng-yor', 'fra-ewe', 'fra-wol', 'por-vmw', 'por-nya'
]

bleu_spearman_list, chrf_spearman_list = [], []
bleu_pearson_list, chrf_pearson_list = [], []
per_lp = {}

for lp in ALL_LPS:
    print(f'  {lp}...')
    data = load_ssa_mte_test(lp)
    human = np.array([d['z_score'] for d in data])
    bleu_scores = np.array([compute_bleu(d['mt'], d['ref']) for d in data])
    chrf_scores = np.array([compute_chrf(d['mt'], d['ref']) for d in data])

    bleu_s = spearmanr(bleu_scores, human)[0] if np.std(bleu_scores) > 1e-8 else 0.0
    chrf_s = spearmanr(chrf_scores, human)[0] if np.std(chrf_scores) > 1e-8 else 0.0
    bleu_p = pearsonr(bleu_scores, human)[0] if np.std(bleu_scores) > 1e-8 else 0.0
    chrf_p = pearsonr(chrf_scores, human)[0] if np.std(chrf_scores) > 1e-8 else 0.0

    print(f'    BLEU: Spearman={bleu_s:.3f}, ChrF++: Spearman={chrf_s:.3f}')
    bleu_spearman_list.append(bleu_s)
    chrf_spearman_list.append(chrf_s)
    bleu_pearson_list.append(bleu_p)
    chrf_pearson_list.append(chrf_p)
    per_lp[lp] = {'bleu': bleu_s, 'chrf++': chrf_s}

import json
avg_bleu_s = float(np.mean(bleu_spearman_list))
avg_chrf_s = float(np.mean(chrf_spearman_list))
avg_bleu_p = float(np.mean(bleu_pearson_list))
avg_chrf_p = float(np.mean(chrf_pearson_list))
print(f'\nAVERAGES: BLEU Spearman={avg_bleu_s:.3f}, ChrF++ Spearman={avg_chrf_s:.3f}')

scores = {
    'experiments': {
        'ssa_mte_mte': {
            'results': {
                'bleu': {'type': 'baseline', 'spearman_r': avg_bleu_s, 'pearson_r': avg_bleu_p},
                'chrf++': {'type': 'baseline', 'spearman_r': avg_chrf_s, 'pearson_r': avg_chrf_p},
            }
        }
    }
}
with open('scoring/intermediate/baseline_scores.json', 'w') as f:
    json.dump(scores, f, indent=2)
print('Baseline scores written.')
"

# ── Step 2: SSA-COMET evaluation on all LPs ──────────────────────────────────
echo ""
echo "[2/3] Running SSA-COMET-MTL on all 11 LPs (GPU)..."

python3 -c "
import sys, os, json
sys.path.insert(0, '/home/user/.local')
sys.path.insert(0, '/home/user')
os.environ['HF_HOME'] = '/home/user/shared/hf_cache'
os.environ['TRANSFORMERS_CACHE'] = '/home/user/shared/hf_cache'
os.environ['COMET_CACHE_DIR'] = '/home/user/shared/hf_cache'

import numpy as np
from scipy.stats import spearmanr, pearsonr
from eval.data_loader import load_ssa_mte_test
from eval.comet_inference import run_comet_model

MODEL_PATH = '/home/user/checkpoints/ssa_comet_mtl/checkpoints/model.ckpt'
ALL_LPS = [
    'eng-amh', 'eng-hau', 'eng-kik', 'eng-kin', 'eng-luo',
    'eng-twi', 'eng-yor', 'fra-ewe', 'fra-wol', 'por-vmw', 'por-nya'
]

all_results = {}
spearman_list, pearson_list = [], []

for lp in ALL_LPS:
    print(f'  {lp}...')
    data = load_ssa_mte_test(lp)
    print(f'    {len(data)} samples')

    comet_data = [{'src': d['src'], 'mt': d['mt'], 'ref': d['ref']} for d in data]
    scores = run_comet_model(MODEL_PATH, comet_data, batch_size=32, gpus=1)

    if scores is None:
        print(f'    ERROR: COMET inference failed for {lp}')
        continue

    human = np.array([d['z_score'] for d in data])
    sr = float(spearmanr(scores, human)[0])
    pr = float(pearsonr(scores, human)[0])
    print(f'    Spearman={sr:.3f}, Pearson={pr:.3f}')

    all_results[f'ssa_comet_{lp}'] = {'type': 'proposed', 'spearman_r': sr, 'pearson_r': pr}
    spearman_list.append(sr)
    pearson_list.append(pr)

# Compute average
avg_sr = float(np.mean(spearman_list))
avg_pr = float(np.mean(pearson_list))
print(f'\n  SSA-COMET-MTL Average: Spearman={avg_sr:.3f}, Pearson={avg_pr:.3f}')

# Write per-LP results
all_results['ssa_comet_mtl'] = {'type': 'proposed', 'spearman_r': avg_sr, 'pearson_r': avg_pr}

scores = {
    'experiments': {
        'ssa_mte_mte': {'results': all_results}
    }
}
with open('scoring/intermediate/comet_scores.json', 'w') as f:
    json.dump(scores, f, indent=2)
print('COMET scores written.')

# Also print per-LP table for reference
print('\n  Per-LP Spearman:')
for lp, sr in zip(ALL_LPS, spearman_list):
    print(f'    {lp}: {sr:.3f}')
" 2>&1

# ── Step 3: Merge results ─────────────────────────────────────────────────────
echo ""
echo "[3/3] Merging results into scoring/scores.json..."

python3 -c "
import json

KEY_MAP = {'bleu_baseline': 'bleu', 'chrf_baseline': 'chrf++'}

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

baseline_file = 'scoring/intermediate/baseline_scores.json'
comet_file = 'scoring/intermediate/comet_scores.json'
scores_file = 'scoring/scores.json'

scores = {'experiments': {'ssa_mte_mte': {'results': {}}}}

if __import__('os').path.exists(baseline_file):
    with open(baseline_file) as f:
        data = json.load(f)
    remap_keys(data)
    scores['experiments'] = deep_merge(scores.get('experiments', {}), data.get('experiments', {}))

if __import__('os').path.exists(comet_file):
    with open(comet_file) as f:
        data = json.load(f)
    scores['experiments'] = deep_merge(scores.get('experiments', {}), data.get('experiments', {}))

with open(scores_file, 'w') as f:
    json.dump(scores, f, indent=2)

print('Results summary:')
for exp_name, exp_data in scores.get('experiments', {}).items():
    print(f'  {exp_name}:')
    for method, results in exp_data.get('results', {}).items():
        sr = results.get('spearman_r', 'N/A')
        pr = results.get('pearson_r', 'N/A')
        tag = '(paper: 0.387)' if method == 'bleu' else '(paper: 0.498)' if method == 'chrf++' else '(paper: 0.639)' if method == 'ssa_comet_mtl' else ''
        print(f'    {method}: Spearman={sr:.3f if isinstance(sr, float) else sr}, Pearson={pr:.3f if isinstance(pr, float) else pr} {tag}')
"

echo ""
echo "=========================================="
echo "Evaluation complete!"
echo "=========================================="
