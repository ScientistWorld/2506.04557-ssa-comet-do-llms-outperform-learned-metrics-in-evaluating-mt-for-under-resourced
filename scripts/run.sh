#!/bin/bash
# CPU-only job: all 11 LPs, 100 samples each.
# FORCE CPU mode: unset CUDA_VISIBLE_DEVICES so PyTorch can't use GPU.
# GPU jobs consistently die with SIGKILL. CPU works on login node.
# Estimate: ~100min total (100 samples * 11 LPs * ~1min per batch of 8).

set -e

cd /home/user

# CRITICAL: Force CPU-only by hiding all GPUs from PyTorch
unset CUDA_VISIBLE_DEVICES
unset GPU_DEVICE_ORDINAL
export PYTHONPATH="/home/user/.local:/home/user:$PYTHONPATH"
export HF_HOME="/home/user/shared/hf_cache"
export TRANSFORMERS_CACHE="/home/user/shared/hf_cache"
export COMET_CACHE_DIR="/home/user/shared/hf_cache"

echo "=========================================="
echo "SSA-COMET CPU Evaluation (Forced CPU)"
echo "=========================================="

python3 --version
python3 -c "import torch; print('CUDA available:', torch.cuda.is_available())"

mkdir -p scoring/predictions scoring/intermediate

SAMPLES=100
MODEL="/home/user/checkpoints/ssa_comet_mtl/checkpoints/model.ckpt"

echo "Processing 11 LPs, $SAMPLES samples each (forced CPU)"
echo "=" * 60

python3 -c "
import json, sys, os, time, gc
sys.path.insert(0, '/home/user')
sys.path.insert(0, '/home/user/.local')

import numpy as np
import torch
# Double-check: disable CUDA in PyTorch
torch.cuda.is_available = lambda: False
torch.cuda.device_count = lambda: 0

from scipy.stats import spearmanr, pearsonr
from eval.data_loader import load_ssa_mte_test
from eval.comet_inference import run_comet_model

LPS = [
    'eng-amh', 'eng-hau', 'eng-kik', 'eng-kin', 'eng-luo',
    'eng-twi', 'eng-yor', 'fra-ewe', 'fra-wol', 'por-vmw', 'por-nya'
]

all_results = {}
sr_list, pr_list = [], []

for lp in LPS:
    print(f'\n[{lp}]')
    t0 = time.time()
    try:
        data = load_ssa_mte_test(lp)
    except Exception as e:
        print(f'  ERROR: {e}')
        all_results[lp] = {'error': str(e)}
        continue

    np.random.seed(42)
    idx = np.random.choice(len(data), min($SAMPLES, len(data)), replace=False)
    sample = [data[i] for i in idx]
    print(f'  {len(data)} total, sampled {len(sample)}')

    comet_data = [{'src': d['src'], 'mt': d['mt'], 'ref': d['ref']} for d in sample]
    print(f'  Running COMET (batch=8, CPU)...')
    scores = run_comet_model('$MODEL', comet_data, batch_size=8, gpus=0)

    elapsed = time.time() - t0
    if scores is None:
        print(f'  FAILED ({elapsed:.0f}s)')
        all_results[lp] = {'error': 'failed', 'elapsed': elapsed}
        continue

    human = np.array([d['z_score'] for d in sample])
    sr, _ = spearmanr(scores, human)
    pr, _ = pearsonr(scores, human)
    print(f'  Spearman={sr:.3f}, Pearson={pr:.3f} ({elapsed:.0f}s)')

    all_results[lp] = {'spearman_r': float(sr), 'pearson_r': float(pr), 'n': len(sample), 'elapsed': elapsed}
    sr_list.append(sr)
    pr_list.append(pr)

if sr_list:
    avg_sr = float(np.mean(sr_list))
    avg_pr = float(np.mean(pr_list))
    print(f'\nAverage: Spearman={avg_sr:.3f}, Pearson={avg_pr:.3f}')

    cs = {'experiments': {'ssa_mte_mte': {'results': {}}}}
    cs['experiments']['ssa_mte_mte']['results']['ssa_comet_mtl'] = {
        'type': 'proposed', 'spearman_r': avg_sr, 'pearson_r': avg_pr
    }
    for lp, res in all_results.items():
        if 'error' not in res:
            cs['experiments']['ssa_mte_mte']['results'][f'ssa_comet_{lp}'] = {
                'type': 'proposed',
                'spearman_r': res['spearman_r'],
                'pearson_r': res['pearson_r'],
            }
    with open('scoring/intermediate/comet_scores.json', 'w') as f:
        json.dump(cs, f, indent=2)

    scores = {'experiments': {'ssa_mte_mte': {'results': {}}}}
    km = {'bleu_baseline': 'bleu', 'chrf_baseline': 'chrf++'}
    def dm(base, ov):
        for k, v in ov.items():
            if k not in base: base[k] = v
            elif 'results' in v and 'results' in base[k]: base[k]['results'].update(v['results'])
        return base
    def rk(o):
        if isinstance(o, dict):
            if 'results' in o:
                for ok, nk in km.items():
                    if ok in o['results'] and nk not in o['results']:
                        o['results'][nk] = o['results'].pop(ok)
            for v in o.values(): rk(v)
        elif isinstance(o, list):
            for x in o: rk(x)

    if os.path.exists('scoring/intermediate/baseline_scores.json'):
        with open('scoring/intermediate/baseline_scores.json') as f: bd = json.load(f)
        rk(bd)
        if 'experiments' in bd: scores['experiments'] = dm(scores['experiments'], bd['experiments'])
        else: scores['experiments'] = dm(scores['experiments'], bd)
    if os.path.exists('scoring/intermediate/comet_scores.json'):
        with open('scoring/intermediate/comet_scores.json') as f: cd = json.load(f)
        if 'experiments' in cd: scores['experiments'] = dm(scores['experiments'], cd['experiments'])
        else: scores['experiments'] = dm(scores['experiments'], cd)
    with open('scoring/scores.json', 'w') as f: json.dump(scores, f, indent=2)
    print(f'Written: scoring/scores.json')

    print('\n=== Results ===')
    for exp, edata in scores.get('experiments', {}).items():
        for method, res in edata.get('results', {}).items():
            sr = res.get('spearman_r', 'N/A')
            pr = res.get('pearson_r', 'N/A')
            print(f'  [{res.get(\"type\",\"?\")}] {method}: Spearman={sr:.3f if isinstance(sr,float) else sr}')

print('\nDONE')
"

echo "=========================================="
