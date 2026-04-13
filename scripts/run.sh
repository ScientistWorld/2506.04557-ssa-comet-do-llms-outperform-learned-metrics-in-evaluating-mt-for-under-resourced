#!/bin/bash
# Full SSA-COMET evaluation job — runs on GPU.
#
# Pipeline:
#   1. Install CUDA torch in runtime (setup.sh has CPU torch)
#   2. Baseline methods (BLEU, ChrF++)
#   3. SSA-COMET-MTL on all 11 LPs
#   4. Merge into scoring/scores.json

set -e

cd /home/user

echo "=========================================="
echo "SSA-COMET Full Evaluation (GPU)"
echo "=========================================="
echo "Python: $(python3 --version)"

# Install CUDA torch if not already present (for GPU inference)
echo ""
echo "[0] Installing torch with CUDA 12.1..."
if ! python3 -c "import torch; print('Current torch:', torch.__version__)" 2>&1 | grep -q "cu121"; then
    pip3 install torch --index-url https://download.pytorch.org/whl/cu121 || true
fi
python3 -c "import torch; print('torch:', torch.__version__, 'CUDA:', torch.cuda.is_available())"

mkdir -p scoring/predictions scoring/intermediate

# ── Step 1: Baseline methods ──────────────────────────────────────────────────
echo ""
echo "[1/3] Running baseline methods (BLEU + ChrF++)..."
python3 -c "
import sys, json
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

avg_bleu_s = float(np.mean(bleu_spearman_list))
avg_chrf_s = float(np.mean(chrf_spearman_list))
avg_bleu_p = float(np.mean(bleu_pearson_list))
avg_chrf_p = float(np.mean(chrf_pearson_list))
print(f'\n  AVERAGES: BLEU Spearman={avg_bleu_s:.3f}, ChrF++ Spearman={avg_chrf_s:.3f}')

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

avg_sr = float(np.mean(spearman_list))
avg_pr = float(np.mean(pearson_list))
print(f'\n  SSA-COMET-MTL Average: Spearman={avg_sr:.3f}, Pearson={avg_pr:.3f}')

all_results['ssa_comet_mtl'] = {'type': 'proposed', 'spearman_r': avg_sr, 'pearson_r': avg_pr}
scores = {'experiments': {'ssa_mte_mte': {'results': all_results}}}
with open('scoring/intermediate/comet_scores.json', 'w') as f:
    json.dump(scores, f, indent=2)

print('\n  Per-LP Spearman:')
for lp, sr in zip(ALL_LPS, spearman_list):
    print(f'    {lp}: {sr:.3f}')
"

# ── Step 3: Merge results ─────────────────────────────────────────────────────
echo ""
echo "[3/3] Merging results into scoring/scores.json..."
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
for fname in ['scoring/intermediate/baseline_scores.json', 'scoring/intermediate/comet_scores.json']:
    if os.path.exists(fname):
        with open(fname) as f:
            data = json.load(f)
        scores['experiments'] = deep_merge(scores.get('experiments', {}), data.get('experiments', {}))

with open('scoring/scores.json', 'w') as f:
    json.dump(scores, f, indent=2)

print('Results summary:')
for exp_name, exp_data in scores.get('experiments', {}).items():
    for method, results in exp_data.get('results', {}).items():
        sr = results.get('spearman_r', 'N/A')
        pr = results.get('pearson_r', 'N/A')
        tag = '(paper: 0.387)' if method == 'bleu' else '(paper: 0.498)' if method == 'chrf++' else '(paper: 0.639)' if method == 'ssa_comet_mtl' else ''
        print(f'  {method}: Spearman={sr:.3f if isinstance(sr, float) else sr}, Pearson={pr:.3f if isinstance(pr, float) else pr} {tag}')
"

echo ""
echo "=========================================="
echo "Evaluation complete!"
echo "=========================================="
