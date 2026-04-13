#!/bin/bash
# Full SSA-COMET evaluation.
# Uses direct COMET inference to bypass unbabel-comet's slow Lightning Trainer.
# Processes all 11 LPs with resumability (checkpoint after each LP).

set -e
cd /home/user

echo "=========================================="
echo "SSA-COMET Full Evaluation"
echo "=========================================="
echo "Python: $(python3 --version)"

# Check torch
if python3 -c "import torch" 2>/dev/null; then
    CUDA=$(python3 -c 'import torch; print(torch.cuda.is_available())')
    CUDA_STR=$(python3 -c "import torch; print('CUDA: ' + str(torch.cuda.is_available()))")
    echo "torch: $(python3 -c 'import torch; print(torch.__version__)') | $CUDA_STR"
    if [ "$CUDA" = "True" ]; then
        echo "  GPU: $(python3 -c 'import torch; print(torch.cuda.get_device_name(0))')"
        python3 -c "import torch; torch.backends.cudnn.benchmark = True"
    fi
    TORCH_AVAILABLE=1
else
    echo "torch: NOT AVAILABLE (baselines only)"
    TORCH_AVAILABLE=0
fi

mkdir -p scoring/intermediate

# ── Step 1: Baseline methods ───────────────────────────────────────────────────
echo ""
echo "[1/4] Baseline methods..."
if [ -f scoring/intermediate/baseline_scores.json ]; then
    echo "  Skipping (already computed)"
else
    python3 -c "
import sys, json
sys.path.insert(0, '/home/user')
import numpy as np
from scipy.stats import spearmanr, pearsonr
from eval.data_loader import load_ssa_mte_test
from eval.baseline_metrics import compute_bleu, compute_chrf

ALL_LPS = ['eng-amh','eng-hau','eng-kik','eng-kin','eng-luo','eng-twi','eng-yor','fra-ewe','fra-wol','por-vmw','por-nya']
bleu_s, chrf_s, bleu_p, chrf_p = [], [], [], []
for lp in ALL_LPS:
    data = load_ssa_mte_test(lp)
    h = np.array([d['z_score'] for d in data])
    b = np.array([compute_bleu(d['mt'],d['ref']) for d in data])
    c = np.array([compute_chrf(d['mt'],d['ref']) for d in data])
    bleu_s.append(spearmanr(b,h)[0] if np.std(b)>1e-8 else 0.0)
    chrf_s.append(spearmanr(c,h)[0] if np.std(c)>1e-8 else 0.0)
    bleu_p.append(pearsonr(b,h)[0] if np.std(b)>1e-8 else 0.0)
    chrf_p.append(pearsonr(c,h)[0] if np.std(c)>1e-8 else 0.0)
    print(f'  {lp}: BLEU={bleu_s[-1]:.3f}, ChrF++={chrf_s[-1]:.3f}')

scores = {'experiments': {'ssa_mte_mte': {'results': {
    'bleu': {'type':'baseline','spearman_r':float(np.mean(bleu_s)),'pearson_r':float(np.mean(bleu_p))},
    'chrf++': {'type':'baseline','spearman_r':float(np.mean(chrf_s)),'pearson_r':float(np.mean(chrf_p))}
}}}}
with open('scoring/intermediate/baseline_scores.json','w') as f:
    json.dump(scores, f, indent=2)
print(f'  Avg: BLEU={np.mean(bleu_s):.3f}, ChrF++={np.mean(chrf_s):.3f}')
"
fi

# ── Step 2: SSA-COMET (direct inference, resumable) ───────────────────────────
echo ""
echo "[2/4] SSA-COMET-MTL evaluation..."
if [ "$TORCH_AVAILABLE" != "1" ]; then
    echo "  SKIP (torch not available)"
else
python3 << 'PYEOF'
import sys, os, json, time
sys.path.insert(0, '/home/user/.local')  # local comet with multitask module
sys.path.insert(0, '/home/user')         # eval/ module
os.environ['HF_HOME'] = '/home/user/shared/hf_cache'
os.environ['TRANSFORMERS_CACHE'] = '/home/user/shared/hf_cache'
os.environ['COMET_CACHE_DIR'] = '/home/user/shared/hf_cache'

import numpy as np
from scipy.stats import spearmanr, pearsonr
from eval.data_loader import load_ssa_mte_test
from eval.comet_inference import CometDirectInference

MODEL_CKPT = '/home/user/checkpoints/ssa_comet_mtl/checkpoints/model.ckpt'
ALL_LPS = ['eng-amh','eng-hau','eng-kik','eng-kin','eng-twi','eng-yor','eng-luo','fra-ewe','fra-wol','por-vmw','por-nya']

checkpoint_file = 'scoring/intermediate/comet_checkpoint.json'
completed = {}
if os.path.exists(checkpoint_file):
    with open(checkpoint_file) as f:
        completed = json.load(f)
    print(f'  Resuming from checkpoint. Completed: {sorted(completed.keys())}')

# Load model once
print('  Loading COMET model (via comet library)...')
import torch
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f'  Device: {device}')
model = CometDirectInference(MODEL_CKPT, device=device)

# Process each LP
for lp in ALL_LPS:
    if lp in completed:
        print(f'  {lp}: SKIP (already done: Spearman={completed[lp]["spearman_r"]:.3f})')
        continue

    t0 = time.time()
    print(f'  {lp}: Processing...')
    sys.stdout.flush()

    data = load_ssa_mte_test(lp)
    n = len(data)
    print(f'    {n} samples')
    sys.stdout.flush()

    comet_data = [{'src': d['src'], 'mt': d['mt'], 'ref': d.get('ref', '')} for d in data]

    scores, elapsed = model.predict_batch(comet_data, batch_size=16)
    print(f'    Inference: {elapsed:.1f}s ({n / max(elapsed, 0.1):.0f} samples/s)')
    sys.stdout.flush()

    human = np.array([d['z_score'] for d in data])
    sr = float(spearmanr(scores, human)[0])
    pr = float(pearsonr(scores, human)[0])
    total = time.time() - t0
    print(f'    Spearman={sr:.3f}, Pearson={pr:.3f} ({total:.0f}s total)')
    sys.stdout.flush()

    completed[lp] = {'spearman_r': sr, 'pearson_r': pr, 'n': n, 'time': total}

    # Save checkpoint
    with open(checkpoint_file, 'w') as f:
        json.dump(completed, f, indent=2)
    print(f'    Checkpoint saved ({len(completed)}/{len(ALL_LPS)} done)')
    sys.stdout.flush()

# Compute averages
if completed:
    sr_vals = [v['spearman_r'] for k, v in completed.items() if k in ALL_LPS]
    pr_vals = [v['pearson_r'] for k, v in completed.items() if k in ALL_LPS]
    avg_sr = float(np.mean(sr_vals))
    avg_pr = float(np.mean(pr_vals))
    print(f'  SSA-COMET-MTL avg: Spearman={avg_sr:.3f}, Pearson={avg_pr:.3f}')

    # Save per-LP + aggregate scores
    all_results = {}
    for lp in ALL_LPS:
        if lp in completed:
            all_results[f'ssa_comet_{lp}'] = {
                'type': 'proposed', 'spearman_r': completed[lp]['spearman_r'],
                'pearson_r': completed[lp]['pearson_r']
            }
    all_results['ssa_comet_mtl'] = {
        'type': 'proposed', 'spearman_r': avg_sr, 'pearson_r': avg_pr
    }

    with open('scoring/intermediate/comet_scores.json', 'w') as f:
        json.dump({'experiments': {'ssa_mte_mte': {'results': all_results}}}, f, indent=2)
    print('  Scores saved.')

    print('  Per-LP:')
    for lp in ALL_LPS:
        if lp in completed:
            print(f'    {lp}: {completed[lp]["spearman_r"]:.3f}')
else:
    print('  WARNING: No results!')
PYEOF
fi

# ── Step 3: Merge results ───────────────────────────────────────────────────
echo ""
echo "[3/4] Merging results..."
python3 << 'PYEOF'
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

print('Results:')
for method, results in sorted(scores.get('experiments', {}).get('ssa_mte_mte', {}).get('results', {}).items()):
    sr = results.get('spearman_r', 'N/A')
    pr = results.get('pearson_r', 'N/A')
    ref_map = {'bleu': '(paper: 0.387)', 'chrf++': '(paper: 0.498)', 'ssa_comet_mtl': '(paper: 0.639)'}
    ref = ref_map.get(method, '')
    sr_str = f'{sr:.3f}' if isinstance(sr, float) else str(sr)
    pr_str = f'{pr:.3f}' if isinstance(pr, float) else str(pr)
    print(f'  {method}: Spearman={sr_str}, Pearson={pr_str} {ref}')
PYEOF

echo ""
echo "=========================================="
echo "Evaluation complete!"
echo "=========================================="
