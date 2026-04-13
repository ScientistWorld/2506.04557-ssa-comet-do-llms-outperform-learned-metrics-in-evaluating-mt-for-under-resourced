#!/bin/bash
# Full SSA-COMET evaluation.
# Processes all 11 LPs with resumability (checkpoint after each LP).
# Packages are installed by setup.sh.

set -e

cd /home/user

echo "=========================================="
echo "SSA-COMET Full Evaluation"
echo "=========================================="
echo "Python: $(python3 --version)"

# Check if torch is available
if python3 -c "import torch" 2>/dev/null; then
    echo "torch: $(python3 -c 'import torch; print(torch.__version__)') | CUDA: $(python3 -c 'import torch; print(torch.cuda.is_available())')"
    TORCH_AVAILABLE=1
else
    echo "torch: NOT AVAILABLE (will run baselines only)"
    TORCH_AVAILABLE=0
fi

mkdir -p scoring/intermediate

# ── Step 1: Run baseline methods ─────────────────────────────────────────────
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

# ── Step 2: SSA-COMET evaluation (resumable, one LP at a time) ──────────────
echo ""
echo "[2/4] SSA-COMET-MTL evaluation..."
if [ "$TORCH_AVAILABLE" != "1" ]; then
    echo "  SKIP (torch not available)"
else
python3 -c "
import sys, os, json, time
sys.path.insert(0, '/home/user')
os.environ['HF_HOME'] = '/home/user/shared/hf_cache'
os.environ['TRANSFORMERS_CACHE'] = '/home/user/shared/hf_cache'
os.environ['COMET_CACHE_DIR'] = '/home/user/shared/hf_cache'

import numpy as np
from scipy.stats import spearmanr, pearsonr
from eval.data_loader import load_ssa_mte_test
from eval.comet_inference import run_comet_model

MODEL_PATH = '/home/user/checkpoints/ssa_comet_mtl/checkpoints/model.ckpt'
ALL_LPS = ['eng-amh','eng-hau','eng-kik','eng-kin','eng-luo','eng-twi','eng-yor','fra-ewe','fra-wol','por-vmw','por-nya']

checkpoint_file = 'scoring/intermediate/comet_checkpoint.json'
completed = set()
all_results = {}

# Load checkpoint if exists
if os.path.exists(checkpoint_file):
    with open(checkpoint_file) as f:
        ckpt = json.load(f)
    completed = set(ckpt.get('completed', []))
    all_results = ckpt.get('results', {})
    print(f'  Resuming from checkpoint. Already completed: {sorted(completed)}')

# Process each LP
for lp in ALL_LPS:
    if lp in completed:
        print(f'  {lp}: SKIP (already done)')
        continue

    t0 = time.time()
    print(f'  {lp}: Processing...')
    sys.stdout.flush()

    data = load_ssa_mte_test(lp)
    print(f'    {len(data)} samples')
    sys.stdout.flush()

    comet_data = [{'src':d['src'],'mt':d['mt'],'ref':d['ref']} for d in data]

    # Detect GPU and configure
    import torch
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False
        print(f'    GPU: {torch.cuda.get_device_name(0)} ({torch.cuda.device_count()} device(s))')
        gpus = 1
    else:
        import os
        torch.set_num_threads(os.cpu_count() or 8)
        print(f'    CPU mode')
        gpus = 0

    scores = run_comet_model(MODEL_PATH, comet_data, batch_size=32, gpus=gpus)

    if scores is None:
        print(f'    ERROR: COMET failed for {lp}')
        continue

    human = np.array([d['z_score'] for d in data])
    sr = float(spearmanr(scores, human)[0])
    pr = float(pearsonr(scores, human)[0])
    elapsed = time.time() - t0
    print(f'    Spearman={sr:.3f}, Pearson={pr:.3f} ({elapsed:.0f}s)')
    sys.stdout.flush()

    all_results[f'ssa_comet_{lp}'] = {'type':'proposed','spearman_r':sr,'pearson_r':pr}
    completed.add(lp)

    # Save checkpoint after each LP
    with open(checkpoint_file,'w') as f:
        json.dump({'completed':sorted(completed),'results':all_results}, f, indent=2)
    print(f'    Checkpoint saved ({len(completed)}/{len(ALL_LPS)} LPs done)')
    sys.stdout.flush()

# Compute and save final averages
if all_results:
    sr_vals = [v['spearman_r'] for k,v in all_results.items() if k.startswith('ssa_comet_') and not k.endswith('_mtl')]
    pr_vals = [v['pearson_r'] for k,v in all_results.items() if k.startswith('ssa_comet_') and not k.endswith('_mtl')]
    if sr_vals:
        all_results['ssa_comet_mtl'] = {'type':'proposed','spearman_r':float(np.mean(sr_vals)),'pearson_r':float(np.mean(pr_vals))}
        print(f'  SSA-COMET-MTL avg: Spearman={np.mean(sr_vals):.3f}, Pearson={np.mean(pr_vals):.3f}')

    with open('scoring/intermediate/comet_scores.json','w') as f:
        json.dump({'experiments':{'ssa_mte_mte':{'results':all_results}}}, f, indent=2)
    print('  Comet scores saved.')

    print('  Per-LP Spearman:')
    for lp in ALL_LPS:
        key = f'ssa_comet_{lp}'
        if key in all_results:
            print(f'    {lp}: {all_results[key][\"spearman_r\"]:.3f}')
else:
    print('  WARNING: No COMET results computed!')
"
fi

# ── Step 3: Merge all results ─────────────────────────────────────────────────
echo ""
echo "[3/4] Merging results..."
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

print('Results:')
for method, results in sorted(scores.get('experiments',{}).get('ssa_mte_mte',{}).get('results',{}).items()):
    sr = results.get('spearman_r', 'N/A')
    pr = results.get('pearson_r', 'N/A')
    ref_map = {'bleu':'(paper: 0.387)','chrf++':'(paper: 0.498)','ssa_comet_mtl':'(paper: 0.639)'}
    ref = ref_map.get(method, '')
    sr_str = f'{sr:.3f}' if isinstance(sr, float) else str(sr)
    pr_str = f'{pr:.3f}' if isinstance(pr, float) else str(pr)
    print(f'  {method}: Spearman={sr_str}, Pearson={pr_str} {ref}')
"

echo ""
echo "=========================================="
echo "Evaluation complete!"
echo "=========================================="
