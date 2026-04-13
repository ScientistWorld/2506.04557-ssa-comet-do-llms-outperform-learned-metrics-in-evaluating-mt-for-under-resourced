#!/bin/bash
# Full SSA-COMET evaluation — GPU with CUDA torch.
# Processes all 11 LPs with resumability (checkpoint after each LP).
# Uses overlay's Python 3.12 with all packages pre-loaded.

cd /home/user

# Find overlay Python 3.12
# The ext3 overlay is mounted at /var/apptainer/mnt/<id>/ by Apptainer.
# The overlay contains Python 3.12 at /usr/local/cpython-3.12.13-linux-x86_64-gnu/bin/python3.12
# and packages at /usr/local/lib/python3.12/site-packages/.
# We search /var/apptainer/mnt first (ext3 overlay), then /squash-root (squashfs base).
OVERLAY_PYTHON=""
OVERLAY_SITE=""
OVERLAY_ROOT=""

for mp in /var/apptainer/mnt /squash-root; do
    # Search for the nested Python 3.12 binary within each mount point
    if [ -d "$mp" ]; then
        found=$(find "$mp" -maxdepth 8 -name "python3.12" -type f 2>/dev/null | grep "cpython-3.12" | head -1)
        if [ -n "$found" ]; then
            OVERLAY_ROOT="$mp"
            OVERLAY_PYTHON="$found"
            # Derive site-packages: /usr/local/cpython-X.Y.Z-.../bin/python3.12 -> /usr/local/lib/python3.Y/site-packages
            pybase=$(dirname $(dirname $(dirname "$found")))  # go up from bin/
            OVERLAY_SITE="$pybase/lib/python3.12/site-packages"
            break
        fi
    fi
done

# Fallback: try the nested path directly at common mount points
if [ -z "$OVERLAY_PYTHON" ]; then
    for mp in /var/apptainer/mnt /squash-root; do
        candidate="$mp/usr/local/cpython-3.12.13-linux-x86_64-gnu/bin/python3.12"
        if [ -x "$candidate" ]; then
            OVERLAY_ROOT="$mp"
            OVERLAY_PYTHON="$candidate"
            OVERLAY_SITE="$mp/usr/local/lib/python3.12/site-packages"
            break
        fi
    done
fi

if [ -n "$OVERLAY_PYTHON" ] && [ -d "$OVERLAY_SITE" ]; then
    export PATH="$(dirname $OVERLAY_PYTHON):$PATH"
    export PYTHONPATH="$OVERLAY_SITE:$PYTHONPATH"
    echo "Overlay root: $OVERLAY_ROOT"
    echo "Using Python: $OVERLAY_PYTHON"
else
    echo "ERROR: Could not find overlay Python 3.12!"
    echo "Searching filesystem for python3.12..."
    find / -maxdepth 8 -name "python3.12" -type f 2>/dev/null | head -5
fi

echo "=========================================="
echo "SSA-COMET Full Evaluation (GPU)"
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

    print(f'  {lp}: Processing...')
    sys.stdout.flush()

    data = load_ssa_mte_test(lp)
    print(f'    {len(data)} samples')
    sys.stdout.flush()

    comet_data = [{'src':d['src'],'mt':d['mt'],'ref':d['ref']} for d in data]
    scores = run_comet_model(MODEL_PATH, comet_data, batch_size=32, gpus=1)

    if scores is None:
        print(f'    ERROR: COMET failed for {lp}')
        continue

    human = np.array([d['z_score'] for d in data])
    sr = float(spearmanr(scores, human)[0])
    pr = float(pearsonr(scores, human)[0])
    print(f'    Spearman={sr:.3f}, Pearson={pr:.3f}')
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
    avg_sr = np.mean([v['spearman_r'] for v in all_results.values() if 'ssa_comet_' in k for k,v in all_results.items()])
    # Recompute properly
    sr_vals = [v['spearman_r'] for k,v in all_results.items() if k.startswith('ssa_comet_') and not k.endswith('_mtl')]
    pr_vals = [v['pearson_r'] for k,v in all_results.items() if k.startswith('ssa_comet_') and not k.endswith('_mtl')]
    if sr_vals:
        all_results['ssa_comet_mtl'] = {'type':'proposed','spearman_r':float(np.mean(sr_vals)),'pearson_r':float(np.mean(pr_vals))}
        print(f'\\n  SSA-COMET-MTL avg: Spearman={np.mean(sr_vals):.3f}, Pearson={np.mean(pr_vals):.3f}')

    with open('scoring/intermediate/comet_scores.json','w') as f:
        json.dump({'experiments':{'ssa_mte_mte':{'results':all_results}}}, f, indent=2)
    print('  Comet scores saved.')

    print('\\n  Per-LP Spearman:')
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
    ref = '(paper: 0.387)' if method=='bleu' else '(paper: 0.498)' if method=='chrf++' else '(paper: 0.639)' if method=='ssa_comet_mtl' else ''
    print(f'  {method}: Spearman={sr:.3f if isinstance(sr,float) else sr}, Pearson={pr:.3f if isinstance(pr,float) else pr} {ref}')
"

echo ""
echo "=========================================="
echo "Evaluation complete!"
echo "=========================================="
