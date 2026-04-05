#!/bin/bash
# Verify/download SSA-MTE dataset and SSA-COMET models.
#
# This script runs BOTH on the login node (internet available) and
# on compute nodes (no internet).
#
# On login node: downloads data from HuggingFace.
# On compute node: verifies existing downloads.
#
# Downloads go to the workspace data/ and checkpoints/ directories.

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."

echo "=== SSA-COMET Download Script ==="

# Step 1: Download SSA-MTE dataset (only if not already present)
echo ""
echo "[1/2] Checking SSA-MTE dataset..."
python3 -c "
import os
from datasets import load_dataset

LPS = [
    'eng-amh', 'eng-hau', 'eng-kik', 'eng-kin', 'eng-luo',
    'eng-twi', 'eng-yor', 'fra-ewe', 'fra-wol', 'por-vmw', 'por-nya',
    'eng-ibo', 'eng-zul', 'fra-lin', 'eng-sot', 'eng-swa'
]

os.makedirs('data/SSA-MTE', exist_ok=True)
missing = 0
for lp in LPS:
    lp_dir = f'data/SSA-MTE/{lp}'
    os.makedirs(lp_dir, exist_ok=True)
    for split in ['train', 'validation', 'test']:
        split_file = f'{lp_dir}/{split}.json'
        if os.path.exists(split_file) and os.path.getsize(split_file) > 100:
            continue  # Already exists
        missing += 1
        try:
            ds = load_dataset('McGill-NLP/SSA-MTE', lp, split=split, trust_remote_code=True)
            import json
            data = [dict(item) for item in ds]
            with open(split_file, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            print(f'  Downloaded {lp}/{split}: {len(data)} samples')
        except Exception as e:
            print(f'  ERROR downloading {lp}/{split}: {e}')
if missing == 0:
    print(f'  Dataset already present: {len(LPS)} language pairs')
" 2>&1

# Step 2: Verify/download SSA-COMET models
echo ""
echo "[2/2] Checking SSA-COMET models..."
python3 -c "
import os
from comet import download_model

os.makedirs('checkpoints', exist_ok=True)

models = [
    'McGill-NLP/ssa-comet-mtl',
    'McGill-NLP/ssa-comet-stl',
    'McGill-NLP/ssa-comet-qe',
]

for model_name in models:
    model_dir = f'checkpoints/{model_name.replace(\"/\", \"_\")}'
    if os.path.exists(model_dir):
        print(f'  {model_name}: already present')
    else:
        try:
            print(f'  Downloading {model_name}...')
            path = download_model(model_name)
            print(f'  Downloaded to: {path}')
        except Exception as e:
            print(f'  ERROR: {e}')
" 2>&1

echo ""
echo "=== Download complete ==="
