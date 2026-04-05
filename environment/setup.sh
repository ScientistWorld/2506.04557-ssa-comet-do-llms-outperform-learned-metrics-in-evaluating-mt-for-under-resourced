#!/bin/bash
# Install Python packages into the container overlay.
#
# This script is run by the system on the login node (which has internet)
# inside the container with a persistent overlay. Changes persist across
# job submissions without rebuilding the container.
#
# This script ALSO downloads data and models needed for the evaluation,
# since download.sh may not be called automatically before job submission.
#
# IMPORTANT: Install into the SYSTEM Python, not a virtual environment.
# Use: pip install --quiet
# Do NOT create a venv (python -m venv, virtualenv, etc.).

set -e

echo "=== SSA-COMET Setup ==="

# Step 1: Install Python packages
echo ""
echo "[1/3] Installing Python packages..."
pip install --quiet \
    torch \
    datasets \
    huggingface_hub \
    scipy \
    numpy \
    pandas \
    scikit-learn \
    unbabel-comet \
    sacrebleu \
    2>&1 | tail -3

# Step 2: Download SSA-MTE dataset
echo ""
echo "[2/3] Downloading SSA-MTE dataset..."
python3 -c "
import os
from datasets import load_dataset

LPS = [
    'eng-amh', 'eng-hau', 'eng-kik', 'eng-kin', 'eng-luo',
    'eng-twi', 'eng-yor', 'fra-ewe', 'fra-wol', 'por-vmw', 'por-nya',
    'eng-ibo', 'eng-zul', 'fra-lin', 'eng-sot', 'eng-swa'
]

os.makedirs('data/SSA-MTE', exist_ok=True)
for lp in LPS:
    lp_dir = f'data/SSA-MTE/{lp}'
    os.makedirs(lp_dir, exist_ok=True)
    for split in ['train', 'validation', 'test']:
        split_file = f'{lp_dir}/{split}.json'
        if os.path.exists(split_file):
            continue
        try:
            ds = load_dataset('McGill-NLP/SSA-MTE', lp, split=split, trust_remote_code=True)
            import json
            data = [dict(item) for item in ds]
            with open(split_file, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            print(f'  {lp}/{split}: {len(data)} samples')
        except Exception as e:
            print(f'  {lp}/{split}: ERROR - {e}')
" 2>&1

# Step 3: Download SSA-COMET models
echo ""
echo "[3/3] Downloading SSA-COMET models..."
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
        print(f'  {model_name}: already exists')
        continue
    try:
        print(f'  Downloading {model_name}...')
        path = download_model(model_name)
        print(f'  Downloaded to: {path}')
    except Exception as e:
        print(f'  ERROR: {e}')
" 2>&1

echo ""
echo "=== Setup complete ==="
