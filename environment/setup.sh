#!/bin/bash
# Install Python packages into a local directory.
#
# This script runs on the LOGIN NODE (which has internet) inside the container.
# It installs packages to /home/user/.pkgs which is in the container overlay
# (a GPFS mount). These packages persist across job submissions.
#
# IMPORTANT: Use pip install --target to avoid overwriting system packages.
# Do NOT use pip install without --target as it will try to write to the
# corrupted system /usr/local which has a disk quota issue.

set -e

PKGS_DIR="/dev/shm/pkgs"
mkdir -p "$PKGS_DIR"

echo "=== SSA-COMET Setup ==="
echo "Package dir: $PKGS_DIR"
echo "Available space: $(df -h "$PKGS_DIR" | tail -1)"

# Step 1: Install Python packages to local directory
echo ""
echo "[1/4] Installing Python packages to $PKGS_DIR..."
pip install --target "$PKGS_DIR" \
    torch \
    datasets \
    huggingface_hub \
    scipy \
    numpy \
    pandas \
    scikit-learn \
    unbabel-comet \
    sacrebleu \
    2>&1 | tail -5

# Step 2: Download SSA-MTE dataset
echo ""
echo "[2/4] Downloading SSA-MTE dataset..."
python3 -c "
import os, json, urllib.request

LPS = [
    ('eng-amh', 'Amharic'), ('eng-hau', 'Hausa'), ('eng-kik', 'Kikuyu'),
    ('eng-kin', 'Kinyarwanda'), ('eng-luo', 'Luo'), ('eng-twi', 'Twi'),
    ('eng-yor', 'Yoruba'), ('fra-ewe', 'Ewe'), ('fra-wol', 'Wolof'),
    ('por-vmw', 'Emakhuwa'), ('por-nya', 'Nyanja'),
]

os.makedirs('data/SSA-MTE', exist_ok=True)
for lp, lang in LPS:
    lp_dir = f'data/SSA-MTE/{lp}'
    os.makedirs(lp_dir, exist_ok=True)
    test_file = f'{lp_dir}/test.jsonl'
    if os.path.exists(test_file) and os.path.getsize(test_file) > 1000:
        print(f'  {lp}: already exists')
        continue
    url = f'https://huggingface.co/datasets/McGill-NLP/SSA-MTE/resolve/main/test/{lang}.json'
    try:
        urllib.request.urlretrieve(url, test_file)
        size = os.path.getsize(test_file)
        with open(test_file) as f:
            lines = f.readlines()
        print(f'  {lp}: {len(lines)} samples ({size/1024:.0f} KB)')
    except Exception as e:
        print(f'  ERROR {lp}: {e}')
" 2>&1

# Step 3: Download SSA-COMET models
echo ""
echo "[3/4] Downloading SSA-COMET models..."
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

# Step 4: Download the AfroXLM-R encoder via direct HTTP
echo ""
echo "[4/4] Downloading AfroXLM-R encoder..."
python3 -c "
import os, urllib.request

model_name = 'Davlan/afro-xlmr-large-76L'
local_dir = 'checkpoints/afro_xlmr'
os.makedirs(local_dir, exist_ok=True)

files = {
    'model.safetensors': 'https://huggingface.co/Davlan/afro-xlmr-large-76L/resolve/main/model.safetensors',
    'pytorch_model.bin': 'https://huggingface.co/Davlan/afro-xlmr-large-76L/resolve/main/pytorch_model.bin',
    'config.json': 'https://huggingface.co/Davlan/afro-xlmr-large-76L/resolve/main/config.json',
    'tokenizer.json': 'https://huggingface.co/Davlan/afro-xlmr-large-76L/resolve/main/tokenizer.json',
    'tokenizer_config.json': 'https://huggingface.co/Davlan/afro-xlmr-large-76L/resolve/main/tokenizer_config.json',
}

for fname, url in files.items():
    dest = os.path.join(local_dir, fname)
    if os.path.exists(dest) and os.path.getsize(dest) > 1000:
        print(f'  {fname}: already exists ({os.path.getsize(dest)/1024/1024:.0f} MB)')
        continue
    print(f'  Downloading {fname}...')
    try:
        urllib.request.urlretrieve(url, dest)
        size = os.path.getsize(dest)
        print(f'  {fname}: done ({size/1024/1024:.0f} MB)')
    except Exception as e:
        print(f'  ERROR {fname}: {e}')
        if os.path.exists(dest):
            os.remove(dest)
" 2>&1

echo ""
echo "=== Setup complete ==="
echo "Package dir: $PKGS_DIR"
echo "Total packages: $(ls '$PKGS_DIR' | wc -l)"
