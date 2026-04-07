#!/bin/bash
# Download SSA-MTE dataset and SSA-COMET models.
#
# This script runs on the LOGIN NODE (with internet access).
# Downloads go to /home/user/data/ and /home/user/checkpoints/.
#
# Estimated download size:
#   - SSA-MTE test data: ~16 MB (11 LPs x ~1.5 MB each)
#   - SSA-COMET models: ~4 GB (3 models x ~1.3 GB each)
#   - AfroXLM-R encoder: ~4.3 GB
#   Total: ~8.3 GB
#
# Estimated disk usage: ~8.3 GB in /home/user/

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."

echo "=== SSA-COMET Download Script ==="
echo "Target directories: data/ and checkpoints/"

# Step 1: Download SSA-MTE dataset
echo ""
echo "[1/3] Downloading SSA-MTE dataset..."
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

# Step 2: Download SSA-COMET models
echo ""
echo "[2/3] Downloading SSA-COMET models..."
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

# Step 3: Download AfroXLM-R encoder
echo ""
echo "[3/3] Downloading AfroXLM-R encoder..."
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
        print(f'  {fname}: already exists')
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
echo "=== Download complete ==="
