#!/bin/bash
# Environment setup script — installs Python packages and verifies data.
#
# This script runs inside the CONTAINER on the compute node.
# It has internet access and installs/verifies all dependencies.
#
# NOTE: For fast setup, packages are pre-installed at /home/user/.local (GPFS).
# If those don't work (Python version mismatch), reinstall with pip.

set -e

echo "=== SSA-COMET Environment Setup ==="

# Use pre-installed packages from /home/user/.local (GPFS)
PKGS_DIR="/home/user/.local"
export PYTHONPATH="$PKGS_DIR:$PYTHONPATH"
export HF_HOME="${HF_HOME:-/home/user/.hf_cache}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-/home/user/.hf_cache}"

# Test if packages work; if not, reinstall
echo "[Setup] Testing pre-installed packages..."
if python3 -c "import torch; print('  torch:', torch.__version__)" 2>/dev/null; then
    echo "  Using pre-installed packages from /home/user/.local"
else
    echo "  Pre-installed packages incompatible, reinstalling with pip..."
    pip install --target "$PKGS_DIR" --upgrade \
        torch --index-url https://download.pytorch.org/whl/cu121 \
        numpy scipy scikit-learn transformers datasets huggingface_hub sentencepiece \
        unbabel-comet sacrebleu \
        2>&1 | tail -5
fi

echo ""
echo "[Setup] Packages verified:"
python3 -c "import numpy; print('  numpy:', numpy.__version__)"
python3 -c "import torch; print('  torch:', torch.__version__)"
python3 -c "import transformers; print('  transformers:', transformers.__version__)"
python3 -c "import comet; print('  comet: OK')"
python3 -c "import sacrebleu; print('  sacrebleu:', sacrebleu.__version__)"

# Step 1: Verify SSA-MTE dataset
echo "[1/3] Verifying SSA-MTE dataset..."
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
        print(f'  {lp}: OK ({os.path.getsize(test_file)/1024:.0f} KB)')
    else:
        url = f'https://huggingface.co/datasets/McGill-NLP/SSA-MTE/resolve/main/test/{lang}.json'
        try:
            urllib.request.urlretrieve(url, test_file)
            # Convert JSON to JSONL
            with open(test_file) as f:
                data = json.load(f)
            with open(test_file, 'w') as f:
                for item in data:
                    f.write(json.dumps(item) + '\n')
            print(f'  {lp}: downloaded ({os.path.getsize(test_file)/1024:.0f} KB)')
        except Exception as e:
            print(f'  ERROR {lp}: {e}')
" 2>&1

# Step 2: Download SSA-COMET models (these are small yaml+ckpt files)
echo ""
echo "[2/3] Downloading SSA-COMET MTL model..."
python3 -c "
import os, urllib.request

model_name = 'McGill-NLP/ssa-comet-mtl'
model_dir = f'checkpoints/ssa_comet_mtl'
os.makedirs(model_dir, exist_ok=True)

if os.path.exists(f'{model_dir}/checkpoints/model.ckpt'):
    print(f'  SSA-COMET-MTL: already exists ({os.path.getsize(f\"{model_dir}/checkpoints/model.ckpt\")/1024/1024:.0f} MB)')
else:
    print(f'  Downloading SSA-COMET-MTL...')
    # Download checkpoint
    ckpt_url = 'https://huggingface.co/McGill-NLP/ssa-comet-mtl/resolve/main/checkpoints/model.ckpt'
    os.makedirs(f'{model_dir}/checkpoints', exist_ok=True)
    urllib.request.urlretrieve(ckpt_url, f'{model_dir}/checkpoints/model.ckpt')
    print(f'  model.ckpt: downloaded ({os.path.getsize(f\"{model_dir}/checkpoints/model.ckpt\")/1024/1024:.0f} MB)')

    # Download hparams.yaml
    yaml_url = 'https://huggingface.co/McGill-NLP/ssa-comet-mtl/resolve/main/hparams.yaml'
    urllib.request.urlretrieve(yaml_url, f'{model_dir}/hparams.yaml')
    print(f'  hparams.yaml: downloaded')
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
    'config.json': 'https://huggingface.co/Davlan/afro-xlmr-large-76L/resolve/main/config.json',
    'tokenizer.json': 'https://huggingface.co/Davlan/afro-xlmr-large-76L/resolve/main/tokenizer.json',
    'tokenizer_config.json': 'https://huggingface.co/Davlan/afro-xlmr-large-76L/resolve/main/tokenizer_config.json',
    'special_tokens map.json': 'https://huggingface.co/Davlan/afro-xlmr-large-76L/resolve/main/special_tokens_map.json',
    'vocab.json': 'https://huggingface.co/Davlan/afro-xlmr-large-76L/resolve/main/vocab.json',
    'merges.txt': 'https://huggingface.co/Davlan/afro-xlmr-large-76L/resolve/main/merges.txt',
}

for fname, url in files.items():
    dest = os.path.join(local_dir, fname)
    if os.path.exists(dest) and os.path.getsize(dest) > 1000:
        print(f'  {fname}: already exists ({os.path.getsize(dest)/1024/1024:.0f} MB)')
    else:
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
