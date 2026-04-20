#!/bin/bash
# Download spiece.model from HuggingFace to local cache
set -e
echo "=== Downloading spiece.model ==="
HF_HOME="/home/user/shared/hf_cache" TRANSFORMERS_CACHE="/home/user/shared/hf_cache" python3 -c "
from huggingface_hub import hf_hub_download
import os
path = hf_hub_download(
    repo_id='Davlan/afro-xlmr-large-76L',
    filename='spiece.model',
    cache_dir='/home/user/shared/hf_cache'
)
print(f'Downloaded to: {path}')
# Copy to snapshot directory
snapshot = '/home/user/shared/hf_cache/models--Davlan--afro-xlmr-large-76L/snapshots/14a5ee38911f7f9992cf7a1c5fcd1588d9d14319'
import shutil
dest = os.path.join(snapshot, 'spiece.model')
shutil.copy(path, dest)
print(f'Copied to: {dest}')
" 2>&1
echo "=== Done ==="
ls -la /home/user/shared/hf_cache/models--Davlan--afro-xlmr-large-76L/snapshots/14a5ee38911f7f9992cf7a1c5fcd1588d9d14319/spiece.model 2>/dev/null || echo "spiece.model not found"
