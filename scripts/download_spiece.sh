#!/bin/bash
# Download spiece.model from HuggingFace into the packaged encoder directory.
set -euo pipefail
echo "=== Downloading spiece.model ==="
mkdir -p /home/user/data/downloads/afro_xlmr
huggingface-cli download Davlan/afro-xlmr-large-76L \
    spiece.model \
    --local-dir /home/user/data/downloads/afro_xlmr
echo "=== Done ==="
ls -la /home/user/data/downloads/afro_xlmr/spiece.model 2>/dev/null || echo "spiece.model not found"
