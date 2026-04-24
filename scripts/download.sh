#!/bin/bash
# Estimated download: ~6.6 GB (SSA-MTE test shards + SSA-COMET-MTL + SSA-COMET-QE + AfroXLMR-76L).
# Estimated disk usage after download: ~6.6 GB.
# Download the public artifacts needed to run the packaged SSA-COMET method.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."

DOWNLOAD_ROOT="/home/user/data/downloads"
HF_CACHE_DIR="${DOWNLOAD_ROOT}/hf_cache"
DATASET_DIR="${DOWNLOAD_ROOT}/SSA-MTE"
COMET_DIR="${DOWNLOAD_ROOT}/ssa_comet_mtl"
QE_DIR="${DOWNLOAD_ROOT}/ssa_comet_qe"
ENCODER_DIR="${DOWNLOAD_ROOT}/afro_xlmr"

mkdir -p "$HF_CACHE_DIR" "$DATASET_DIR" "$COMET_DIR" "$QE_DIR" "$ENCODER_DIR"

echo "=== SSA-COMET Download Script ==="
echo "Target directory: ${DOWNLOAD_ROOT}"

echo ""
echo "[1/4] Downloading SSA-MTE test data..."
while read -r lp language; do
    lp_dir="${DATASET_DIR}/${lp}"
    test_file="${lp_dir}/test.jsonl"
    mkdir -p "$lp_dir"
    if [ -s "$test_file" ]; then
        echo "  ${lp}: already exists"
        continue
    fi
    curl -L --fail --retry 3 \
        "https://huggingface.co/datasets/McGill-NLP/SSA-MTE/resolve/main/test/${language}.json" \
        -o "$test_file"
    echo "  ${lp}: downloaded"
done <<'EOF'
eng-amh Amharic
eng-hau Hausa
eng-kik Kikuyu
eng-kin Kinyarwanda
eng-luo Luo
eng-twi Twi
eng-yor Yoruba
fra-ewe Ewe
fra-wol Wolof
por-vmw Emakhuwa
por-nya Nyanja
EOF

echo ""
echo "[2/4] Downloading SSA-COMET checkpoint..."
if [ ! -s "${COMET_DIR}/checkpoints/model.ckpt" ]; then
    HF_HOME="$HF_CACHE_DIR" TRANSFORMERS_CACHE="$HF_CACHE_DIR" huggingface-cli download McGill-NLP/ssa-comet-mtl \
        checkpoints/model.ckpt \
        --local-dir "$COMET_DIR"
else
    echo "  McGill-NLP/ssa-comet-mtl: already exists"
fi

echo ""
echo "[3/4] Downloading SSA-COMET-QE checkpoint..."
if [ ! -s "${QE_DIR}/checkpoints/model.ckpt" ]; then
    HF_HOME="$HF_CACHE_DIR" TRANSFORMERS_CACHE="$HF_CACHE_DIR" huggingface-cli download McGill-NLP/ssa-comet-qe \
        checkpoints/model.ckpt \
        --local-dir "$QE_DIR"
else
    echo "  McGill-NLP/ssa-comet-qe: already exists"
fi

echo ""
echo "[4/4] Downloading AfroXLM-R encoder..."
if [ ! -s "${ENCODER_DIR}/model.safetensors" ] || [ ! -s "${ENCODER_DIR}/config.json" ] || [ ! -s "${ENCODER_DIR}/tokenizer.json" ] || [ ! -s "${ENCODER_DIR}/tokenizer_config.json" ]; then
    HF_HOME="$HF_CACHE_DIR" TRANSFORMERS_CACHE="$HF_CACHE_DIR" huggingface-cli download Davlan/afro-xlmr-large-76L \
        model.safetensors \
        config.json \
        tokenizer.json \
        tokenizer_config.json \
        --local-dir "$ENCODER_DIR"
else
    echo "  Davlan/afro-xlmr-large-76L: already exists"
fi

echo ""
echo "=== Download complete ==="
