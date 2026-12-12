#!/bin/bash
# Fetch every public artifact this gym uses (idempotent; needs internet; ~11.5 GB).
#
#   data/downloads/SSA-MTE/{train,dev}/<Language>.json   SSA-MTE train + dev splits (16 languages)
#   data/downloads/ssa_comet_mtl_final/                  reference: McGill-NLP/ssa-comet-mtl-final (AfroXLMR-114L)
#   data/downloads/ssa_comet_mtl/                        McGill-NLP/ssa-comet-mtl (AfroXLMR-76L, paper Table 7)
#   data/downloads/ssa_comet_stl_final/                  McGill-NLP/ssa-comet-stl-final (paper's STL model)
#   data/downloads/ssa_comet_qe_final/                   McGill-NLP/ssa-comet-qe-final  (paper's QE model)
#   data/downloads/afro_xlmr/                            Davlan/afro-xlmr-large-76L (tokenizer/config; encoder
#                                                        weights for training from the encoder)
#
# The SSA-MTE *test* split is NOT downloaded: it is this gym's hidden test and
# lives only in eval/test/data/ (rebuilt from Hugging Face by eval/test/build_data.py).
set -euo pipefail
ROOT=/home/user/data/downloads
HF=https://huggingface.co
mkdir -p "$ROOT"

fetch() {  # fetch <url> <dest>
    if [ -s "$2" ]; then echo "  exists: $2"; return 0; fi
    mkdir -p "$(dirname "$2")"
    curl -L --fail --retry 3 -sS "$1" -o "$2.part" && mv "$2.part" "$2"
    echo "  fetched: $2"
}

echo "[1/3] SSA-MTE train and dev splits"
for split in train dev; do
    for lang in Amharic Emakhuwa Ewe Hausa Igbo Kikuyu Kinyarwanda Lingala Luo Nyanja Sesotho Swahili Twi Wolof Yoruba Zulu; do
        fetch "$HF/datasets/McGill-NLP/SSA-MTE/resolve/main/$split/$lang.json" "$ROOT/SSA-MTE/$split/$lang.json"
    done
done

echo "[2/3] released SSA-COMET checkpoints"
for pair in "ssa-comet-mtl-final:ssa_comet_mtl_final" "ssa-comet-mtl:ssa_comet_mtl" \
            "ssa-comet-stl-final:ssa_comet_stl_final" "ssa-comet-qe-final:ssa_comet_qe_final"; do
    repo="${pair%%:*}"; dir="${pair##*:}"
    fetch "$HF/McGill-NLP/$repo/resolve/main/hparams.yaml" "$ROOT/$dir/hparams.yaml"
    fetch "$HF/McGill-NLP/$repo/resolve/main/checkpoints/model.ckpt" "$ROOT/$dir/checkpoints/model.ckpt"
done

echo "[3/3] AfroXLMR encoder (tokenizer + config + weights)"
for f in config.json tokenizer.json tokenizer_config.json model.safetensors; do
    fetch "$HF/Davlan/afro-xlmr-large-76L/resolve/main/$f" "$ROOT/afro_xlmr/$f"
done
mkdir -p "$ROOT/hf_cache"
echo "=== download complete ==="
