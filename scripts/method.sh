#!/bin/bash
# Run the paper's proposed method (released SSA-COMET checkpoints).
#
# Usage:
#   bash scripts/method.sh [model_name] [lp] [--experiment qe]

set -euo pipefail

cd /home/user
source /home/user/scripts/common_env.sh

MODEL="${1:-McGill-NLP/ssa-comet-mtl}"
shift || true
LP=""
EXPERIMENT="mte"
while [ "$#" -gt 0 ]; do
    case "$1" in
        --experiment)
            EXPERIMENT="${2:?missing experiment value}"
            shift 2
            ;;
        --experiment=*)
            EXPERIMENT="${1#*=}"
            shift
            ;;
        *)
            if [ -z "$LP" ]; then
                LP="$1"
            else
                echo "Unexpected argument: $1" >&2
                exit 2
            fi
            shift
            ;;
    esac
done

if [ "$EXPERIMENT" = "qe" ]; then
    DEFAULT_OUTPUT="scoring/intermediate/comet_qe_scores.json"
else
    DEFAULT_OUTPUT="scoring/intermediate/comet_scores.json"
fi
SCORES_OUTPUT="${SSA_COMET_SCORES_OUTPUT:-$DEFAULT_OUTPUT}"

echo "=== SSA-COMET Method Runner ==="
echo "Model: $MODEL"
echo "Language pair: ${LP:-all}"
echo "Experiment: $EXPERIMENT"
echo "=============================="

EXTRA_ARGS=()
if [ -n "$LP" ]; then
    EXTRA_ARGS+=(--lp "$LP")
fi

python3 /home/user/method/predict.py \
    --model "$MODEL" \
    --experiment "$EXPERIMENT" \
    --scores-output "$SCORES_OUTPUT" \
    --output-dir "scoring/predictions" \
    "${EXTRA_ARGS[@]}"

echo "Method evaluation complete."
