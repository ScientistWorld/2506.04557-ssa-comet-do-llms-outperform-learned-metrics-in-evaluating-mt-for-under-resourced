#!/bin/bash
# Evaluation script — the standard way to evaluate work in this environment.
#
# This script must be SELF-CONTAINED using only code in eval/.
# Do NOT import from method/ — evaluate.sh must work even when the
# paper's method code is hidden from a scientist agent.
#
# Design it so that anyone following the same output format can run
# this script to evaluate their results.
#
# OUTPUT CONTRACT: This script MUST write scoring/scores.json containing
# a JSON dict nested by experiment, e.g.:
#   {"ssa_mte_mte": {"ssa_comet_avg": {"spearman_r": 0.639, ...}}}
# Experiment and metric names must match the keys in scoring/reference.json.
# This file is read by the system for automated comparison.
#
# Usage:
#   ./evaluate.sh                                              # evaluate all LPs with default model
#   ./evaluate.sh McGill-NLP/ssa-comet-mtl                     # specify model
#   ./evaluate.sh McGill-NLP/ssa-comet-mtl eng-amh             # evaluate specific LP
#   ./evaluate.sh McGill-NLP/ssa-comet-qe --experiment qe      # run reference-free QE

set -euo pipefail

cd /home/user
source /home/user/scripts/common_env.sh

# Default model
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
SCORES_OUTPUT="${SSA_COMET_SCORES_OUTPUT:-scoring/scores.json}"

EXTRA_ARGS=()
if [ -n "$LP" ]; then
    EXTRA_ARGS+=(--lp "$LP")
fi

mkdir -p scoring/predictions scoring/intermediate

echo "=== SSA-COMET Evaluation ==="
echo "Model: $MODEL"
echo "Language pair: ${LP:-all}"
echo "Experiment: $EXPERIMENT"
echo "================================"

python3 /home/user/eval/evaluate.py \
    --model "$MODEL" \
    --experiment "$EXPERIMENT" \
    --scores-output "$SCORES_OUTPUT" \
    --output-dir "scoring/predictions" \
    "${EXTRA_ARGS[@]}"

echo ""
echo "Evaluation complete. Results written to $SCORES_OUTPUT"
