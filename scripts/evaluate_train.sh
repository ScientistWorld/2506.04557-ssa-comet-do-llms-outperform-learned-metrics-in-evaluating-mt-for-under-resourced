#!/bin/bash
# Development evaluation: scores every method on disk on the public SSA-MTE dev
# split (data/downloads/SSA-MTE/dev, from scripts/download.sh), with the same
# interface, experiments and metrics as the hidden test.
#
#   bash scripts/evaluate_train.sh       (no arguments)
#
# Methods: checkpoints/<name>/predict.sh   (bash predict.sh <mte|qe> <in.jsonl> <out.txt>)
#      or  checkpoints/<name>/checkpoints/model.ckpt (+ optional <name>/hparams.yaml)
# Writes scoring/scores_train.json; per-language-pair values are under "_details".
set -uo pipefail
cd /home/user
source /home/user/eval/train/env.sh
python3 /home/user/eval/train/evaluate.py
rc=$?
echo "dev evaluation finished (rc=$rc): scoring/scores_train.json"
exit $rc
