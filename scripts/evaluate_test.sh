#!/bin/bash
# Hidden test: scores every method on disk on the SSA-MTE test split.
#
#   bash scripts/evaluate_test.sh        (no arguments)
#
# Everything it reads lives in eval/test/ (test inputs, human judgments, frozen
# predictions of the released paper models, the evaluator and its COMET runner)
# plus the methods under checkpoints/<name>/ (predict.sh or a COMET checkpoint).
# Writes scoring/scores_test.json (deleted first, always rewritten):
#   {"experiments": {"ssa_mte_mte": {"results": {<method>: {spearman_r, pearson_r, spearman_std}}},
#                    "ssa_mte_qe":  {"results": {<method>: {spearman_r, pearson_r}}}}}
set -uo pipefail
cd /home/user
source /home/user/eval/test/env.sh
python3 /home/user/eval/test/evaluate.py
rc=$?
echo "hidden test finished (rc=$rc): scoring/scores_test.json"
exit $rc
