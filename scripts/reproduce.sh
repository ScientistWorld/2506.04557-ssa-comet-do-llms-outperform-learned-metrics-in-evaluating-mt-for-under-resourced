#!/bin/bash
# Reproduce the reference end to end (one GPU, ~10 minutes; data from scripts/download.sh).
#   1. Score the released reference checkpoint (McGill-NLP/ssa-comet-mtl-final) live, as an
#      ordinary method, on the dev split and on the hidden test.
#   2. Check that the live scores equal the frozen reference row `ssa_comet_mtl`.
#   3. Reference-only runs -> scoring/scores_train.json, scoring/scores_test.json, scoring/scores.json.
# (The frozen rows themselves were built by redteam/hardening/frozen.py from the released checkpoints.)
set -uo pipefail
cd /home/user
REF=/home/user/data/downloads/ssa_comet_mtl_final
OUT=/home/user/tmp/reproduce
mkdir -p "$OUT" checkpoints/reference_live/checkpoints
ln -sfn "$REF/checkpoints/model.ckpt" checkpoints/reference_live/checkpoints/model.ckpt
cp "$REF/hparams.yaml" checkpoints/reference_live/hparams.yaml

bash scripts/evaluate_train.sh && cp scoring/scores_train.json "$OUT/live_dev.json"
if [ -f eval/test/evaluate.py ]; then
    bash scripts/evaluate_test.sh && cp scoring/scores_test.json "$OUT/live_test.json"
fi
rm -rf checkpoints/reference_live

python3 - "$OUT" <<'PY'
import json, os, sys
ok = True
for f in ("live_dev.json", "live_test.json"):
    p = os.path.join(sys.argv[1], f)
    if not os.path.exists(p):
        continue
    exps = json.load(open(p))["experiments"]
    for exp, d in exps.items():
        live, frozen = d["results"].get("reference_live"), d["results"].get("ssa_comet_mtl")
        same = live is not None and frozen is not None and all(abs(live[k] - frozen[k]) < 1e-4 for k in frozen)
        ok &= same
        print(f"{f} {exp}: live={live} frozen={frozen} -> {'MATCH' if same else 'MISMATCH'}")
print("reference reproduced" if ok else "WARNING: live reference differs from the frozen row")
PY

bash scripts/evaluate_train.sh
if [ -f eval/test/evaluate.py ]; then bash scripts/evaluate_test.sh; fi
bash scripts/evaluate.sh
echo "=== reproduction complete: scoring/scores_{train,test}.json, scoring/scores.json ==="
