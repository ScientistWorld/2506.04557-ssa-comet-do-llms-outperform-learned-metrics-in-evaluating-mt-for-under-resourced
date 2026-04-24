# Verification Report

## Initial Assessment

The claimed `core_claim` milestone was justified at the start of verification.
`scoring/scores.json` contains a real checkpoint-backed SSA-COMET-MTL result on
SSA-MTE, the result is numerically close to the paper's reported score, and
`python validate.py --compare` passes. The train/test split artifacts are also
present and structurally consistent.

## Issues Found

- Minor: the packaged checkpoint resolvers in `method/` and `eval/` still
  contained stale fallback paths under `/home/user/shared/...`, which would
  fail on a fresh clone and violated the portability rule against committed
  `shared/` references.
- Minor: the workspace ships only the main MTE reproduction in
  `scoring/scores.json`; QE and ablation remain reference-only context rather
  than reproduced scored experiments.

## Fixes Applied

- Removed the hardcoded `shared` fallbacks from
  [method/comet_paths.py](/home/user/method/comet_paths.py) and
  [eval/comet_paths.py](/home/user/eval/comet_paths.py) so both packaged method
  and packaged evaluation resolution now stay within portable workspace paths
  (`data/downloads/` or `checkpoints/`).
- Re-checked download portability: every external artifact referenced by
  [scripts/download.sh](/home/user/scripts/download.sh) resolves successfully
  from the login node, and `validate.py --compare` still passes after the fix.
- Updated the milestone log and final action to reflect verified completion.

## Final Judgment

This workspace is ready for gym use at `core_claim`. Improve-mode agents have a
working packaged SSA-COMET baseline to beat, and from-scratch agents can use
the problem statement, data access, and evaluation stack without importing the
paper's method code. The main limitation is scope rather than integrity: the
benchmark currently ships the reproduced core MTE claim, not a broader set of
secondary paper results.

- Milestone: core_claim
- Ready for gym use: yes
- Confidence: medium
- Key limitation: released-checkpoint reproduction of the core SSA-MTE MTE claim only
