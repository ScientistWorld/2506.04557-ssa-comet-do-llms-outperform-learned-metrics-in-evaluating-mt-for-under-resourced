## SSA-COMET Method Status

This workspace packages the released SSA-COMET checkpoints as an explicit
`method/` implementation instead of routing the paper's method through `eval/`.

Relevant code paths:
- `method/comet_inference.py`: loads the released COMET Lightning checkpoints
  and executes the paper's unified COMET forward path, including the 3-view MTL
  averaging used for SSA-COMET-MTL.
- `method/predict.py`: runs checkpoint-backed SSA-COMET inference on SSA-MTE
  and writes benchmark score files for either MTE or QE.
- `scripts/method.sh`: method entrypoint used by `scripts/reproduce.sh`.

Current scope:
- Released-checkpoint inference for `McGill-NLP/ssa-comet-mtl` and
  `McGill-NLP/ssa-comet-qe` is implemented under `method/`.
- The tracked SSA-MTE loader now lives under `data/ssa_mte.py` so both method
  and evaluation code use the same portable dataset access path.
- Full retraining from the paper's train/dev/WMT pipeline is still not
  reproduced in this workspace.

This remains a released-model reproduction of the paper's method at inference
time, not a full from-scratch training reproduction.
