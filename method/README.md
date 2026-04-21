## SSA-COMET Method Status

This workspace currently validates the paper's released SSA-COMET-MTL model by
running the released COMET checkpoint on the SSA-MTE test set.

Relevant code paths:
- `eval/comet_inference.py`: loads the released `McGill-NLP/ssa-comet-mtl`
  Lightning checkpoint and runs the 3-view MTL inference path.
- `eval/evaluate.py`: evaluates the checkpoint on SSA-MTE and writes
  `scoring/intermediate/comet_scores.json`.
- `scripts/method.sh`: entrypoint for the proposed method.

Current scope:
- Checkpoint-backed inference on the paper's MTE benchmark is implemented.
- Full retraining from the paper's train/dev/WMT pipeline is not yet reproduced
  in this workspace.

This means the current method deliverable is a released-model reproduction of
the paper's core MTE evaluation, not a full training reproduction.
