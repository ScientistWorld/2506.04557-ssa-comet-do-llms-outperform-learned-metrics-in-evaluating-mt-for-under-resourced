# Method: SSA-COMET (reproduced)

The paper's method is a COMET-style learned metric on an African-centric
encoder (AfroXLMR). Its multi-task (MTL) variant is trained on three views,
⟨mt,src⟩, ⟨mt,ref⟩ and ⟨mt,src,ref⟩, and averages them at inference. The
reference row of this gym, `ssa_comet_mtl`, is the released
`McGill-NLP/ssa-comet-mtl-final` checkpoint (AfroXLMR-large-114L) run through
this inference path. It reproduces the paper's Table 3 MTE (0.639 / 0.700)
and Table 4 QE (0.595 / 0.659) averages to the third decimal.

## Code

- `method/comet_infer.py` is the inference half. It loads one or more COMET
  checkpoints and scores the gym's JSONL input (`{"id","lp","src","mt"[,"ref"]}`),
  writing one score per line.
  - For a unified (MTL) model, it averages the three views in `mte` mode and
    uses the ⟨mt,src⟩ view in `qe` mode.
  - `--segments mt,src` restricts the views.
  - Repeated `--ckpt` options average models.
  - `--ckpt-mte` / `--ckpt-qe` route the two settings to different models.
- `method/train_mtl.py` is the training half, with the paper's MTL recipe:
  - one regression head over pooled encoder features;
  - an MSE loss summed over the three views;
  - targets are the min-max-scaled z-scores of SSA-MTE;
  - the encoder is frozen for part of the first epoch, layer-wise LR decay, AdamW.

  Options:
  - `--init encoder` starts from AfroXLMR; `--init released` continues training
    the released checkpoint.
  - It writes `<out-dir>/checkpoints/model.ckpt` + `hparams.yaml`, which the
    evaluators pick up as a COMET checkpoint method.
  - It uses only the public train split. The paper's extra WMT DA data is not
    included.
- `scripts/method.sh <name> [options]` trains into `checkpoints/<name>/`.
  The default is one more epoch on the released checkpoint.

## Writing a `predict.sh` method

```bash
#!/bin/bash
# checkpoints/my_method/predict.sh <mte|qe> <in.jsonl> <out.txt>
source /home/user/scripts/common_env.sh
python3 /home/user/method/comet_infer.py --mode "$1" --input "$2" --output "$3" \
    --ckpt /home/user/data/downloads/ssa_comet_mtl_final/checkpoints/model.ckpt
```

## Results (hidden test, 11 LPs)

| row | MTE Spearman | MTE Pearson | QE Spearman |
|---|---|---|---|
| released MTL-114L (reference) | 0.6392 | 0.7000 | 0.5954 |
| + 1 epoch continued training, seeds 0/1 | 0.6422 / 0.6420 | 0.7011 / 0.7019 | 0.5979 / 0.5968 |
| average of released MTL-76L and MTL-114L | 0.6480 | 0.7065 | 0.6091 |
| retrained from the encoder, 1 epoch, no WMT | 0.5337 | 0.5919 | 0.4642 |
| ⟨mt,src⟩ view only | 0.5954 | 0.6585 | 0.5954 |

The full paper training (3 epochs on SSA-MTE train + WMT DA, about 1M rows) is
not rerun here.
