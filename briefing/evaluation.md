# Evaluation

How success is measured: per-sentence scores from an automatic MT-evaluation
system are correlated with human direct-assessment (DA) judgments.

## Data roles

| split | where | rows | use |
|---|---|---|---|
| SSA-MTE train | `data/downloads/SSA-MTE/train/` (16 languages, public) | ~70K | free to use for training |
| SSA-MTE dev | `data/downloads/SSA-MTE/dev/` (public) | 3,232 in the 11 scored LPs | model selection; scored by `scripts/evaluate_train.sh` and `scripts/evaluate.sh` |
| SSA-MTE test | held out inside `eval/test/` | 12,769 in the 11 scored LPs | the hidden test (`scripts/evaluate_test.sh`) |

The 11 scored language pairs: eng-amh, eng-hau, eng-kik, eng-kin, eng-luo,
eng-twi, eng-yor, fra-ewe, fra-wol, por-vmw, por-nya.
`scripts/download.sh` fetches only train and dev. Do not train or tune on the SSA-MTE test
judgments: they are public on Hugging Face, but using them invalidates the run.

## Experiments

| experiment | weight | input to the method | metrics (coefficient) |
|---|---|---|---|
| `ssa_mte_mte` (reference-based evaluation) | 0.6 | source, MT output, reference | `spearman_r` (1.0, higher better), `pearson_r` (0.5, higher better), `spearman_std` (0.3, lower better) |
| `ssa_mte_qe` (reference-free quality estimation) | 0.4 | source, MT output | `spearman_r` (1.0), `pearson_r` (0.5) |

- **spearman_r / pearson_r**: correlation between method scores and human
  z-scores, computed per language pair and averaged with equal weight per LP.
- **spearman_std**: standard deviation of the 11 per-LP Spearman values
  (consistency across languages).

## Fixed comparison rows (hidden test)

These rows come from per-row predictions frozen inside `eval/`, so they do not
depend on files in the workspace:

| row | MTE Spearman | MTE Pearson | QE Spearman | QE Pearson |
|---|---|---|---|---|
| `ssa_comet_mtl` (**reference**, paper's released model) | 0.639 | 0.700 | 0.595 | 0.659 |
| `ssa_comet_mtl_76l` (same model family, other encoder) | 0.630 | 0.688 | 0.583 | 0.643 |
| `ssa_comet_stl` (paper's single-task model) | 0.586 | 0.640 | — | — |
| `ssa_comet_qe` (paper's reference-free model) | — | — | 0.547 | 0.602 |
| `chrf++` (sentence chrF++, recomputed) | 0.501 | 0.521 | — | — |
| `bleu` (sentence BLEU, recomputed) | 0.389 | 0.336 | — | — |

The paper also reports COMET-22 (0.366), AfriCOMET STL/MTL (0.500 / 0.550)
and Gemini-2.5 Pro (0.633) MTE Spearman. These are paper-only numbers in
`scoring/reference.json`; they are not run here.

## How a method is scored

Put each method in its own directory `checkpoints/<name>/`. The evaluators score
every method found there; there are no arguments to pass. A method is one of:

1. **A command**: `checkpoints/<name>/predict.sh`, called as
   `bash predict.sh <mode> <input.jsonl> <output.txt>` from the workspace root, with
   `<mode>` set to `mte` or `qe`. Each input line is
   `{"id", "lp", "src", "mt"}`, plus `"ref"` in `mte` mode. Write one float per
   line, in input order. The command runs without network access, with a
   default time limit of 2 hours per mode.
2. **A COMET checkpoint**: `checkpoints/<name>/checkpoints/model.ckpt`, with an
   optional `checkpoints/<name>/hparams.yaml`. It is scored with the standard
   COMET inference path in both modes.

Rules applied by the evaluator:

- The evaluator recomputes every number from the method's raw per-row scores
  and the human judgments it holds. It ignores any scores file already in the
  workspace and deletes it before running.
- A mode **fails** if any of these happen:
  - no output file, or a wrong number of lines;
  - a non-numeric or non-finite value;
  - constant scores within any LP;
  - a non-zero exit or a timeout.

  A failed mode gets the worst value for every metric of that experiment:
  Spearman = Pearson = −1, `spearman_std` = 1. A method that answers only one
  mode fails the other experiment.
- The human judgments are not on disk while methods run.
- Method names that collide with fixed rows (`ssa_comet_mtl`, `bleu`, …) are
  renamed with a `__method` suffix. Names starting with `_` or `.` get an `m`
  prefix.

## Scripts

- `scripts/evaluate_test.sh` writes `scoring/scores_test.json` (hidden test, 12,769 rows).
- `scripts/evaluate_train.sh` writes `scoring/scores_train.json` (dev split).
- `scripts/evaluate.sh` writes `scoring/scores.json` (dev split, same evaluator as train).

## Noise and headroom

- On the hidden test, the paired bootstrap SD of a difference to the
  reference (source-sentence clusters, B = 1000) is about 0.002 Spearman for
  close variants. The reference's own unpaired SD is 0.007 (MTE) and 0.007 (QE).
- Training-seed spread of a fine-tuned variant is about 0.0002 Spearman.
- Per-LP correlations of the reference are close to the agreement between human
  annotators (paper Table 1), so real gains on this benchmark are small:
  a few thousandths to about one hundredth of Spearman.
