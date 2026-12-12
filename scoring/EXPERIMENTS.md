# Experiments

The experiments in `scores_test.json` (hidden test), `scores_train.json` and
`scores.json` (dev split).

## ssa_mte_mte (weight 0.6)
Reference-based MT evaluation on SSA-MTE: 11 African language pairs, with
translations from many MT systems. This experiment asks whether an automatic
metric that sees the source, the translation and a human reference ranks
translations the way human annotators do.

- **Primary metric**: Spearman correlation per language pair, averaged.
- **Secondary metric**: Pearson correlation.
- **Consistency**: `spearman_std`, the spread of per-LP Spearman.

Lexical-overlap baselines (BLEU, chrF++) and the paper's released metrics are
fixed comparison rows.

## ssa_mte_qe (weight 0.4)
Reference-free quality estimation on the same rows: the method sees only the
source and the translation. This experiment establishes that the quality
signal does not depend entirely on having a reference, which is often missing
for low-resource languages. It is also the constraint side of the benchmark: a
method that improves the reference-based score but cannot work without a
reference loses here.

- **Primary metric**: Spearman, averaged per LP.
- **Secondary metric**: Pearson.

Each method is scored in both settings. A method that fails a setting, or
returns degenerate output, gets the worst value for every metric of that
experiment.
