# Evaluation Targets

All targets are measured on the hidden SSA-MTE test split (12,769 rows across 11
language pairs) by `scripts/evaluate_test.sh`. The same metrics on the dev split
come from `scripts/evaluate_train.sh`.

## Primary: ssa_mte_mte_spearman
Reference-based evaluation: the average per-LP Spearman correlation with human
DA z-scores.
- **Metric**: spearman_r (higher is better)
- **Target**: ≥ 0.639 (paper; reproduced reference 0.6392)
- **Experiment**: ssa_mte_mte (weight 0.6)

## Secondary: ssa_mte_mte_pearson
- **Metric**: pearson_r (higher is better)
- **Target**: ≥ 0.700 (paper; reproduced 0.7000)
- **Experiment**: ssa_mte_mte

## Constraint: ssa_mte_mte_consistency
Gains should not come from a few language pairs at the expense of others.
- **Metric**: spearman_std across the 11 LPs (lower is better)
- **Target**: ≤ 0.098 (reproduced reference 0.0981)
- **Experiment**: ssa_mte_mte

## Constraint: ssa_mte_qe_spearman
Gains in the reference-based setting must not come at the cost of the
reference-free setting. The same method is also scored without references.
- **Metric**: spearman_r (higher is better); pearson_r secondary
- **Target**: ≥ 0.595 Spearman / 0.659 Pearson (paper; reproduced 0.5954 / 0.6585)
- **Experiment**: ssa_mte_qe (weight 0.4)

## Constraint: lexical_baselines_below
The learned metric must clearly beat surface-overlap baselines on the same rows.
- **Metric**: spearman_r of `chrf++` (0.501; paper 0.498) and `bleu` (0.389; paper 0.387)
- **Target**: the method exceeds both by a wide margin
- **Experiment**: ssa_mte_mte
