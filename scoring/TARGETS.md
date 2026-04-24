# Evaluation Targets

## Primary: ssa_mte_mte_spearman
Average Spearman correlation of the packaged learned metric against human
judgments across 11 language pairs.
- **Metric**: spearman_r (higher is better)
- **Target**: ≥ 0.60 (paper reports 0.639)
- **Experiment**: ssa_mte_mte

## Constraint: bleu_baseline
BLEU remains a simple lexical-overlap baseline for comparison.
- **Metric**: spearman_r (higher is better)
- **Target**: ≥ 0.35 (paper reports 0.387)
- **Experiment**: ssa_mte_mte

## Constraint: chrf_baseline
ChrF++ remains a stronger surface-form baseline for comparison.
- **Metric**: spearman_r (higher is better)
- **Target**: ≥ 0.45 (paper reports 0.498)
- **Experiment**: ssa_mte_mte
