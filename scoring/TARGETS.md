# Evaluation Targets

## Primary: ssa_mte_mte_spearman
Average Spearman correlation of SSA-COMET-MTL with human judgments across 11 language pairs.
- **Metric**: spearman_r (higher is better)
- **Target**: ≥ 0.60 (paper reports 0.639)
- **Experiment**: ssa_mte_mte

## Primary: ssa_mte_qe_spearman
Average Spearman correlation of SSA-COMET-QE (reference-free) with human judgments.
- **Metric**: spearman_r (higher is better)
- **Target**: ≥ 0.50 (paper reports 0.547)
- **Experiment**: ssa_mte_qe

## Constraint: bleu_baseline
BLEU as a simple lexical-overlap baseline for comparison.
- **Metric**: spearman_r (higher is better)
- **Target**: ≥ 0.35 (paper reports 0.387)
- **Experiment**: ssa_mte_mte

## Constraint: chrf_baseline
ChrF++ as a character-level baseline for comparison.
- **Metric**: spearman_r (higher is better)
- **Target**: ≥ 0.45 (paper reports 0.498)
- **Experiment**: ssa_mte_mte
