# Evaluation

How success is measured. The evaluation is based on how well MT evaluation metrics correlate with human judgments.

## Metrics

### Primary Metrics

1. **Spearman Rank Correlation**: Measures how well the metric's ranking of translations matches human ranking. Higher is better (range: -1 to 1).
2. **Pearson Correlation**: Measures linear agreement between predicted scores and human scores. Higher is better (range: -1 to 1).

### Baseline Metrics (for comparison)
- **BLEU**: n-gram precision-based metric (0-100, higher is better)
- **ChrF++**: Character n-gram F-score (0-1, higher is better)

These baselines are simple lexical overlap metrics known to perform poorly on diverse languages.

## Baselines and Targets

### Target Performance (from paper)

The paper reports average Spearman correlations across 11 language pairs:

| Metric | Avg Spearman |
|--------|-------------|
| BLEU | 0.387 |
| ChrF++ | 0.498 |
| COMET-22 | 0.366 |
| AfriCOMET v1.1 STL | 0.500 |
| AfriCOMET v1.1 MTL | 0.550 |
| SSA-COMET STL | 0.586 |
| **SSA-COMET MTL** | **0.639** |
| Gemini-2.5 Pro (LLM) | 0.633 |

The target is to reproduce SSA-COMET MTL's Spearman correlation of ~0.639.

### Per-Language Pair Targets (Table 3)

| LP | SSA-COMET MTL |
|----|--------------|
| eng-amh | 0.615 |
| eng-hau | 0.502 |
| eng-kik | 0.764 |
| eng-kin | 0.584 |
| eng-luo | 0.773 |
| eng-twi | 0.687 |
| eng-yor | 0.604 |
| fra-ewe | 0.618 |
| fra-wol | 0.724 |
| por-vmw | 0.454 |
| por-nya | 0.704 |

## Evaluation Protocol

1. **Dataset**: SSA-MTE test set — 11 language pairs, each with 1,000-1,300 annotated samples
2. **Human scores**: Direct Assessment (DA) scores on 0-100 scale, z-score normalized per evaluator
3. **Metric evaluation**: For each test sample, compute predicted score, then calculate Spearman/Pearson correlation against human z-scores
4. **Aggregation**: Average Spearman across all 11 language pairs (equal weighting per LP, not per sample)
5. **Test set**: Used only for evaluation, never for training or hyperparameter tuning
