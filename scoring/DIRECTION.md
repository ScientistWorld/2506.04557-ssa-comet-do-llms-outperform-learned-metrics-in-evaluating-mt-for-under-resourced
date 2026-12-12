# Research Direction

This benchmark is about improving automatic evaluation of machine translation
for low-resource African language pairs.

## In Scope
- Build better sentence-level quality estimators that track human judgments on
  SSA-MTE.
- Improve robustness across diverse language pairs, especially harder
  low-resource settings where lexical-overlap metrics are weak.
- Strengthen both reference-based and reference-free evaluation if possible,
  while keeping the same benchmark and scoring interface.
- Pursue improvements that would remain useful in an offline, reusable metric
  setting rather than a one-off judging pipeline.

## Good Directions
- Better use of the available supervision signal from human judgments
- Better generalization across language pairs and domains
- More stable behavior across language pairs instead of gains on only one easy
  subset
- Better reference-free scoring without harming the main reference-based task
  (both are scored; the reference-free setting carries 0.4 of the weight)
- Better calibration or ranking quality under the same evaluation protocol

## Out of Scope
- Switching to a different problem such as MT generation, reranking, or
  human-evaluation collection
- Solving the benchmark with proprietary black-box judges that future agents
  cannot reproduce offline
- Changing the task definition or the reported metrics so scores are no longer
  comparable to `reference.json`
- Optimizing only a trivial subset of languages while ignoring the benchmark as
  a whole
