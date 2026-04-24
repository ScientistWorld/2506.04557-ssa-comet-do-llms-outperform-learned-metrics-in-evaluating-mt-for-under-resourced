# Scientist Constraints

These constraints keep the benchmark comparable across future scientist runs.
They define what must stay fixed so that a score gain reflects a better
translation-quality estimator rather than a different task or evaluation setup.

## Task Scope
- Stay within sentence-level machine-translation evaluation for the SSA-MTE
  benchmark.
- The primary objective is correlation with human direct-assessment scores on
  the 11 standard SSA-MTE test language pairs.
- Improvements must target the metric itself, not a different downstream task.

## Data Rules
- Use the provided SSA-MTE data layout and the same train/test role split that
  this workspace uses.
- Do not tune on the held-out test judgments that drive `scores.json`,
  `scores_train.json`, or `scores_test.json`.
- Additional public training data is allowed only if it is documented and does
  not change the evaluation protocol.

## Evaluation Rules
- Compare methods with the same scoring pipeline in `scripts/evaluate.sh`,
  `scripts/evaluate_train.sh`, and `scripts/evaluate_test.sh`.
- Keep the reported metrics on the same scale as `scoring/reference.json`:
  Spearman correlation is the primary metric, Pearson correlation is secondary,
  and lower cross-language variability is preferred where reported.
- The benchmark output format must remain compatible with `scoring/scores.json`.

## Resource and Tooling Limits
- No proprietary or paid API evaluators.
- No hidden external judgments, private datasets, or extra test annotations.
- Extra compute is allowed only if the resulting method still fits the same
  offline evaluation workflow and can be scored through the packaged scripts.

## Compliance Checklist
- [ ] Method is still an automatic MT-evaluation system, not a different task
- [ ] Held-out SSA-MTE judgments were not used for training or tuning
- [ ] Evaluation was run through the packaged scoring scripts
- [ ] No proprietary APIs or private test data were introduced
