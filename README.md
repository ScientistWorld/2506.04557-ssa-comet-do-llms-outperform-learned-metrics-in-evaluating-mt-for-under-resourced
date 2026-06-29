# Frozen normalization coefficients — 2506.04557

These are the **locked** per-paper variance-normalization coefficients used to score submissions on this benchmark task. Once locked they are frozen, so any future submission is scored against a stable, reproducible normalizer (the published score no longer drifts as new models are added to the cohort).

Each `coeffs_<mode>_<phase>.json` carries `cells` (per-cell `coefficient`, `source`, `higher_is_better`), `paper_baseline`, and the cohort it was computed from.

- `normalization/coeffs_improve_test.json` — mode=`improve` phase=`test` locked with **5** cohort models at `2026-06-29T19:52:53.640336+00:00`
- `normalization/coeffs_improve_train.json` — mode=`improve` phase=`train` locked with **5** cohort models at `2026-06-29T19:52:53.640336+00:00`

This is a standalone snapshot branch; it intentionally does not contain the rest of the paper's code or run history.
