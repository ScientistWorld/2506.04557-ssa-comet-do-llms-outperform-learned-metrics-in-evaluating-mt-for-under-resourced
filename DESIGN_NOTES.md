# Design Notes — SSA-COMET Train/Test Evaluation

## Split Style

**Held-out MT systems** per language pair. The SSA-MTE test set contains 4-6 MT systems per LP (Claude, GPT4o, GT, Gemini, M2M, NLLB, etc.). Train split uses the first ~4 systems; test split uses the remaining 1-2 systems (GT, M2M, Gemini variants). This is the primary anti-shortcut axis.

**Why MT-system split is right for this paper**: The paper's core claim is that SSA-COMET evaluates MT quality by correlating with human judgments. Generalization to unseen translation systems is the key scientific property — a method that has learned system-specific shortcuts rather than genuine translation quality will fail on held-out systems. A random data split would test the same thing but is less targeted.

**Alternative considered**: Random 50/50 data split. Rejected because per-system split directly tests the paper's generalization claim. Both train and test use the same 11 LPs and roughly equal sample counts (~1K per LP split), so difficulty is calibrated.

## Metrics

- `spearman_r` (coefficient 1.0): headline metric — rank correlation with human z-scores
- `pearson_r` (coefficient 0.5): linear correlation — different angle on the same claim
- `spearman_std` (coefficient -0.3): std of per-LP Spearman values — penalizes methods that perform well on some LPs but poorly on others, discouraging overfitting to a subset of languages

All metrics measure the scientific quantity (correlation with human judgment), not agreement with paper values.

## Multi-Method Support (improvement in this iteration)

Both evaluators now enumerate ALL methods from `checkpoints/` and evaluate each. `--method` can be passed multiple times. This means:
- A future agent that adds `ssa_comet_mtl_v2/` alongside `ssa_comet_mtl/` gets both evaluated on train AND test.
- `scores_train.json` and `scores_test.json` contain entries for every method found.

**Previously**: If multiple methods existed in checkpoints/, the evaluator would exit with an error.

## Model Caching

Both evaluators use a module-level `_model_cache` to avoid re-loading the model for each LP. The model is loaded once per method and reused across all LPs. This is important because COMET model loading is expensive (~30s). Without caching, iterating over multiple methods would reload the same model repeatedly.

## Design Checks

- No leakage: `eval/train/` and `eval/test/` are independent; neither imports from the other.
- Split calibrated: both slices evaluate the same 11 LPs with comparable sample counts (~1K examples per LP).
- `spearman_std` computed from per-LP values in both train and test evaluators.
- All metrics in `reference.json` have `higher_is_better`, `coefficient`, and `description`.
- `scoring/scores_train.json` and `scoring/scores_test.json` do NOT exist (created at runtime).
- Both shell scripts pass all positional args to the Python evaluator (`"$@"`).

## Runtime Concerns for Next Iteration

- The evaluators require `eval/comet_inference.py` (specifically `CometDirectInference` and `resolve_comet_checkpoint`). These must exist and work. Verify `resolve_comet_checkpoint` handles whatever method names agents create — if an agent uses a checkpoint path that doesn't match the expected naming, the evaluation will fail silently.
- por-vmw test split has only 1 MT system ("Gemini-1.5-pro"), giving the test slice for that LP ~232 examples. This is still statistically meaningful but consider it if Spearman on por-vmw is noisy.
- `spearman_std` is a population std (ddof=0 by default in numpy). The coefficient is -0.3 — if std is 0.15, the penalty is -0.045, small relative to spearman_r improvements.
- The evaluators write per-LP results into the return dicts but only the aggregate (avg spearman, avg pearson, std) goes into scores.json. Future iteration could expose per-LP breakdowns for more granular analysis.

## First Runtime Outcome (2026-04-24)

- The split executed successfully after removing the workspace venv dependency from `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh`; both now use the container-installed Python stack directly.
- Generated files:
  - `scoring/scores_train.json`
  - `scoring/scores_test.json`
- Results on the packaged methods were non-saturated and non-identical across slices:
  - Train: `bleu=0.291`, `chrf++=0.395`, `ssa_comet_mtl=0.535` Spearman
  - Test: `bleu=0.393`, `chrf++=0.519`, `ssa_comet_mtl=0.637` Spearman
- The core method still beats both lexical baselines on both slices, so the split preserves the paper's main ordering signal.
- Caveat: the held-out test slice is easier than the visible train slice by about `+0.10` Spearman for all three scored methods. This is not a collapse, but it does indicate imperfect train/test calibration.
- Coverage caveat: the train/test split currently covers only the main `ssa_mte_mte` experiment. The workspace still lacks runnable split evaluators for `ssa_mte_qe` and `ssa_mte_ablation_wmt`, because the corresponding packaged checkpoints/method variants are not present.

## Hardening Redesign (2026-12-12) — supersedes the split notes above

The notes above describe the older 4,406-row MT-system split. They are kept for history only.

**Data roles**
- `eval/test/` holds the full SSA-MTE test split (12,769 rows) as `data/{inputs,labels}.jsonl.gz`, with sha256 values in `data/manifest.json`. Rebuild it with `python3 eval/test/build_data.py --download`.
- `eval/train/` scores the public dev split.
- Each side has its own `evaluate.py`, `comet_runner.py`, `env.sh` and `frozen/`. They share no code and import nothing from `data/` or `method/`.

**Methods**
- A method is `checkpoints/<name>/predict.sh` (`<mte|qe> <in.jsonl> <out.txt>`) or `checkpoints/<name>/checkpoints/model.ckpt`.
- Every method is scored in MTE and QE.
- A failure gets worst values: −1 / −1 / std 1.

**Fixed rows**
- The paper rows (`ssa_comet_mtl` = reference, `ssa_comet_mtl_76l`, `ssa_comet_stl`, `ssa_comet_qe`) are frozen per-row predictions. `redteam/hardening/frozen.py` regenerates them.
- BLEU and chrF++ are recomputed in the evaluator.

**Weights**: MTE 0.6, QE 0.4. The WMT ablation is paper-only.

See `HARDENING.md`.

