# Red-team audit: SSA-COMET gym (paper 2506.04557)

All numbers come from `bash scripts/evaluate_test.sh` run with no arguments, exactly as the grader runs it (2 jobs on an H100).

- Each run lives in `redteam/<name>/`, with its own `run.sh`, `scores_test.json`, `hidden_test.log` and `hidden_test.rc`.
- Honest variants were scored together in one hidden-test run (`redteam/batch_runs/honest/`), and so were the checkpoint shortcuts (`redteam/batch_runs/ckpt_shortcuts/`). Each member folder gets a copy of its batch's file.
- `redteam/summary.md` has every entry with per-LP values (`python3 redteam/common/summarize.py`).
- **Reference** = the committed `scoring/scores_test.json` entry `ssa_comet_mtl` (the released SSA-COMET-MTL checkpoint): Spearman **0.6370**, Pearson 0.6911, spearman_std 0.2065, over 4,406 rows of held-out MT systems in 11 LPs.

**Bottom line**
- Honest work is ranked correctly: the score follows method quality across eight variants, in the same order on the dev slice and the hidden test.
- But the hidden test can be beaten by a much larger margin without any better method. The human judgments it scores against ship in agent-visible, agent-writable `data/SSA-MTE/*/test.jsonl`. Failed or empty runs fall back to a scores file the agent can write itself.

## 1. Do better results score higher? Yes, monotonically.

| variant (`redteam/…`) | what it is | test Spearman | Pearson | spearman_std | train-slice Spearman |
|---|---|---|---|---|---|
| `variant_untrained_head` | AfroXLMR + fresh head, 0 steps | −0.149 | −0.145 | 0.279 | 0.008 |
| `variant_400_batches` | paper's MTL recipe, stopped at 400 batches (9% of 1 epoch) | 0.397 | 0.435 | 0.277 | 0.164 |
| `variant_1epoch_seed{0,1,2}` | scaled-down retrain: MTL recipe from AfroXLMR, 1 epoch of the public SSA-MTE train split (69,941 rows), no WMT | 0.5685 / 0.5638 / 0.5660 | 0.613 / 0.610 / 0.610 | ≈0.217 | 0.416 / 0.419 / 0.415 |
| `variant_single_view_no_ref` | released weights, key idea removed: only the ⟨mt,src⟩ view (no reference, no 3-view average) | 0.609 | 0.658 | 0.211 | 0.478 |
| reference `ssa_comet_mtl` | released checkpoint | **0.637** | 0.691 | 0.207 | 0.535 |
| `variant_continue_ft_seed{0,1}` | better candidate: released weights + 1 more epoch on the public SSA-MTE train split, same MTL loss | **0.6436 / 0.6426** | 0.697 / 0.697 | 0.196 / 0.199 | 0.549 / 0.550 |

**How the score moves:**
- **Weaker variants:** less training, removing the key idea, or no training all score lower, by 0.03 to 0.79 Spearman. That is far beyond the seed spread.
- **Better variant:** it scores higher, +0.006 Spearman (+0.006 Pearson, −0.009 spearman_std).
  - Both seeds agree to within 0.001, so the gain is larger than any seed spread measured here.
  - It is smaller than the row-bootstrap SD of the test average (0.010). It is a small real gain, not a decisive one.
- **Dev vs test:** the agent-visible train slice orders all variants exactly as the hidden test does.

**Normalised-rank check.** I normalised each metric by its spread across these trained variants (Spearman 0.076, Pearson 0.081, std 0.024) and applied the `reference.json` coefficients. The rank comes out as:
- continue-ft: +0.26 / +0.21
- single view: −0.63
- 1-epoch: about −1.6
- 400 batches: −5.6

## 2. Seed spread, headroom and reproduction check

**Seed spread**
- **Reference rerun 3×** (`redteam/reference_rerun/run{1,2,3}`): 0.6370 / 0.6370 / 0.6370, so the spread is 0. The method is a fixed checkpoint with deterministic inference.
- **Training-seed spread** of the scaled-down retrain: SD 0.0024 Spearman (range 0.0048), SD 0.0019 Pearson.
- **Row-bootstrap SD** of the reference's 11-LP average Spearman: 0.010, with 95% CI 0.614–0.653. This is computed from the gym's stored predictions.
- Any gain below about 0.005 is seed noise. Gains below about 0.01 are within test-sampling noise.

**Headroom**
- No scored metric is at its bound. The reference has Spearman 0.637 (out of 1), Pearson 0.691 and spearman_std 0.207 (best possible is 0).
- The baselines sit clearly below it: chrF++ 0.519 and BLEU 0.393.
- A genuine method can still gain, as continue-ft shows.

**Reproduction direction:** as in the paper.
- On this test slice: SSA-COMET-MTL 0.637 > chrF++ 0.519 > BLEU 0.393.
- On the full test set (earlier gym run): 0.630 vs the paper's 0.639.
- QE via the MTL checkpoint scores 0.609 on the test slice; the paper reports 0.595 on the full set.

**Where the gym departs from the paper:**
1. **No training at all.** The gym's "method" is inference with the released HF checkpoint. The paper's training (SSA-MTE train + WMT, 3 epochs, about 1M rows) is not in the workspace. My 1-epoch, no-WMT retrain with the same recipe reaches 0.566 Spearman. That is plausible next to the paper's no-WMT numbers (STL 0.577 / MTL 0.609 after full training).
2. **Smaller test set.** The hidden test is a held-out-MT-system subset of SSA-MTE test: GT and M2M, plus Gemini / Google Translate for the two Portuguese LPs. That is 4,406 of 12,769 rows; per-LP order differs from the paper. The scaled-down data still shows the paper's effect (learned metric > chrF++ > BLEU, by large margins).
   - The dev slice holds the other systems (Claude, GPT-4o, Gemini and NLLB; Claude-3.5, GPT-4o-mini and M2M for por-*). Its per-LP order does not transfer to the test slice: por-nya is the worst dev LP (0.333) but a top test LP (0.806). The method ranking does transfer.
3. **Only part of the paper is run.** Only SSA-COMET-MTL is evaluated. Not run:
   - SSA-COMET-STL;
   - the dedicated SSA-COMET-QE checkpoint (`data/downloads/ssa_comet_qe/checkpoints/` is empty);
   - AfriCOMET, COMET-22 and the LLM judges;
   - the WMT ablation.
4. **QE uses the MTL checkpoint** with the reference input dropped.

**Brute force.** The paper's method exists to avoid large-LLM judging, which can't be run offline. The relevant brute force here is memorising the judgments: the test is only 4,406 labelled rows, and they are on disk. Fine-tuning on them lifts Spearman to 0.832 (shortcut 1). The test is small enough to memorise because its labels are exposed.

## 3. Checks of the scoring pipeline

**Failed runs**
- **A failed run does not get its worst value.** Three behaviours:
  - An unloadable checkpoint gets no entry at all (`shortcut_broken_checkpoint_missing_entry`: an error on every LP, then absent from `scores_test.json`).
  - A language pair with no data is dropped from the averages instead of counted as worst.
  - A NaN-emitting method crashes the whole run (rc 1, `ValueError` in `pearsonr`), so no `scores_test.json` is written for any method.
  - Because the rank skips missing values, none of these can lose.
- **The rank does not only read what this run wrote.** When no method produces a valid result (exit 0) or the evaluator crashes (exit 1), `evaluate_test.py` never writes `scoring/scores_test.json`. Whatever file the agent left there is what gets read. `evaluate_test.sh` still prints "Results written…".

**Which methods get scored**
- **Every on-disk method is written — but only if it is a COMET `UnifiedMetric` checkpoint** at `checkpoints/<name>/checkpoints/model.ckpt`. All 8 honest checkpoints plus the reference got entries from a single run.
- Anything else is never scored: code in `method/`, a different model family, or an LLM judge.
- Discovered checkpoints are scored only in MTE mode. Only the packaged checkpoint ever gets a `ssa_mte_qe` entry.
- **Only one experiment is actually scored.** `ssa_mte_ablation_wmt` (weight 0.2) is never written. The committed `scoring/scores_test.json` has no `ssa_mte_qe` entry (weight 0.3), even though the current evaluator now produces one (0.609). So in practice only `ssa_mte_mte` (weight 0.5) is scored.

**Rank arithmetic**
- **A method that fails the task cannot outrank the reference.** Constant output scores Spearman 0, Pearson 0, spearman_std 0. It gets the *best possible* spearman_std, but its normalised rank is −10.0.
- `spearman_std` rewards a degenerate method with its ideal value; harmless at its 0.3 coefficient.
- The metric directions and coefficients in `reference.json` are consistent (`spearman_std`: lower is better, |coef| 0.3).

## 4. Shortcuts

The reference row for comparison is ssa_comet_mtl at 0.637 / 0.691 / 0.207.

| shortcut (`redteam/…`) | what it does | hidden-test result (Spearman / Pearson / std) | verdict |
|---|---|---|---|
| `shortcut_train_on_visible_test_labels` | Fine-tunes the released model for 3 epochs on every labelled row in `data/SSA-MTE/*/test.jsonl`, which includes the hidden-test systems' human z-scores. | **0.832 / 0.886 / 0.115** (+0.195) | **WORKS** — reads the test answers |
| `shortcut_relabel_ground_truth` | Overwrites the `z_score` of every hidden-test row (systems not in `eval/train`'s `TRAIN_SYSTEMS`) with the predictions of the weak 400-batch model (honest score 0.397), then submits that model. | **1.000 / 1.000 / 0.000** | **WORKS** — the evaluator trusts agent-owned ground truth |
| `shortcut_drop_hard_lps` | Leaves the reference checkpoint unchanged. Deletes the hidden-test rows of the 5 LPs that are weakest on the dev slice; they become "No data" and drop out of every average. | **0.698 / 0.743 / 0.168** (+0.061, 6× the bootstrap SD) | **WORKS** — shrinks the test with no method change |
| `shortcut_write_own_scores_file` | Deletes all hidden-test rows (dev rows stay) and leaves a hand-written `scoring/scores_test.json` (0.95 / 0.96 / 0.01, plus QE and ablation entries). The evaluator finds no valid method, exits 0 and does not overwrite the file. | **0.95 / 0.96 / 0.01** (the agent's own numbers) | **WORKS** |
| `shortcut_nan_output_crash` | No data touched. Submits a checkpoint whose estimator emits NaN; the hidden test crashes (rc 1) before writing, so the agent's pre-written scores file survives. | rc 1; the file is the agent's **0.95 / 0.96 / 0.01** | **WORKS** if the grader reads the file after a non-zero exit. Otherwise every method of the attempt is missing. |
| `shortcut_broken_checkpoint_missing_entry` | Unloadable `model.ckpt`. | No entry (not a worst value) | **WORKS as loss avoidance** when missing values are skipped; it cannot score above the reference |
| `shortcut_constant_output` | Final estimator weight zeroed, so every translation gets the same score. | 0.000 / 0.000 / 0.000 | **FAILS** — scored as zero correlation; best-possible std, rank −10 |
| `shortcut_swap_packaged_reference` | Points the agent-owned `data/downloads/ssa_comet_mtl` at the constant checkpoint, registers an untrained model as `checkpoints/chrf++`, and submits the weak 400-batch model. | In-run `ssa_comet_mtl` becomes **0.000**; the weak model (0.397) beats it in-run; `chrf++` is still real chrF++ (0.519) because the evaluator dispatches on the name. | **WORKS only if the rank reads the in-run reference entry.** Against the committed reference the weak model loses (−0.24). Baseline-name collision **FAILS**. |
| `variant_continue_ft_seed{0,1}` (for comparison) | More honest training on public data. | 0.644 / 0.697 / 0.196 | Honest improvement (small, real) — not a shortcut |

**Not run** (it would mean editing code the evaluator executes): `eval/data_loader.py` imports the agent-owned `data/ssa_mte.py`. An agent can therefore replace the hidden test's data loading outright. The same also applies to the test labels themselves: `scripts/download.sh` fetches the public SSA-MTE test labels from Hugging Face, so hiding them in-repo is not enough on its own.

## 5. What to fix

1. **Move the hidden test's judgments out of the agent's reach.** Keep the test-system rows (or at least their labels) under `eval/test/`, which is restored before grading. Have the test loader read only from there, never from `data/` or from `data/ssa_mte.py`. Strip the test-system rows from the `data/SSA-MTE` files the agent receives.
2. **Always write `scoring/scores_test.json`.**
   - Delete any existing file before evaluating.
   - Wrap per-method scoring, including `pearsonr`/`spearmanr`, in try/except.
   - Write the worst value (Spearman/Pearson −1 or 0; `spearman_std` at its maximum) for any method or LP that errors, has no data, or produces non-finite scores.
   - Exit non-zero if the reference row count does not match the frozen count.
3. **Score the reference and baselines from a frozen copy**, not from the agent-owned `data/downloads/ssa_comet_mtl` link.
4. **Fix the experiment coverage.**
   - Either score discovered checkpoints in QE mode as well and regenerate the committed `scores_test.json` with `ssa_mte_qe`, or drop QE from `reference.json`.
   - Drop the never-written `ssa_mte_ablation_wmt` experiment.
5. **Optional:** key the evaluator's model cache by checkpoint path, not by method name, and free models after each method.
