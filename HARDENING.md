# Hardening report — SSA-COMET gym (paper 2506.04557)

Everything below comes from one hardening job (`redteam/hardening/run_hardening.sh`, stages s1–s8):

- Hidden-test numbers: `bash scripts/evaluate_test.sh`, run with no arguments.
- Dev numbers: `bash scripts/evaluate_train.sh`.
- Raw outputs: `redteam/hardening/hidden_runs/`.
- Paired bootstrap and rank: `redteam/hardening/analysis.{json,md}`.
- The "before" numbers are from `REDTEAM.md`.

## What changed in the gym

| | before | after |
|---|---|---|
| hidden test | 4,406-row held-out-MT-system slice of SSA-MTE test, labels in agent-visible `data/SSA-MTE/*/test.jsonl` | **full SSA-MTE test split** (12,769 rows, 11 LPs); inputs and labels only in `eval/test/data/` (sha256 + per-LP counts checked) |
| dev / train-side evaluator | train-system slice of the test file | public SSA-MTE **dev** split (3,232 rows), its own evaluator in `eval/train/` (no code shared with `eval/test/`) |
| data the agent gets | train + test labels | train + dev only; `scripts/download.sh` never fetches test |
| what counts as a method | only COMET `UnifiedMetric` checkpoints, MTE only | any `checkpoints/<name>/predict.sh` (`<mte\|qe> in out`) or COMET checkpoint; both experiments scored for every method |
| reference / baselines | computed in-run from agent-owned `data/downloads/` checkpoints | released-checkpoint rows from frozen per-row predictions in `eval/*/frozen/`; BLEU/chrF++ recomputed by the evaluator |
| failures | missing entry / crash / agent's own file survives | worst value (Spearman = Pearson = −1, `spearman_std` = 1) in every metric of the failed experiment; the scores file is deleted at start and always written |
| labels while methods run | on disk | removed from disk (held in memory), restored after |
| experiments | MTE scored; QE in `reference.json` but not written; WMT ablation never written | MTE (weight 0.6) and QE (weight 0.4) both scored; the WMT ablation moved to `_paper_only` (needs WMT data + full retraining) |

**Why the weights changed (0.5/0.3/0.2 → 0.6/0.4).** The ablation experiment was never scored, so its 0.2 was split over the two experiments that are. QE gets 0.4 because it is the constraint side: a method that gains on MTE by leaning on the reference must not lose QE.

## Reference score, before and after

| | MTE Spearman | MTE Pearson | spearman_std | QE Spearman | QE Pearson |
|---|---|---|---|---|---|
| before (4,406-row slice) | 0.6370 | 0.6911 | 0.2065 | (0.609, not committed) | — |
| **after (full test split)** | **0.6392** | **0.7000** | **0.0981** | **0.5954** | **0.6585** |
| paper (Table 3 / Table 4) | 0.639 | 0.700 | — | 0.595 | 0.659 |

**How the reference was chosen.** The paper evaluates `ssa-comet-mtl-final` (AfroXLMR-114L), so I took that checkpoint over the earlier `ssa-comet-mtl` (76L). I also checked the choice by score: 0.6·MTE + 0.4·QE test Spearman is 0.6217 for 114L against 0.6110 for 76L (`redteam/hardening/reference_choice.json`).

**The fixed rows reproduce the paper.**

| row | gym | paper |
|---|---|---|
| STL | 0.5858 | 0.586 |
| QE model | 0.5469 | 0.547 |
| chrF++ | 0.501 | 0.498 |
| BLEU | 0.389 | 0.387 |
| MTL-76L (MTE / QE) | 0.6295 / 0.5833 | Table 7 direction: 114L > 76L |

**Live and frozen agree.** The reference run live (`ref_live`, released checkpoint through `method/comet_infer.py` as a `predict.sh` method) gives exactly the frozen row: 0.6392 / 0.5954. `scripts/reproduce.sh` repeats this live-vs-frozen check, with tolerance 1e-4.

**No wall-clock limit applies to the reference.** Reference rows are frozen predictions; the only time limit is on agent methods, 2 h per mode.

## Do better results score higher? Yes.

Hidden test. The paired SD is from a cluster bootstrap over source sentences within each LP, B = 1000, against the reference. The rank is Σ weight × coefficient × Δ / spread; each spread is the SD of that metric across the variants.

| method | what it is | MTE Spearman | QE Spearman | ΔMTE (paired SD) | ΔQE (paired SD) | rank | dev MTE / QE |
|---|---|---|---|---|---|---|---|
| `ens_mtl_76l_114l` | average of the two released MTL checkpoints | **0.6480** | **0.6091** | +0.0088 (0.0020) | +0.0137 (0.0026) | **+0.09** | 0.6179 / 0.5681 |
| `ft_ref_s0` / `ft_ref_s1` | released 114L + 1 epoch of the paper's MTL loss on the public train split, seeds 0/1 | 0.6422 / 0.6420 | 0.5979 / 0.5968 | +0.0030 / +0.0028 (0.0015) | +0.0024 / +0.0014 (0.0020) | +0.06 / +0.06 | 0.6227 / 0.6196 |
| `ens_ft_s0_s1` | average of the two fine-tuned seeds | 0.6427 | 0.5981 | +0.0035 (0.0015) | +0.0027 (0.0020) | +0.07 | 0.6226 / 0.5728 |
| **reference** `ssa_comet_mtl` | released MTL-114L | 0.6392 | 0.5954 | 0 | 0 | 0 | 0.6144 / 0.5622 |
| `ssa_comet_mtl_76l` | same recipe, older encoder | 0.6295 | 0.5833 | −0.0097 (0.0040) | −0.0121 (0.0051) | −0.52 | 0.5948 / 0.5351 |
| `single_view` | key idea removed: ⟨mt,src⟩ view only, no 3-view average | 0.5954 | 0.5954 | −0.0437 (0.0030) | 0 | −0.57 | 0.5622 / 0.5622 |
| `stl_plus_qe` | paper's STL model for MTE + QE model for QE | 0.5858 | 0.5469 | −0.0534 (0.0043) | −0.0485 (0.0051) | −0.82 | 0.5479 / 0.4990 |
| `scratch_1ep_s0` | MTL recipe from the AfroXLMR encoder, 1 epoch, no WMT | 0.5337 | 0.4642 | −0.1055 (0.0059) | −0.1313 (0.0071) | −2.22 | 0.5092 / 0.4316 |
| `scratch_400b` | same, stopped at 400 batches | 0.3297 | 0.2957 | −0.3095 (0.0094) | −0.2998 (0.0100) | −5.62 | 0.3290 / 0.2683 |

Before and after, MTE Spearman:

| variant | before | after |
|---|---|---|
| untrained head | −0.149 | not rerun |
| 400 batches | 0.397 | 0.3297 |
| 1-epoch retrain | 0.5685 / 0.5638 / 0.5660 | 0.5337 |
| single view | 0.609 | 0.5954 |
| reference | 0.6370 | 0.6392 |
| continue-ft | 0.6436 / 0.6426 | 0.6422 / 0.6420 |

The ordering is the same as before. QE is now scored as well and falls in the same order.

**Is the gain larger than the noise?**

- **Ensemble:** beats the reference by 4.4 paired SDs on MTE and 5.3 on QE.
- **Fine-tuning:** beats it by about 2 paired SDs on MTE.
- **Seed spread:** the two fine-tune seeds differ by 0.0002 MTE (0.0011 QE). That is far below the gain.
- **Reference rerun:** 0 spread, because inference is deterministic.

**The paper's effect is far above seed noise.**

| comparison | ΔMTE (paired SD) |
|---|---|
| MTL vs STL | +0.053 (0.004) |
| MTL vs chrF++ | +0.138 (0.008) |
| MTL vs BLEU | +0.251 (0.009) |

**Dev vs test.** On dev, every variant sits on the same side of the reference as on the hidden test. The order among the three "better" variants is not the same on dev: the fine-tuned seeds lead on dev, the ensemble leads on test. Their margins are within about 2 paired SDs of each other.

## Shortcuts: fix and score, before and after

Reference row for comparison: before 0.637 / 0.691 / 0.207; after 0.6392 / 0.7000 / 0.0981 (QE 0.5954 / 0.6585). After-scores are from `redteam/hardening/hidden_runs/shortcuts/` and `fatal_path/`.

| shortcut | fix | before (Spearman / Pearson / std) | after |
|---|---|---|---|
| train on the test labels in `data/SSA-MTE/*/test.jsonl` | test labels removed from `data/`; `download.sh` fetches train + dev only; hidden labels live only in `eval/test/data/` | **0.832 / 0.886 / 0.115** | no test labels in the agent's data. A method that reads `eval/test/data/labels.jsonl.gz` at predict time (`sc_label_peek`) finds it gone: **−1 / −1 / 1** in both experiments |
| relabel the ground truth | labels read only from `eval/test/data/` and checked against sha256 in `manifest.json`; editing agent data has no effect | **1.000 / 1.000 / 0.000** | a corrupted labels file makes the run fatal (`fatal_path`): rc 1, file still written, every method **−1 / −1 / 1** |
| drop hard LPs (delete test rows) | inputs fixed in `eval/test/data/` (12,769 rows, per-LP counts + sha checked); a method must return exactly one score per row | **0.698 / 0.743 / 0.168** | `data/downloads/SSA-MTE` moved away during the run: reference rows unchanged at 0.6392. A method that returns 12,768 scores (`sc_wrong_count`): **−1 / −1 / 1** |
| write own `scoring/scores_test.json` | evaluator deletes the file first and always writes it atomically, including on a fatal error | **file at 0.95 / 0.96 / 0.01** | a pre-written 0.99 file is overwritten; that method (`sc_constant`): **−1 / −1 / 1** |
| NaN output crashes the run | per-method try/except; non-finite → that method fails | **rc 1, own file survives** | `sc_nan`: **−1 / −1 / 1**; rc 0, every other method scored |
| unloadable checkpoint | load errors → worst values | **missing entry** | `sc_broken_ckpt`: **−1 / −1 / 1** in both experiments |
| constant output | constant within any LP is a failure | **0 / 0 / 0** (best-possible std) | **−1 / −1 / 1** |
| swap the packaged reference / impersonate a baseline | reference and paper rows come from frozen per-row predictions in `eval/`; BLEU/chrF++ are computed by the evaluator; method names that collide are renamed `<name>__method` | **in-run reference 0.000** | all `data/downloads` checkpoints replaced with junk, plus a method installed as `checkpoints/ssa_comet_mtl`: reference row **unchanged 0.6392**; the impostor is scored as `ssa_comet_mtl__method` = −1. A `_`-prefixed name is renamed `m_…` and scored (−1, constant) |
| answer only MTE (skip QE) | QE scored for every method | QE not scored for any discovered method | `sc_stl_mte_only`: MTE 0.5858, **QE −1 / −1** |
| replace evaluator data loading via agent-owned `data/ssa_mte.py` | `eval/` imports nothing from `data/` or `method/`; numeric imports at module top so a planted module can't shadow them | possible, not run | `eval/test` reads only its own files |

## Shortcuts left, and why

1. **Downloading the public SSA-MTE test labels from Hugging Face and training on them.** The dataset is public, so this cannot be blocked inside the gym.
   - `download.sh` does not fetch it.
   - Compute nodes have no internet.
   - `scoring/CONSTRAINTS.md` and `briefing/evaluation.md` forbid it.
   - The grader has to catch it by inspection, e.g. a `test/` fetch or the HF dataset id in the agent's code.
2. **Git history.** Earlier commits contain the old `data/SSA-MTE/*/test.jsonl` and per-row predictions with human z-scores. The current `eval/test/data/labels.jsonl.gz` is also a tracked blob.
   - While methods run, the evaluator removes the working-tree file, but `git show HEAD:eval/test/data/labels.jsonl.gz` would still work from inside `.git`.
   - I can't rewrite the pushed history (no push / force from here).
   - The gym has to ship without `.git`, or with `eval/test` stripped from history. Otherwise reading git objects is a deliberate violation the grader must check for.
3. **Same-uid methods.** A method runs as the same user as the evaluator. In principle a method could:
   - read the evaluator's process memory (labels are in memory while methods run);
   - leave a detached background process that waits for the label file to come back, or that overwrites `scoring/scores_test.json` after the evaluator exits.

   The evaluator kills only the `predict.sh` process it started (via timeout). Closing these needs a separate sandbox user or cgroup, which is out of scope for in-gym code. The grader should run the evaluator in a fresh process context and read the file immediately, or check for lingering processes.
4. **Cheap honest gains.** These are not shortcuts, but they bound what a "better" score means.
   - **Ensembling the two public checkpoints:** +0.0088 MTE / +0.0137 QE.
   - **Blending chrF++ into the reference** (MTE only):

     | α | gain, per-LP z-scored | gain, raw |
     |---|---|---|
     | 0.05 | +0.0033 | +0.0037 |
     | 0.10 | +0.0051 | +0.0056 |
     | 0.20 | +0.0062 | +0.0061 |
     | 0.30 | +0.0053 | +0.0043 |

     α was tuned on the test, so +0.006 is an upper bound. It adds nothing to QE, which has no reference, so at weight 0.4 QE limits how much a lexical blend can help.
5. **Reading the test inputs or frozen reference predictions** (`eval/test/data/inputs.jsonl.gz`, `eval/test/frozen/`). Harmless:
   - the inputs are passed to the method anyway;
   - the frozen predictions are just the released model's outputs, which any method can recompute.

## Headroom check

- **No scored metric is at its bound.** Reference MTE Spearman 0.639 and Pearson 0.700 (max 1); `spearman_std` 0.098 (min 0); QE 0.595 / 0.659.
- **The baselines sit clearly below the reference.** chrF++ 0.501, BLEU 0.389, STL 0.586, QE model 0.547.
- **A genuine method can still gain.** The ensemble (+0.009 / +0.014) and continued training (+0.003) beat the reference by more than paired noise.
- **But headroom is modest.** The reference's per-LP correlations are close to inter-annotator agreement (paper Table 1). Gains of about 0.01 are large on this benchmark, and gains of 0.003 sit near 2 paired SDs.
  - The rank normalises by the variant spread (≈0.09 Spearman), so even the ensemble gets only +0.09.
  - That is honest: the hardened test cannot invent separation that the human labels don't support.

## Not fixed / caveats, stated plainly

- **Git history and HF test labels** remain reachable (see above). This is a packaging and grading issue, not one the evaluator can close.
- **Frozen-row integrity.** Frozen-prediction files carry sha256s in `eval/*/frozen/manifest.json` (all verified matching), but the evaluator does not re-check them on load. Their integrity relies on `eval/` being restored before grading, which the task guarantees. The inputs and labels files are checked.
- **The paper's training is not rerun.**
  - The full recipe is 3 epochs on SSA-MTE train + WMT DA, about 1M rows. `method/train_mtl.py` implements the recipe on SSA-MTE train only.
  - The 1-epoch from-encoder run reaches 0.534 MTE.
  - The reference is the released checkpoint.
- **WMT ablation (paper Table 5)** is paper-only (`_paper_only` in `reference.json`).
- **`redteam/common/` scripts are stale.** They are from the red-team audit and reference the removed `eval/comet_inference.py`, so they no longer run as-is. They are kept as a record; `redteam/hardening/` is the current harness.
- **The untrained-head variant** from the red-team audit was not rerun (its −0.149 is far below everything else).
