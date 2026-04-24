# Verification Report

## Initial Assessment

The claimed `core_claim` milestone was justified when I started. The main MTE
reproduction in `scoring/scores.json` is consistent with the paper, `validate.py`
passes, and the packaged train/test split artifacts are structurally valid.

## Issues Found

- Minor: `scoring/CONSTRAINTS.md`, `scoring/DIRECTION.md`, and
  `scoring/EXPERIMENTS.md` leaked method details that should not be visible to
  from-scratch scientist agents.
- Minor: `scripts/download.sh` required `spiece.model` for the encoder, but that
  file does not exist at the upstream Hugging Face source and would break a
  fresh-clone download.
- Minor: the workspace contained obvious root-level and `eval/` debugging debris
  that should not ship as part of a reusable gym.

## Fixes Applied

- Rewrote the scientist-facing scoring docs to stay problem- and
  evaluation-focused without naming the paper's architecture or training design.
- Fixed `scripts/download.sh` to fetch only verified encoder files and corrected
  the progress labels.
- Removed unused helper scripts, stale score artifacts, debug evaluators, Python
  bytecode caches, and tracked root-level build debris that were not part of the
  packaged benchmark.
- Updated `CHECKLIST.md`, `MILESTONES.md`, and `action.yaml` to reflect the
  verified final state.

## Final Judgment

This workspace is ready for gym use at `core_claim`. A scientist agent can use
the problem definition and evaluation stack without seeing the paper's method,
and improve-mode agents have a working packaged baseline to beat. The main
remaining limitation is scope, not integrity: the shipped reproduced score is
the core MTE result, while QE and ablation coverage remain secondary follow-on
work.

- Milestone: core_claim
- Ready for gym use: yes
- Confidence: medium
- Key limitation: checkpoint-backed reproduction of the main MTE claim only
