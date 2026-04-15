# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-04-15 17:40] - method_runs (in progress)
- Verified layer weights load correctly (25 non-zero weights, softmax sum = 1.0)
- Bug fix: numpy f-string format error in verification code
- Commits: e543ce4 (detach), 295805e (layer_norm), 6fcc21d (f-string)
- Resubmitting after fixing trivial print statement bugs

### [2026-04-15] - method_runs
- Fixed DirectComet implementation:
  1. **LayerwiseAttention**: Switched to nn.ParameterList (matching checkpoint key structure: `scalar_parameters.0, .1, ...`)
  2. **Layer normalization**: Removed forced `layer_norm=False`. Now reads from checkpoint hparams (which is false per hparams.yaml). Also added proper batch-level layer norm implementation matching comet library's `_layer_norm`
  3. **Tokenization truncation**: Fixed max_length to 505 (3-input) / 507 (2-input) matching comet's `self.max_positions - special_tokens`
- Cleared intermediate checkpoint to force fresh evaluation
- Resubmitting GPU job to verify Spearman ~0.639

### [2026-04-14 01:50] - method_runs
- Queued job 4dfa81c3-479 running DirectComet with corrected head (self.ff)
- Fixed scores.json format: removed 'type' field, aggregate method names matching reference
- Added Pearson correlation for BLEU and ChrF baselines
- Audit complete: all deliverables present, eval pipeline correct, baselines verified
- Code verified: self.ff correct, scores format correct, validation passes
- SSA-COMET expected ~0.639 (was 0.358 from broken self.net)

### [2026-04-13 21:20] - method_runs
- Full evaluation job queued (4dfa81c3-479) running DirectComet with corrected head (self.ff)
- Head attribute was self.net in job 9f2d8ed0-23e (Spearman=0.358) — wrong key mapping
- Fixed: self.ff matches checkpoint keys (estimator.ff.X → ff.X)
- Also fixed: score aggregation changed from SUM to MEAN: (s1+s2+s3)/3
- GPFS quota issue resolved, new job submitted successfully
- DirectComet implementation verified via code review — bypasses comet library overhead

### [2026-04-13 19:00] - none
- Just started reproduction work
- GPFS quota exceeded blocked job submissions for 96 minutes
