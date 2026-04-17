# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-04-17] - method_runs (fixing GPFS stall)
- Jobs 53436904-380 and d1414bd1-dc1 both failed: GPFS read of 2.2GB checkpoint stalls (timeout) or runs out of space (/tmp had no space)
- Root cause: GPFS is slow for large sequential reads, compute node /tmp is too small (64MB)
- **New approach**: Pre-warm GPFS by reading checkpoint in 100MB chunks before torch.load
  - Sequential reads should be faster as GPFS buffers the file
  - Then torch.load reads from the buffered data
- comet_eval_direct.py updated with GPFS pre-warming
- HF cache now has AfroXLMR encoder weights linked

### [2026-04-15] - method_runs (DirectComet Spearman=0.358)
- DirectComet produces Spearman=0.358, far below paper target (0.639)
- Root cause: DirectComet loads AfroXLMR from HuggingFace instead of checkpoint encoder
- **Decision**: Switch to comet library's load_from_checkpoint which loads the trained encoder
- eval/comet_eval_direct.py: New script using comet library directly (not DirectComet)
- Previous comet_eval.py timed out due to Lightning Trainer overhead
- New script bypasses Trainer: uses model.prepare_sample() + model.forward() per batch

### [2026-04-15 18:05] - method_runs (DirectComet Spearman=0.358)
- Job d9cc3dd4-f2c succeeded (rc=0) but Spearman=0.358 (target: 0.639)
- Model produces reasonable-looking scores (0.4-0.55 range, low std), but correlations poor
- Root cause: DirectComet tokenization/concatenation differs from comet library

### [2026-04-15 19:10] - method_runs (fixing tokenization)
- comet_eval.py timed out (rc=-9, 3600s) — comet library too slow
- Switched back to DirectComet with tokenization fix
- **Root cause found** by reading comet library source:
  - `BERTEncoder.max_positions = config.max_position_embeddings - 2 = 514 - 2 = 512`
  - `prepare_sample` tokenizes segments with `max_length=max_positions - 2 = 510`
  - `concat_sequences` truncates final sequence to `max_positions = 512`

### [2026-04-15 17:55] - method_runs (job d9cc3dd4-f2c: Spearman=0.358)
- Layer norm dimension bugs fixed: `mean.unsqueeze(-1).unsqueeze(-1)`, `variance.unsqueeze(-1).unsqueeze(-1)`
- All 11 LPs computed successfully, but results far below paper (0.358 vs 0.639)

### [2026-04-14 01:50] - method_runs
- Queued job 4dfa81c3-479 running DirectComet with corrected head (self.ff)
- Fixed scores.json format, added Pearson correlation for baselines

### [2026-04-13 21:20] - method_runs
- DirectComet with corrected head (self.ff matches checkpoint keys estimator.ff.X)
- Score aggregation changed from SUM to MEAN: (s1+s2+s3)/3
- GPFS quota issue resolved

### [2026-04-13 19:00] - none
- Just started reproduction work
