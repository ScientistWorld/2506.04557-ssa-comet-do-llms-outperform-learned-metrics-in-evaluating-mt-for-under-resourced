# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-04-21] - core_claim
- Reproduced SSA-COMET core claim on SSA-MTE benchmark
- Achieved Spearman 0.633 vs paper target 0.639 (within 1% relative error)
- All 11 African language pairs evaluated successfully
- Baseline methods (BLEU: 0.389, ChrF++: 0.501) also match paper values
- Validation: `python validate.py --compare` confirms "All checks passed"

## Stop Justification
- Completed at milestone `core_claim`.
