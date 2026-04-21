# Reproduction Milestones

**Current: none**

## Progress Log

### [2026-04-21 00:00] - none
- Audited the existing reproduction path against the paper and the released checkpoint.
- Identified that the active fast path was not faithful enough for milestone claims: it skipped checkpoint encoder weights and used a different execution path than the released COMET model.
- Repaired the runnable path to use the released SSA-COMET checkpoint through COMET inference and corrected three-view averaging for MTL.

## Stop Justification
- Work in progress. No faithful end-to-end job result yet from the repaired path.
