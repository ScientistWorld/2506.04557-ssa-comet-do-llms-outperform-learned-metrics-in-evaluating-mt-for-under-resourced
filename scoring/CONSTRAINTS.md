# Scientist Constraints

A scientist agent will attempt to improve on your reproduced results.
These constraints define what the scientist must hold fixed, so that
any improvement reflects genuine methodological innovation — not just
throwing more resources at the problem.

## Model
The scientist must use the pre-trained SSA-COMET-MTL model
(`McGill-NLP/ssa-comet-mtl`) as the starting point.
The base encoder (AfroXLMR-76L) and model architecture must remain fixed.
The scientist may:
- Fine-tune on the SSA-MTE training data
- Add auxiliary training data
- Modify the training procedure (learning rate, batch size, epochs)
- Add adapter layers or modify the prediction head
- Experiment with different input configurations

The scientist may NOT:
- Use a different base encoder (e.g., switch to XLM-R, mT5)
- Scale up to a larger LLM-based evaluation
- Use proprietary models (GPT-4o, Gemini-2.5 Pro, Claude-3.7)

## Data
The scientist must use only the SSA-MTE training split for model
development. The test set (scoring/predictions and scoring/scores.json)
must be used ONLY for evaluation, never for training or hyperparameter
selection.

Allowed training data:
- SSA-MTE training split (57K+ samples across 14+ language pairs)
- WMT Non-African DA data (as used in the paper)
- Any additional data the scientist can justify

## Evaluation Protocol
The scientist must evaluate using Spearman rank correlation against
human z-normalized DA scores, averaged across the 11 standard language
pairs (eng-amh, eng-hau, eng-kik, eng-kin, eng-luo, eng-twi, eng-yor,
fra-ewe, fra-wol, por-vmw, por-nya).

## Compliance Checklist
- [ ] Model is fine-tuned from McGill-NLP/ssa-comet-mtl (not a different architecture)
- [ ] No proprietary LLM APIs used for evaluation
- [ ] Test set used only for final evaluation, not training or tuning
- [ ] Evaluation metric is Spearman correlation (primary) against human z-scores
