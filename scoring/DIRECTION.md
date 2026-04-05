# Research Direction

Define the research direction a scientist must follow when trying to
improve on the paper's results. This is about the methodological scope.

## Research Problem
This paper improves automatic evaluation of machine translation quality
for under-resourced African languages. The core question is: how can
we build a metric that accurately predicts human judgments of translation
quality when training data is limited and languages are diverse?

## Core Contribution
The paper's novelty is combining an African-centric encoder (AfroXLMR)
with multi-task learning (MTL) across multiple input configurations
(source-translation, translation-reference, source-translation-reference)
to predict human direct assessment scores. The scientist must work on
improving this kind of contribution: how to build better learned metrics
for African language MT evaluation.

## Approach Scope
The scientist should focus on the evaluation metric itself, specifically:
- Improving correlation with human judgments across diverse African languages
- Handling extremely low-resource languages (Twi, Luo, Yorùbá)
- Reducing the gap between reference-based (MTE) and reference-free (QE) evaluation
- Improving generalization to languages not seen during training

The scientist may:
- Fine-tune SSA-COMET with different hyperparameters
- Add new training data or data augmentation strategies
- Design curriculum learning or multi-stage training
- Experiment with loss functions or score normalization
- Improve robustness across language pairs with low inter-annotator agreement
- Explore alternative input configurations or multi-view learning

## Out of Bounds
- Replacing the COMET-style regression framework with a different
  paradigm (e.g., pure LLM prompting, retrieval-based methods).
  The paper's thesis is that learned metrics can match LLMs while being
  faster — switching to LLM prompting sidesteps that thesis.
- Using proprietary models (GPT-4o, Gemini-2.5 Pro) as the evaluation
  method — the goal is improving the metric itself, not the tool.
- Ensemble methods that combine SSA-COMET with a separate LLM evaluator.
  The goal is a single-metric contribution.
- Improving only on high-resource African languages while ignoring
  the low-resource ones. The paper's value is in the hard cases.
