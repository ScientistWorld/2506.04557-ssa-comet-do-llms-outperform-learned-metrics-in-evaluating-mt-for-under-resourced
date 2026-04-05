# Overview

- **Paper ID:** 2506.04557
- **Title:** SSA-COMET: Do LLMs Outperform Learned Metrics in Evaluating MT for Under-Resourced African Languages?
- **Domain:** Natural Language Processing / Machine Translation Evaluation
- **TL;DR:** A new learned metric (SSA-COMET) achieves the highest correlation with human judgments for African language MT evaluation, matching frontier LLMs while being orders of magnitude faster and smaller.

## Short Summary

The paper addresses the challenge of evaluating machine translation quality for under-resourced African languages. The authors introduce SSA-MTE, a large-scale human-annotated dataset with 73K+ annotations across 14 African language pairs, and SSA-COMET, a family of learned evaluation metrics built on an African-centric multilingual encoder (AfroXLMR). The key finding is that SSA-COMET-MTL achieves 0.639 average Spearman correlation with human judgments — competitive with Gemini-2.5 Pro (0.633) while being a much smaller model with significantly lower inference cost.

## Key Results

- **SSA-COMET-MTL** achieves 0.639 average Spearman correlation, the highest among regression-based methods, surpassing AfriCOMET v1.1 (0.550) by a large margin
- **SSA-COMET-MTL** is competitive with **Gemini-2.5 Pro** LLM prompting (0.639 vs 0.633) while being orders of magnitude faster
- **Major gains on low-resource languages**: Twi (+0.091), Wolof (+0.206), Yorùbá (+0.128) vs. AfriCOMET v1.1
- **Reference-free QE**: SSA-COMET-QE achieves 0.547 average Spearman, competitive with the best LLM baselines
