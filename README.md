# SSA-COMET: Do LLMs Outperform Learned Metrics in Evaluating MT for Under-Resourced African Languages?

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2506.04557"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2506.04557-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2506.04557](https://arxiv.org/abs/2506.04557) |
|:---|:---|
| **Domain** | Natural Language Processing / Machine Translation Evaluation |
| **TL;DR** | A new learned metric (SSA-COMET) achieves the highest correlation with human judgments for African language MT evaluation, matching frontier LLMs while being orders of magnitude faster and smaller. |

## Summary

The paper addresses the challenge of evaluating machine translation quality for under-resourced African languages. The authors introduce SSA-MTE, a large-scale human-annotated dataset with 73K+ annotations across 14 African language pairs, and SSA-COMET, a family of learned evaluation metrics built on an African-centric multilingual encoder (AfroXLMR). The key finding is that SSA-COMET-MTL achieves 0.639 average Spearman correlation with human judgments — competitive with Gemini-2.5 Pro (0.633) while being a much smaller model with significantly lower inference cost.

## Problem

How well can automated metrics predict human judgment of machine translation quality for under-resourced African languages? Specifically, given a source sentence, a machine-generated translation, and optionally a reference translation, can we automatically assess how adequate the translation is at preserving meaning?

## The paper's method

SSA-COMET (Self-Supervised Assessment COMET for African MT Evaluation) is a family of learned metrics that predict human judgments of translation quality for African languages. It uses a COMET-style regression framework with an African-centric multilingual encoder.

## Key results of the paper

- **SSA-COMET-MTL** achieves 0.639 average Spearman correlation, the highest among regression-based methods, surpassing AfriCOMET v1.1 (0.550) by a large margin
- **SSA-COMET-MTL** is competitive with **Gemini-2.5 Pro** LLM prompting (0.639 vs 0.633) while being orders of magnitude faster
- **Major gains on low-resource languages**: Twi (+0.091), Wolof (+0.206), Yorùbá (+0.128) vs. AfriCOMET v1.1
- **Reference-free QE**: SSA-COMET-QE achieves 0.547 average Spearman, competitive with the best LLM baselines

## Run it

```bash
pip install sciworld
sw research 2506.04557 --mode innovate --agent claude-code
sw evaluate 2506.04557
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

