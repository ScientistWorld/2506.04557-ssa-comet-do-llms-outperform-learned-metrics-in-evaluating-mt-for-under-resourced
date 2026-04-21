# Paper's Method

How the paper approaches the problem — the SSA-COMET metric for African language MT evaluation.

## Key Contribution

SSA-COMET (Self-Supervised Assessment COMET for African MT Evaluation) is a family of learned metrics that predict human judgments of translation quality for African languages. It uses a COMET-style regression framework with an African-centric multilingual encoder.

## Approach

### Architecture
- **Base encoder**: AfroXLMR-114L (110 African languages plus English, French, Arabic, and Portuguese)
- **Framework**: COMET — a neural regression-based metric that encodes source, translation, and reference
- **Output**: Score between 0 and 1 (1 = perfect translation)

### Training Setup

**Multi-Task Learning (MTL)** — the primary model:
- Jointly trained on three input configurations: `<src, mt>`, `<mt, ref>`, and `<src, mt, ref>`
- Final score = average of three predictions
- Uses z-normalized DA scores scaled to [0, 1]

**Training data**:
- SSA-MTE training split (57K+ samples)
- WMT Non-African DA data (additional training signal)
- Score preprocessing: z-normalization per evaluator, then min-max scaling

### Two Settings
1. **MTE (Machine Translation Evaluation)**: Uses source + translation + reference (standard evaluation)
2. **QE (Quality Estimation)**: Uses source + translation only (no reference needed)

### Three Model Variants
1. **SSA-COMET-STL**: Single-task learning, one input configuration
2. **SSA-COMET-MTL**: Multi-task learning, three input configurations (best performance)
3. **SSA-COMET-QE**: Reference-free, trained only on `<src, mt>` pairs

## Main Claims

1. **Highest correlation**: SSA-COMET-MTL achieves the highest average Spearman correlation (0.639) among regression-based methods, surpassing all AfriCOMET variants
2. **Competitive with LLMs**: SSA-COMET-MTL matches Gemini-2.5 Pro (0.639 vs 0.633) despite being much smaller
3. **Strong on low-resource**: Major gains on Twi, Luo, Yorùbá — languages where AfriCOMET failed
4. **Efficient**: Evaluates each language pair in under 2 minutes vs. significant LLM API costs
5. **Generalizes**: Outperforms AfriCOMET variants even on the AfriMTE benchmark (out-of-domain)
