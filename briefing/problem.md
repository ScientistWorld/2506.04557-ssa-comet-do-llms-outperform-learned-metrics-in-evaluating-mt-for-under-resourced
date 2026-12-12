# Problem Definition

What problem does this paper address? Write this so that someone with no knowledge of the paper can understand what needs to be solved and how success is measured.

## Research Question

How well can automated metrics predict human judgment of machine translation quality for under-resourced African languages? Specifically, given a source sentence, a machine-generated translation, and optionally a reference translation, can we automatically assess how adequate the translation is at preserving meaning?

## Why It Matters

African languages are severely underrepresented in NLP research. Evaluating machine translation for these languages is challenging because existing automatic metrics (BLEU, METEOR, etc.) correlate poorly with human judgments for low-resource languages. Better evaluation metrics are essential for developing and comparing translation systems for these languages.

## Success Criteria

A successful MT evaluation metric for African languages should:
- Achieve high correlation (Spearman and Pearson) with human direct assessment (DA) scores
- Work across diverse translation systems (neural, rule-based, commercial APIs)
- Handle 10+ typologically diverse African languages including extremely low-resource ones
- Operate in both reference-based (MTE) and reference-free (QE) settings
- Be computationally efficient (small model, fast inference)

## How It Is Measured Here

A method gives one quality score per (source, translation[, reference]) item.
The benchmark has 11 African language pairs from SSA-MTE. Scores are
correlated with human DA z-scores per language pair, then averaged.

- **Reference-based setting (MTE)**: the method sees source, translation and reference.
- **Reference-free setting (QE)**: the method sees only source and translation.

Both settings are scored on a held-out test split that the method never sees
labels for. See `briefing/evaluation.md` for the protocol and the fixed
comparison rows.
