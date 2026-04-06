#!/usr/bin/env python3
"""
Baseline MT metrics: BLEU and ChrF++.

These serve as simple lexical-overlap baselines for comparison
against SSA-COMET's neural metric.
"""

from typing import List, Tuple
import numpy as np

try:
    import sacrebleu
    HAS_SACREBLEU = True
except ImportError:
    HAS_SACREBLEU = False
    print("Warning: sacrebleu not installed. BLEU/ChrF++ will return 0.0")


def compute_bleu(
    hypothesis: str,
    reference: str,
) -> float:
    """
    Compute sentence-level BLEU score.

    Args:
        hypothesis: The translation to evaluate
        reference: The reference translation

    Returns:
        BLEU score (0-100 scale)
    """
    if not HAS_SACREBLEU:
        return 0.0

    try:
        bleu = sacrebleu.sentence_bleu(hypothesis, [reference])
        return bleu.score
    except Exception:
        return 0.0


def compute_chrf(
    hypothesis: str,
    reference: str,
    char_order: int = 6,
    word_order: int = 2,
) -> float:
    """
    Compute ChrF++ score.

    Args:
        hypothesis: The translation to evaluate
        reference: The reference translation

    Returns:
        ChrF++ score (0-1 scale)
    """
    if not HAS_SACREBLEU:
        return 0.0

    try:
        chrf = sacrebleu.sentence_chrf(hypothesis, [reference], char_order=char_order, word_order=word_order)
        return chrf.score / 100.0  # Normalize to 0-1
    except Exception:
        return 0.0


def compute_corpus_bleu(
    hypotheses: List[str],
    references: List[str],
) -> float:
    """
    Compute corpus-level BLEU score.

    Args:
        hypotheses: List of translations
        references: List of reference translations

    Returns:
        Corpus BLEU score
    """
    if not HAS_SACREBLEU:
        return 0.0

    try:
        bleu = sacrebleu.corpus_bleu(hypotheses, [references])
        return bleu.score
    except Exception:
        return 0.0


def compute_corpus_chrf(
    hypotheses: List[str],
    references: List[str],
    char_order: int = 6,
    word_order: int = 2,
) -> float:
    """
    Compute corpus-level ChrF++ score.

    Args:
        hypotheses: List of translations
        references: List of reference translations

    Returns:
        Corpus ChrF++ score (0-1 scale)
    """
    if not HAS_SACREBLEU:
        return 0.0

    try:
        chrf = sacrebleu.corpus_chrf(hypotheses, [references], char_order=char_order, word_order=word_order)
        return chrf.score / 100.0
    except Exception:
        return 0.0


def compute_all_baselines(
    hypotheses: List[str],
    references: List[str],
) -> dict:
    """
    Compute all baseline metrics at corpus level.

    Args:
        hypotheses: List of translations
        references: List of reference translations

    Returns:
        Dict with bleu and chrf scores
    """
    return {
        "corpus_bleu": compute_corpus_bleu(hypotheses, references),
        "corpus_chrf": compute_corpus_chrf(hypotheses, references),
    }


if __name__ == "__main__":
    # Quick test
    hyp = "The weather is nice today"
    ref = "The weather is lovely today"

    bleu = compute_bleu(hyp, ref)
    chrf = compute_chrf(hyp, ref)

    print(f"BLEU: {bleu:.2f}")
    print(f"ChrF++: {chrf:.4f}")
