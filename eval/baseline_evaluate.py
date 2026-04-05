#!/usr/bin/env python3
"""
Baseline evaluation: BLEU and ChrF++ on SSA-MTE test set.
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr, pearsonr

from eval.data_loader import load_ssa_mte_test
from eval.baseline_metrics import compute_bleu, compute_chrf


def main():
    parser = argparse.ArgumentParser(description="Baseline BLEU/ChrF++ evaluation")
    parser.add_argument("--lp", default=None, help="Language pair (default: all)")
    parser.add_argument("--scores-output", default="scoring/scores.json")
    parser.add_argument("--subset", default=None, help="Comma-separated LPs")
    args = parser.parse_args()

    ALL_LPS = [
        "eng-amh", "eng-hau", "eng-kik", "eng-kin", "eng-luo",
        "eng-twi", "eng-yor", "fra-ewe", "fra-wol", "por-vmw", "por-nya"
    ]

    if args.lp:
        lps = [args.lp]
    elif args.subset:
        lps = args.subset.split(",")
    else:
        lps = ALL_LPS

    print(f"Evaluating baselines on: {lps}")

    all_results = {}
    bleu_spearman_list = []
    chrf_spearman_list = []
    bleu_pearson_list = []
    chrf_pearson_list = []

    for lp in lps:
        print(f"  {lp}...")
        try:
            test_data = load_ssa_mte_test(lp)
        except Exception as e:
            print(f"  ERROR: {e}")
            all_results[lp] = {"error": str(e)}
            continue

        if not test_data:
            print(f"  No test data for {lp}")
            continue

        human_scores = np.array([d["z_score"] for d in test_data])
        bleu_scores = np.array([compute_bleu(d["mt"], d["ref"]) for d in test_data])
        chrf_scores = np.array([compute_chrf(d["mt"], d["ref"]) for d in test_data])

        # Spearman
        bleu_spear = spearmanr(bleu_scores, human_scores)[0] if np.std(bleu_scores) > 1e-8 else 0.0
        chrf_spear = spearmanr(chrf_scores, human_scores)[0] if np.std(chrf_scores) > 1e-8 else 0.0

        # Pearson
        bleu_pear = pearsonr(bleu_scores, human_scores)[0] if np.std(bleu_scores) > 1e-8 else 0.0
        chrf_pear = pearsonr(chrf_scores, human_scores)[0] if np.std(chrf_scores) > 1e-8 else 0.0

        print(f"    BLEU: Spearman={bleu_spear:.3f}, Pearson={bleu_pear:.3f}")
        print(f"    ChrF++: Spearman={chrf_spear:.3f}, Pearson={chrf_pear:.3f}")

        bleu_spearman_list.append(bleu_spear)
        chrf_spearman_list.append(chrf_spear)
        bleu_pearson_list.append(bleu_pear)
        chrf_pearson_list.append(chrf_pear)

        all_results[lp] = {
            "bleu_spearman": float(bleu_spear),
            "chrf_spearman": float(chrf_spear),
            "bleu_pearson": float(bleu_pear),
            "chrf_pearson": float(chrf_pear),
            "n_samples": len(test_data),
        }

    # Compute averages
    if bleu_spearman_list:
        avg_bleu_spear = float(np.mean(bleu_spearman_list))
        avg_chrf_spear = float(np.mean(chrf_spearman_list))
        avg_bleu_pear = float(np.mean(bleu_pearson_list))
        avg_chrf_pear = float(np.mean(chrf_pearson_list))

        print(f"\nAVERAGES:")
        print(f"  BLEU:   Spearman={avg_bleu_spear:.3f}, Pearson={avg_bleu_pear:.3f}")
        print(f"  ChrF++: Spearman={avg_chrf_spear:.3f}, Pearson={avg_chrf_pear:.3f}")

    # Write scores.json
    scores = {
        "experiments": {
            "ssa_mte_mte": {
                "results": {}
            }
        }
    }

    # Add averages only (matching reference.json metric names)
    if bleu_spearman_list:
        scores["experiments"]["ssa_mte_mte"]["results"]["bleu"] = {
            "type": "baseline",
            "spearman_r": avg_bleu_spear,
            "pearson_r": avg_bleu_pear,
        }
        scores["experiments"]["ssa_mte_mte"]["results"]["chrf++"] = {
            "type": "baseline",
            "spearman_r": avg_chrf_spear,
            "pearson_r": avg_chrf_pear,
        }

    with open(args.scores_output, "w") as f:
        json.dump(scores, f, indent=2)
    print(f"\nScores written to {args.scores_output}")


if __name__ == "__main__":
    main()
