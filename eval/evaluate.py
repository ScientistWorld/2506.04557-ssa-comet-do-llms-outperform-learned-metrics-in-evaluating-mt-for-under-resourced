#!/usr/bin/env python3
"""
Evaluation script for SSA-COMET reproduction.

Evaluates SSA-COMET models on the SSA-MTE test set by computing
Spearman correlation between predicted scores and human z-scores,
per language pair, then aggregating.

Usage:
    python eval/evaluate.py [--model MODEL_NAME] [--lp LANGUAGE_PAIR] [--output OUTPUT_PATH]
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from scipy.stats import spearmanr, pearsonr

# Import from eval/ (these are standalone modules)
from eval.data_loader import load_ssa_mte_test
from eval.comet_inference import run_comet_model


def evaluate_on_lp(
    lp: str,
    model_name: str,
    test_data: List[Dict],
    output_path: Optional[str] = None
) -> Dict:
    """
    Evaluate SSA-COMET on a single language pair.

    Args:
        lp: Language pair name (e.g., "eng-amh")
        model_name: COMET model name or path
        test_data: List of test examples with src, mt, ref, z_score
        output_path: Optional path to save predictions

    Returns:
        Dict with spearman_r, pearson_r, and per-example predictions
    """
    if not test_data:
        return {"spearman_r": 0.0, "pearson_r": 0.0, "n_samples": 0, "error": "No test data"}

    print(f"  Evaluating {lp}: {len(test_data)} test samples")

    # Prepare data for COMET
    comet_data = []
    for item in test_data:
        comet_data.append({
            "src": item["src"],
            "mt": item["mt"],
            "ref": item["ref"],
        })

    # Run COMET model
    comet_scores = run_comet_model(model_name, comet_data)
    if comet_scores is None:
        print(f"  ERROR: COMET inference failed for {lp}")
        return {"spearman_r": 0.0, "pearson_r": 0.0, "n_samples": len(test_data), "error": "COMET inference failed"}

    # Get human z-scores
    human_scores = np.array([item["z_score"] for item in test_data])

    # Ensure arrays match
    if len(comet_scores) != len(human_scores):
        print(f"  ERROR: Score length mismatch: COMET={len(comet_scores)}, human={len(human_scores)}")
        return {"spearman_r": 0.0, "pearson_r": 0.0, "n_samples": len(test_data), "error": "Score length mismatch"}

    # Compute correlations
    spearman_r, spearman_p = spearmanr(comet_scores, human_scores)
    pearson_r, pearson_p = pearsonr(comet_scores, human_scores)

    print(f"  {lp} - Spearman: {spearman_r:.3f}, Pearson: {pearson_r:.3f}")

    # Prepare predictions for saving
    predictions = []
    for i, item in enumerate(test_data):
        predictions.append({
            "input_id": item.get("input_id", f"{lp}_{i}"),
            "src": item["src"],
            "mt": item["mt"],
            "ref": item["ref"],
            "human_zscore": float(human_scores[i]),
            "comet_score": float(comet_scores[i]),
        })

    result = {
        "lp": lp,
        "spearman_r": float(spearman_r),
        "pearson_r": float(pearson_r),
        "spearman_p": float(spearman_p),
        "pearson_p": float(pearson_p),
        "n_samples": len(test_data),
        "predictions": predictions,
    }

    if output_path:
        with open(output_path, "w") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        print(f"  Saved predictions to {output_path}")

    return result


def main():
    parser = argparse.ArgumentParser(description="Evaluate SSA-COMET on SSA-MTE")
    parser.add_argument("--model", default="McGill-NLP/ssa-comet-mtl",
                        help="COMET model name or path")
    parser.add_argument("--lp", default=None,
                        help="Language pair to evaluate (default: all)")
    parser.add_argument("--output-dir", default="scoring/predictions",
                        help="Directory to save predictions")
    parser.add_argument("--scores-output", default="scoring/intermediate/comet_scores.json",
                        help="Output path for scores.json")
    parser.add_argument("--subset", default=None,
                        help="Evaluate on a subset of LPs (comma-separated)")
    args = parser.parse_args()

    # Language pairs from the paper's main evaluation (11 LPs with test sets)
    ALL_LPS = [
        "eng-amh", "eng-hau", "eng-kik", "eng-kin", "eng-luo",
        "eng-twi", "eng-yor", "fra-ewe", "fra-wol", "por-vmw", "por-nya"
    ]

    # Determine which LPs to evaluate
    if args.lp:
        lps = [args.lp]
    elif args.subset:
        lps = args.subset.split(",")
    else:
        lps = ALL_LPS

    print(f"Evaluating model: {args.model}")
    print(f"Language pairs: {lps}")
    print("=" * 60)

    os.makedirs(args.output_dir, exist_ok=True)

    all_results = {}
    spearman_list = []
    pearson_list = []

    for lp in lps:
        print(f"\n[{lp}]")

        # Load test data
        try:
            test_data = load_ssa_mte_test(lp)
        except Exception as e:
            print(f"  ERROR loading test data: {e}")
            all_results[lp] = {"error": str(e)}
            continue

        if not test_data:
            print(f"  WARNING: No test data for {lp}")
            all_results[lp] = {"error": "No test data"}
            continue

        output_path = os.path.join(args.output_dir, f"{lp}_predictions.json")
        result = evaluate_on_lp(lp, args.model, test_data, output_path)
        all_results[lp] = result

        if "error" not in result:
            spearman_list.append(result["spearman_r"])
            pearson_list.append(result["pearson_r"])

    # Compute averages
    print("\n" + "=" * 60)
    print("OVERALL RESULTS")
    print("=" * 60)

    if spearman_list:
        avg_spearman = np.mean(spearman_list)
        avg_pearson = np.mean(pearson_list)

        print(f"\nSSA-COMET ({args.model}):")
        print(f"  Average Spearman: {avg_spearman:.3f}")
        print(f"  Average Pearson:  {avg_pearson:.3f}")
        print(f"\n  Per-LP results:")
        for lp, result in all_results.items():
            if "error" not in result:
                print(f"    {lp}: Spearman={result['spearman_r']:.3f}, Pearson={result['pearson_r']:.3f}")

    # Write scores.json in the same format as reference.json
    # so automated comparison works
    scores = {
        "experiments": {
            "ssa_mte_mte": {
                "results": {}
            }
        }
    }

    # Add per-LP COMET results
    for lp, result in all_results.items():
        if "error" not in result:
            scores["experiments"]["ssa_mte_mte"]["results"][f"ssa_comet_{lp}"] = {
                "type": "proposed",
                "spearman_r": result["spearman_r"],
                "pearson_r": result["pearson_r"],
            }

    # Add aggregate COMET result (matches reference.json "ssa_comet_mtl" entry)
    if spearman_list:
        scores["experiments"]["ssa_mte_mte"]["results"]["ssa_comet_mtl"] = {
            "type": "proposed",
            "spearman_r": float(avg_spearman),
            "pearson_r": float(avg_pearson),
        }

    # Ensure parent directories exist
    os.makedirs(os.path.dirname(args.scores_output) or ".", exist_ok=True)
    with open(args.scores_output, "w") as f:
        json.dump(scores, f, indent=2)

    print(f"\nScores written to {args.scores_output}")

    return scores


if __name__ == "__main__":
    main()
