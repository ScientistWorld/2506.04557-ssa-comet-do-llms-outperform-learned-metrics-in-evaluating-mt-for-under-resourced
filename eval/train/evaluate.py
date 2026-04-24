#!/usr/bin/env python3
"""
Train split evaluation for SSA-COMET on SSA-MTE.

Train split: held-out MT systems per language pair.
Each language pair is stratified by MT system, and ~40% of systems
are held out as train (seen during method development) while ~60%
are held out as test (held out from future agents).

This evaluator scores on the train systems — those a future agent sees
during method development. Scores written to scoring/scores_train.json.

Usage:
    python eval/train/evaluate.py --method <method_name> [--lp <lp>]
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr, pearsonr

# Add parent directory to path for data_loader import
sys.path.insert(0, str(Path(__file__).parent.parent))
from eval.data_loader import load_ssa_mte_test

# All language pairs from the paper's main evaluation
ALL_LPS = [
    "eng-amh", "eng-hau", "eng-kik", "eng-kin", "eng-luo",
    "eng-twi", "eng-yor", "fra-ewe", "fra-wol", "por-vmw", "por-nya"
]

# System split: which systems are in train vs test, per LP.
# Train systems are those the agent sees during development.
# Test systems are held out (see eval/test/evaluate.py).
TRAIN_SYSTEMS = {
    "eng-amh":  ["Claude", "GPT4o", "Gemeni-Google", "NLLB"],
    "eng-hau":  ["Claude", "GPT4o", "Gemeni-Google", "NLLB"],
    "eng-kik":  ["Claude", "GPT4o", "Gemeni-Google", "NLLB"],
    "eng-kin":  ["Claude", "GPT4o", "Gemeni-Google", "NLLB"],
    "eng-luo":  ["Claude", "GPT4o", "Gemeni-Google", "NLLB"],
    "eng-twi":  ["Claude", "GPT4o", "Gemeni-Google", "NLLB"],
    "eng-yor":  ["Claude", "GPT4o", "Gemeni-Google", "NLLB"],
    "fra-ewe":  ["Claude", "Gemeni-Google", "NLLB"],
    "fra-wol":  ["Claude", "Gemeni-Google", "NLLB"],
    "por-vmw":  ["Claude-3.5", "GPT4o-mini", "M2M"],
    "por-nya":  ["Claude-3.5", "GPT4o-mini", "M2M"],
}


def load_lp_data(lp: str, systems: list) -> list:
    """Load SSA-MTE test data, filtered to only the specified MT systems."""
    all_data = load_ssa_mte_test(lp)
    if systems:
        return [d for d in all_data if d.get("system") in systems]
    return all_data


def get_model_runner(model_name: str):
    """Get the COMET inference runner for a given model name.

    This uses the same resolution logic as eval/evaluate.py, so future
    agents can add new model checkpoints and they will be auto-discovered.
    """
    import torch
    from eval.comet_inference import CometDirectInference, resolve_comet_checkpoint
    ckpt = resolve_comet_checkpoint(model_name)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    return CometDirectInference(ckpt, device=device)


def evaluate_method_on_lp(
    lp: str,
    model_name: str,
    test_data: list,
) -> dict:
    """Evaluate a method on a single language pair (train systems only).

    Args:
        lp: Language pair name.
        model_name: Method/model name as it appears in checkpoints/.
        test_data: Filtered list of test examples (train systems only).

    Returns:
        Dict with spearman_r, pearson_r, n_samples.
    """
    if not test_data:
        return {"spearman_r": 0.0, "pearson_r": 0.0, "n_samples": 0, "error": "No data"}

    comet_data = [{"src": d["src"], "mt": d["mt"], "ref": d["ref"]} for d in test_data]
    human_scores = np.array([d["z_score"] for d in test_data])

    try:
        runner = get_model_runner(model_name)
        scores_raw, _ = runner.predict_batch(comet_data, batch_size=16)
        comet_scores = np.array(scores_raw)
    except Exception as e:
        return {"spearman_r": 0.0, "pearson_r": 0.0, "n_samples": len(test_data), "error": str(e)}

    if len(comet_scores) != len(human_scores):
        return {"spearman_r": 0.0, "pearson_r": 0.0, "n_samples": len(test_data), "error": "Length mismatch"}

    spearman_r, _ = spearmanr(comet_scores, human_scores)
    pearson_r, _ = pearsonr(comet_scores, human_scores)

    return {
        "lp": lp,
        "spearman_r": float(spearman_r),
        "pearson_r": float(pearson_r),
        "n_samples": len(test_data),
    }


def enumerate_methods() -> list:
    """Discover available methods by scanning checkpoints/ directory.

    Returns list of method names (directory basenames).
    """
    checkpoints_dir = Path("/home/user/checkpoints")
    if not checkpoints_dir.exists():
        return []
    methods = [d.name for d in checkpoints_dir.iterdir() if d.is_dir()]
    return sorted(methods)


def run_evaluation(model_name: str, output_path: str, lps: list = None):
    """Run train-split evaluation and write scores to output_path."""
    if lps is None:
        lps = ALL_LPS

    all_results = {}
    spear_list = []
    pear_list = []

    for lp in lps:
        train_systems = TRAIN_SYSTEMS.get(lp, [])
        train_data = load_lp_data(lp, train_systems)

        result = evaluate_method_on_lp(lp, model_name, train_data)

        if "error" not in result:
            print(f"  {lp}: Spearman={result['spearman_r']:.3f} (n={result['n_samples']})")
            spear_list.append(result["spearman_r"])
            pear_list.append(result["pearson_r"])
        else:
            print(f"  {lp}: ERROR {result['error']}")

        all_results[lp] = result

    if not spear_list:
        print("ERROR: No successful evaluations")
        return

    avg_spearman = float(np.mean(spear_list))
    avg_pearson = float(np.mean(pear_list))
    spearman_std = float(np.std(spear_list)) if len(spear_list) > 1 else 0.0

    # Write scores in the standard format
    scores = {
        "experiments": {
            "ssa_mte_mte": {
                "results": {
                    model_name: {
                        "spearman_r": avg_spearman,
                        "pearson_r": avg_pearson,
                        "spearman_std": spearman_std,
                    }
                }
            }
        }
    }

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(scores, f, indent=2)
    print(f"\nTrain scores written to {output_path}")
    print(f"  Average Spearman: {avg_spearman:.3f}")
    print(f"  Average Pearson:  {avg_pearson:.3f}")
    print(f"  Spearman Std:     {spearman_std:.3f}")


def main():
    parser = argparse.ArgumentParser(description="Train-split evaluation for SSA-COMET")
    parser.add_argument("--method", default=None,
                        help="Method name (scans checkpoints/ if not given)")
    parser.add_argument("--lp", default=None,
                        help="Language pair to evaluate (default: all)")
    parser.add_argument("--output", default="scoring/scores_train.json",
                        help="Output path for scores_train.json")
    args = parser.parse_args()

    os.environ.setdefault("HF_HOME", "/home/user/shared/hf_cache")
    os.environ.setdefault("TRANSFORMERS_CACHE", "/home/user/shared/hf_cache")

    # Auto-detect method if not specified
    if args.method is None:
        methods = enumerate_methods()
        if not methods:
            print("ERROR: No methods found in checkpoints/. Run method.sh first.")
            sys.exit(1)
        if len(methods) > 1:
            print(f"Multiple methods found: {methods}. Run with --method explicitly.")
            sys.exit(1)
        model_name = methods[0]
    else:
        model_name = args.method

    print(f"=== Train-split evaluation ===")
    print(f"Method: {model_name}")
    print(f"Output: {args.output}")

    lps = [args.lp] if args.lp else ALL_LPS
    run_evaluation(model_name, args.output, lps)


if __name__ == "__main__":
    main()
