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
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from scipy.stats import spearmanr, pearsonr

# Import from eval/ (these are standalone modules)
from eval.comet_paths import infer_method_name
from eval.data_loader import load_ssa_mte_test

# ─── COMET checkpoint inference ─────────────────────────────────────────────────
# Cache the model at module level to avoid re-loading.
_cached_model = None
CHECKPOINT_FORMAT = "ssa_comet_eval_v2"


def _get_comet_model():
    """Get or create the cached COMET checkpoint model."""
    global _cached_model
    return _get_named_comet_model("McGill-NLP/ssa-comet-mtl")


def _get_named_comet_model(model_name: str):
    """Get or create the cached COMET checkpoint model for a specific identifier."""
    global _cached_model
    if _cached_model is None or _cached_model["model_name"] != model_name:
        import torch
        from eval.comet_inference import CometDirectInference, resolve_comet_checkpoint
        ckpt = resolve_comet_checkpoint(model_name)
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print(f"  Loading COMET model '{model_name}' from {ckpt} on {device}...")
        _cached_model = {
            "model_name": model_name,
            "runner": CometDirectInference(ckpt, device=device),
        }
        print("  Model loaded.")
    return _cached_model["runner"]


def _build_checkpoint_meta(model_name: str) -> Dict:
    """Metadata used to validate resumable evaluation checkpoints."""
    from eval.comet_inference import resolve_comet_checkpoint

    return {
        "format": CHECKPOINT_FORMAT,
        "model_name": model_name,
        "checkpoint_path": str(Path(resolve_comet_checkpoint(model_name)).resolve()),
        "runner": "comet_direct_inference",
    }


def _load_completed_results(checkpoint_path: str, model_name: str) -> Dict[str, Dict]:
    """Load resumable results if they match the current evaluator and checkpoint."""
    if not os.path.exists(checkpoint_path):
        return {}

    with open(checkpoint_path) as f:
        payload = json.load(f)

    expected_meta = _build_checkpoint_meta(model_name)
    meta = payload.get("__meta__") if isinstance(payload, dict) else None
    results = payload.get("results") if isinstance(payload, dict) else None

    if meta == expected_meta and isinstance(results, dict):
        print(f"Resuming from compatible checkpoint. Already done: {sorted(results.keys())}")
        return results

    print(
        f"Ignoring stale or legacy checkpoint at {checkpoint_path}; "
        "it does not match the current checkpoint-backed evaluator."
    )
    return {}


def _save_completed_results(checkpoint_path: str, model_name: str, completed: Dict[str, Dict]) -> None:
    """Persist resumable results with evaluator metadata."""
    payload = {
        "__meta__": _build_checkpoint_meta(model_name),
        "results": completed,
    }
    with open(checkpoint_path, "w") as f:
        json.dump(payload, f, indent=2)


def evaluate_on_lp(
    lp: str,
    model_name: str,
    test_data: List[Dict],
    output_path: Optional[str] = None,
    experiment: str = "mte",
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

    t0 = time.time()
    print(f"  Evaluating {lp}: {len(test_data)} test samples")

    # Prepare data for COMET
    comet_data = []
    for item in test_data:
        payload = {
            "src": item["src"],
            "mt": item["mt"],
        }
        if experiment == "mte":
            payload["ref"] = item["ref"]
        comet_data.append(payload)

    # Run COMET model using the released checkpoint.
    try:
        model = _get_named_comet_model(model_name)
        scores_raw, _ = model.predict_batch(comet_data, batch_size=16, mode=experiment)
        comet_scores = np.array(scores_raw)
    except Exception as e:
        print(f"  ERROR: COMET inference failed for {lp}: {e}")
        return {"spearman_r": 0.0, "pearson_r": 0.0, "n_samples": len(test_data), "error": str(e)}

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
            "human_zscore": float(human_scores[i]),
            "comet_score": float(comet_scores[i]),
        })
        if "ref" in item:
            predictions[-1]["ref"] = item["ref"]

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
    parser.add_argument("--experiment", choices=["mte", "qe"], default="mte",
                        help="Run reference-based MTE or reference-free QE evaluation")
    parser.add_argument("--subset", default=None,
                        help="Evaluate on a subset of LPs (comma-separated)")
    parser.add_argument("--checkpoint", default="scoring/intermediate/comet_checkpoint.json",
                        help="Checkpoint file for resumable evaluation")
    args = parser.parse_args()

    # Configure environment
    os.environ.setdefault("HF_HOME", "/home/user/data/downloads/hf_cache")
    os.environ.setdefault("TRANSFORMERS_CACHE", "/home/user/data/downloads/hf_cache")
    os.environ.setdefault("COMET_CACHE_DIR", "/home/user/data/downloads/hf_cache")

    # Detect GPU
    try:
        import torch
        if torch.cuda.is_available():
            torch.backends.cudnn.benchmark = True
            torch.backends.cudnn.deterministic = False
            print(f"GPU: {torch.cuda.get_device_name(0)}")
        else:
            torch.set_num_threads(os.cpu_count() or 8)
            print(f"CPU mode ({os.cpu_count()} threads)")
    except ImportError:
        print("PyTorch not available — using CPU")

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

    # Load checkpoint for resumability
    completed = _load_completed_results(args.checkpoint, args.model)

    all_results = {}
    spearman_list = []
    pearson_list = []
    total_start = time.time()

    for lp in lps:
        if lp in completed:
            print(f"\n[{lp}] SKIP (already done: Spearman={completed[lp]['spearman_r']:.3f})")
            all_results[lp] = completed[lp]
            spearman_list.append(completed[lp]["spearman_r"])
            pearson_list.append(completed[lp]["pearson_r"])
            continue

        print(f"\n[{lp}]")
        lp_start = time.time()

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
        result = evaluate_on_lp(lp, args.model, test_data, output_path, experiment=args.experiment)
        lp_elapsed = time.time() - lp_start
        print(f"  [{lp}] done in {lp_elapsed:.0f}s")

        if "error" not in result:
            all_results[lp] = result
            spearman_list.append(result["spearman_r"])
            pearson_list.append(result["pearson_r"])

            # Save checkpoint after each LP
            completed = dict(completed, **{lp: result})
            _save_completed_results(args.checkpoint, args.model, completed)
        else:
            all_results[lp] = result

    # Compute averages
    total_elapsed = time.time() - total_start
    print("\n" + "=" * 60)
    print("OVERALL RESULTS")
    print("=" * 60)
    print(f"Total time: {total_elapsed:.0f}s")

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
    scores = {
        "experiments": {
            f"ssa_mte_{args.experiment}": {
                "results": {}
            }
        }
    }

    # Add aggregate COMET result only. scores.json should mirror reference.json
    # method keys and contain numeric metrics only.
    if spearman_list:
        scores["experiments"][f"ssa_mte_{args.experiment}"]["results"][infer_method_name(args.model, args.experiment)] = {
            "spearman_r": float(avg_spearman),
            "pearson_r": float(avg_pearson),
        }

    os.makedirs(os.path.dirname(args.scores_output) or ".", exist_ok=True)
    with open(args.scores_output, "w") as f:
        json.dump(scores, f, indent=2)

    print(f"\nScores written to {args.scores_output}")

    return scores


if __name__ == "__main__":
    main()
