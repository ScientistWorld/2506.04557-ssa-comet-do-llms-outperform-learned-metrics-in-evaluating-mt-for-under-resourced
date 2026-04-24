#!/usr/bin/env python3
"""
Run the released SSA-COMET method on SSA-MTE and write benchmark scores.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from scipy.stats import pearsonr, spearmanr

from data.ssa_mte import load_ssa_mte_test
from method.comet_inference import CometDirectInference, resolve_comet_checkpoint
from method.comet_paths import infer_method_name


_cached_model = None
CHECKPOINT_FORMAT = "ssa_comet_method_v1"


def _get_named_comet_model(model_name: str):
    global _cached_model
    if _cached_model is None or _cached_model["model_name"] != model_name:
        import torch

        ckpt = resolve_comet_checkpoint(model_name)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"  Loading SSA-COMET model '{model_name}' from {ckpt} on {device}...")
        _cached_model = {
            "model_name": model_name,
            "runner": CometDirectInference(ckpt, device=device),
        }
        print("  Model loaded.")
    return _cached_model["runner"]


def _build_checkpoint_meta(model_name: str, experiment: str) -> Dict:
    return {
        "format": CHECKPOINT_FORMAT,
        "model_name": model_name,
        "experiment": experiment,
        "checkpoint_path": str(Path(resolve_comet_checkpoint(model_name)).resolve()),
        "runner": "method.comet_inference",
    }


def _load_completed_results(checkpoint_path: str, model_name: str, experiment: str) -> Dict[str, Dict]:
    if not os.path.exists(checkpoint_path):
        return {}

    with open(checkpoint_path) as f:
        payload = json.load(f)

    meta = payload.get("__meta__") if isinstance(payload, dict) else None
    results = payload.get("results") if isinstance(payload, dict) else None
    if meta == _build_checkpoint_meta(model_name, experiment) and isinstance(results, dict):
        print(f"Resuming compatible method checkpoint. Already done: {sorted(results.keys())}")
        return results

    print(f"Ignoring stale method checkpoint at {checkpoint_path}")
    return {}


def _save_completed_results(checkpoint_path: str, model_name: str, experiment: str, completed: Dict[str, Dict]) -> None:
    payload = {
        "__meta__": _build_checkpoint_meta(model_name, experiment),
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
    if not test_data:
        return {"spearman_r": 0.0, "pearson_r": 0.0, "n_samples": 0, "error": "No test data"}

    print(f"  Evaluating {lp}: {len(test_data)} test samples")
    comet_data = []
    for item in test_data:
        payload = {"src": item["src"], "mt": item["mt"]}
        if experiment == "mte":
            payload["ref"] = item["ref"]
        comet_data.append(payload)

    try:
        model = _get_named_comet_model(model_name)
        scores_raw, _ = model.predict_batch(comet_data, batch_size=16, mode=experiment)
        comet_scores = np.array(scores_raw)
    except Exception as e:
        print(f"  ERROR: SSA-COMET inference failed for {lp}: {e}")
        return {"spearman_r": 0.0, "pearson_r": 0.0, "n_samples": len(test_data), "error": str(e)}

    human_scores = np.array([item["z_score"] for item in test_data])
    if len(comet_scores) != len(human_scores):
        return {"spearman_r": 0.0, "pearson_r": 0.0, "n_samples": len(test_data), "error": "Score length mismatch"}

    spearman_r, spearman_p = spearmanr(comet_scores, human_scores)
    pearson_r, pearson_p = pearsonr(comet_scores, human_scores)

    predictions = []
    for idx, item in enumerate(test_data):
        row = {
            "input_id": item.get("input_id", f"{lp}_{idx}"),
            "src": item["src"],
            "mt": item["mt"],
            "human_zscore": float(human_scores[idx]),
            "comet_score": float(comet_scores[idx]),
        }
        if "ref" in item:
            row["ref"] = item["ref"]
        predictions.append(row)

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

    print(f"  {lp} - Spearman: {spearman_r:.3f}, Pearson: {pearson_r:.3f}")
    return result


def main():
    parser = argparse.ArgumentParser(description="Run SSA-COMET on SSA-MTE")
    parser.add_argument("--model", default="McGill-NLP/ssa-comet-mtl")
    parser.add_argument("--lp", default=None)
    parser.add_argument("--output-dir", default="scoring/predictions")
    parser.add_argument("--scores-output", default="scoring/intermediate/comet_scores.json")
    parser.add_argument("--experiment", choices=["mte", "qe"], default="mte")
    parser.add_argument("--subset", default=None)
    parser.add_argument("--checkpoint", default="scoring/intermediate/comet_method_checkpoint.json")
    args = parser.parse_args()

    os.environ.setdefault("HF_HOME", "/home/user/data/downloads/hf_cache")
    os.environ.setdefault("TRANSFORMERS_CACHE", "/home/user/data/downloads/hf_cache")
    os.environ.setdefault("COMET_CACHE_DIR", "/home/user/data/downloads/hf_cache")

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
        print("PyTorch not available; using CPU")

    all_lps = [
        "eng-amh",
        "eng-hau",
        "eng-kik",
        "eng-kin",
        "eng-luo",
        "eng-twi",
        "eng-yor",
        "fra-ewe",
        "fra-wol",
        "por-vmw",
        "por-nya",
    ]
    if args.lp:
        lps = [args.lp]
    elif args.subset:
        lps = args.subset.split(",")
    else:
        lps = all_lps

    print(f"Running model: {args.model}")
    print(f"Language pairs: {lps}")
    print("=" * 60)

    os.makedirs(args.output_dir, exist_ok=True)
    completed = _load_completed_results(args.checkpoint, args.model, args.experiment)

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
        test_data = load_ssa_mte_test(lp)
        output_path = os.path.join(args.output_dir, f"{lp}_{args.experiment}.json")
        result = evaluate_on_lp(lp, args.model, test_data, output_path=output_path, experiment=args.experiment)
        all_results[lp] = result
        completed[lp] = result
        _save_completed_results(args.checkpoint, args.model, args.experiment, completed)

        if "error" not in result:
            spearman_list.append(result["spearman_r"])
            pearson_list.append(result["pearson_r"])

    avg_spearman = float(np.mean(spearman_list)) if spearman_list else 0.0
    avg_pearson = float(np.mean(pearson_list)) if pearson_list else 0.0
    spearman_std = float(np.std(spearman_list)) if spearman_list else 0.0

    method_name = infer_method_name(args.model, experiment=args.experiment)
    experiment_name = "ssa_mte_qe" if args.experiment == "qe" else "ssa_mte_mte"

    scores_payload = {
        "experiments": {
            experiment_name: {
                "results": {
                    method_name: {
                        "spearman_r": avg_spearman,
                        "pearson_r": avg_pearson,
                    }
                }
            }
        }
    }
    if args.experiment == "mte":
        scores_payload["experiments"][experiment_name]["results"][method_name]["spearman_std"] = spearman_std

    with open(args.scores_output, "w") as f:
        json.dump(scores_payload, f, indent=2)

    elapsed = time.time() - total_start
    print("\n=== Summary ===")
    print(f"Average Spearman: {avg_spearman:.3f}")
    print(f"Average Pearson:  {avg_pearson:.3f}")
    if args.experiment == "mte":
        print(f"Spearman Std:     {spearman_std:.3f}")
    print(f"Elapsed:          {elapsed:.1f}s")
    print(f"Written to:       {args.scores_output}")


if __name__ == "__main__":
    main()
