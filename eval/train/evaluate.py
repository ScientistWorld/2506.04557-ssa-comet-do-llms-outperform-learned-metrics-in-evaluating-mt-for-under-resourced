#!/usr/bin/env python3
"""
Train split evaluation for SSA-COMET on SSA-MTE.

Train split: held-out MT systems per language pair.
Each language pair is stratified by MT system, and ~40% of systems
are in train (agent sees during development) while ~60% are in test
(held out — see eval/test/evaluate.py).

This evaluator scores on the train systems — those a future agent sees
during method development. Scores written to scoring/scores_train.json.

Supports multi-method evaluation: evaluates the packaged public checkpoint in
data/downloads/ plus any methods found in checkpoints/, or methods specified
via --method (can be passed multiple times).

Usage:
    python eval/train/evaluate.py                              # auto-detect packaged + local methods
    python eval/train/evaluate.py --method ssa_comet_mtl      # specific method
    python eval/train/evaluate.py --method m1 --method m2      # multiple methods
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr, pearsonr

# Add parent directory to path for data_loader import
sys.path.insert(0, str(Path(__file__).parent.parent))
from eval.baseline_metrics import compute_bleu, compute_chrf
from eval.comet_paths import infer_method_name, get_packaged_checkpoint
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

REFERENCE_PATH = Path("/home/user/scoring/reference.json")
PACKAGED_METHODS = {
    "ssa_comet_mtl": get_packaged_checkpoint("ssa_comet_mtl"),
    "McGill-NLP/ssa-comet-mtl": get_packaged_checkpoint("McGill-NLP/ssa-comet-mtl"),
    "ssa_comet_mtl_qe": get_packaged_checkpoint("ssa_comet_mtl"),
    "ssa_comet_qe": get_packaged_checkpoint("ssa_comet_qe"),
    "McGill-NLP/ssa-comet-qe": get_packaged_checkpoint("McGill-NLP/ssa-comet-qe"),
}


def load_method_types() -> dict[str, str]:
    """Load method type labels from the reference file when available."""
    if not REFERENCE_PATH.is_file():
        return {}

    with open(REFERENCE_PATH) as f:
        payload = json.load(f)

    results = payload.get("experiments", {}).get("ssa_mte_mte", {}).get("results", {})
    return {
        method_name: metrics["type"]
        for method_name, metrics in results.items()
        if isinstance(metrics, dict) and "type" in metrics
    }


def load_lp_data(lp: str, systems: list) -> list:
    """Load SSA-MTE test data, filtered to only the specified MT systems."""
    all_data = load_ssa_mte_test(lp)
    if systems:
        return [d for d in all_data if d.get("system") in systems]
    return all_data


# Module-level model cache: keyed by model_name, value is the runner instance.
_model_cache = {}


def get_model_runner(model_key: str, checkpoint_path: str):
    """Get or create a cached COMET inference runner for a given model name.

    This uses the same resolution logic as eval/evaluate.py, so future
    agents can add new model checkpoints and they will be auto-discovered.
    The runner is cached so multiple LP evaluations reuse the same model.
    """
    if model_key in _model_cache:
        return _model_cache[model_key]

    import torch
    from eval.comet_inference import CometDirectInference
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"  Loading model '{model_key}' from {checkpoint_path} on {device}...")
    runner = CometDirectInference(checkpoint_path, device=device)
    _model_cache[model_key] = runner
    return runner


def evaluate_method_on_lp(
    lp: str,
    method_name: str,
    test_data: list,
    checkpoint_path: str | None = None,
    mode: str = "mte",
) -> dict:
    """Evaluate a method on a single language pair (train systems only).

    Args:
        lp: Language pair name.
        method_name: Method/model name as it appears in the packaged downloads or checkpoints/.
        test_data: Filtered list of test examples (train systems only).
        checkpoint_path: Optional local checkpoint path for COMET-based methods.

    Returns:
        Dict with spearman_r, pearson_r, n_samples.
    """
    if not test_data:
        return {"spearman_r": 0.0, "pearson_r": 0.0, "n_samples": 0, "error": "No data"}

    human_scores = np.array([d["z_score"] for d in test_data])

    if method_name == "bleu":
        metric_scores = np.array([compute_bleu(d["mt"], d["ref"]) for d in test_data])
    elif method_name == "chrf++":
        metric_scores = np.array([compute_chrf(d["mt"], d["ref"]) for d in test_data])
    else:
        comet_data = [{"src": d["src"], "mt": d["mt"]} for d in test_data]
        if mode == "mte":
            for i, row in enumerate(test_data):
                comet_data[i]["ref"] = row["ref"]
        try:
            runner = get_model_runner(method_name, checkpoint_path)
            scores_raw, _ = runner.predict_batch(comet_data, batch_size=16, mode=mode)
            metric_scores = np.array(scores_raw)
        except Exception as e:
            return {"spearman_r": 0.0, "pearson_r": 0.0, "n_samples": len(test_data), "error": str(e)}

    if len(metric_scores) != len(human_scores):
        return {"spearman_r": 0.0, "pearson_r": 0.0, "n_samples": len(test_data), "error": "Length mismatch"}

    if np.std(metric_scores) <= 1e-8:
        spearman_r = 0.0
        pearson_r = 0.0
    else:
        spearman_r, _ = spearmanr(metric_scores, human_scores)
        pearson_r, _ = pearsonr(metric_scores, human_scores)

    return {
        "lp": lp,
        "spearman_r": float(spearman_r),
        "pearson_r": float(pearson_r),
        "n_samples": len(test_data),
    }


def enumerate_methods() -> list[dict]:
    """Discover available methods.

    Baseline methods are always included. Learned methods are discovered from
    checkpoint directories that contain a COMET checkpoint file.
    """
    methods = [
        {"name": "bleu", "checkpoint_path": None, "experiment": "ssa_mte_mte", "mode": "mte"},
        {"name": "chrf++", "checkpoint_path": None, "experiment": "ssa_mte_mte", "mode": "mte"},
    ]
    seen = set()

    packaged_ckpt = PACKAGED_METHODS["ssa_comet_mtl"]
    if packaged_ckpt and packaged_ckpt.is_file():
        methods.append({"name": "ssa_comet_mtl", "checkpoint_path": str(packaged_ckpt), "experiment": "ssa_mte_mte", "mode": "mte"})
        methods.append({"name": "ssa_comet_mtl_qe", "checkpoint_path": str(packaged_ckpt), "experiment": "ssa_mte_qe", "mode": "qe"})
        seen.add(str(packaged_ckpt.resolve()))

    packaged_qe_ckpt = PACKAGED_METHODS["ssa_comet_qe"]
    if packaged_qe_ckpt and packaged_qe_ckpt.is_file():
        methods.append({"name": "ssa_comet_qe", "checkpoint_path": str(packaged_qe_ckpt), "experiment": "ssa_mte_qe", "mode": "qe"})
        seen.add(str(packaged_qe_ckpt.resolve()))

    checkpoints_dir = Path("/home/user/checkpoints")
    if not checkpoints_dir.exists():
        return methods

    discovered = []
    for d in sorted(checkpoints_dir.iterdir()):
        if not d.is_dir():
            continue
        ckpt = d / "checkpoints" / "model.ckpt"
        if ckpt.is_file() and str(ckpt.resolve()) not in seen:
            discovered.append({"name": infer_method_name(str(ckpt), "mte"), "checkpoint_path": str(ckpt), "experiment": "ssa_mte_mte", "mode": "mte"})

    methods.extend(discovered)
    return methods


def resolve_requested_methods(requested_methods: list[str]) -> list[dict]:
    """Resolve --method arguments into baseline names or checkpoint-backed methods."""
    resolved = []
    for method_name in requested_methods:
        if method_name in {"bleu", "chrf++"}:
            resolved.append({"name": method_name, "checkpoint_path": None, "experiment": "ssa_mte_mte", "mode": "mte"})
            continue

        candidate = Path(method_name)
        if candidate.is_file():
            result_name = infer_method_name(str(candidate), "qe" if "qe" in candidate.parts else "mte")
            experiment = "ssa_mte_qe" if result_name.endswith("_qe") else "ssa_mte_mte"
            mode = "qe" if experiment == "ssa_mte_qe" else "mte"
            resolved.append({"name": result_name, "checkpoint_path": str(candidate), "experiment": experiment, "mode": mode})
            continue

        packaged_ckpt = PACKAGED_METHODS.get(method_name)
        if packaged_ckpt and packaged_ckpt.is_file():
            experiment = "ssa_mte_qe" if method_name.endswith("_qe") or method_name == "ssa_comet_qe" or method_name == "McGill-NLP/ssa-comet-qe" else "ssa_mte_mte"
            mode = "qe" if experiment == "ssa_mte_qe" else "mte"
            resolved.append({"name": infer_method_name(method_name, mode), "checkpoint_path": str(packaged_ckpt), "experiment": experiment, "mode": mode})
            continue

        ckpt = Path("/home/user/checkpoints") / method_name / "checkpoints" / "model.ckpt"
        if ckpt.is_file():
            experiment = "ssa_mte_qe" if method_name.endswith("_qe") else "ssa_mte_mte"
            mode = "qe" if experiment == "ssa_mte_qe" else "mte"
            resolved.append({"name": infer_method_name(method_name, mode), "checkpoint_path": str(ckpt), "experiment": experiment, "mode": mode})
            continue

        raise ValueError(
            f"Unsupported method '{method_name}': expected bleu, chrf++, "
            "the packaged ssa_comet_mtl checkpoint, or a checkpoint directory under /home/user/checkpoints"
        )

    return resolved


def evaluate_one_method(method_spec: dict, lps: list) -> dict:
    """Evaluate a single method across all LPs. Returns per-LP results."""
    method_name = method_spec["name"]
    all_results = {}
    spear_list = []
    pear_list = []

    for lp in lps:
        train_systems = TRAIN_SYSTEMS.get(lp, [])
        train_data = load_lp_data(lp, train_systems)

        result = evaluate_method_on_lp(
            lp,
            method_name,
            train_data,
            checkpoint_path=method_spec.get("checkpoint_path"),
            mode=method_spec.get("mode", "mte"),
        )

        if "error" not in result:
            print(f"  {lp}: Spearman={result['spearman_r']:.3f} (n={result['n_samples']})")
            spear_list.append(result["spearman_r"])
            pear_list.append(result["pearson_r"])
        else:
            print(f"  {lp}: ERROR {result['error']}")

        all_results[lp] = result

    if not spear_list:
        return {}

    avg_spearman = float(np.mean(spear_list))
    avg_pearson = float(np.mean(pear_list))
    spearman_std = float(np.std(spear_list)) if len(spear_list) > 1 else 0.0

    return {
        "spearman_r": avg_spearman,
        "pearson_r": avg_pearson,
        "spearman_std": spearman_std,
        "per_lp": all_results,
    }


def run_evaluation(method_specs: list[dict], output_path: str, lps: list = None):
    """Run train-split evaluation for all methods. Writes scores to output_path."""
    if lps is None:
        lps = ALL_LPS

    method_types = load_method_types()
    all_scores = {}
    for method_spec in method_specs:
        method_name = method_spec["name"]
        experiment_name = method_spec.get("experiment", "ssa_mte_mte")
        print(f"\n=== Evaluating: {method_name} ===")
        result = evaluate_one_method(method_spec, lps)
        if result:
            entry = {
                "spearman_r": result["spearman_r"],
                "pearson_r": result["pearson_r"],
                "spearman_std": result["spearman_std"],
            }
            if method_name in method_types:
                entry["type"] = method_types[method_name]
            all_scores.setdefault(experiment_name, {})[method_name] = entry
            print(f"  {method_name}: Spearman={result['spearman_r']:.3f}, Pearson={result['pearson_r']:.3f}, Std={result['spearman_std']:.3f}")
        else:
            print(f"  {method_name}: No successful evaluations")

    if not all_scores:
        print("ERROR: No methods produced valid results")
        return

    # Write scores in the standard format
    scores = {"experiments": {exp: {"results": results} for exp, results in all_scores.items()}}

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(scores, f, indent=2)
    print(f"\nTrain scores written to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Train-split evaluation for SSA-COMET")
    parser.add_argument("--method", action="append", default=[],
                        help="Method name (scans checkpoints/ if not given; can be repeated)")
    parser.add_argument("--lp", default=None,
                        help="Language pair to evaluate (default: all)")
    parser.add_argument("--output", default="scoring/scores_train.json",
                        help="Output path for scores_train.json")
    args = parser.parse_args()

    os.environ.setdefault("HF_HOME", "/home/user/data/downloads/hf_cache")
    os.environ.setdefault("TRANSFORMERS_CACHE", "/home/user/data/downloads/hf_cache")

    # Resolve methods: explicit args first, then auto-detect from checkpoints
    if args.method:
        method_specs = resolve_requested_methods(args.method)
    else:
        method_specs = enumerate_methods()
        if not method_specs:
            print("ERROR: No methods found in checkpoints/. Run method.sh first.")
            sys.exit(1)

    print(f"=== Train-slice evaluation ===")
    print(f"Methods: {[spec['name'] for spec in method_specs]}")
    print(f"Output: {args.output}")

    lps = [args.lp] if args.lp else ALL_LPS
    run_evaluation(method_specs, args.output, lps)


if __name__ == "__main__":
    main()
