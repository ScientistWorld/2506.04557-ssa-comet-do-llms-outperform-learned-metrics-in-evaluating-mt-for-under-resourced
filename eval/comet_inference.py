#!/usr/bin/env python3
"""
COMET model inference for SSA-COMET evaluation.

Uses the unbabel-comet library to run SSA-COMET models.
"""

import os
from pathlib import Path
from typing import List, Dict, Optional
import numpy as np


def get_comet_cache_dir() -> str:
    """Get the COMET model cache directory."""
    cache_dir = os.environ.get("COMET_CACHE_DIR", os.path.join(os.path.expanduser("~"), ".cache", "comet"))
    os.makedirs(cache_dir, exist_ok=True)
    return cache_dir


def download_comet_model(model_name: str) -> str:
    """
    Download a COMET model from HuggingFace.

    Args:
        model_name: HuggingFace model name (e.g., "McGill-NLP/ssa-comet-mtl")

    Returns:
        Path to the downloaded model
    """
    try:
        from comet import download_model
        model_path = download_model(model_name)
        print(f"Downloaded COMET model to: {model_path}")
        return model_path
    except Exception as e:
        raise RuntimeError(f"Failed to download COMET model {model_name}: {e}")


def load_comet_model(model_path: str):
    """
    Load a COMET model from a local path.

    Args:
        model_path: Path to the model (local directory or HuggingFace model name)

    Returns:
        Loaded COMET model
    """
    try:
        from comet import load_from_checkpoint
        model = load_from_checkpoint(model_path)
        print(f"Loaded COMET model from: {model_path}")
        return model
    except Exception as e:
        raise RuntimeError(f"Failed to load COMET model from {model_path}: {e}")


def run_comet_model(
    model_name_or_path: str,
    data: List[Dict],
    batch_size: int = 16,
    gpus: int = 1,
) -> Optional[np.ndarray]:
    """
    Run a COMET model on a list of translation examples.

    Args:
        model_name_or_path: HuggingFace model name or local path
        data: List of dicts with keys: src, mt, ref (and optionally src)
        batch_size: Batch size for inference
        gpus: Number of GPUs to use

    Returns:
        Array of predicted scores (0-1 scale), or None if inference fails
    """
    try:
        from comet import download_model, load_from_checkpoint
    except ImportError:
        print("ERROR: unbabel-comet not installed. Run: pip install unbabel-comet")
        return None

    # Download or load model
    if "/" in model_name_or_path and not os.path.exists(model_name_or_path):
        # It's a HuggingFace model name
        try:
            model_path = download_model(model_name_or_path)
        except Exception as e:
            print(f"Warning: Failed to download {model_name_or_path}: {e}")
            print("Trying to load directly...")
            model_path = model_name_or_path
    else:
        model_path = model_name_or_path

    try:
        model = load_from_checkpoint(model_path)
    except Exception as e:
        print(f"ERROR: Failed to load model from {model_path}: {e}")
        return None

    # Run prediction
    try:
        # COMET models expect data in format:
        # [{"src": "...", "mt": "...", "ref": "..."}, ...]
        # Scores are returned with system_score, segment_scores, etc.
        outputs = model.predict(data, batch_size=batch_size, gpus=gpus)

        # Extract segment scores
        if hasattr(outputs, 'segment_scores'):
            scores = outputs.segment_scores
        elif isinstance(outputs, dict):
            if 'scores' in outputs:
                scores = outputs['scores']
            elif 'segment_scores' in outputs:
                scores = outputs['segment_scores']
            else:
                # Try to extract from the output object
                scores = outputs
        else:
            scores = outputs

        # Convert to numpy array
        if hasattr(scores, '__iter__') and not isinstance(scores, str):
            scores = np.array(list(scores))
        else:
            print(f"ERROR: Unexpected output type: {type(scores)}")
            return None

        return scores

    except Exception as e:
        print(f"ERROR: COMET prediction failed: {e}")
        import traceback
        traceback.print_exc()
        return None


def run_comet_qe(
    model_name_or_path: str,
    data: List[Dict],
    batch_size: int = 16,
    gpus: int = 1,
) -> Optional[np.ndarray]:
    """
    Run a COMET-QE model (reference-free) on a list of translation examples.

    Args:
        model_name_or_path: HuggingFace model name or local path
        data: List of dicts with keys: src, mt (no ref needed)
        batch_size: Batch size for inference
        gpus: Number of GPUs to use

    Returns:
        Array of predicted scores (0-1 scale), or None if inference fails
    """
    # For QE, we just pass src and mt (no ref)
    qe_data = [{"src": d["src"], "mt": d["mt"]} for d in data]
    return run_comet_model(model_name_or_path, qe_data, batch_size, gpus)


if __name__ == "__main__":
    # Quick test
    test_data = [
        {
            "src": "Nadal scored seven unanswered points against Canada.",
            "mt": "Nadal sàkọọ́lẹ̀ ìforígbárí o ní àmì méje sóódo pẹ̀lú ilẹ̀ Canada.",
            "ref": "Nadal scored seven unanswered points against Canada."
        },
        {
            "src": "He recently lost to Raoniki in the Brisbane Open.",
            "mt": "Laipe yi o padanu si Raoniki ni ere Sisi Brisbeni.",
            "ref": "He recently lost to Raoniki in the Brisbane Open."
        }
    ]

    print("Testing COMET model loading...")
    try:
        scores = run_comet_model("McGill-NLP/ssa-comet-mtl", test_data)
        if scores is not None:
            print(f"Scores: {scores}")
        else:
            print("COMET inference returned None")
    except Exception as e:
        print(f"Error: {e}")
