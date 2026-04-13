#!/usr/bin/env python3
"""
COMET model inference for SSA-COMET evaluation.

Uses the unbabel-comet library to run SSA-COMET models.
"""

import os
import sys
from pathlib import Path
from typing import List, Dict, Optional
import numpy as np

# ─── Configure PyTorch ───────────────────────────────────────────────────────────
try:
    import torch
    # Try to enable CUDA
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False
    else:
        torch.set_num_threads(os.cpu_count() or 8)
except ImportError:
    pass

# ─── Patch the COMET encoder to load local files for local paths ────────────────
# This is needed because the HF blob cache (/scratch) has no disk space.
# The patch makes the XLM-R encoder use local_files_only=True for local paths.


def _patch_comet_encoders():
    """Patch COMET's XLM-R encoder to use local files for local model paths."""
    try:
        import comet.encoders.xlmr as xlmr_mod
    except ImportError:
        return

    original_init = xlmr_mod.XLMREncoder.__init__

    def patched_init(self, pretrained_model, load_pretrained_weights=True, local_files_only=False):
        # Force local_files_only=True for local paths to avoid HF blob cache
        if os.path.exists(str(pretrained_model)):
            local_files_only = True
        original_init(self, pretrained_model, load_pretrained_weights, local_files_only)

    xlmr_mod.XLMREncoder.__init__ = patched_init


_patch_comet_encoders()


def get_comet_cache_dir():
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


# ─── Model caching ──────────────────────────────────────────────────────────────
# Cache loaded models in memory to avoid re-loading for each LP
_model_cache: Dict[str, object] = {}


def load_comet_model(model_path: str, force_reload: bool = False):
    """
    Load a COMET model from a local path.

    Args:
        model_path: Path to the model checkpoint file (.ckpt)
        force_reload: Force reload even if cached

    Returns:
        Loaded COMET model
    """
    global _model_cache

    # Cache by model path
    if not force_reload and model_path in _model_cache:
        print(f"Using cached model: {model_path}")
        return _model_cache[model_path]

    # Clear previous GPU memory if any
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass

    try:
        from comet import load_from_checkpoint
        _patch_comet_encoders()  # Ensure patch is applied
        model = load_from_checkpoint(model_path)
        print(f"Loaded COMET model from: {model_path}")
        _model_cache[model_path] = model
        return model
    except Exception as e:
        raise RuntimeError(f"Failed to load COMET model from {model_path}: {e}")


def run_comet_model(
    model_name_or_path: str,
    data: List[Dict],
    batch_size: int = 16,
    gpus: Optional[int] = None,
) -> Optional[np.ndarray]:
    """
    Run a COMET model on a list of translation examples.

    Args:
        model_name_or_path: HuggingFace model name or local path
        data: List of dicts with keys: src, mt, ref (and optionally src)
        batch_size: Batch size for inference
        gpus: Number of GPUs to use (auto-detected if None)

    Returns:
        Array of predicted scores (0-1 scale), or None if inference fails
    """
    # Auto-detect GPUs if not specified
    if gpus is None:
        try:
            import torch
            if torch.cuda.is_available():
                gpus = 1
                torch.backends.cudnn.benchmark = True
            else:
                gpus = 0
                import os as _os
                torch.set_num_threads(_os.cpu_count() or 8)
        except ImportError:
            gpus = 0

    try:
        from comet import download_model, load_from_checkpoint
    except ImportError:
        print("ERROR: unbabel-comet not installed. Run: pip install unbabel-comet")
        return None

    # Determine model path
    if os.path.exists(model_name_or_path):
        # It's a local path
        model_path = model_name_or_path
    elif "/" in str(model_name_or_path):
        # It's a HuggingFace model name - find downloaded model
        # Known aliases
        aliases = {
            "McGill-NLP/ssa-comet-mtl": "ssa_comet_mtl",
            "McGill-NLP/ssa-comet-stl": "ssa_comet_stl",
            "McGill-NLP/ssa-comet-qe": "ssa_comet_qe",
        }
        model_dir_name = aliases.get(model_name_or_path)
        if model_dir_name:
            model_dir = os.path.join("/home/user/checkpoints", model_dir_name)
            ckpt_path = os.path.join(model_dir, "checkpoints", "model.ckpt")
            if os.path.exists(ckpt_path):
                model_path = ckpt_path
            else:
                model_path = model_name_or_path
        else:
            # Generic fallback: strip HF org, use base name with underscores
            parts = model_name_or_path.split("/")
            base_name = parts[-1] if len(parts) == 2 else model_name_or_path
            safe_name = base_name.replace("-", "_")
            model_dir = os.path.join("/home/user/checkpoints", safe_name)
            ckpt_path = os.path.join(model_dir, "checkpoints", "model.ckpt")
            if os.path.exists(ckpt_path):
                model_path = ckpt_path
            else:
                model_path = model_name_or_path
    else:
        model_path = model_name_or_path

    # Load model
    try:
        model = load_comet_model(model_path)
    except Exception as e:
        print(f"ERROR: Failed to load model from {model_path}: {e}")
        return None

    # Run prediction
    try:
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
        scores = run_comet_model("/home/user/checkpoints/ssa_comet_mtl/checkpoints/model.ckpt", test_data)
        if scores is not None:
            print(f"Scores: {scores}")
        else:
            print("COMET inference returned None")
    except Exception as e:
        print(f"Error: {e}")
