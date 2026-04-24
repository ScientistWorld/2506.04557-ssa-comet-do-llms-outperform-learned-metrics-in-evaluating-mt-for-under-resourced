#!/usr/bin/env python3
"""
Direct COMET inference using the comet library's UnifiedMetric.
Bypasses the slow Lightning Trainer by calling forward() directly.
"""
import os, sys, time, importlib.util, importlib
os.environ.setdefault("HF_HOME", "/home/user/data/downloads/hf_cache")
os.environ.setdefault("TRANSFORMERS_CACHE", "/home/user/data/downloads/hf_cache")
os.environ.setdefault("COMET_CACHE_DIR", "/home/user/data/downloads/hf_cache")

import numpy as np
import torch
from typing import List, Dict
from eval.comet_paths import QE_ALIASES, MTL_ALIASES, get_local_encoder_dir, get_packaged_checkpoint


def _resolve_comet_dir() -> str:
    """Resolve the installed comet package directory inside the container."""
    spec = importlib.util.find_spec("comet")
    if spec and spec.submodule_search_locations:
        return list(spec.submodule_search_locations)[0]

    fallback = "/home/user/.local/comet"
    if os.path.isdir(fallback):
        return fallback

    raise ImportError("Could not locate an installed 'comet' package directory")


LOCAL_COMET_DIR = _resolve_comet_dir()


def _load_local_unified_metric():
    """Load UnifiedMetric from local comet source using importlib.
    
    Strategy: The PyPI comet has UnifiedMetric source files but empty __init__.py.
    We directly load unified_metric.py via importlib (no sys.path pollution),
    ensuring its base class imports resolve to the PyPI comet modules.
    """
    # comet.models.base from PyPI must be available
    if "comet.models.base" not in sys.modules:
        try:
            from comet.models import base as bm
            sys.modules["comet.models.base"] = bm
        except ImportError:
            pass  # Will fail later if truly missing

    # Register the local multitask package
    multitask_dir = os.path.join(LOCAL_COMET_DIR, "models", "multitask")
    if "comet.models.multitask" not in sys.modules:
        import types
        pkg = types.ModuleType("comet.models.multitask")
        pkg.__path__ = [multitask_dir]
        pkg.__package__ = "comet.models.multitask"
        pkg.__file__ = os.path.join(multitask_dir, "__init__.py")
        sys.modules["comet.models.multitask"] = pkg

    # Load unified_metric.py directly
    um_path = os.path.join(multitask_dir, "unified_metric.py")
    spec = importlib.util.spec_from_file_location(
        "comet.models.multitask.unified_metric", um_path,
        submodule_search_locations=[multitask_dir]
    )
    um_mod = importlib.util.module_from_spec(spec)
    um_mod.__package__ = "comet.models.multitask"
    um_mod.__file__ = um_path
    sys.modules["comet.models.multitask.unified_metric"] = um_mod

    try:
        spec.loader.exec_module(um_mod)
    except Exception as e:
        print(f"  ERROR loading unified_metric: {e}")
        raise

    return getattr(um_mod, "UnifiedMetric", None)


# ─── Patch COMET encoder to use local files ─────────────────────────────────────
def _patch_comet_encoders():
    try:
        from comet.encoders import xlmr as xlmr_mod
    except ImportError:
        return
    orig = xlmr_mod.XLMREncoder.__init__
    def patched(self, pretrained_model, load_pretrained_weights=True, local_files_only=False):
        local_encoder_dir = get_local_encoder_dir()
        if str(pretrained_model) in {
            "Davlan/afro-xlmr-large-76L",
            "afro-xlmr-large-76L",
        } and local_encoder_dir and local_encoder_dir.is_dir():
            pretrained_model = str(local_encoder_dir)
        if os.path.exists(str(pretrained_model)):
            local_files_only = True
        orig(self, pretrained_model, load_pretrained_weights, local_files_only)
    xlmr_mod.XLMREncoder.__init__ = patched


_patch_comet_encoders()

# Load local UnifiedMetric
print(f"  Loading local comet UnifiedMetric from {LOCAL_COMET_DIR}...")
UnifiedMetric = _load_local_unified_metric()
if UnifiedMetric is None:
    raise ImportError("Could not load UnifiedMetric from local comet source")
print(f"  UnifiedMetric loaded: {UnifiedMetric}")


class CometDirectInference:
    """Run COMET inference using comet's UnifiedMetric forward() directly."""

    def __init__(self, ckpt_path: str, device: str = "cuda"):
        self.device = device
        print(f"Loading COMET model from {ckpt_path}...")
        self.model = UnifiedMetric.load_from_checkpoint(ckpt_path)
        self.model.to(device)
        self.model.eval()
        print(f"  Model: {type(self.model).__name__}")
        print(f"  Encoder: {type(self.model.encoder).__name__}")
        print(f"  Input segments: {self.model.hparams.input_segments}")
        print(f"  Layerwise attention: {self.model.layerwise_attention}")

    def predict_batch(self, samples: List[Dict], batch_size: int = 16, mode: str = "auto"):
        """Run COMET. Returns (scores, elapsed_time)."""
        all_scores = []
        t0 = time.time()

        with torch.no_grad():
            for i in range(0, len(samples), batch_size):
                batch = samples[i:i + batch_size]
                batch_mode = mode
                if batch_mode == "auto":
                    batch_mode = "qe" if any("ref" not in sample for sample in batch) else "mte"

                inputs = {
                    "src": [d["src"] for d in batch],
                    "mt": [d["mt"] for d in batch],
                }
                if batch_mode == "mte":
                    inputs["ref"] = [d["ref"] for d in batch]

                mt_seq = self.model.encoder.prepare_sample(inputs["mt"], False, None)
                src_seq = self.model.encoder.prepare_sample(inputs["src"], False, None)

                def to_device(d):
                    return {k: v.to(self.device) for k, v in d.items()}

                if batch_mode == "qe":
                    src_input, _, _ = self.model.encoder.concat_sequences([mt_seq, src_seq], False)
                    with torch.no_grad():
                        batch_scores = self.model.forward(**to_device(src_input)).score

                elif self.model.hparams.input_segments == ["mt", "src", "ref"]:
                    ref_seq = self.model.encoder.prepare_sample(inputs["ref"], False, None)
                    src_input, _, _ = self.model.encoder.concat_sequences([mt_seq, src_seq], False)
                    ref_input, _, _ = self.model.encoder.concat_sequences([mt_seq, ref_seq], False)
                    full_input, _, _ = self.model.encoder.concat_sequences([mt_seq, src_seq, ref_seq], False)

                    with torch.no_grad():
                        s1 = self.model.forward(**to_device(src_input)).score
                        s2 = self.model.forward(**to_device(ref_input)).score
                        s3 = self.model.forward(**to_device(full_input)).score
                        batch_scores = torch.stack([s1, s2, s3], dim=0).mean(dim=0)

                elif self.model.hparams.input_segments == ["mt", "src"]:
                    src_input, _, _ = self.model.encoder.concat_sequences([mt_seq, src_seq], False)
                    with torch.no_grad():
                        batch_scores = self.model.forward(**to_device(src_input)).score

                else:
                    raise ValueError(f"Unknown input_segments: {self.model.hparams.input_segments}")

                all_scores.extend(batch_scores.cpu().numpy().tolist())

                if i == 0:
                    scores_np = batch_scores.cpu().numpy()
                    print(f"    Debug: scores={[f'{s:.3f}' for s in scores_np[:5]]}, "
                          f"mean={scores_np.mean():.3f}, std={scores_np.std():.3f}")

        elapsed = time.time() - t0
        return np.array(all_scores), elapsed


def resolve_comet_checkpoint(model_name_or_path: str) -> str:
    """Resolve a user-facing model identifier to a local checkpoint path."""
    if os.path.isfile(model_name_or_path):
        return model_name_or_path
    if model_name_or_path in MTL_ALIASES | QE_ALIASES:
        ckpt = get_packaged_checkpoint(model_name_or_path)
        if ckpt:
            return str(ckpt)
    raise ValueError(
        "Only the released SSA-COMET MTL/QE checkpoints are supported in this workspace. "
        f"Unsupported model argument: {model_name_or_path}"
    )


if __name__ == "__main__":
    ckpt = resolve_comet_checkpoint("McGill-NLP/ssa-comet-mtl")
    test_data = [
        {"src": "Nadal scored seven unanswered points.",
         "mt": "Nadal sàkọọ́lẹ̀ ìforígbárí o.",
         "ref": "Nadal scored seven."},
        {"src": "He lost to Raoniki.",
         "mt": "Laipe yi o padanu si Raoniki.",
         "ref": "He lost to Raoniki."},
    ]
    print("=== Direct COMET Test ===")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    model = CometDirectInference(ckpt, device=device)
    scores, elapsed = model.predict_batch(test_data, batch_size=2)
    print(f"Scores: {scores}")
    print(f"Elapsed: {elapsed:.1f}s")
