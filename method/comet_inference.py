#!/usr/bin/env python3
"""
Direct SSA-COMET checkpoint inference using the COMET UnifiedMetric.
"""

from __future__ import annotations

import importlib
import importlib.util
import os
import sys
import time
from typing import Dict, List

import numpy as np
import torch

from method.comet_paths import QE_ALIASES, MTL_ALIASES, get_local_encoder_dir, get_packaged_checkpoint


os.environ.setdefault("HF_HOME", "/home/user/data/downloads/hf_cache")
os.environ.setdefault("TRANSFORMERS_CACHE", "/home/user/data/downloads/hf_cache")
os.environ.setdefault("COMET_CACHE_DIR", "/home/user/data/downloads/hf_cache")


def _resolve_comet_dir() -> str:
    spec = importlib.util.find_spec("comet")
    if spec and spec.submodule_search_locations:
        return list(spec.submodule_search_locations)[0]

    fallback = "/home/user/.local/comet"
    if os.path.isdir(fallback):
        return fallback

    raise ImportError("Could not locate an installed 'comet' package directory")


LOCAL_COMET_DIR = _resolve_comet_dir()


def _load_local_unified_metric():
    if "comet.models.base" not in sys.modules:
        try:
            from comet.models import base as comet_base

            sys.modules["comet.models.base"] = comet_base
        except ImportError:
            pass

    multitask_dir = os.path.join(LOCAL_COMET_DIR, "models", "multitask")
    if "comet.models.multitask" not in sys.modules:
        import types

        pkg = types.ModuleType("comet.models.multitask")
        pkg.__path__ = [multitask_dir]
        pkg.__package__ = "comet.models.multitask"
        pkg.__file__ = os.path.join(multitask_dir, "__init__.py")
        sys.modules["comet.models.multitask"] = pkg

    um_path = os.path.join(multitask_dir, "unified_metric.py")
    spec = importlib.util.spec_from_file_location(
        "comet.models.multitask.unified_metric",
        um_path,
        submodule_search_locations=[multitask_dir],
    )
    um_mod = importlib.util.module_from_spec(spec)
    um_mod.__package__ = "comet.models.multitask"
    um_mod.__file__ = um_path
    sys.modules["comet.models.multitask.unified_metric"] = um_mod
    spec.loader.exec_module(um_mod)
    return getattr(um_mod, "UnifiedMetric", None)


def _patch_comet_encoders():
    try:
        from comet.encoders import xlmr as xlmr_mod
    except ImportError:
        return

    original_init = xlmr_mod.XLMREncoder.__init__

    def patched(self, pretrained_model, load_pretrained_weights=True, local_files_only=False):
        local_encoder_dir = get_local_encoder_dir()
        if str(pretrained_model) in {"Davlan/afro-xlmr-large-76L", "afro-xlmr-large-76L"} and local_encoder_dir and local_encoder_dir.is_dir():
            pretrained_model = str(local_encoder_dir)
        if os.path.exists(str(pretrained_model)):
            local_files_only = True
        original_init(self, pretrained_model, load_pretrained_weights, local_files_only)

    xlmr_mod.XLMREncoder.__init__ = patched


_patch_comet_encoders()
UnifiedMetric = _load_local_unified_metric()
if UnifiedMetric is None:
    raise ImportError("Could not load UnifiedMetric from the installed COMET source")


class CometDirectInference:
    """Run released SSA-COMET checkpoints through COMET's UnifiedMetric forward path."""

    def __init__(self, ckpt_path: str, device: str = "cuda"):
        self.device = device
        self.model = UnifiedMetric.load_from_checkpoint(ckpt_path)
        self.model.to(device)
        self.model.eval()

    def predict_batch(self, samples: List[Dict], batch_size: int = 16, mode: str = "auto"):
        all_scores = []
        t0 = time.time()

        with torch.no_grad():
            for i in range(0, len(samples), batch_size):
                batch = samples[i : i + batch_size]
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

                def to_device(payload):
                    return {key: value.to(self.device) for key, value in payload.items()}

                if batch_mode == "qe":
                    src_input, _, _ = self.model.encoder.concat_sequences([mt_seq, src_seq], False)
                    batch_scores = self.model.forward(**to_device(src_input)).score
                elif self.model.hparams.input_segments == ["mt", "src", "ref"]:
                    ref_seq = self.model.encoder.prepare_sample(inputs["ref"], False, None)
                    src_input, _, _ = self.model.encoder.concat_sequences([mt_seq, src_seq], False)
                    ref_input, _, _ = self.model.encoder.concat_sequences([mt_seq, ref_seq], False)
                    full_input, _, _ = self.model.encoder.concat_sequences([mt_seq, src_seq, ref_seq], False)

                    s1 = self.model.forward(**to_device(src_input)).score
                    s2 = self.model.forward(**to_device(ref_input)).score
                    s3 = self.model.forward(**to_device(full_input)).score
                    batch_scores = torch.stack([s1, s2, s3], dim=0).mean(dim=0)
                elif self.model.hparams.input_segments == ["mt", "src"]:
                    src_input, _, _ = self.model.encoder.concat_sequences([mt_seq, src_seq], False)
                    batch_scores = self.model.forward(**to_device(src_input)).score
                else:
                    raise ValueError(f"Unknown input_segments: {self.model.hparams.input_segments}")

                all_scores.extend(batch_scores.cpu().numpy().tolist())

        elapsed = time.time() - t0
        return np.array(all_scores), elapsed


def resolve_comet_checkpoint(model_name_or_path: str) -> str:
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
