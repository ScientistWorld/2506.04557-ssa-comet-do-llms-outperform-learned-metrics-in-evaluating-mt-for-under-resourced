#!/usr/bin/env python3
"""
Direct COMET inference using the comet library's UnifiedMetric.
Bypasses the slow Lightning Trainer by calling forward() directly.
"""
import os, sys, time
os.environ.setdefault("HF_HOME", "/home/user/shared/hf_cache")
os.environ.setdefault("TRANSFORMERS_CACHE", "/home/user/shared/hf_cache")
os.environ.setdefault("COMET_CACHE_DIR", "/home/user/shared/hf_cache")

# Prepend local comet source to sys.path so we get the full package with multitask
LOCAL_COMET = "/home/user/.local"
if LOCAL_COMET not in sys.path:
    sys.path.insert(0, LOCAL_COMET)

import numpy as np
import torch
from typing import List, Dict

# ─── Patch COMET encoder to use local files for local paths ────────────────────
def _patch_comet_encoders():
    try:
        import comet.encoders.xlmr as xlmr_mod
    except ImportError:
        return
    orig = xlmr_mod.XLMREncoder.__init__
    def patched(self, pretrained_model, load_pretrained_weights=True, local_files_only=False):
        if os.path.exists(str(pretrained_model)):
            local_files_only = True
        orig(self, pretrained_model, load_pretrained_weights, local_files_only)
    xlmr_mod.XLMREncoder.__init__ = patched

_patch_comet_encoders()


class CometDirectInference:
    """Run COMET inference using comet's UnifiedMetric forward() directly."""

    def __init__(self, ckpt_path: str, device: str = "cuda"):
        self.device = device
        print(f"Loading COMET model from {ckpt_path}...")
        from comet.models.multitask import UnifiedMetric
        self.model = UnifiedMetric.load_from_checkpoint(ckpt_path)
        self.model.to(device)
        self.model.eval()
        print(f"  Model loaded: {type(self.model).__name__}")
        print(f"  Encoder: {type(self.model.encoder).__name__}")
        print(f"  Input segments: {self.model.hparams.input_segments}")
        print(f"  Layerwise attention: {self.model.layerwise_attention}")

    def predict_batch(self, samples: List[Dict], batch_size: int = 16):
        """Run COMET. Returns (scores, elapsed_time)."""
        all_scores = []
        t0 = time.time()

        with torch.no_grad():
            for i in range(0, len(samples), batch_size):
                batch = samples[i:i + batch_size]

                # Prepare inputs: tokenize mt, src, ref
                inputs = {k: [d[k] for d in batch] for k in ["src", "mt", "ref"]}

                # Tokenize each segment
                mt_seq = self.model.encoder.prepare_sample(inputs["mt"], word_level=False, tokens=None)
                src_seq = self.model.encoder.prepare_sample(inputs["src"], word_level=False, tokens=None)
                ref_seq = self.model.encoder.prepare_sample(inputs["ref"], word_level=False, tokens=None)

                def to_device(d):
                    return {k: v.to(self.device) for k, v in d.items()}

                # Three concatenated inputs (matching UnifiedMetric.prepare_sample)
                if self.model.hparams.input_segments == ["mt", "src", "ref"]:
                    src_input, _, _ = self.model.encoder.concat_sequences([mt_seq, src_seq], return_label_ids=False)
                    ref_input, _, _ = self.model.encoder.concat_sequences([mt_seq, ref_seq], return_label_ids=False)
                    full_input, _, _ = self.model.encoder.concat_sequences([mt_seq, src_seq, ref_seq], return_label_ids=False)

                    with torch.no_grad():
                        score_src = self.model.forward(**to_device(src_input)).score
                        score_ref = self.model.forward(**to_device(ref_input)).score
                        score_full = self.model.forward(**to_device(full_input)).score
                        # Final score = sum of all three (matching training loss)
                        batch_scores = score_src + score_ref + score_full

                elif self.model.hparams.input_segments == ["mt", "src"]:
                    src_input, _, _ = self.model.encoder.concat_sequences([mt_seq, src_seq], return_label_ids=False)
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


if __name__ == "__main__":
    ckpt = "/home/user/checkpoints/ssa_comet_mtl/checkpoints/model.ckpt"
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
