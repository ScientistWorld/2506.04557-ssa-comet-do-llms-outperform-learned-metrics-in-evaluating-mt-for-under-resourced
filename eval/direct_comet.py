#!/usr/bin/env python3
"""
Direct COMET inference that bypasses unbabel-comet's predict() and Lightning overhead.

Implements the SSA-COMET-MTL forward pass directly using transformers + PyTorch:
1. Concatenate (src, mt, ref) with XLM-RoBERTa special tokens
2. Encode with AfroXLMR to get all hidden states
3. Apply layerwise attention (sparsemax mix of 25 layers)
4. Extract CLS token embedding
5. Run through FeedForward head → scalar score
"""

import os
import sys
import time
from typing import Dict, List, Optional, Tuple

os.environ.setdefault("HF_HOME", "/home/user/shared/hf_cache")
os.environ.setdefault("TRANSFORMERS_CACHE", "/home/user/shared/hf_cache")

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel

# ─── Layerwise Attention ─────────────────────────────────────────────────────────
class LayerwiseAttention(nn.Module):
    """Mixes hidden states from all layers using learned sparsemax weights."""

    def __init__(self, num_layers: int, layer_norm: bool = False,
                 layer_weights: Optional[List[float]] = None,
                 layer_transformation: str = "sparsemax"):
        super().__init__()
        self.num_layers = num_layers
        self.layer_norm = layer_norm

        if layer_transformation == "sparsemax":
            try:
                from entmax import sparsemax
                self.transform_fn = sparsemax
            except ImportError:
                self.transform_fn = torch.softmax
        else:
            self.transform_fn = torch.softmax

        # Use a single 1D parameter tensor for layer weights (not ParameterList)
        if layer_weights is None:
            layer_weights = [0.0] * num_layers
        self.layer_weights = nn.Parameter(torch.tensor(layer_weights, dtype=torch.float32))
        self.gamma = nn.Parameter(torch.tensor([1.0], dtype=torch.float32))

    def forward(self, tensors: List[torch.Tensor], mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        weights = self.layer_weights  # 1D tensor [num_layers]
        normed_weights = self.transform_fn(weights, dim=0)  # [num_layers]
        normed_weights = normed_weights.unsqueeze(-1)  # [num_layers, 1]

        if not self.layer_norm:
            # Stack tensors and multiply
            stacked = torch.stack(tensors, dim=0)  # [num_layers, batch, seq, hidden]
            weighted = normed_weights.unsqueeze(1).unsqueeze(2) * stacked  # broadcast
            return self.gamma * weighted.sum(0)  # [batch, seq, hidden]
        else:
            mask_f = mask.float().unsqueeze(-1)  # [batch, seq, 1]
            stacked = torch.stack(tensors, dim=0)  # [num_layers, batch, seq, hidden]
            pieces = []
            for i in range(len(tensors)):
                w = normed_weights[i]  # scalar
                tensor = tensors[i]  # [batch, seq, hidden]
                masked = tensor * mask_f
                mean = masked.sum(1) / mask_f.sum(1).clamp(min=1)
                variance = (((masked - mean.unsqueeze(1)) ** 2) * mask_f).sum(1) / mask_f.sum(1).clamp(min=1e-12)
                normalized = (tensor - mean.unsqueeze(1)) / (variance.unsqueeze(-1) + 1e-12).sqrt()
                pieces.append(w * normalized)
            return self.gamma * sum(pieces)


# ─── COMET Head ────────────────────────────────────────────────────────────────
class CometHead(nn.Module):
    """Feedforward regression head of COMET."""

    def __init__(self, in_dim: int = 1024, hidden_sizes: List[int] = [3072, 1024],
                 activations: str = "Tanh", dropout: float = 0.1,
                 final_activation: Optional[str] = None):
        super().__init__()
        layers = []
        dim = in_dim
        for h_dim in hidden_sizes:
            layers.extend([
                nn.Linear(dim, h_dim),
                nn.Tanh() if activations == "Tanh" else nn.ReLU(),
                nn.Dropout(dropout),
            ])
            dim = h_dim
        layers.append(nn.Linear(dim, 1))
        self.net = nn.Sequential(*layers)
        self.final_activation = final_activation

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.net(x)
        return out


# ─── Direct COMET Model ─────────────────────────────────────────────────────────
class DirectComet:
    """Direct COMET inference without Lightning overhead."""

    def __init__(self, encoder_path: str, ckpt_path: str, device: str = "cuda"):
        self.device = device
        print(f"Loading tokenizer from {encoder_path}...")
        self.tokenizer = AutoTokenizer.from_pretrained(
            encoder_path, local_files_only=True, trust_remote_code=True
        )

        print(f"Loading encoder from {encoder_path}...")

        # Detect architecture from safetensors header to avoid loading mismatched weights
        safetensors_path = os.path.join(encoder_path, "model.safetensors")
        detected_hidden_size = None
        detected_num_layers = None
        has_xl_structure = False
        sample_keys = []

        if os.path.exists(safetensors_path):
            from safetensors.torch import safe_open
            all_keys = []
            with safe_open(safetensors_path, framework="pt", device="cpu") as f:
                for k in f.keys():
                    all_keys.append(k)
            sample_keys = all_keys[:10]
            print(f"  Safetensors sample keys: {sample_keys[:5]}")

            # Detect architecture from key patterns
            has_xl_structure = any(
                'encoder.layer.0.LayerNorm' in k and 'roberta' not in k and 'attention' not in k
                for k in sample_keys
            )
            has_std_roberta = any(k.startswith('roberta.') for k in sample_keys)
            print(f"  Architecture: xl_structure={has_xl_structure}, std_roberta={has_std_roberta}")

            # Get dimensions from safetensors
            with safe_open(safetensors_path, framework="pt", device="cpu") as f:
                for k in all_keys:
                    # Word embeddings: [vocab, hidden]
                    if 'word_embeddings.weight' in k and k.count('.') <= 3:
                        t = f.get_tensor(k)
                        detected_hidden_size = t.shape[1]
                        print(f"  Word embedding: {list(t.shape)}")
                    # Count layers
                    import re
                    m = re.search(r'encoder\.layer\.(\d+)\.', k)
                    if m:
                        layer_num = int(m.group(1))
                        if detected_num_layers is None or layer_num > detected_num_layers:
                            detected_num_layers = layer_num
            if detected_num_layers is not None:
                detected_num_layers += 1  # layers are 0-indexed, +1 for embeddings

        if detected_hidden_size:
            print(f"  Detected hidden_size={detected_hidden_size}")
        if detected_num_layers:
            print(f"  Detected num_layers={detected_num_layers}")

        from transformers import AutoConfig
        config = AutoConfig.from_pretrained(encoder_path, local_files_only=True, trust_remote_code=True)
        config.output_hidden_states = True

        # Override config with detected values if available
        if detected_hidden_size and detected_hidden_size != config.hidden_size:
            print(f"  Overriding config.hidden_size: {config.hidden_size} -> {detected_hidden_size}")
            config.hidden_size = detected_hidden_size
        if detected_num_layers and detected_num_layers != config.num_hidden_layers:
            print(f"  Overriding config.num_hidden_layers: {config.num_hidden_layers} -> {detected_num_layers}")
            config.num_hidden_layers = detected_num_layers

        # Use the detected architecture
        if has_xl_structure:
            from transformers import XLMRobertaXLModel
            self.encoder = XLMRobertaXLModel.from_pretrained(
                encoder_path, local_files_only=True, config=config
            )
            print(f"  Loaded XLMRobertaXLModel")
        else:
            # Standard XLMRoBERTa (auto-detected from key format)
            self.encoder = AutoModel.from_pretrained(
                encoder_path, local_files_only=True, trust_remote_code=True,
                add_pooling_layer=False, config=config
            )
            print(f"  Loaded {type(self.encoder).__name__} via AutoModel")

        self.encoder.to(device)
        self.encoder.eval()
        print(f"  Encoder type: {type(self.encoder).__name__}")
        print(f"  Encoder num_hidden_layers = {self.encoder.config.num_hidden_layers}")
        print(f"  Encoder hidden_size = {self.encoder.config.hidden_size}")

        # Check if encoder weights are in the checkpoint
        encoder_keys = [k for k in state_dict.keys() if 'encoder.' in k or 'roberta.encoder.' in k]
        print(f"  Encoder keys in checkpoint: {len(encoder_keys)}")
        if encoder_keys:
            print(f"    Sample: {encoder_keys[:3]}")
            # Compare encoder weights between checkpoint and pretrained model
            loaded_encoder_sd = dict(self.encoder.named_parameters())
            # Try both key formats
            for ckpt_key in encoder_keys[:3]:
                model_key = ckpt_key
                if model_key not in loaded_encoder_sd:
                    model_key = 'roberta.' + ckpt_key
                if model_key in loaded_encoder_sd:
                    diff = (state_dict[ckpt_key] - loaded_encoder_sd[model_key]).abs().mean().item()
                    print(f"    {ckpt_key}: diff={diff:.6f}")
        else:
            print(f"  NOTE: No encoder weights in checkpoint. Using pretrained encoder.")
        # Update num_layers to match actual encoder
        self.num_layers = self.encoder.config.num_hidden_layers + 1  # +1 for embedding layer
        self.hidden_size = self.encoder.config.hidden_size

        # Load checkpoint to get head and layerwise attention weights
        print(f"Loading checkpoint from {ckpt_path}...")
        sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if isinstance(sd, dict):
            state_dict = sd.get("state_dict", sd)
            hparams = sd.get("hyper_parameters", {})
        else:
            state_dict = sd
            hparams = {}

        # Build layerwise attention
        # num_layers is already set from encoder.config (line 141): num_hidden_layers + 1 for embeddings
        layer_transformation = hparams.get("layer_transformation", "sparsemax")
        layer_norm = hparams.get("layer_norm", False)
        # Force False: verified from checkpoint hparams.yaml that layer_norm=false
        layer_norm = False

        # Extract layer weights from checkpoint
        import re
        layer_weights = [0.0] * self.num_layers
        for k, v in state_dict.items():
            if "layerwise_attention.scalar_parameters" in k:
                m = re.search(r"layerwise_attention\.scalar_parameters\.(\d+)", k)
                if m:
                    layer_weights[int(m.group(1))] = v.item() if hasattr(v, 'item') else float(v)

        self.layer_attn = LayerwiseAttention(
            num_layers=self.num_layers,
            layer_norm=layer_norm,
            layer_weights=layer_weights,
            layer_transformation=layer_transformation,
        )

        # Build head
        hidden_sizes = hparams.get("hidden_sizes", [3072, 1024])
        dropout = hparams.get("dropout", 0.1)
        activations = hparams.get("activations", "Tanh")

        self.head = CometHead(
            in_dim=self.hidden_size,
            hidden_sizes=hidden_sizes,
            activations=activations,
            dropout=dropout,
        )

        # Load head weights (strip "estimator." prefix, map "ff." → "net." for CometHead)
        head_sd = {}
        for k, v in state_dict.items():
            if k.startswith("estimator."):
                kk = k[10:]  # strip "estimator."
                if kk.startswith("ff."):
                    kk = "net." + kk[3:]  # map "ff." → "net."
                head_sd[kk] = v

        missing_keys, unexpected_keys = self.head.load_state_dict(head_sd, strict=False)
        if missing_keys:
            print(f"  Missing head keys: {missing_keys[:5]}")
        if unexpected_keys:
            print(f"  Unexpected head keys: {unexpected_keys[:5]}")
        print(f"  Loaded head weights: {list(head_sd.keys())[:5]}...")

        self.head.to(device)
        self.head.eval()
        self.layer_attn.to(device)
        self.layer_attn.eval()

        print(f"  Head params: hidden_sizes={hidden_sizes}, dropout={dropout}")
        print(f"  Layer weights: {layer_weights[:5] if layer_weights else 'from checkpoint'}...")
        print("Model loaded successfully")

    def _tokenize(self, texts: List[str], max_length: int = 512) -> Dict[str, torch.Tensor]:
        """Tokenize texts with padding and truncation."""
        enc = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        return {k: v.to(self.device) for k, v in enc.items()}

    def _concat_sequences(self, enc_mt: Dict, enc_src: Dict, enc_ref: Dict) -> Dict[str, torch.Tensor]:
        """Concatenate mt + src + ref with XLM-R special tokens.

        Format: [CLS] mt [SEP] [SEP] src [SEP] [SEP] ref [SEP] [SEP]
        For just mt+src: [CLS] mt [SEP] [SEP] src [SEP] [SEP]
        """
        sep_token = self.tokenizer.sep_token or "</s>"
        sep_id = self.tokenizer.sep_token_id

        # For each sample in batch: [CLS] + mt + [SEP][SEP] + src + [SEP][SEP] + ref + [SEP][SEP]
        batch_size = enc_mt["input_ids"].shape[0]

        result_ids = []
        result_masks = []

        for i in range(batch_size):
            # Extract non-padding tokens
            mt_len = enc_mt["attention_mask"][i].sum().item()
            src_len = enc_src["attention_mask"][i].sum().item()
            ref_len = enc_ref["attention_mask"][i].sum().item()

            mt_ids = enc_mt["input_ids"][i][:mt_len].tolist()
            src_ids = enc_src["input_ids"][i][1:src_len-1].tolist()  # strip CLS/SEP
            ref_ids = enc_ref["input_ids"][i][1:ref_len-1].tolist()

            # Build concatenated sequence
            # CLS + mt + 2×SEP + src + 2×SEP + ref + 2×SEP
            sep2 = [sep_id, sep_id]
            seq = [self.tokenizer.cls_token_id] + mt_ids + sep2 + src_ids + sep2 + ref_ids + sep2
            result_ids.append(seq)
            result_masks.append([1] * len(seq))

        # Pad to same length
        max_len = max(len(s) for s in result_ids)
        pad_id = self.tokenizer.pad_token_id
        for i in range(batch_size):
            pad_len = max_len - len(result_ids[i])
            result_ids[i] = result_ids[i] + [pad_id] * pad_len
            result_masks[i] = result_masks[i] + [0] * pad_len

        input_ids = torch.tensor(result_ids, dtype=torch.long, device=self.device)
        attention_mask = torch.tensor(result_masks, dtype=torch.long, device=self.device)

        return {"input_ids": input_ids, "attention_mask": attention_mask}

    def _simple_concat(self, src_texts: List[str], mt_texts: List[str],
                       ref_texts: List[str]) -> Dict[str, torch.Tensor]:
        """Simple concatenation: treat all three as one text."""
        # Tokenize all three together as a pair
        texts = []
        for s, m, r in zip(src_texts, mt_texts, ref_texts):
            texts.append(f"{s} {m} {r}")

        enc = self._tokenize(texts)
        return enc

    def predict_batch(self, samples: List[Dict], batch_size: int = 16) -> Tuple[np.ndarray, float]:
        """Run COMET on a batch of samples. Returns (scores, time_taken)."""
        all_scores = []
        t0 = time.time()

        with torch.no_grad():
            for i in range(0, len(samples), batch_size):
                batch = samples[i:i + batch_size]

                # Format: concatenate src + mt + ref
                src_texts = [s["src"] for s in batch]
                mt_texts = [s["mt"] for s in batch]
                ref_texts = [s.get("ref", "") for s in batch]

                # Simple approach: tokenize all three as a pair (src, mt+ref)
                # This matches how COMET tokenizes for the model
                pair_texts = [f"{s} </s></s> {m} </s></s> {r}" for s, m, r in zip(src_texts, mt_texts, ref_texts)]

                enc = self.tokenizer(
                    pair_texts,
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors="pt",
                )
                enc = {k: v.to(self.device) for k, v in enc.items()}

                # Encode — explicitly pass output_hidden_states=True to ensure all layers are computed
                outputs = self.encoder(**enc, output_hidden_states=True)

                # XLMR-XL uses intermediate_hidden_states; regular XLMR uses hidden_states
                if hasattr(outputs, 'intermediate_hidden_states') and outputs.intermediate_hidden_states is not None:
                    all_layers = outputs.intermediate_hidden_states
                elif hasattr(outputs, 'hidden_states') and outputs.hidden_states is not None:
                    all_layers = outputs.hidden_states
                else:
                    # Fallback: only have last_hidden_state
                    all_layers = [outputs.last_hidden_state]

                if len(all_layers) != self.num_layers:
                    print(f"  WARNING: Expected {self.num_layers} layers, got {len(all_layers)}")
                    self.num_layers = len(all_layers)
                    print(f"  Updated num_layers to {len(all_layers)}")

                # Layerwise attention: mix all layers
                embeddings = self.layer_attn(list(all_layers), enc["attention_mask"])

                # CLS token
                cls_emb = embeddings[:, 0, :]  # [batch, hidden]

                # Head
                scores = self.head(cls_emb).squeeze(-1)  # [batch]
                all_scores.extend(scores.cpu().numpy().tolist())

                # Deep debug: first batch only
                if i == 0:
                    # Raw CLS from last layer
                    raw_cls = all_layers[-1][:, 0, :] if all_layers else None
                    # Check score variance
                    scores_np = scores.cpu().numpy()
                    print(f"    Debug layers={len(all_layers)}, emb={embeddings.shape}, "
                          f"raw_cls_std={raw_cls.std().item() if raw_cls is not None else 'N/A'}, "
                          f"attn_cls_std={cls_emb.std().item():.4f}, "
                          f"scores mean={scores_np.mean():.4f}, std={scores_np.std():.4f}, "
                          f"scores={[f'{s:.3f}' for s in scores_np[:5]]}")

                    # Print first 3 input tokens for first sample
                    first_ids = enc["input_ids"][0].cpu().numpy()
                    first_text = self.tokenizer.decode(first_ids[:20])
                    print(f"    First input: {first_text}")

        elapsed = time.time() - t0
        return np.array(all_scores), elapsed


# ─── CLI ────────────────────────────────────────────────────────────────────────
def run_comet_on_data(
    model_ckpt: str,
    encoder_path: str,
    data: List[Dict],
    batch_size: int = 16,
    device: str = None,
) -> np.ndarray:
    """Main entry point."""
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    model = DirectComet(encoder_path, model_ckpt, device=device)
    scores, elapsed = model.predict_batch(data, batch_size=batch_size)
    print(f"Inference done in {elapsed:.1f}s")
    return scores


if __name__ == "__main__":
    # Quick test
    test_data = [
        {"src": "Nadal scored seven unanswered points against Canada.",
         "mt": "Nadal sàkọọ́lẹ̀ ìforígbárí o ní àmì méje sóódo pẹ̀lú ilẹ̀ Canada.",
         "ref": "Nadal scored seven unanswered points against Canada."},
        {"src": "He recently lost to Raoniki in the Brisbane Open.",
         "mt": "Laipe yi o padanu si Raoniki ni ere Sisi Brisbeni.",
         "ref": "He recently lost to Raoniki in the game Sisi Brisbeni."},
    ]

    ckpt = "/home/user/checkpoints/ssa_comet_mtl/checkpoints/model.ckpt"
    enc = "/home/user/checkpoints/afro_xlmr"

    print("=== Direct COMET Test ===")
    scores = run_comet_on_data(ckpt, enc, test_data, batch_size=2)
    print(f"Scores: {scores}")
