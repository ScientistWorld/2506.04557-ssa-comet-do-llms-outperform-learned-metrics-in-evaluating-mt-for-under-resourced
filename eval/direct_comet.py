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

# ─── Custom Sparsemax (replaces entmax when not available) ─────────────────────
# Correct implementation from entmax library (Peters & Niculae, 2019)
def _make_ix_like(X, dim):
    d = X.size(dim)
    rho = torch.arange(1, d + 1, device=X.device, dtype=X.dtype)
    view = [1] * X.dim()
    view[0] = -1
    return rho.view(view).transpose(0, dim)


def _sparsemax_threshold_and_support(X, dim=-1, k=None):
    """Core sparsemax: optimal threshold and support size."""
    if k is None or k >= X.shape[dim]:
        topk, _ = torch.sort(X, dim=dim, descending=True)
    else:
        topk, _ = torch.topk(X, k=k, dim=dim)

    topk_cumsum = topk.cumsum(dim) - 1
    rhos = _make_ix_like(topk, dim)
    support = rhos * topk > topk_cumsum
    support_size = support.sum(dim=dim).unsqueeze(dim)
    tau = topk_cumsum.gather(dim, support_size - 1)
    tau /= support_size.to(X.dtype)
    return tau, support_size


def sparsemax(X, dim=-1, k=None):
    """Sparsemax: normalizing sparse transform (Martins & Astudillo, 2016).

    Projects onto the simplex (sum=1) with sparsity. Matches entmax library exactly.
    """
    max_val, _ = X.max(dim=dim, keepdim=True)
    X_stable = X - max_val
    tau, _ = _sparsemax_threshold_and_support(X_stable, dim=dim, k=k)
    output = torch.clamp(X_stable - tau, min=0)
    return output


class LayerwiseAttention(nn.Module):
    """Mixes hidden states from all layers using learned sparsemax weights.

    Matches the comet library's LayerwiseAttention exactly:
    - Uses nn.ParameterList (matching checkpoint key structure: scalar_parameters.0, scalar_parameters.1, ...)
    - Uses batch-level layer norm (flattening seq dim) matching comet's _layer_norm
    """

    def __init__(self, num_layers: int, layer_norm: bool = False,
                 layer_weights: Optional[List[float]] = None,
                 layer_transformation: str = "sparsemax"):
        super().__init__()
        self.num_layers = num_layers
        self.layer_norm = layer_norm

        if layer_transformation == "sparsemax":
            try:
                from entmax import sparsemax as _entmax
                self.transform_fn = _entmax
            except ImportError:
                self.transform_fn = sparsemax
        else:
            self.transform_fn = torch.softmax

        # Use nn.ParameterList matching comet library and checkpoint key structure exactly
        # Keys are: layerwise_attention.scalar_parameters.0, scalar_parameters.1, ...
        if layer_weights is None:
            layer_weights = [0.0] * num_layers
        self.scalar_parameters = nn.ParameterList([
            nn.Parameter(torch.tensor([layer_weights[i]], dtype=torch.float32), requires_grad=True)
            for i in range(num_layers)
        ])
        self.gamma = nn.Parameter(torch.tensor([1.0], dtype=torch.float32), requires_grad=True)

    def _layer_norm(self, tensor, mask):
        """Layer norm matching comet library's implementation.

        Computes statistics over the FLATTENED (seq * hidden) dims per batch element.
        This normalizes per-sentence, not per-position like standard layer norm.
        """
        broadcast_mask = mask.unsqueeze(-1)
        tensor_masked = tensor * broadcast_mask
        batch_size, _, input_dim = tensor.size()
        mask_float = mask.float()
        num_elements_not_masked = mask_float.sum(1) * input_dim
        mean = tensor_masked.view(batch_size, -1).sum(1) / num_elements_not_masked.clamp(min=1.0)
        mean = mean.unsqueeze(-1).unsqueeze(-1)  # [B] -> [B,1,1]
        variance = (((tensor_masked - mean) * broadcast_mask) ** 2).view(batch_size, -1).sum(1)
        variance = variance / num_elements_not_masked.clamp(min=1e-12)
        variance = variance.unsqueeze(-1).unsqueeze(-1)  # [B] -> [B,1,1]
        normalized = (tensor - mean) / (variance + 1e-12).sqrt()
        return normalized

    def forward(self, tensors: List[torch.Tensor], mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        if len(tensors) != self.num_layers:
            raise ValueError(f"Expected {self.num_layers} tensors, got {len(tensors)}")

        # Concatenate scalar_parameters to match comet library (line 118 of layerwise_attention.py)
        weights = torch.cat([p for p in self.scalar_parameters])
        gamma = self.gamma

        normed_weights = self.transform_fn(weights, dim=0)
        normed_weights = torch.split(normed_weights, split_size_or_sections=1)

        pieces = []
        for weight, tensor in zip(normed_weights, tensors):
            if self.layer_norm:
                pieces.append(weight * self._layer_norm(tensor, mask))
            else:
                pieces.append(weight * tensor)
        return gamma * sum(pieces)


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
        self.ff = nn.Sequential(*layers)
        self.final_activation = final_activation

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.ff(x)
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
        # max_positions matches comet's BERTEncoder: config.max_position_embeddings - 2
        self.max_positions = self.encoder.config.max_position_embeddings - 2
        print(f"  Encoder max_positions = {self.max_positions}")

        # Load checkpoint to get head and layerwise attention weights
        print(f"Loading checkpoint from {ckpt_path}...")
        sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if isinstance(sd, dict):
            state_dict = sd.get("state_dict", sd)
            hparams = sd.get("hyper_parameters", {})
        else:
            state_dict = sd
            hparams = {}

        # num_layers must be set before LayerwiseAttention uses it
        self.num_layers = self.encoder.config.num_hidden_layers + 1  # +1 for embedding layer
        self.hidden_size = self.encoder.config.hidden_size

        # Build layerwise attention using self.num_layers (set above) and state_dict (set above)
        layer_transformation = hparams.get("layer_transformation", "sparsemax")
        layer_norm = hparams.get("layer_norm", False)
        print(f"  Layer norm from checkpoint: {layer_norm}")

        # Extract layer weights from checkpoint
        import re
        layer_weights = [0.0] * self.num_layers
        for k, v in state_dict.items():
            if "layerwise_attention.scalar_parameters" in k:
                m = re.search(r"layerwise_attention\.scalar_parameters\.(\d+)", k)
                if m:
                    layer_weights[int(m.group(1))] = v.item() if hasattr(v, 'item') else float(v)

        # Create layerwise attention with fresh parameters, then load weights
        self.layer_attn = LayerwiseAttention(
            num_layers=self.num_layers,
            layer_norm=layer_norm,
            layer_weights=None,  # Start with zeros, load from checkpoint
            layer_transformation=layer_transformation,
        )

        # Load scalar_parameters from checkpoint into ParameterList
        # Checkpoint has "layerwise_attention.scalar_parameters.N", model uses "scalar_parameters.N"
        attn_sd = {}
        for k, v in state_dict.items():
            if "layerwise_attention" in k:
                # Strip "layerwise_attention." prefix so keys match the ParameterList structure
                stripped = k.replace("layerwise_attention.", "")
                attn_sd[stripped] = v
        missing_la, unexpected_la = self.layer_attn.load_state_dict(attn_sd, strict=False)
        if missing_la:
            print(f"  Missing layer_attn keys: {missing_la[:5]}")
        if unexpected_la:
            print(f"  Unexpected layer_attn keys: {unexpected_la[:5]}")
        print(f"  Layerwise attention weights loaded from checkpoint")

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

        # Load head weights (strip "estimator." prefix, keep "ff." as-is)
        head_sd = {}
        for k, v in state_dict.items():
            if k.startswith("estimator."):
                kk = k[10:]  # strip "estimator." → "ff.0.weight", etc.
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
        self.pool = hparams.get("pool", "cls")  # avg or cls
        print(f"  Pooling: {self.pool}")

        # Verify layer weights loaded correctly
        actual_weights = torch.cat([p.detach().cpu() for p in self.layer_attn.scalar_parameters]).numpy()
        print(f"  Layer weights (25 layers): {actual_weights[:5]}...{actual_weights[-3:]}")
        print(f"  Layer weights non-zero: {np.count_nonzero(actual_weights)}")
        softmax_sum = float(np.exp(actual_weights).sum())
        print(f"  Layer weights softmax sum: {softmax_sum:.4f}")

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
        """Run COMET on a batch of samples. Returns (scores, time_taken).

        Uses 3-input multi-task format matching UnifiedMetric training:
        [mt, src] -> score1, [mt, ref] -> score2, [mt, src, ref] -> score3
        Final = score1 + score2 + score3
        """
        all_scores = []
        t0 = time.time()
        sep_id = self.tokenizer.sep_token_id
        cls_id = self.tokenizer.cls_token_id
        pad_id = self.tokenizer.pad_token_id

        with torch.no_grad():
            for i in range(0, len(samples), batch_size):
                batch = samples[i:i + batch_size]

                src_texts = [s["src"] for s in batch]
                mt_texts = [s["mt"] for s in batch]
                ref_texts = [s.get("ref", "") for s in batch]

                def tokenize(texts):
                    enc = self.tokenizer(
                        texts, padding=True, truncation=True,
                        max_length=512, return_tensors="pt"
                    )
                    return {k: v.to(self.device) for k, v in enc.items()}

                def build_concat_inputs_batch(mt_texts, seg_texts, seg2_texts=None):
                    """Build concatenated input matching comet's concat_sequences exactly.

                    Uses tokenizer.build_inputs_with_special_tokens for correct tokenization.
                    For 2 inputs: [CLS] + mt + [SEP,SEP] + seg + [SEP]
                    For 3 inputs: [CLS] + mt + [SEP,SEP] + src + [SEP,SEP] + ref + [SEP]
                    """
                    # Tokenize each segment, matching comet's prepare_sample:
                    # max_length = max_positions - 2 = 512 - 2 = 510 (encoder's effective limit)
                    seg_max_len = self.max_positions - 2  # = 510
                    mt_enc = self.tokenizer(mt_texts, padding=True, truncation=True,
                                           max_length=seg_max_len,
                                           return_tensors="pt")
                    seg_enc = self.tokenizer(seg_texts, padding=True, truncation=True,
                                             max_length=seg_max_len,
                                             return_tensors="pt")
                    if seg2_texts is not None:
                        seg2_enc = self.tokenizer(seg2_texts, padding=True, truncation=True,
                                                  max_length=seg_max_len,
                                                  return_tensors="pt")
                    else:
                        seg2_enc = None

                    batch_size = len(mt_texts)
                    all_ids = []

                    for j in range(batch_size):
                        # Get real token count (including CLS and SEP)
                        mt_len = mt_enc["attention_mask"][j].sum().item()
                        seg_len = seg_enc["attention_mask"][j].sum().item()

                        # Extract tokens, then strip CLS and SEP to get content only
                        # (matches comet: new_sequence[1:-1])
                        mt_ids = mt_enc["input_ids"][j][:mt_len].tolist()
                        seg_ids = seg_enc["input_ids"][j][:seg_len].tolist()
                        mt_content = mt_ids[1:-1]  # strip CLS and final SEP
                        seg_content = seg_ids[1:-1]

                        if seg2_enc is not None:
                            seg2_len = seg2_enc["attention_mask"][j].sum().item()
                            seg2_ids = seg2_enc["input_ids"][j][:seg2_len].tolist()
                            seg2_content = seg2_ids[1:-1]

                        # Build sequence manually (build_inputs_with_special_tokens not available on XLMRobertaTokenizer)
                        # For XLMR: [CLS] + content + [SEP][SEP] + content + [SEP]
                        # Two-step for 3 inputs: first pair then concatenate with third
                        if seg2_enc is not None:
                            # 3-input: two-step concatenation
                            # Step 1: [CLS] + mt + [SEP][SEP] + seg + [SEP]
                            seq1 = [cls_id] + mt_content + [sep_id, sep_id] + seg_content + [sep_id]
                            # Step 2: strip CLS/SEP from pair1, add seg2 with [SEP][SEP] + seg2 + [SEP]
                            seq = seq1[:-1] + [sep_id, sep_id] + seg2_content + [sep_id]
                        else:
                            # 2-input: [CLS] + mt + [SEP][SEP] + seg + [SEP]
                            seq = [cls_id] + mt_content + [sep_id, sep_id] + seg_content + [sep_id]

                        # Truncate to self.max_positions (512), matching comet's concat_sequences.
                        # The comet library truncates after concatenation: new_sequence[:self.max_positions]
                        # This preserves more content than pre-truncating at 505/507.
                        if len(seq) > self.max_positions:
                            seq = seq[:self.max_positions]

                        all_ids.append(seq)

                    # Pad to same length
                    max_len_batch = max(len(s) for s in all_ids)
                    result_ids = []
                    result_masks = []
                    for seq in all_ids:
                        pad_len = max_len_batch - len(seq)
                        result_ids.append(seq + [pad_id] * pad_len)
                        result_masks.append([1] * len(seq) + [0] * pad_len)

                    return {
                        "input_ids": torch.tensor(result_ids, dtype=torch.long, device=self.device),
                        "attention_mask": torch.tensor(result_masks, dtype=torch.long, device=self.device),
                    }

                # Build three concatenated inputs
                enc_mt_src = build_concat_inputs_batch(mt_texts, src_texts, None)
                enc_mt_ref = build_concat_inputs_batch(mt_texts, ref_texts, None)
                enc_full = build_concat_inputs_batch(mt_texts, src_texts, ref_texts)

                def encode_and_score(enc_input, pool="cls"):
                    try:
                        outputs = self.encoder(**enc_input, output_hidden_states=True)
                    except Exception as e:
                        raise RuntimeError(f"Encoder forward failed: {e}") from e
                    if hasattr(outputs, 'intermediate_hidden_states') and outputs.intermediate_hidden_states is not None:
                        layers = outputs.intermediate_hidden_states
                    elif hasattr(outputs, 'hidden_states') and outputs.hidden_states is not None:
                        layers = outputs.hidden_states
                    else:
                        layers = [outputs.last_hidden_state]
                    try:
                        emb = self.layer_attn(list(layers), enc_input["attention_mask"])
                    except Exception as e:
                        raise RuntimeError(f"Layer attention failed: {e}") from e
                    try:
                        if pool == "cls":
                            pooled = emb[:, 0, :]
                        elif pool == "avg":
                            # Average pooling over all non-padding tokens
                            mask = enc_input["attention_mask"].unsqueeze(-1).float()
                            pooled = (emb * mask).sum(1) / mask.sum(1).clamp(min=1)
                        elif pool == "avgsep":
                            # Average pooling over all non-padding tokens (same as avg for our case)
                            mask = enc_input["attention_mask"].unsqueeze(-1).float()
                            pooled = (emb * mask).sum(1) / mask.sum(1).clamp(min=1)
                        result = self.head(pooled).squeeze(-1)
                    except Exception as e:
                        raise RuntimeError(f"Head forward failed: {e}") from e
                    return result

                # Score each input and mean (matching comet library: loss = sum, but predict = mean of 3 scores)
                # Use avg pooling matching the checkpoint's pool setting
                s1 = encode_and_score(enc_mt_src, pool=self.pool)
                s2 = encode_and_score(enc_mt_ref, pool=self.pool)
                s3 = encode_and_score(enc_full, pool=self.pool)
                batch_scores = (s1 + s2 + s3) / 3

                all_scores.extend(batch_scores.cpu().numpy().tolist())

                if i == 0:
                    scores_np = batch_scores.cpu().numpy()
                    print(f"    Debug: s1={[f'{x:.3f}' for x in s1.cpu().numpy()[:3]]}, "
                          f"s2={[f'{x:.3f}' for x in s2.cpu().numpy()[:3]]}, "
                          f"s3={[f'{x:.3f}' for x in s3.cpu().numpy()[:3]]}")
                    print(f"    Debug: combined={[f'{x:.3f}' for x in scores_np[:5]]}, "
                          f"mean={scores_np.mean():.4f}, std={scores_np.std():.4f}")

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
