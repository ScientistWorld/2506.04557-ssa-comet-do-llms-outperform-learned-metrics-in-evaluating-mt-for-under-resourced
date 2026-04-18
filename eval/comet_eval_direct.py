#!/usr/bin/env python3
"""
SSA-COMET evaluation using direct transformers + torch.load.
Bypasses the comet library entirely to avoid timeout/memory issues.
"""
import sys, json, os, time, numpy as np
from scipy.stats import spearmanr, pearsonr
from dataclasses import dataclass
from typing import List, Dict, Optional, Tuple
import torch.nn as nn
try:
    from entmax import Sparsemax as _Sparsemax
    _SPARSEMAX_AVAILABLE = True
except ImportError:
    _SPARSEMAX_AVAILABLE = False

sys.path.insert(0, '/home/user')
os.environ['HF_HOME'] = '/home/user/shared/hf_cache'
os.environ['TRANSFORMERS_CACHE'] = '/home/user/shared/hf_cache'
os.environ['COMET_CACHE_DIR'] = '/home/user/shared/hf_cache'

from eval.data_loader import load_ssa_mte_test
from eval.baseline_metrics import compute_bleu, compute_chrf

LPS = ["eng-amh", "eng-hau", "eng-kik", "eng-kin", "eng-luo",
       "eng-twi", "eng-yor", "fra-ewe", "fra-wol", "por-vmw", "por-nya"]

FINAL_FILE = "/home/user/scoring/scores.json"
CKPT_PATH = "/home/user/checkpoints/ssa_comet_mtl/checkpoints/model.ckpt"
ENCODER_PATH = "/home/user/checkpoints/afro_xlmr"


def build_final_scores(all_results):
    scores = {"experiments": {"ssa_mte_mte": {"results": {}}}}
    completed_lps = [lp for lp in LPS if lp in all_results]
    if not completed_lps:
        return {"experiments": {"ssa_mte_mte": {"results": {}}}}, 0.0

    spear_list = [all_results[lp]["spearman_r"] for lp in completed_lps]
    pear_list = [all_results[lp]["pearson_r"] for lp in completed_lps]
    bleu_list = [all_results[lp]["bleu_spearman"] for lp in completed_lps]
    chrf_list = [all_results[lp]["chrf_spearman"] for lp in completed_lps]

    avg_spear = float(np.mean(spear_list))
    avg_pear = float(np.mean(pear_list))
    avg_bleu = float(np.mean(bleu_list))
    avg_chrf = float(np.mean(chrf_list))
    avg_bleu_pear = float(np.mean([all_results[lp]["bleu_pearson"] for lp in completed_lps]))
    avg_chrf_pear = float(np.mean([all_results[lp]["chrf_pearson"] for lp in completed_lps]))

    scores["experiments"]["ssa_mte_mte"]["results"]["ssa_comet_mtl"] = {
        "type": "proposed",
        "spearman_r": avg_spear,
        "pearson_r": avg_pear,
    }
    scores["experiments"]["ssa_mte_mte"]["results"]["bleu"] = {
        "type": "baseline",
        "spearman_r": avg_bleu,
        "pearson_r": avg_bleu_pear,
    }
    scores["experiments"]["ssa_mte_mte"]["results"]["chrf++"] = {
        "type": "baseline",
        "spearman_r": avg_chrf,
        "pearson_r": avg_chrf_pear,
    }
    return scores, avg_spear


class DirectSSACOMET:
    """Direct SSA-COMET-MTL evaluation without comet library overhead."""

    def __init__(self, ckpt_path: str, encoder_path: str, device: str = "cuda"):
        import torch
        from transformers import AutoTokenizer, AutoModel, AutoConfig

        self.device = device

        print(f"Loading tokenizer from {encoder_path}...")
        self.tokenizer = AutoTokenizer.from_pretrained(
            encoder_path, local_files_only=True, trust_remote_code=True, use_fast=True
        )

        print("Pre-warming GPFS...")
        t0 = time.time()
        with open(ckpt_path, 'rb') as f:
            total = 0
            while f.read(100 * 1024 * 1024):
                total += 1
        print(f"  GPFS pre-warm: {total*100}MB in {time.time()-t0:.1f}s")

        print("Loading checkpoint...")
        t0 = time.time()
        sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if isinstance(sd, dict):
            state_dict = sd.get("state_dict", sd)
            hparams = sd.get("hyper_parameters", sd.get("hparams", {}))
        else:
            state_dict = sd
            hparams = {}
        print(f"  Checkpoint loaded in {time.time()-t0:.1f}s")
        print(f"  Checkpoint keys: {len(state_dict)}")

        # Load encoder config
        config = AutoConfig.from_pretrained(encoder_path, local_files_only=True)
        config.output_hidden_states = True

        print(f"Loading encoder from {encoder_path}...")
        t0 = time.time()
        self.encoder = AutoModel.from_pretrained(
            encoder_path, local_files_only=True, trust_remote_code=True, config=config
        )
        self.encoder.to(device)
        self.encoder.eval()
        print(f"  Encoder loaded in {time.time()-t0:.1f}s ({type(self.encoder).__name__})")
        print(f"  Hidden size: {self.encoder.config.hidden_size}, Layers: {self.encoder.config.num_hidden_layers}")

        # Build layerwise attention
        num_layers = self.encoder.config.num_hidden_layers + 1
        layer_transformation = hparams.get("layer_transformation", "sparsemax")
        layer_norm = hparams.get("layer_norm", False)

        import re
        layer_weights = [0.0] * num_layers
        for k, v in state_dict.items():
            if "layerwise_attention.scalar_parameters" in k:
                m = re.search(r"layerwise_attention\.scalar_parameters\.(\d+)", k)
                if m:
                    layer_weights[int(m.group(1))] = v.item() if hasattr(v, 'item') else float(v)

        self.layer_attn = LayerwiseAttention(
            num_layers=num_layers,
            layer_norm=layer_norm,
            layer_weights=layer_weights,
            layer_transformation=layer_transformation,
            device=device
        )

        # Load layer attention weights
        attn_sd = {}
        for k, v in state_dict.items():
            if "layerwise_attention" in k:
                stripped = k.replace("layerwise_attention.", "")
                attn_sd[stripped] = v
        missing_la, _ = self.layer_attn.load_state_dict(attn_sd, strict=False)
        self.layer_attn.to(device)
        self.layer_attn.eval()

        # Build head
        hidden_sizes = hparams.get("hidden_sizes", [3072, 1024])
        dropout = hparams.get("dropout", 0.1)
        activations = hparams.get("activations", "Tanh")
        self.head = CometHead(
            in_dim=self.encoder.config.hidden_size,
            hidden_sizes=hidden_sizes,
            activations=activations,
            dropout=dropout,
            device=device
        )

        head_sd = {}
        for k, v in state_dict.items():
            if k.startswith("estimator."):
                kk = k[10:]  # "estimator.ff.0.weight" -> "ff.0.weight"
                # Strip "ff." prefix too since nn.Sequential uses "0.weight", "0.bias", etc.
                if kk.startswith("ff."):
                    kk = kk[3:]  # "ff.0.weight" -> "0.weight"
                head_sd[kk] = v
        missing_h, _ = self.head.load_state_dict(head_sd, strict=False)
        self.head.to(device)
        self.head.eval()

        self.pool = hparams.get("pool", "avg")
        print(f"  Pool: {self.pool}")

        # Print diagnostics
        weights = torch.cat([p.detach().cpu() for p in self.layer_attn.scalar_parameters]).numpy()
        print(f"  Layer weights (first 5): {weights[:5].tolist()}")
        print(f"  Layer weights non-zero: {np.count_nonzero(weights)}")

    def predict_batch(self, samples: List[Dict], batch_size: int = 8) -> np.ndarray:
        import torch

        all_scores = []

        with torch.no_grad():
            for i in range(0, len(samples), batch_size):
                batch = samples[i:i + batch_size]
                n = len(batch)

                # Build 3 inputs: (mt, src), (mt, ref), (mt, src, ref)
                mt_texts = [s["mt"] for s in batch]
                src_texts = [s["src"] for s in batch]
                ref_texts = [s["ref"] for s in batch]

                inputs = []

                # Input 1: mt + src
                enc1 = self._build_concat_input(mt_texts, src_texts, None)
                inputs.append(enc1)

                # Input 2: mt + ref
                enc2 = self._build_concat_input(mt_texts, ref_texts, None)
                inputs.append(enc2)

                # Input 3: mt + src + ref
                enc3 = self._build_concat_input(mt_texts, src_texts, ref_texts)
                inputs.append(enc3)

                # Score each input
                s1 = self._score_input(inputs[0])
                s2 = self._score_input(inputs[1])
                s3 = self._score_input(inputs[2])
                batch_scores = (s1 + s2 + s3) / 3
                all_scores.extend(batch_scores.cpu().numpy().tolist())

                if i == 0:
                    print(f"    Debug: s1={[f'{x:.3f}' for x in s1.cpu().numpy()[:3]]}")
                    print(f"    Debug: s2={[f'{x:.3f}' for x in s2.cpu().numpy()[:3]]}")
                    print(f"    Debug: s3={[f'{x:.3f}' for x in s3.cpu().numpy()[:3]]}")
                    print(f"    Debug: combined={[f'{x:.3f}' for x in batch_scores.cpu().numpy()[:5]]}")
                    print(f"    Debug: enc1 seq_lens={[enc1['attention_mask'][j].sum().item() for j in range(min(3, n))]}")
                    print(f"    Debug: enc2 seq_lens={[enc2['attention_mask'][j].sum().item() for j in range(min(3, n))]}")
                    print(f"    Debug: enc3 seq_lens={[enc3['attention_mask'][j].sum().item() for j in range(min(3, n))]}")

        return np.array(all_scores)

    def _score_input(self, enc_input):
        import torch
        outputs = self.encoder(**enc_input, output_hidden_states=True)
        if hasattr(outputs, 'intermediate_hidden_states'):
            layers = outputs.intermediate_hidden_states
        elif hasattr(outputs, 'hidden_states') and outputs.hidden_states is not None:
            layers = outputs.hidden_states
        else:
            layers = [outputs.last_hidden_state]

        emb = self.layer_attn(list(layers), enc_input["attention_mask"])

        if self.pool == "cls":
            pooled = emb[:, 0, :]
        else:
            mask = enc_input["attention_mask"].unsqueeze(-1).float()
            pooled = (emb * mask).sum(1) / mask.sum(1).clamp(min=1)

        return self.head(pooled)

    def _build_concat_input(self, mt_texts, seg_texts, seg2_texts):
        import torch

        sep_id = self.tokenizer.sep_token_id
        pad_id = self.tokenizer.pad_token_id
        cls_id = self.tokenizer.cls_token_id

        # Tokenize each segment with max_length=510, add_special_tokens=True
        # This produces: [CLS] + content_ids + [SEP]
        enc_mt = self.tokenizer(
            mt_texts, padding=True, truncation=True, max_length=510, add_special_tokens=True
        )
        enc_seg = self.tokenizer(
            seg_texts, padding=True, truncation=True, max_length=510, add_special_tokens=True
        )

        batch_size = len(mt_texts)
        all_ids = []
        all_mask = []

        if seg2_texts is not None:
            enc_seg2 = self.tokenizer(
                seg2_texts, padding=True, truncation=True, max_length=510, add_special_tokens=True
            )
            for i in range(batch_size):
                # concat_sequences strips [CLS] and [SEP] from each input with [1:-1]
                # then calls build_inputs_with_special_tokens(sequence[1:-1], new_segment[1:-1])
                # For XLM-R, build_inputs_with_special_tokens adds [CLS] + seq1 + [SEP][SEP] + seq2 + [SEP]
                mt_stripped = enc_mt["input_ids"][i][1:-1]   # strip [CLS] and [SEP]
                src_stripped = enc_seg["input_ids"][i][1:-1]
                ref_stripped = enc_seg2["input_ids"][i][1:-1]
                # First concatenation: mt + src
                pair1 = [cls_id] + mt_stripped + [sep_id, sep_id] + src_stripped + [sep_id]
                # Second concatenation: pair1[1:-1] + ref
                combined = [cls_id] + pair1[1:-1] + [sep_id, sep_id] + ref_stripped + [sep_id]
                if len(combined) > 512:
                    combined = combined[:512]
                length = len(combined)
                pad_len = 512 - length
                all_ids.append(combined + [pad_id] * pad_len)
                all_mask.append([1] * length + [0] * pad_len)
        else:
            for i in range(batch_size):
                mt_stripped = enc_mt["input_ids"][i][1:-1]
                seg_stripped = enc_seg["input_ids"][i][1:-1]
                # build_inputs_with_special_tokens: [CLS] + mt + [SEP][SEP] + seg + [SEP]
                combined = [cls_id] + mt_stripped + [sep_id, sep_id] + seg_stripped + [sep_id]
                if len(combined) > 512:
                    combined = combined[:512]
                length = len(combined)
                pad_len = 512 - length
                all_ids.append(combined + [pad_id] * pad_len)
                all_mask.append([1] * length + [0] * pad_len)

        return {
            "input_ids": torch.tensor(all_ids, dtype=torch.long).to(self.device),
            "attention_mask": torch.tensor(all_mask, dtype=torch.long).to(self.device),
        }


class LayerwiseAttention(nn.Module):
    def __init__(self, num_layers, layer_norm, layer_weights, layer_transformation, device):
        super().__init__()
        import torch
        import torch.nn as nn
        self.num_layers = num_layers
        self.layer_norm = layer_norm
        self.device = device

        if layer_transformation == "sparsemax":
            self.transform_fn = self._sparsemax
        else:
            self.transform_fn = lambda w, d: torch.softmax(w, dim=d)

        self.scalar_parameters = nn.ParameterList([
            nn.Parameter(torch.tensor([layer_weights[i]], dtype=torch.float32), requires_grad=False)
            for i in range(num_layers)
        ])
        self.gamma = nn.Parameter(torch.tensor([1.0], dtype=torch.float32), requires_grad=False)

    def _sparsemax(self, X, dim=-1):
        # Use entmax Sparsemax (alpha=2 entmax)
        if _SPARSEMAX_AVAILABLE:
            sparsemax_fn = _Sparsemax(dim=dim)
            return sparsemax_fn(X)
        # Fallback: softmax-based approximation
        return torch.softmax(X, dim=dim)

    def _layer_norm(self, tensor, mask):
        import torch
        broadcast_mask = mask.unsqueeze(-1)
        tensor_masked = tensor * broadcast_mask
        batch_size, seq_len, input_dim = tensor.size()
        mask_float = mask.float()
        num_elements = mask_float.sum(1) * input_dim
        mean = tensor_masked.view(batch_size, -1).sum(1) / num_elements.clamp(min=1.0)
        mean = mean.unsqueeze(-1).unsqueeze(-1)
        variance = (((tensor_masked - mean) * broadcast_mask) ** 2).view(batch_size, -1).sum(1)
        variance = variance / num_elements.clamp(min=1e-12)
        variance = variance.unsqueeze(-1).unsqueeze(-1)
        normalized = (tensor - mean) / (variance + 1e-12).sqrt()
        return normalized

    def forward(self, tensors, mask):
        import torch
        if len(tensors) != self.num_layers:
            raise ValueError(f"Expected {self.num_layers} tensors, got {len(tensors)}")

        weights = torch.cat([p for p in self.scalar_parameters])
        normed_weights = self.transform_fn(weights, dim=0)

        pieces = []
        for weight, tensor in zip(torch.split(normed_weights, 1), tensors):
            if self.layer_norm:
                pieces.append(weight * self._layer_norm(tensor, mask))
            else:
                pieces.append(weight * tensor)
        return self.gamma * sum(pieces)


class CometHead(nn.Module):
    def __init__(self, in_dim, hidden_sizes, activations, dropout, device):
        super().__init__()
        self.device = device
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
        self.to(device)

    def forward(self, x):
        return self.ff(x).squeeze(-1)


def main():
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        gpu_name = torch.cuda.get_device_name(0)
        gpu_mem = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"GPU: {gpu_name} ({gpu_mem:.1f} GB)")
    else:
        print("WARNING: CUDA not available, using CPU")

    model = DirectSSACOMET(CKPT_PATH, ENCODER_PATH, device)

    all_results = {}
    for lp in LPS:
        print(f"\n=== {lp} ===")
        try:
            test_data = load_ssa_mte_test(lp)
        except Exception as e:
            print(f"  ERROR loading data: {e}")
            continue
        n = len(test_data)
        print(f"  {n} samples")

        t0 = time.time()
        comet_data = [{"src": d["src"], "mt": d["mt"], "ref": d["ref"]} for d in test_data]
        comet_scores = model.predict_batch(comet_data, batch_size=8)
        elapsed = time.time() - t0

        human_scores = np.array([d['z_score'] for d in test_data])
        spear = spearmanr(comet_scores, human_scores)[0]
        pear = pearsonr(comet_scores, human_scores)[0]
        print(f"  SSA-COMET: Spearman={spear:.3f}, Pearson={pear:.3f} (inference: {elapsed:.1f}s)")
        print(f"  Scores: mean={comet_scores.mean():.3f}, std={comet_scores.std():.3f}")

        bleu_scores = np.array([compute_bleu(d['mt'], d['ref']) for d in test_data])
        chrf_scores = np.array([compute_chrf(d['mt'], d['ref']) for d in test_data])
        bleu_spear = spearmanr(bleu_scores, human_scores)[0]
        bleu_pear = pearsonr(bleu_scores, human_scores)[0]
        chrf_spear = spearmanr(chrf_scores, human_scores)[0]
        chrf_pear = pearsonr(chrf_scores, human_scores)[0]
        print(f"  BLEU:    Spearman={bleu_spear:.3f}")
        print(f"  ChrF++:  Spearman={chrf_spear:.3f}")

        all_results[lp] = {
            "spearman_r": float(spear),
            "pearson_r": float(pear),
            "bleu_spearman": float(bleu_spear),
            "bleu_pearson": float(bleu_pear),
            "chrf_spearman": float(chrf_spear),
            "chrf_pearson": float(chrf_pear),
            "n_samples": n,
        }

        scores_out, avg_spear = build_final_scores(all_results)
        with open(FINAL_FILE, 'w') as f:
            json.dump(scores_out, f, indent=2)
        print(f"  [Progress: {len(all_results)}/{len(LPS)} LPs, avg Spearman={avg_spear:.3f}]")

    print("\n" + "="*60)
    print("FINAL RESULTS")
    print("="*60)
    scores_out, avg_spear = build_final_scores(all_results)
    print(f"\nAvg Spearman: {avg_spear:.3f}")
    print(f"Paper target: 0.639")
    print(f"\nResults written to {FINAL_FILE}")


if __name__ == "__main__":
    main()