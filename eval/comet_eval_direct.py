#!/usr/bin/env python3
"""
SSA-COMET evaluation: reimplementation of XLMREncoder prepare_sample + concat_sequences
without importing from comet library (which has broken dependencies).
Replicates exact tokenization behavior from comet.encoders.xlmr.
"""
import sys, json, os, time, numpy as np
from scipy.stats import spearmanr, pearsonr
from typing import List, Dict
import torch
import torch.nn as nn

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


class XLMRTokenizerWrapper:
    """
    Replicates comet.encoders.xlmr.XLMREncoder tokenization:
    - size_separator = 2 (XLM-R uses </s></s> between segments)
    - max_positions = config.max_position_embeddings - 2 = 512
    - prepare_sample: tokenizer() with max_length=max_positions-2=510, add_special_tokens=True
    - concat_sequences: strips [CLS] and [SEP] from each input, calls build_inputs_with_special_tokens
    """

    def __init__(self, encoder_path: str, device: str = "cuda"):
        from transformers import AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(
            encoder_path, local_files_only=True, trust_remote_code=True
        )
        self.device = device
        # XLM-R uses 2 separator tokens between segments (</s></s>)
        self.size_separator = 2
        # max_positions = 512, so segments tokenized with max_length=510
        self.max_positions = self.tokenizer.model_max_length
        print(f"  Tokenizer: {type(self.tokenizer).__name__}")
        print(f"  Size separator: {self.size_separator}")
        print(f"  Max positions: {self.max_positions}")

    def prepare_sample(self, sample: List[str]) -> Dict:
        """
        Replicates comet.encoders.base.Encoder.prepare_sample().
        Tokenizes with add_special_tokens=True, truncation=True,
        max_length=max_positions-2=510.
        """
        tokenized = self.tokenizer(
            sample,
            padding=True,
            truncation=True,
            max_length=self.max_positions - 2,
            return_tensors="pt",
        )
        return tokenized

    def concat_sequences(self, inputs: List[Dict]) -> Dict:
        """
        Replicates comet.encoders.base.Encoder.concat_sequences().
        For XLMR, size_separator=2 means build_inputs_with_special_tokens
        adds: [CLS] + seq1 + [SEP][SEP] + seq2 + [SEP]
        Two-step for 3 inputs: [CLS] + (pair1)[1:-1] + [SEP][SEP] + seq3 + [SEP]
        """
        # Remove padding before concatenation
        concat_input_ids = []
        for encoder_input in inputs:
            input_ids = encoder_input["input_ids"]
            input_ids = [
                x.masked_select(x.ne(self.tokenizer.pad_token_id)).tolist()
                for x in input_ids.unbind(dim=0)
            ]
            concat_input_ids.append(input_ids)

        batch_size = len(concat_input_ids[0])
        batch = []
        lengths = []

        for i in range(batch_size):
            # Exclude [CLS] and [SEP] before build_inputs_with_special_tokens
            lengths_tuple = tuple(len(x[i][1:-1]) for x in concat_input_ids)
            special_tokens = 1 + len(inputs) * self.size_separator

            # First sequence: strip [CLS] and [SEP]
            new_sequence = concat_input_ids[0][i]

            # Concatenate subsequent inputs
            for j in range(1, len(inputs)):
                new_sequence = self.tokenizer.build_inputs_with_special_tokens(
                    new_sequence[1:-1], concat_input_ids[j][i][1:-1]
                )

            # Truncate to max_positions
            if sum(lengths_tuple) > self.max_positions - special_tokens:
                new_sequence = new_sequence[: self.max_positions]

            batch.append(new_sequence)
            lengths.append(len(new_sequence))

        max_len = max(lengths)

        # Pad all sequences
        padded = []
        attention_masks = []
        for seq in batch:
            pad_len = max_len - len(seq)
            padded_seq = seq + [self.tokenizer.pad_token_id] * pad_len
            padded.append(padded_seq)
            attention_masks.append([1] * len(seq) + [0] * pad_len)

        return {
            "input_ids": torch.tensor(padded, dtype=torch.long),
            "attention_mask": torch.tensor(attention_masks, dtype=torch.long),
        }

    def _build_input(self, mt_texts: List[str], seg_texts: List[str], seg2_texts: List[str] = None) -> Dict:
        """Build concatenated input using comet's prepare_sample + concat_sequences."""
        prep_mt = self.prepare_sample(mt_texts)
        prep_seg = self.prepare_sample(seg_texts)

        if seg2_texts is not None:
            prep_seg2 = self.prepare_sample(seg2_texts)
            combined = self.concat_sequences([prep_mt, prep_seg, prep_seg2])
        else:
            combined = self.concat_sequences([prep_mt, prep_seg])

        return {
            "input_ids": combined["input_ids"].to(self.device),
            "attention_mask": combined["attention_mask"].long().to(self.device),
        }


class DirectSSACOMET:
    """Direct SSA-COMET-MTL evaluation without comet library."""

    def __init__(self, ckpt_path: str, encoder_path: str, device: str = "cuda"):
        from transformers import AutoModel, AutoConfig

        self.device = device

        # Load tokenizer wrapper for correct tokenization
        print("Loading tokenizer wrapper...")
        self.tokenizer_wrapper = XLMRTokenizerWrapper(encoder_path, device)

        # Pre-warm GPFS for checkpoint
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

        attn_sd = {}
        for k, v in state_dict.items():
            if "layerwise_attention" in k:
                stripped = k.replace("layerwise_attention.", "")
                attn_sd[stripped] = v
        missing_la, _ = self.layer_attn.load_state_dict(attn_sd, strict=False)
        self.layer_attn.to(device)
        self.layer_attn.eval()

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
                kk = k[10:]  # strip "estimator." -> "ff.0.weight"
                if kk.startswith("ff."):
                    kk = kk[3:]  # strip "ff." -> "0.weight"
                head_sd[kk] = v
        missing_h, _ = self.head.load_state_dict(head_sd, strict=False)
        if missing_h:
            # Try alternative: keep the "ff." prefix (checkpoint key matches Module key)
            head_sd2 = {}
            for k, v in state_dict.items():
                if k.startswith("estimator."):
                    head_sd2[k[10:]] = v
            missing_h2, _ = self.head.load_state_dict(head_sd2, strict=False)
            print(f"  Alt head mapping missing: {missing_h2}")
        self.head.to(device)
        self.head.eval()

        self.pool = hparams.get("pool", "avg")
        print(f"  Pool: {self.pool}")
        print(f"  Missing layer attn keys: {missing_la}")
        print(f"  Missing head keys: {missing_h}")

        weights = torch.cat([p.detach().cpu() for p in self.layer_attn.scalar_parameters]).numpy()
        print(f"  Layer weights (first 5): {weights[:5].tolist()}")

    def predict_batch(self, samples: List[Dict], batch_size: int = 8) -> np.ndarray:
        all_scores = []

        with torch.no_grad():
            for i in range(0, len(samples), batch_size):
                batch = samples[i:i + batch_size]
                n = len(batch)

                mt_texts = [s["mt"] for s in batch]
                src_texts = [s["src"] for s in batch]
                ref_texts = [s["ref"] for s in batch]

                # Input 1: mt + src
                enc1 = self.tokenizer_wrapper._build_input(mt_texts, src_texts, None)
                # Input 2: mt + ref
                enc2 = self.tokenizer_wrapper._build_input(mt_texts, ref_texts, None)
                # Input 3: mt + src + ref
                enc3 = self.tokenizer_wrapper._build_input(mt_texts, src_texts, ref_texts)

                s1 = self._score_input(enc1)
                s2 = self._score_input(enc2)
                s3 = self._score_input(enc3)
                batch_scores = (s1 + s2 + s3) / 3
                all_scores.extend(batch_scores.cpu().numpy().tolist())

                if i == 0:
                    print(f"    Debug: s1={[f'{x:.3f}' for x in s1.cpu().numpy()[:3]]}")
                    print(f"    Debug: s2={[f'{x:.3f}' for x in s2.cpu().numpy()[:3]]}")
                    print(f"    Debug: s3={[f'{x:.3f}' for x in s3.cpu().numpy()[:3]]}")
                    print(f"    Debug: combined={[f'{x:.3f}' for x in batch_scores.cpu().numpy()[:5]]}")
                    seq_lens = [enc1["attention_mask"][j].sum().item() for j in range(min(3, n))]
                    print(f"    Debug: enc1 seq_lens={seq_lens}")

        return np.array(all_scores)

    def _score_input(self, enc_input):
        outputs = self.encoder(**enc_input, output_hidden_states=True)
        if hasattr(outputs, 'hidden_states') and outputs.hidden_states is not None:
            layers = list(outputs.hidden_states)
        else:
            layers = [outputs.last_hidden_state]

        emb = self.layer_attn(layers, enc_input["attention_mask"])

        if self.pool == "cls":
            pooled = emb[:, 0, :]
        else:
            mask = enc_input["attention_mask"].unsqueeze(-1).float()
            pooled = (emb * mask).sum(1) / mask.sum(1).clamp(min=1)

        return self.head(pooled)


class LayerwiseAttention(nn.Module):
    def __init__(self, num_layers, layer_norm, layer_weights, layer_transformation, device):
        super().__init__()
        self.num_layers = num_layers
        self.layer_norm = layer_norm
        self.device = device

        try:
            from entmax import Sparsemax as _Sparsemax
            self._sparsemax_cls = _Sparsemax
            self._sparsemax_available = True
        except ImportError:
            self._sparsemax_cls = None
            self._sparsemax_available = False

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
        if self._sparsemax_available:
            sparsemax_fn = self._sparsemax_cls(dim=dim)
            return sparsemax_fn(X)
        return torch.softmax(X, dim=dim)

    def _layer_norm(self, tensor, mask):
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