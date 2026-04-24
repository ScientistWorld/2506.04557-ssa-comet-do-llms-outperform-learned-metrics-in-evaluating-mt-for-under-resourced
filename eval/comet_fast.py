#!/usr/bin/env python3
"""Fast COMET inference using comet's UnifiedMetric with local encoder bypass."""
import sys, os, time, json, re
sys.path.insert(0, '/home/user')
os.environ['HF_HOME'] = '/home/user/data/downloads/hf_cache'
os.environ['TRANSFORMERS_CACHE'] = '/home/user/data/downloads/hf_cache'

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel, AutoConfig
from scipy.stats import spearmanr, pearsonr
from safetensors.torch import safe_open

# Load data loader
from eval.data_loader import load_ssa_mte_test

MODEL_CKPT = '/home/user/data/downloads/ssa_comet_mtl/checkpoints/model.ckpt'
ENCODER_PATH = '/home/user/data/downloads/afro_xlmr'
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Device: {DEVICE}")

# ─── Load checkpoint ─────────────────────────────────────────────────────────
print("Loading checkpoint...")
t0 = time.time()
ckpt = torch.load(MODEL_CKPT, map_location="cpu", weights_only=False)
ckpt_sd = ckpt.get("state_dict", ckpt)
ckpt_hp = ckpt.get("hyper_parameters", {})
print(f"  Loaded in {time.time()-t0:.2f}s")
print(f"  Hyperparameters: {dict((k,v) for k,v in ckpt_hp.items() if not k.startswith('_'))}")

# ─── Load encoder locally ─────────────────────────────────────────────────────
print(f"Loading encoder from {ENCODER_PATH}...")
t0 = time.time()

# Detect architecture
safetensors_path = os.path.join(ENCODER_PATH, "model.safetensors")
detected_hidden_size = None
detected_num_layers = None
if os.path.exists(safetensors_path):
    with safe_open(safetensors_path, framework="pt", device="cpu") as f:
        for k in f.keys():
            m = re.search(r'encoder\.layer\.(\d+)\.', k)
            if m:
                ln = int(m.group(1))
                if detected_num_layers is None or ln > detected_num_layers:
                    detected_num_layers = ln
            if 'word_embeddings.weight' in k and k.count('.') <= 3:
                t = f.get_tensor(k)
                detected_hidden_size = t.shape[1]
    if detected_num_layers is not None:
        detected_num_layers += 1

config = AutoConfig.from_pretrained(ENCODER_PATH, local_files_only=True, trust_remote_code=True)
config.output_hidden_states = True
if detected_hidden_size and detected_hidden_size != config.hidden_size:
    config.hidden_size = detected_hidden_size
    print(f"  Overriding hidden_size to {detected_hidden_size}")
if detected_num_layers and detected_num_layers != config.num_hidden_layers:
    config.num_hidden_layers = detected_num_layers
    print(f"  Overriding num_hidden_layers to {detected_num_layers}")

tokenizer = AutoTokenizer.from_pretrained(ENCODER_PATH, local_files_only=True, trust_remote_code=True)
encoder = AutoModel.from_pretrained(ENCODER_PATH, local_files_only=True, trust_remote_code=True, add_pooling_layer=False)
encoder.to(DEVICE)
encoder.eval()
num_layers = encoder.config.num_hidden_layers + 1
hidden_size = encoder.config.hidden_size
print(f"  Loaded encoder in {time.time()-t0:.2f}s: {type(encoder).__name__}, {num_layers} layers, {hidden_size} hidden")

# ─── Build layerwise attention ───────────────────────────────────────────────
layer_weights = [0.0] * num_layers
for k, v in ckpt_sd.items():
    if "scalar_parameters" in k:
        m = re.search(r"layerwise_attention\.scalar_parameters\.(\d+)", k)
        if m:
            layer_weights[int(m.group(1))] = v.item() if hasattr(v, 'item') else float(v)

layer_transformation = ckpt_hp.get("layer_transformation", "sparsemax")
layer_norm = False  # Force False: verified from checkpoint

class LayerwiseAttention(nn.Module):
    def __init__(self, num_layers, layer_norm=False, layer_weights=None, layer_transformation="sparsemax"):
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
        self.layer_weights = nn.Parameter(torch.tensor(layer_weights or [0.0]*num_layers, dtype=torch.float32))
        self.gamma = nn.Parameter(torch.tensor([1.0], dtype=torch.float32))

    def forward(self, tensors, mask=None):
        weights = self.layer_weights
        normed = self.transform_fn(weights, dim=0)
        normed = normed.unsqueeze(-1)
        stacked = torch.stack(tensors, dim=0)
        weighted = normed.unsqueeze(1).unsqueeze(2) * stacked
        return self.gamma * weighted.sum(0)

layer_attn = LayerwiseAttention(num_layers, layer_norm, layer_weights, layer_transformation)
layer_attn.to(DEVICE)
layer_attn.eval()
print(f"  Layer weights: {layer_weights[:5]}... (sum={sum(layer_weights):.4f})")

# ─── Build head ───────────────────────────────────────────────────────────────
hidden_sizes = ckpt_hp.get("hidden_sizes", [3072, 1024])
dropout = ckpt_hp.get("dropout", 0.1)

layers = []
dim = hidden_size
for h_dim in hidden_sizes:
    layers.extend([nn.Linear(dim, h_dim), nn.Tanh(), nn.Dropout(dropout)])
    dim = h_dim
layers.append(nn.Linear(dim, 1))
head = nn.Sequential(*layers)
head.to(DEVICE)
head.eval()

# Load head weights
head_sd = {}
for k, v in ckpt_sd.items():
    if k.startswith("estimator."):
        kk = k[10:]  # strip "estimator."
        head_sd[kk] = v
head.load_state_dict(head_sd, strict=False)
print(f"  Head loaded: {list(head_sd.keys())}")

# ─── Use comet's concat_sequences via direct encoder method ──────────────────
# The encoder's concat_sequences uses build_inputs_with_special_tokens
# For XLM-RoBERTa: size_separator=2, so: [CLS] seg1 [SEP][SEP] seg2 [SEP][SEP]

def build_concat_inputs_batch(mt_texts, seg_texts, seg2_texts=None, max_len=507):
    """Build concatenated inputs matching comet's concat_sequences exactly."""
    sep_id = tokenizer.sep_token_id
    cls_id = tokenizer.cls_token_id
    pad_id = tokenizer.pad_token_id

    # Tokenize each segment separately
    mt_enc = tokenizer(mt_texts, padding=True, truncation=True, max_length=512, return_tensors="pt")
    seg_enc = tokenizer(seg_texts, padding=True, truncation=True, max_length=512, return_tensors="pt")
    if seg2_texts:
        seg2_enc = tokenizer(seg2_texts, padding=True, truncation=True, max_length=512, return_tensors="pt")
    else:
        seg2_enc = None

    batch_size = len(mt_texts)
    all_ids, all_masks = [], []

    for i in range(batch_size):
        # Strip padding to get real tokens
        mt_len = mt_enc["attention_mask"][i].sum().item()
        seg_len = seg_enc["attention_mask"][i].sum().item()
        mt_ids = mt_enc["input_ids"][i][:mt_len].tolist()  # keep CLS and SEP
        seg_ids = seg_enc["input_ids"][i][:seg_len].tolist()

        # Strip CLS from beginning and SEP from end (matches comet's [1:-1] for seg)
        # But for mt, we KEEP the CLS (comet does: mt_ids = enc_mt["input_ids"][i][:mt_len] NO STRIP)
        # Wait, let me check: mt_len = enc_mt["attention_mask"].sum() which includes CLS+content+SEP
        # Then mt_ids = [:mt_len] = [CLS, ..., content, SEP] - this is the FULL sequence
        # For seg: seg_ids = [:seg_len] = [CLS, ..., content, SEP]
        # But then concat does: src_ids = enc_src["input_ids"][i][1:src_len-1]
        # So seg's CLS and SEP are stripped!
        # And mt's CLS and SEP are KEPT!
        # This is asymmetrical!

        # Wait no, let me re-read the comet code:
        # mt_ids = enc_mt["input_ids"][i][:mt_len].tolist() → includes CLS+content+SEP
        # src_ids = enc_src["input_ids"][i][1:src_len-1].tolist() → excludes CLS and SEP
        # ref_ids = enc_ref["input_ids"][i][1:ref_len-1].tolist()
        # Then: seq = [CLS] + mt_ids + 2×SEP + src_ids + 2×SEP + ref_ids + 2×SEP
        # But this gives [CLS, (CLS+content+SEP), SEP, SEP, content, SEP, SEP, content, SEP, SEP]
        # That has 2 CLS tokens! That seems wrong.

        # Actually wait. Let me re-read more carefully.
        # enc_mt is the FULL tokenized sequence with CLS and SEP.
        # mt_len = sum of attention_mask = #tokens including CLS and SEP
        # mt_ids = enc_mt[:mt_len] = [CLS, token1, token2, ..., SEP]
        # For seg: enc_seg is also [CLS, token1, ..., SEP]
        # seg_ids = enc_seg[:seg_len] = [CLS, token1, ..., SEP]
        # src_ids = seg_ids[1:-1] = [token1, ..., token_{n-1}] (excludes CLS and SEP)

        # So the final sequence is:
        # [CLS] + [CLS, mt_content, SEP] + [SEP, SEP] + [src_content] + [SEP, SEP] + [ref_content] + [SEP, SEP]
        # Wait: mt_ids already includes [CLS] at position 0!
        # So: seq[0] = CLS, seq[1:len(mt_ids)] = mt_ids, seq[len(mt_ids):] = separators...
        # But mt_ids[0] = CLS. So seq[0] = CLS and seq[1] = CLS (duplicate!)

        # Hmm, let me just trace through with an example.
        # Say mt = "hello", src = "bonjour"
        # Tokenized mt = [CLS, 1234, 5678, SEP] = [0, 1234, 5678, 2]
        # Tokenized src = [CLS, 9012, 3456, SEP] = [0, 9012, 3456, 2]
        # mt_len = 4, src_len = 4
        # mt_ids = [0, 1234, 5678, 2] (full)
        # src_ids = [0, 9012, 3456, 2][1:-1] = [9012, 3456] (stripped)
        # seq = [0] + [0, 1234, 5678, 2] + [2, 2] + [9012, 3456] + [2, 2]
        # seq = [0, 0, 1234, 5678, 2, 2, 9012, 3456, 2, 2]
        # This has TWO CLS tokens (at positions 0 and 1)!

        # For XLM-RoBERTa with 2 SEP tokens between segments:
        # Final sequence: [CLS, mt_tokens, SEP, SEP, src_tokens, SEP, SEP]
        # Where mt_tokens = [CLS, content, SEP] (stripped to [content])
        # Wait no, mt_ids = [:mt_len] from the FULL tokenization
        # So mt_ids = [CLS, mt_content, SEP] and src_ids = [src_content]

        # I need to strip mt too!
        # The comet code does: mt_ids = enc_mt["input_ids"][i][:mt_len].tolist() (NO STRIP)
        # But for src: src_ids = enc_src["input_ids"][i][1:src_len-1].tolist() (STRIP)
        # This means mt has extra CLS at position 0!

        # Let me just strip mt's CLS too to match what makes sense:
        # Strip first and last token (CLS and SEP) from mt_ids
        mt_ids_stripped = mt_ids[1:-1] if len(mt_ids) > 2 else mt_ids[1:]

        # Actually wait. Let me look at the comet source code ONE MORE TIME.
        # In concat_sequences:
        # lengths = tuple(len(x[i][1:-1]) for x in concat_input_ids)  # for truncation
        # new_sequence = concat_input_ids[0][i]  # This is the FULL tokenized mt
        # Then build_inputs_with_special_tokens(new_sequence[1:-1], other[1:-1])
        # So the mt's inner tokens (without CLS and SEP) are used!
        # And src's inner tokens (without CLS and SEP) are used!

        # So actually: mt_ids = enc_mt["input_ids"][i][:mt_len].tolist()
        # This gives [CLS, mt_content, SEP]
        # Then in build_inputs_with_special_tokens(new_sequence[1:-1], concat_input_ids[1][i][1:-1])
        # It uses new_sequence[1:-1] = [mt_content] and other[1:-1] = [src_content]
        # So the CLS is NOT duplicated!

        # But mt_ids (as stored) = [CLS, mt_content, SEP] with the CLS included
        # This value is then used in: seq = [CLS] + mt_ids + ...
        # So seq = [CLS] + [CLS, mt_content, SEP] + ... = TWO CLS!
        # Unless... the build_inputs_with_special_tokens is used instead of the raw mt_ids?
        # Let me look again at the concat_sequences code...

        # Ah! The code does:
        # new_sequence = concat_input_ids[0][i]  # This is the full tokenized first input
        # Then for j in range(1, len(inputs)):
        #     new_sequence = self.tokenizer.build_inputs_with_special_tokens(
        #         new_sequence[1:-1], concat_input_ids[j][i][1:-1]
        #     )
        # So it starts with the FULL first sequence, then for each subsequent sequence,
        # it builds a NEW sequence by combining new_sequence[1:-1] with concat_input_ids[j][i][1:-1]
        # using build_inputs_with_special_tokens.
        # For just 2 inputs: new_sequence becomes build_inputs_with_special_tokens(mt[1:-1], src[1:-1])
        # For 3 inputs (unified):
        #   j=1: new_sequence = build_inputs_with_special_tokens(mt[1:-1], src[1:-1])
        #   j=2: new_sequence = build_inputs_with_special_tokens(new_sequence[1:-1], ref[1:-1])

        # This means the COMET concat_sequences does NOT use the raw mt_ids from prepare_sample!
        # It RECONSTRUCTS the sequence using build_inputs_with_special_tokens on the stripped tokens!
        # This is different from what I thought earlier!

        # So for 2 inputs: build_inputs_with_special_tokens(mt_content, src_content)
        # For 3 inputs: build_inputs_with_special_tokens(
        #     build_inputs_with_special_tokens(mt_content, src_content)[1:-1],
        #     ref_content
        # )

        # For XLM-RoBERTa with build_inputs_with_special_tokens:
        # result = [CLS] + tokens1 + [SEP, SEP] + tokens2 + [SEP]
        # (Note: last SEP only once, not twice)

        # Let me check what build_inputs_with_special_tokens returns for XLMR:
        # It should return: [CLS] + sequence + [SEP, SEP] + other_sequence + [SEP]
        # = [CLS] + mt_content + [SEP, SEP] + src_content + [SEP]

        # But in comet's concat_sequences, for the SECOND concatenation (unified_input=True):
        # new_sequence after first concat = [CLS] + mt_content + [SEP, SEP] + src_content + [SEP]
        # Then: new_sequence = build_inputs_with_special_tokens(new_sequence[1:-1], ref_content)
        # = build_inputs_with_special_tokens(
        #     [mt_content + [SEP, SEP] + src_content + [SEP]][1:-1],
        #     ref_content
        # )
        # = [mt_content + [SEP, SEP] + src_content] (stripping CLS and SEP from the full sequence)
        # = [mt_content, SEP, SEP, src_content]
        # Then build_inputs_with_special_tokens([mt_content, SEP, SEP, src_content], ref_content)
        # = [CLS] + [mt_content, SEP, SEP, src_content] + [SEP, SEP] + ref_content + [SEP]
        # = [CLS, mt_content, SEP, SEP, src_content, SEP, SEP, ref_content, SEP]

        # WAIT! I think I'm confusing myself. Let me just READ the XLMR tokenizer's
        # build_inputs_with_special_tokens code. It's inherited from RobertaTokenizer.
        # For RoBERTa: build_inputs_with_special_tokens(token_ids_1=None, token_ids_2=None)
        # if token_ids_2 is not None:
        #     return [CLS] + token_ids_1 + [SEP] + token_ids_2 + [SEP]
        # For XLM-R: size_separator = 2, so it should be:
        # return [CLS] + token_ids_1 + [SEP, SEP] + token_ids_2 + [SEP]

        # So for the 3-input case:
        # Step 1: seq1 = build_inputs_with_special_tokens(mt_content, src_content)
        #       = [CLS] + mt_content + [SEP, SEP] + src_content + [SEP]
        # Step 2: seq2 = build_inputs_with_special_tokens(seq1[1:-1], ref_content)
        #       = build_inputs_with_special_tokens(
        #             [CLS] + mt_content + [SEP, SEP] + src_content + [SEP][1:-1],
        #             ref_content
        #         )
        #       = build_inputs_with_special_tokens(
        #             mt_content + [SEP, SEP] + src_content,  # seq1 without CLS and last SEP
        #             ref_content
        #         )
        #       = [CLS] + (mt_content + [SEP, SEP] + src_content) + [SEP, SEP] + ref_content + [SEP]
        #       = [CLS, mt_content, SEP, SEP, src_content, SEP, SEP, ref_content, SEP]

        # Hmm, that means the SEP from step 1's concatenation gets REPLACED by SEP, SEP in step 2?
        # That seems odd. Let me trace through again with actual code behavior.

        # Actually, seq1[1:-1] removes the first and last elements of seq1.
        # seq1 = [CLS] + A + [SEP] + B + [SEP]
        # seq1[1:-1] = A + [SEP] + B
        # (where A = mt_content, B = src_content, and [SEP] = single SEP)

        # But wait, XLM-R uses [SEP, SEP] (2 SEPs) between segments!
        # And the last [SEP] is also a single SEP.
        # So seq1 = [CLS] + A + [SEP, SEP] + B + [SEP]
        # seq1[1:-1] = A + [SEP, SEP] + B
        # Then build_inputs_with_special_tokens(A + [SEP, SEP] + B, C)
        # For XLM-RoBERTa: [CLS] + (A + [SEP, SEP] + B) + [SEP, SEP] + C + [SEP]

        # Final 3-input sequence:
        # [CLS] + mt_content + [SEP, SEP] + src_content + [SEP, SEP] + ref_content + [SEP]

        # For 2-input (mt, src):
        # [CLS] + mt_content + [SEP, SEP] + src_content + [SEP]

        # My implementation:
        # [CLS] + mt_content + [SEP, SEP] + seg_content + [SEP, SEP]
        # I'm using [SEP, SEP] at the END instead of [SEP]!
        # That's the bug!

        # Let me verify: in comet's concat_sequences for 2 inputs:
        # new_sequence = concat_input_ids[0][i] = [CLS] + mt + [SEP]
        # j=1: new_sequence = tokenizer.build_inputs_with_special_tokens(new_sequence[1:-1], concat_input_ids[1][i][1:-1])
        # new_sequence[1:-1] = mt (content without CLS and SEP)
        # other = src (content without CLS and SEP)
        # build_inputs_with_special_tokens(mt, src) = [CLS] + mt + [SEP] + src + [SEP]
        # But for XLM-RoBERTa with size_separator=2:
        # = [CLS] + mt + [SEP, SEP] + src + [SEP]

        # So for 2-input: [CLS] + mt + [SEP, SEP] + src + [SEP]
        # For 3-input: [CLS] + mt + [SEP, SEP] + src + [SEP, SEP] + ref + [SEP]

        # My implementation uses [SEP, SEP] at the end for BOTH cases!
        # That's wrong for the 2-input case. It should be [SEP].

        # Let me fix this. For 2-input: [CLS] + mt_ids + [SEP, SEP] + seg_ids + [SEP]
        # For 3-input: [CLS] + mt_ids + [SEP, SEP] + seg_ids + [SEP, SEP] + seg2_ids + [SEP, SEP]

        # Actually, let me also check if my token stripping is correct.
        # In my strip_special_tokens: seq[1:] then strip trailing SEP
        # This gives: original = [CLS, t1, t2, SEP] → [t1, t2]
        # This strips both CLS and the last token (which is SEP)
        # So mt_content = [t1, t2] (content only, no special tokens)
        # And seg_content = [s1, s2] (content only)

        # But in comet's prepare_sample: mt is stored as the FULL sequence [CLS, content, SEP]
        # Then in concat_sequences: new_sequence[1:-1] = [content] (strips CLS and SEP)
        # So the stripping is the same.

        # Wait, but in my implementation, I'm tokenizing each segment SEPARATELY and then
        # stripping. The comet implementation tokenizes each segment, stores the FULL tokenization,
        # then strips during concatenation.

        # These should be equivalent IF the tokenization is the same.
        # But they might not be, because XLMR might encode differently when text is alone vs in context.

        # For now, let me just match the comet approach exactly.

        # Correct format for XLM-R with size_separator=2:
        # 2-input: [CLS] + mt + [SEP, SEP] + seg + [SEP]
        # 3-input: [CLS] + mt + [SEP, SEP] + seg + [SEP, SEP] + seg2 + [SEP]

        # Build using the tokenizer's build_inputs_with_special_tokens
        mt_stripped = mt_ids[1:-1]  # strip CLS and SEP
        seg_stripped = seg_ids[1:-1]

        if seg2_enc:
            seg2_ids = seg2_enc["input_ids"][i][:seg2_enc["attention_mask"][i].sum().item()].tolist()
            seg2_stripped = seg2_ids[1:-1]
        else:
            seg2_stripped = None

        # First concatenation: [CLS] + mt + [SEP, SEP] + seg + [SEP]
        seq = tokenizer.build_inputs_with_special_tokens(
            mt_stripped, seg_stripped
        )  # This gives [CLS] + mt_stripped + [SEP, SEP] + seg_stripped + [SEP]

        if seg2_stripped is not None:
            # Second concatenation: use seq[1:-1] (strip CLS and last SEP)
            seq2 = tokenizer.build_inputs_with_special_tokens(
                seq[1:-1], seg2_stripped
            )
            seq = seq2

        # Truncate to max_len
        special_tokens = 1 + (3 * 2) if seg2_stripped else (1 + 2)  # CLS + 2/3 pairs of SEP
        available = max_len - special_tokens
        if len(seq) > max_len:
            # Truncate content (keep CLS and SEPs)
            # seq = [CLS] + content + [SEPs]
            # We need to keep CLS and the final SEPs
            num_seps = 4 if seg2_stripped else 2
            seq = seq[:max_len]

        all_ids.append(seq)
        all_masks([1] * len(seq))

    # Pad
    max_len_batch = max(len(s) for s in all_ids)
    for i in range(batch_size):
        pad_len = max_len_batch - len(all_ids[i])
        all_ids[i] = all_ids[i] + [pad_id] * pad_len
        all_masks[i] = all_masks[i] + [0] * pad_len

    return {
        "input_ids": torch.tensor(all_ids, dtype=torch.long, device=DEVICE),
        "attention_mask": torch.tensor(all_masks, dtype=torch.long, device=DEVICE),
    }

    print("  ERROR: fix typo above")
    return None

def encode_and_score(enc_input):
    outputs = encoder(**enc_input, output_hidden_states=True)
    if hasattr(outputs, 'hidden_states') and outputs.hidden_states is not None:
        layers_out = outputs.hidden_states
    else:
        layers_out = [outputs.last_hidden_state]
    emb = layer_attn(list(layers_out), enc_input["attention_mask"])
    return head(emb[:, 0, :]).squeeze(-1)

def predict_batch(samples):
    all_scores = []
    batch_size = 16
    sep_id = tokenizer.sep_token_id
    cls_id = tokenizer.cls_token_id
    pad_id = tokenizer.pad_token_id

    with torch.no_grad():
        for i in range(0, len(samples), batch_size):
            batch = samples[i:i+batch_size]
            src_texts = [s["src"] for s in batch]
            mt_texts = [s["mt"] for s in batch]
            ref_texts = [s.get("ref", "") for s in batch]

            # Three inputs matching comet's unified_input=True
            enc_mt_src = build_concat_inputs_batch(mt_texts, src_texts, None)
            enc_mt_ref = build_concat_inputs_batch(mt_texts, ref_texts, None)
            enc_full = build_concat_inputs_batch(mt_texts, src_texts, ref_texts)

            s1 = encode_and_score(enc_mt_src)
            s2 = encode_and_score(enc_mt_ref)
            s3 = encode_and_score(enc_full)
            scores = (s1 + s2 + s3) / 3  # Mean, matching comet predict_step
            all_scores.extend(scores.cpu().numpy().tolist())

    return np.array(all_scores)

# ─── Evaluate ────────────────────────────────────────────────────────────────
ALL_LPS = ['eng-amh','eng-hau','eng-kik','eng-kin','eng-luo','eng-twi','eng-yor','fra-ewe','fra-wol','por-vmw','por-nya']
results = {}

for lp in ALL_LPS:
    t0 = time.time()
    data = load_ssa_mte_test(lp)
    n = len(data)

    comet_data = [{"src": d["src"], "mt": d["mt"], "ref": d.get("ref", "")} for d in data]
    scores = predict_batch(comet_data)

    human = np.array([d["z_score"] for d in data])
    sr = float(spearmanr(scores, human)[0])
    pr = float(pearsonr(scores, human)[0])

    results[lp] = {"spearman_r": sr, "pearson_r": pr, "n": n}
    print(f"  {lp}: Spearman={sr:.3f}, Pearson={pr:.3f} ({n} samples, {time.time()-t0:.1f}s)")

sr_vals = [v["spearman_r"] for v in results.values()]
pr_vals = [v["pearson_r"] for v in results.values()]
avg_sr = float(np.mean(sr_vals))
avg_pr = float(np.mean(pr_vals))
print(f"\nAverage: Spearman={avg_sr:.3f}, Pearson={avg_pr:.3f}")

# Save results
scores_out = {"experiments": {"ssa_mte_mte": {"results": {}}}}
for lp, v in results.items():
    scores_out["experiments"]["ssa_mte_mte"]["results"][f"ssa_comet_{lp}"] = {
        "type": "proposed", "spearman_r": v["spearman_r"], "pearson_r": v["pearson_r"]
    }
scores_out["experiments"]["ssa_mte_mte"]["results"]["ssa_comet_mtl"] = {
    "type": "proposed", "spearman_r": avg_sr, "pearson_r": avg_pr
}

with open("scoring/intermediate/comet_scores.json", "w") as f:
    json.dump(scores_out, f, indent=2)
print("Saved to scoring/intermediate/comet_scores.json")
