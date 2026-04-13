#!/usr/bin/env python3
"""Quick debug: compare tokenization approaches with a few samples."""
import sys, os
sys.path.insert(0, '/home/user')
os.environ['HF_HOME'] = '/home/user/shared/hf_cache'
os.environ['TRANSFORMERS_CACHE'] = '/home/user/shared/hf_cache'

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel, AutoConfig
from scipy.stats import spearmanr
from safetensors.torch import safe_open
import re

# Load checkpoint
sd = torch.load('/home/user/checkpoints/ssa_comet_mtl/checkpoints/model.ckpt',
               map_location="cpu", weights_only=False)
sd = sd.get("state_dict", sd)
hp = sd.get("hyper_parameters", {})

# Load encoder
detected_layers = None
with safe_open("/home/user/checkpoints/afro_xlmr/model.safetensors", framework="pt", device="cpu") as f:
    for k in f.keys():
        m = re.search(r'encoder\.layer\.(\d+)\.', k)
        if m:
            detected_layers = max(detected_layers or 0, int(m.group(1)))
if detected_layers:
    detected_layers += 1

config = AutoConfig.from_pretrained("/home/user/checkpoints/afro_xlmr",
                                  local_files_only=True, trust_remote_code=True)
if detected_layers:
    config.num_hidden_layers = detected_layers
config.output_hidden_states = True

tokenizer = AutoTokenizer.from_pretrained("/home/user/checkpoints/afro_xlmr",
                                       local_files_only=True, trust_remote_code=True)
encoder = AutoModel.from_pretrained("/home/user/checkpoints/afro_xlmr",
                                  local_files_only=True, trust_remote_code=True,
                                  add_pooling_layer=False, config=config)
num_layers = config.num_hidden_layers + 1

# Layer attention
layer_weights = {}
for k, v in sd.items():
    if "scalar_parameters" in k:
        m = re.search(r"layerwise_attention\.scalar_parameters\.(\d+)", k)
        if m:
            layer_weights[int(m.group(1))] = v.item()
lw = [layer_weights.get(i, 0.0) for i in range(num_layers)]

from entmax import sparsemax
class LA(nn.Module):
    def __init__(self, nl, lw):
        super().__init__()
        self.lw = nn.Parameter(torch.tensor(lw, dtype=torch.float32))
        self.gamma = nn.Parameter(torch.tensor([1.0], dtype=torch.float32))
    def forward(self, tensors, mask=None):
        w = sparsemax(self.lw, dim=0).unsqueeze(-1)
        stacked = torch.stack(tensors, dim=0)
        return self.gamma * (w.unsqueeze(1).unsqueeze(2) * stacked).sum(0)

layer_attn = LA(num_layers, lw)

# Head
hs = hp.get("hidden_sizes", [3072, 1024])
do = hp.get("dropout", 0.1)
layers = []
dim = 1024
for h in hs:
    layers.extend([nn.Linear(dim, h), nn.Tanh(), nn.Dropout(do)])
    dim = h
layers.append(nn.Linear(dim, 1))
head = nn.Sequential(*layers)
hsd = {}
for k, v in sd.items():
    if k.startswith("estimator."):
        hsd[k[10:]] = v
head.load_state_dict(hsd, strict=False)

def score_seq(seq_ids):
    enc = {"input_ids": torch.tensor([seq_ids]), "attention_mask": torch.tensor([[1]*len(seq_ids)])}
    with torch.no_grad():
        out = encoder(**enc, output_hidden_states=True)
        attn = layer_attn(list(out.hidden_states))
        return head(attn[:, 0, :]).item()

# Test approaches
mt = "Neymar scored seven unanswered points against Canada."
src = "Neymar akayi ku bura babona injyana yuzuye."
ref = "Neymar scored seven unanswered points against Canada."

# Tokenize
me = tokenizer(mt, return_tensors="pt")
se = tokenizer(src, return_tensors="pt")
re = tokenizer(ref, return_tensors="pt")

def get_content(ids, mask):
    length = mask.sum().item()
    ids = ids[:length].tolist()
    return ids[1:-1]  # strip CLS and SEP

mt_c = get_content(me["input_ids"][0], me["attention_mask"][0])
src_c = get_content(se["input_ids"][0], se["attention_mask"][0])
ref_c = get_content(re["input_ids"][0], re["attention_mask"][0])

# Approach A: manual 2 SEPs
A1 = [tokenizer.cls_token_id] + mt_c + [tokenizer.sep_token_id]*2 + src_c + [tokenizer.sep_token_id]*2
A2 = [tokenizer.cls_token_id] + mt_c + [tokenizer.sep_token_id]*2 + ref_c + [tokenizer.sep_token_id]*2
A3 = [tokenizer.cls_token_id] + mt_c + [tokenizer.sep_token_id]*2 + src_c + [tokenizer.sep_token_id]*2 + ref_c + [tokenizer.sep_token_id]*2

# Approach B: build_inputs_with_special_tokens
B1 = tokenizer.build_inputs_with_special_tokens(mt_c, src_c)
B2 = tokenizer.build_inputs_with_special_tokens(mt_c, ref_c)
B3_step = tokenizer.build_inputs_with_special_tokens(mt_c, src_c)
B3 = tokenizer.build_inputs_with_special_tokens(B3_step[1:-1], ref_c)

print(f"A1: {tokenizer.convert_ids_to_tokens(A1)[:8]}")
print(f"B1: {tokenizer.convert_ids_to_tokens(B1)[:8]}")
print(f"Match: {A1 == B1}")
print(f"len(A1)={len(A1)}, len(B1)={len(B1)}")
print(f"\nA2: {tokenizer.convert_ids_to_tokens(A2)[:8]}")
print(f"B2: {tokenizer.convert_ids_to_tokens(B2)[:8]}")
print(f"Match: {A2 == B2}")
print(f"len(A2)={len(A2)}, len(B2)={len(B2)}")
print(f"\nA3: {tokenizer.convert_ids_to_tokens(A3)[:8]}")
print(f"B3: {tokenizer.convert_ids_to_tokens(B3)[:8]}")
print(f"Match: {A3 == B3}")
print(f"len(A3)={len(A3)}, len(B3)={len(B3)}")

print(f"\n=== Scores ===")
print(f"A1={score_seq(A1):.4f}, A2={score_seq(A2):.4f}, A3={score_seq(A3):.4f}, mean={(score_seq(A1)+score_seq(A2)+score_seq(A3))/3:.4f}")
print(f"B1={score_seq(B1):.4f}, B2={score_seq(B2):.4f}, B3={score_seq(B3):.4f}, mean={(score_seq(B1)+score_seq(B2)+score_seq(B3))/3:.4f}")

# Evaluate eng-amh quickly
print(f"\n=== eng-amh Quick Eval ===")
from eval.data_loader import load_ssa_mte_test
data = load_ssa_mte_test('eng-amh')[:100]  # just first 100 for speed
human = np.array([d['z_score'] for d in data])

scores_A, scores_B = [], []
for d in data:
    me2 = tokenizer(d['mt'], return_tensors="pt")
    se2 = tokenizer(d['src'], return_tensors="pt")
    re2 = tokenizer(d.get('ref',''), return_tensors="pt")
    mc = get_content(me2["input_ids"][0], me2["attention_mask"][0])
    sc = get_content(se2["input_ids"][0], se2["attention_mask"][0])
    rc = get_content(re2["input_ids"][0], re2["attention_mask"][0])

    # A
    s1 = score_seq([tokenizer.cls_token_id] + mc + [tokenizer.sep_token_id]*2 + sc + [tokenizer.sep_token_id]*2)
    s2 = score_seq([tokenizer.cls_token_id] + mc + [tokenizer.sep_token_id]*2 + rc + [tokenizer.sep_token_id]*2)
    s3 = score_seq([tokenizer.cls_token_id] + mc + [tokenizer.sep_token_id]*2 + sc + [tokenizer.sep_token_id]*2 + rc + [tokenizer.sep_token_id]*2)
    scores_A.append((s1+s2+s3)/3)

    # B
    sq1 = tokenizer.build_inputs_with_special_tokens(mc, sc)
    sq2 = tokenizer.build_inputs_with_special_tokens(mc, rc)
    sq3_step = tokenizer.build_inputs_with_special_tokens(mc, sc)
    sq3 = tokenizer.build_inputs_with_special_tokens(sq3_step[1:-1], rc)
    s1b = score_seq(sq1)
    s2b = score_seq(sq2)
    s3b = score_seq(sq3)
    scores_B.append((s1b+s2b+s3b)/3)

sr_A = spearmanr(scores_A, human)[0]
sr_B = spearmanr(scores_B, human)[0]
print(f"Approach A (manual 2SEP): Spearman={sr_A:.3f} (n={len(scores_A)})")
print(f"Approach B (build_inputs): Spearman={sr_B:.3f} (n={len(scores_B)})")
print(f"A: mean={np.mean(scores_A):.4f}, std={np.std(scores_A):.4f}")
print(f"B: mean={np.mean(scores_B):.4f}, std={np.std(scores_B):.4f}")
