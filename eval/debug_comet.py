#!/usr/bin/env python3
"""Quick debug: inspect checkpoint hparams and layer weights."""
import sys, os, time
sys.path.insert(0, '/home/user')
os.environ['HF_HOME'] = '/home/user/data/downloads/hf_cache'
os.environ['TRANSFORMERS_CACHE'] = '/home/user/data/downloads/hf_cache'

import torch
import json

ckpt_path = '/home/user/data/downloads/ssa_comet_mtl/checkpoints/model.ckpt'
print(f"Loading checkpoint from {ckpt_path}...")
t0 = time.time()
sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
print(f"Loaded in {time.time()-t0:.2f}s")

if isinstance(sd, dict):
    state_dict = sd.get("state_dict", sd)
    hparams = sd.get("hyper_parameters", {})
else:
    state_dict = sd
    hparams = {}

print(f"\n=== Hyperparameters ===")
for k, v in sorted(hparams.items()):
    if not k.startswith('_'):
        print(f"  {k}: {v}")

# Show all layerwise attention weights
import re
print(f"\n=== Layerwise Attention Weights ({sum(1 for k in state_dict if 'scalar_parameters' in k)} layers) ===")
weights = {}
for k, v in state_dict.items():
    if "scalar_parameters" in k:
        m = re.search(r"layerwise_attention\.scalar_parameters\.(\d+)", k)
        if m:
            idx = int(m.group(1))
            weights[idx] = v.item() if hasattr(v, 'item') else float(v)
for i in sorted(weights.keys()):
    print(f"  layer {i}: {weights[i]:.6f}")

# Check estimator keys
print(f"\n=== Estimator Keys ===")
for k in sorted(state_dict.keys()):
    if k.startswith("estimator."):
        v = state_dict[k]
        shape = list(v.shape) if hasattr(v, 'shape') else str(type(v))
        print(f"  {k}: {shape}")

# Check if there are different estimator prefixes
prefixes = {}
for k in state_dict.keys():
    parts = k.split('.')
    if len(parts) >= 2:
        p = parts[0] + '.' + parts[1]
        prefixes[p] = prefixes.get(p, 0) + 1
print(f"\n=== Top-level prefixes ({len(prefixes)}) ===")
for p, c in sorted(prefixes.items()):
    print(f"  {p}: {c} keys")

# Check for hidden_size info
print(f"\n=== Hidden Size Clues ===")
for k in sorted(state_dict.keys()):
    if 'bias' in k or 'weight' in k:
        v = state_dict[k]
        if hasattr(v, 'shape'):
            shape = list(v.shape)
            if len(shape) == 1 and shape[0] == 1024:
                print(f"  {k}: {shape} (might be hidden_size)")
            elif len(shape) == 1 and shape[0] in [3072, 1]:
                print(f"  {k}: {shape}")
            elif len(shape) == 2 and shape[0] == 3072:
                print(f"  {k}: {shape}")

# Check encoder keys
enc_keys = [k for k in state_dict.keys() if k.startswith('encoder.')]
print(f"\n=== Encoder keys: {len(enc_keys)} ===")
if enc_keys:
    for k in sorted(enc_keys)[:5]:
        print(f"  {k}: {list(state_dict[k].shape)}")
else:
    print("  (none)")

# Quick test: try to load the comet model from HuggingFace
print(f"\n=== Testing HuggingFace Model ===")
try:
    from transformers import AutoModel, AutoTokenizer
    model_name = "McGill-NLP/ssa-comet-mtl"
    print(f"Loading from HuggingFace: {model_name}")
    enc = AutoModel.from_pretrained(model_name, trust_remote_code=True)
    print(f"Loaded: {type(enc).__name__}")
    print(f"Hidden size: {enc.config.hidden_size}")
    print(f"Layers: {enc.config.num_hidden_layers}")
except Exception as e:
    print(f"Failed: {e}")
