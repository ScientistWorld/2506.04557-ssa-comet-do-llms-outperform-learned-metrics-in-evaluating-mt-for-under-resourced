#!/usr/bin/env python3
"""Inspect the encoder checkpoint architecture to determine correct model class and dimensions."""
import os, sys
os.environ.setdefault("HF_HOME", "/home/user/data/downloads/hf_cache")
os.environ.setdefault("TRANSFORMERS_CACHE", "/home/user/data/downloads/hf_cache")

# Use safetensors to read header without loading full model
from safetensors.torch import safe_open

ckpt_path = "/home/user/data/downloads/afro_xlmr/model.safetensors"
print(f"Inspecting: {ckpt_path}")

keys_found = []
with safe_open(ckpt_path, framework="pt", device="cpu") as f:
    for key in f.keys():
        keys_found.append(key)

print(f"Total keys: {len(keys_found)}")

# Categorize keys
emb_keys = [k for k in keys_found if 'embedding' in k.lower() and 'weight' in k]
ln_keys = [k for k in keys_found if 'LayerNorm' in k and 'weight' in k]
attn_keys = [k for k in keys_found if 'attention' in k and 'weight' in k]
int_keys = [k for k in keys_found if 'intermediate' in k and 'weight' in k]

print("\n=== Embedding keys ===")
for k in emb_keys:
    shape = f.metadata(key) if hasattr(f, 'metadata') else None
    pass  # get shape differently

# Get shapes from a few representative keys
shapes = {}
with safe_open(ckpt_path, framework="pt", device="cpu") as f:
    # Word embeddings
    for k in ['roberta.embeddings.word_embeddings.weight',
              'roberta.embeddings.position_embeddings.weight',
              'lm_head.weight']:
        if k in f.keys():
            t = f.get_tensor(k)
            shapes[k] = list(t.shape)
            print(f"  {k}: {list(t.shape)}")

    # First layer attention
    for k in keys_found[:20]:
        t = f.get_tensor(k)
        shapes[k] = list(t.shape)
        print(f"  {k}: {list(t.shape)}")

    # Find the largest hidden dim
    hidden_dims = set()
    for k in keys_found:
        t = f.get_tensor(k)
        if t.dim() == 2:
            hidden_dims.add(t.shape[1])
    print(f"\n  Unique hidden dims (col of 2D tensors): {hidden_dims}")

    # Check attention weights
    for k in keys_found:
        if 'attention.self.key.weight' in k or 'attention.self.query.weight' in k:
            t = f.get_tensor(k)
            print(f"  {k}: {list(t.shape)}")
            break

    # Check intermediate size
    for k in keys_found:
        if 'intermediate.dense.weight' in k:
            t = f.get_tensor(k)
            print(f"  {k}: {list(t.shape)}")
            break

    # Check layer norm in encoder
    for k in keys_found:
        if 'encoder.layer.0.attention.output.LayerNorm.weight' in k:
            t = f.get_tensor(k)
            print(f"  {k}: {list(t.shape)}")
            break

    # Check encoder LayerNorm
    for k in keys_found:
        if k.startswith('roberta.encoder') and 'LayerNorm.weight' in k and 'layer.' not in k:
            t = f.get_tensor(k)
            print(f"  {k}: {list(t.shape)}")
            break

print("\n=== Architecture determination ===")
# XLMR-XL has encoder.LayerNorm and encoder.layer.N.LayerNorm
# Standard XLMR has roberta.encoder.layer.N.attention.output.LayerNorm

has_xl_structure = any('encoder.layer.0.LayerNorm' in k for k in keys_found)
has_std_structure = any('encoder.layer.0.attention' in k for k in keys_found)
has_roberta_prefix = any(k.startswith('roberta.') for k in keys_found)

print(f"  Has XLMR-XL structure (encoder.layer.N.LayerNorm): {has_xl_structure}")
print(f"  Has standard structure (encoder.layer.N.attention): {has_std_structure}")
print(f"  Has roberta prefix: {has_roberta_prefix}")

# Count layers
layer_nums = set()
for k in keys_found:
    import re
    m = re.search(r'encoder\.layer\.(\d+)\.', k)
    if m:
        layer_nums.add(int(m.group(1)))
if layer_nums:
    print(f"  Layer numbers: {sorted(layer_nums)[:5]}...{sorted(layer_nums)[-3:]}")
    print(f"  Total encoder layers: {max(layer_nums) + 1}")
