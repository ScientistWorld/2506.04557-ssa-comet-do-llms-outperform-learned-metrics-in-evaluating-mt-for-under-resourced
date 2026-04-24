#!/usr/bin/env python3
"""Deep debug: inspect checkpoint keys and understand the multi-input format."""
import os, sys
os.environ.setdefault("HF_HOME", "/home/user/data/downloads/hf_cache")
os.environ.setdefault("TRANSFORMERS_CACHE", "/home/user/data/downloads/hf_cache")

import torch

ckpt_path = '/home/user/data/downloads/ssa_comet_mtl/checkpoints/model.ckpt'
sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)

if isinstance(sd, dict):
    state_dict = sd.get("state_dict", sd)
    hparams = sd.get("hyper_parameters", {})
else:
    state_dict = sd
    hparams = {}

print(f"=== Top-level key prefixes ===")
prefixes = {}
for k in sorted(state_dict.keys()):
    prefix = k.split('.')[0]
    prefixes[prefix] = prefixes.get(prefix, 0) + 1
for p, c in sorted(prefixes.items()):
    print(f"  {p}: {c} keys")

print(f"\n=== Sample keys by prefix ===")
for prefix in sorted(prefixes.keys()):
    keys = [k for k in state_dict.keys() if k.split('.')[0] == prefix]
    print(f"\n  [{prefix}] ({len(keys)} keys):")
    for k in sorted(keys)[:5]:
        v = state_dict[k]
        print(f"    {k}: {list(v.shape)}")

print(f"\n=== Hyperparameters ===")
for k, v in sorted(hparams.items()):
    print(f"  {k}: {v}")

# Check if encoder is in checkpoint
encoder_prefixes = ['encoder', 'roberta', 'xlm_roberta']
for ep in encoder_prefixes:
    ep_keys = [k for k in state_dict.keys() if k.startswith(ep + '.')]
    if ep_keys:
        print(f"\n=== Encoder prefix '{ep}': {len(ep_keys)} keys ===")
        for k in sorted(ep_keys)[:3]:
            print(f"  {k}: {list(state_dict[k].shape)}")

# Check if there's a nested model key
nested_keys = [k for k in state_dict.keys() if '.' in k and k.split('.')[0] not in ['layerwise_attention', 'estimator', 'encoder', 'roberta', 'xlm_roberta']]
print(f"\n=== Non-standard prefixes ===")
other_prefixes = set(k.split('.')[0] for k in nested_keys)
for p in sorted(other_prefixes)[:10]:
    keys = [k for k in nested_keys if k.split('.')[0] == p]
    print(f"  {p}: {len(keys)} keys")
    for k in sorted(keys)[:3]:
        print(f"    {k}: {list(state_dict[k].shape)}")

# Check encoder.model prefix
em_keys = [k for k in state_dict.keys() if k.startswith('encoder.model.')]
if em_keys:
    print(f"\n=== encoder.model: {len(em_keys)} keys ===")
    for k in sorted(em_keys)[:5]:
        print(f"  {k}: {list(state_dict[k].shape)}")

# Check the model key (might be at top level)
model_keys = [k for k in state_dict.keys() if k.startswith('model.')]
if model_keys:
    print(f"\n=== model.: {len(model_keys)} keys ===")
    for k in sorted(model_keys)[:5]:
        print(f"  {k}: {list(state_dict[k].shape)}")
