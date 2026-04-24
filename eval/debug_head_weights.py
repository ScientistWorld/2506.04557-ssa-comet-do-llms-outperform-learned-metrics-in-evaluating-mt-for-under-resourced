#!/usr/bin/env python3
"""Debug: figure out exactly how checkpoint keys map to nn.Sequential keys."""
import sys, os
sys.path.insert(0, '/home/user')
os.environ['HF_HOME'] = '/home/user/data/downloads/hf_cache'
os.environ['TRANSFORMERS_CACHE'] = '/home/user/data/downloads/hf_cache'

import torch
import torch.nn as nn

ckpt_path = '/home/user/data/downloads/ssa_comet_mtl/checkpoints/model.ckpt'
sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
state_dict = sd.get("state_dict", sd)

print("=== All checkpoint keys containing 'estimator' ===")
est_keys = sorted([k for k in state_dict.keys() if 'estimator' in k])
for k in est_keys:
    v = state_dict[k]
    print(f"  {k}: {list(v.shape)}")

print("\n=== Build head and see expected keys ===")
# Simulate CometHead
hidden_sizes = [3072, 1024]
activations = "Tanh"
dropout = 0.1
layers = []
dim = 1024  # hidden size
for h_dim in hidden_sizes:
    layers.extend([
        nn.Linear(dim, h_dim),
        nn.Tanh() if activations == "Tanh" else nn.ReLU(),
        nn.Dropout(dropout),
    ])
    dim = h_dim
layers.append(nn.Linear(dim, 1))
head = nn.Sequential(*layers)

print("\n=== nn.Sequential state_dict keys ===")
for k, v in head.state_dict().items():
    print(f"  {k}: {list(v.shape)}")

print("\n=== Checkpoint keys vs nn.Sequential keys ===")
for k in est_keys:
    ckpt_key = k
    stripped1 = k[10:]  # strip "estimator."
    stripped2 = stripped1[3:] if stripped1.startswith("ff.") else stripped1
    print(f"  Checkpoint: {ckpt_key}")
    print(f"    -> stripped1 (estimator.): '{stripped1}'")
    print(f"    -> stripped2 (estimator.ff.): '{stripped2}'")
    if stripped2 in head.state_dict():
        print(f"    -> MATCHES nn.Sequential key!")
    else:
        print(f"    -> NOT in nn.Sequential keys")
        # Try to find similar keys
        similar = [sk for sk in head.state_dict().keys() if stripped2.split('.')[0] in sk]
        if similar:
            print(f"      Similar keys: {similar}")

print("\n=== Try direct load ===")
head_sd = {}
for k in est_keys:
    kk = k[10:]  # strip "estimator."
    if kk.startswith("ff."):
        kk = kk[3:]  # strip "ff."
    head_sd[kk] = state_dict[k]

print(f"head_sd keys: {sorted(head_sd.keys())}")
missing, unexpected = head.load_state_dict(head_sd, strict=False)
print(f"Missing: {missing}")
print(f"Unexpected: {unexpected}")
if not missing:
    print("SUCCESS! Head weights loaded correctly.")
else:
    print("FAILED to load head weights.")
    print(f"Expected keys: {sorted(head.state_dict().keys())}")