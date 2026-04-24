#!/usr/bin/env python3
"""Minimal debug: inspect checkpoint head keys WITHOUT loading encoder."""
import sys, os
sys.path.insert(0, '/home/user')
os.environ['HF_HOME'] = '/home/user/data/downloads/hf_cache'
os.environ['TRANSFORMERS_CACHE'] = '/home/user/data/downloads/hf_cache'

import torch
import re

# Load checkpoint
sd = torch.load('/home/user/data/downloads/ssa_comet_mtl/checkpoints/model.ckpt',
               map_location="cpu", weights_only=False)
sd = sd.get("state_dict", sd)
hp = sd.get("hyper_parameters", {})

print("=== Hyperparameters ===")
for k, v in sorted(hp.items()):
    if not k.startswith('_'):
        print(f"  {k}: {v}")

print(f"\n=== HP: hidden_sizes={hp.get('hidden_sizes')}, dropout={hp.get('dropout')}, activations={hp.get('activations')} ===")
print(f"  final_activation: {hp.get('final_activation')}")

# List all estimator keys
print(f"\n=== All estimator.* keys ===")
est_keys = sorted([k for k in sd.keys() if k.startswith("estimator.")])
for k in est_keys:
    v = sd[k]
    if hasattr(v, 'shape'):
        print(f"  {k}: {list(v.shape)}, mean={v.float().mean():.6f}, std={v.float().std():.6f}")
    else:
        print(f"  {k}: {type(v)}")

# List all "net." keys
net_keys = sorted([k for k in sd.keys() if k.startswith("net.")])
if net_keys:
    print(f"\n=== All net.* keys ===")
    for k in net_keys:
        v = sd[k]
        if hasattr(v, 'shape'):
            print(f"  {k}: {list(v.shape)}, mean={v.float().mean():.6f}, std={v.float().std():.6f}")

# List all "ff." keys
ff_keys = sorted([k for k in sd.keys() if k.startswith("ff.")])
if ff_keys:
    print(f"\n=== All ff.* keys ===")
    for k in ff_keys:
        v = sd[k]
        if hasattr(v, 'shape'):
            print(f"  {k}: {list(v.shape)}, mean={v.float().mean():.6f}, std={v.float().std():.6f}")

# Check the FeedForward structure: should be:
# estimator.ff.0.weight (Linear 1024->3072), estimator.ff.0.bias
# estimator.ff.3.weight (Linear 3072->1024), estimator.ff.3.bias
# estimator.ff.6.weight (Linear 1024->1), estimator.ff.6.bias
# But if layer_norm is in the path too: estimator.ff.0.weight, estimator.ff.0.bias, estimator.layer_norm.weight, estimator.layer_norm.bias
# Or different structure?
print(f"\n=== Check for layer_norm in estimator ===")
for k in est_keys:
    if 'layer_norm' in k or 'norm' in k:
        v = sd[k]
        if hasattr(v, 'shape'):
            print(f"  {k}: {list(v.shape)}")

# Build the FeedForward head and try loading with different key mappings
hidden_sizes = hp.get('hidden_sizes', [3072, 1024])
dropout = hp.get('dropout', 0.1)
activations = hp.get('activations', 'Tanh')
final_activation = hp.get('final_activation')

print(f"\n=== Building FeedForward head ===")
print(f"  hidden_sizes: {hidden_sizes}")
print(f"  dropout: {dropout}")
print(f"  activations: {activations}")
print(f"  final_activation: {final_activation}")

import torch.nn as nn

# Build exactly like FeedForward does
modules = []
dim = 1024
for h_dim in hidden_sizes:
    modules.append(nn.Linear(dim, h_dim))
    # Activation
    if activations == "Tanh":
        modules.append(nn.Tanh())
    elif activations == "ReLU":
        modules.append(nn.ReLU())
    modules.append(nn.Dropout(dropout))
    dim = h_dim
modules.append(nn.Linear(dim, 1))
if final_activation is not None:
    if final_activation == "Tanh":
        modules.append(nn.Tanh())
    elif final_activation == "ReLU":
        modules.append(nn.ReLU())

head = nn.Sequential(*modules)
print(f"  Head layers: {len(list(head.named_parameters()))} params")
for name, param in head.named_parameters():
    print(f"    {name}: {list(param.shape)}")

# Try loading with "ff." prefix (as-is after stripping "estimator.")
head_sd_ff = {}
for k, v in sd.items():
    if k.startswith("estimator."):
        kk = k[10:]  # strip "estimator."
        head_sd_ff[kk] = v

result_ff = head.load_state_dict(head_sd_ff, strict=False)
print(f"\n=== Load with 'ff.' prefix (after strip estimator.) ===")
print(f"  Missing: {result_ff.missing_keys[:5]}")
print(f"  Unexpected: {result_ff.unexpected_keys[:5]}")
for name, param in head.named_parameters():
    print(f"  After load - {name}: mean={param.mean():.6f}, std={param.std():.6f}")

# Try loading with "net." prefix
head2 = nn.Sequential(*modules)
head_sd_net = {}
for k, v in sd.items():
    if k.startswith("estimator."):
        kk = k[10:]  # strip "estimator."
        if kk.startswith("ff."):
            kk = "net." + kk[3:]  # map ff. -> net.
        head_sd_net[kk] = v

result_net = head2.load_state_dict(head_sd_net, strict=False)
print(f"\n=== Load with 'ff.' -> 'net.' mapping ===")
print(f"  Missing: {result_net.missing_keys[:5]}")
print(f"  Unexpected: {result_net.unexpected_keys[:5]}")
for name, param in head2.named_parameters():
    print(f"  After load - {name}: mean={param.mean():.6f}, std={param.std():.6f}")

# Check if head weights are random or from checkpoint
# Compare with freshly initialized head
head3 = nn.Sequential(*modules)
print(f"\n=== Fresh (random) head ===")
for name, param in head3.named_parameters():
    print(f"  {name}: mean={param.mean():.6f}, std={param.std():.6f}")

# Check if ff. or net. mapping produces non-random weights
w0_loaded = head[0].weight.data  # ff. mapping
w0_net = head2[0].weight.data    # net. mapping
w0_random = head3[0].weight.data  # random

print(f"\n=== Weight comparison (ff.0.weight) ===")
print(f"  Loaded (ff. prefix): mean={w0_loaded.mean():.6f}, std={w0_loaded.std():.6f}")
print(f"  Loaded (net. prefix): mean={w0_net.mean():.6f}, std={w0_net.std():.6f}")
print(f"  Random: mean={w0_random.mean():.6f}, std={w0_random.std():.6f}")
print(f"  Loaded(ff) == Random: {torch.allclose(w0_loaded, w0_random)}")
print(f"  Loaded(net) == Random: {torch.allclose(w0_net, w0_random)}")
print(f"  Loaded(ff) == Loaded(net): {torch.allclose(w0_loaded, w0_net)}")

# Check the actual checkpoint keys
print(f"\n=== Do checkpoint keys match 'ff.X'? ===")
for k in est_keys[:5]:
    kk = k[10:]
    print(f"  {k} -> stripped: {kk}")

# Are the checkpoint values near zero?
print(f"\n=== Are checkpoint head weights near zero? ===")
for k in est_keys:
    if hasattr(sd[k], 'float'):
        v = sd[k].float()
        print(f"  {k}: mean={v.mean():.6f}, std={v.std():.6f}")