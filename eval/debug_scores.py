#!/usr/bin/env python3
"""Debug script to inspect checkpoint and score distributions."""
import os, sys
os.environ.setdefault("HF_HOME", "/home/user/shared/hf_cache")
os.environ.setdefault("TRANSFORMERS_CACHE", "/home/user/shared/hf_cache")

import numpy as np
import torch
import json

# Load checkpoint
ckpt_path = '/home/user/checkpoints/ssa_comet_mtl/checkpoints/model.ckpt'
print(f"=== Checkpoint: {ckpt_path} ===")
sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)

if isinstance(sd, dict):
    state_dict = sd.get("state_dict", sd)
    hparams = sd.get("hyper_parameters", {})
else:
    state_dict = sd
    hparams = {}

print(f"\nTop-level keys: {[k for k in list(state_dict.keys())[:20]]}")
print(f"Total keys: {len(state_dict)}")

# Categorize keys
prefixes = {}
for k in state_dict.keys():
    prefix = k.split('.')[0]
    prefixes[prefix] = prefixes.get(prefix, 0) + 1
print(f"\nKey prefixes: {prefixes}")

# Check encoder keys
encoder_keys = [k for k in state_dict.keys() if 'encoder' in k.lower()]
print(f"\nEncoder keys: {len(encoder_keys)}")
if encoder_keys:
    print(f"  First 5: {encoder_keys[:5]}")

# Check head keys
head_keys = [k for k in state_dict.keys() if 'estimator' in k.lower() or 'head' in k.lower()]
print(f"\nHead keys: {len(head_keys)}")
if head_keys:
    print(f"  First 5: {head_keys[:5]}")

# Check layerwise attention
la_keys = [k for k in state_dict.keys() if 'layerwise' in k.lower()]
print(f"\nLayerwise attention keys: {len(la_keys)}")
if la_keys:
    print(f"  First 5: {la_keys[:5]}")

# Print hparams
print(f"\nHyperparameters: {hparams}")

# Now check score distributions from last run
ckpt_file = '/home/user/scoring/intermediate/comet_checkpoint.json'
if os.path.exists(ckpt_file):
    print(f"\n=== Checkpoint scores ===")
    with open(ckpt_file) as f:
        scores = json.load(f)
    for lp, result in scores.items():
        sr = result.get('spearman_r', 0)
        pr = result.get('pearson_r', 0)
        n = result.get('n', '?')
        print(f"  {lp}: Spearman={sr:.3f}, Pearson={pr:.3f}, n={n}")

# Check predictions for eng-amh
pred_file = '/home/user/scoring/predictions/eng-amh_predictions.json'
if os.path.exists(pred_file):
    print(f"\n=== eng-amh predictions (first 10) ===")
    with open(pred_file) as f:
        pred_data = json.load(f)
    preds = [p['comet_score'] for p in pred_data.get('predictions', [])[:10]]
    human = [p['human_zscore'] for p in pred_data.get('predictions', [])[:10]]
    print(f"  COMET scores: {[f'{p:.4f}' for p in preds]}")
    print(f"  Human zscores: {[f'{h:.4f}' for h in human]}")
    print(f"  COMET mean={np.mean(preds):.4f}, std={np.std(preds):.4f}")
    print(f"  Human mean={np.mean(human):.4f}, std={np.std(human):.4f}")

    # Also check all predictions for variance
    all_preds = [p['comet_score'] for p in pred_data.get('predictions', [])]
    all_human = [p['human_zscore'] for p in pred_data.get('predictions', [])]
    print(f"  All COMET: mean={np.mean(all_preds):.4f}, std={np.std(all_preds):.4f}, min={np.min(all_preds):.4f}, max={np.max(all_preds):.4f}")
    print(f"  All Human: mean={np.mean(all_human):.4f}, std={np.std(all_human):.4f}, min={np.min(all_human):.4f}, max={np.max(all_human):.4f}")
