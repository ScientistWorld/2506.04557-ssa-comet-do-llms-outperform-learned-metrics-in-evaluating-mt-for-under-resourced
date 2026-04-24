#!/usr/bin/env python3
"""
Diagnostic: Check checkpoint structure and model behavior.
"""
import sys, os, json
sys.path.insert(0, '/home/user')
os.environ['HF_HOME'] = '/home/user/data/downloads/hf_cache'
os.environ['TRANSFORMERS_CACHE'] = '/home/user/data/downloads/hf_cache'

import numpy as np
import torch
from scipy.stats import spearmanr

# First: dump checkpoint structure
ckpt = '/home/user/data/downloads/ssa_comet_mtl/checkpoints/model.ckpt'
print("=== CHECKPOINT STRUCTURE ===")
sd = torch.load(ckpt, map_location='cpu', weights_only=False)
if isinstance(sd, dict):
    state = sd.get('state_dict', sd)
    hp = sd.get('hyper_parameters', {})
    print(f"Hyper parameters: {json.dumps(hp, indent=2)}")
else:
    state = sd
    hp = {}

# Layerwise attention
la_keys = sorted([k for k in state.keys() if 'layerwise_attention' in k])
print(f"\nLayerwise attention keys ({len(la_keys)}):")
for k in la_keys[:5]:
    v = state[k]
    if hasattr(v, 'shape'):
        print(f'  {k}: shape={list(v.shape)}, values={[float(x) for x in v.flatten()[:5]]}')
    else:
        print(f'  {k}: {v}')

# Estimator keys
est_keys = sorted([k for k in state.keys() if 'estimator' in k])
print(f"\nEstimator keys ({len(est_keys)}):")
for k in est_keys[:10]:
    v = state[k]
    if hasattr(v, 'shape'):
        print(f'  {k}: shape={list(v.shape)}')

# Layer weights as list
layer_weights_list = {}
for k in la_keys:
    if 'scalar_parameters' in k:
        import re
        m = re.search(r'scalar_parameters\.(\d+)', k)
        if m:
            idx = int(m.group(1))
            layer_weights_list[idx] = float(state[k].item() if hasattr(state[k], 'item') else float(state[k]))
layer_weights_arr = np.array([layer_weights_list.get(i, 0.0) for i in range(25)])
print(f"\nLayer weights (25): {layer_weights_arr}")
print(f"Non-zero: {np.count_nonzero(layer_weights_arr)}, Max: {layer_weights_arr.max():.4f}, Min: {layer_weights_arr.min():.4f}")

# Now test model
from eval.data_loader import load_ssa_mte_test
from eval.direct_comet import DirectComet

device = "cuda" if torch.cuda.is_available() else "cpu"
enc = '/home/user/data/downloads/afro_xlmr'
model = DirectComet(enc, ckpt, device=device)

# Check model layer weights
model_weights = torch.cat([p.detach().cpu() for p in model.layer_attn.scalar_parameters]).numpy()
print(f"\nModel layer weights: {model_weights[:5]}... non-zero: {np.count_nonzero(model_weights)}")

# Test on eng-amh
lp = 'eng-amh'
test_data = load_ssa_mte_test(lp)
print(f"\n=== {lp} ({len(test_data)} samples) ===")
comet_data = [{"src": d["src"], "mt": d["mt"], "ref": d["ref"]} for d in test_data]
scores_raw, _ = model.predict_batch(comet_data, batch_size=16)
scores = np.array(scores_raw)
human = np.array([d['z_score'] for d in test_data])
spear = spearmanr(scores, human)[0]
print(f"Spearman: {spear:.3f}")
print(f"COMET: mean={scores.mean():.3f}, std={scores.std():.3f}, range=[{scores.min():.3f}, {scores.max():.3f}]")
print(f"Human: mean={human.mean():.3f}, std={human.std():.3f}, range=[{human.min():.3f}, {human.max():.3f}]")

# Save everything
output = {
    "spearman": float(spear),
    "layer_weights_from_ckpt": layer_weights_arr.tolist(),
    "layer_weights_from_model": model_weights.tolist(),
    "hp": hp,
    "n_la_keys": len(la_keys),
    "n_est_keys": len(est_keys),
    "comet_stats": {"mean": float(scores.mean()), "std": float(scores.std()), "min": float(scores.min()), "max": float(scores.max())},
    "human_stats": {"mean": float(human.mean()), "std": float(human.std()), "min": float(human.min()), "max": float(human.max())},
}
with open('/home/user/scoring/intermediate/diagnostic.json', 'w') as f:
    json.dump(output, f, indent=2)
print("\nSaved to scoring/intermediate/diagnostic.json")
