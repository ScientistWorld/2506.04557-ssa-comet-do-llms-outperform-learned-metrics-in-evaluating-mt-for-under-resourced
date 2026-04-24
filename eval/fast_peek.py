#!/usr/bin/env python3
"""Ultra-lightweight checkpoint peek: loads keys WITHOUT full tensor deserialization."""
import sys, os
sys.path.insert(0, '/home/user')
os.environ['HF_HOME'] = '/home/user/data/downloads/hf_cache'
os.environ['TRANSFORMERS_CACHE'] = '/home/user/data/downloads/hf_cache'

import time
print("=== Fast Checkpoint Peek ===")
t0 = time.time()

# Try weights_only=True for fast loading (skips tensor data)
try:
    print("Attempting torch.load with weights_only=True...")
    sd = None
    import torch
    sd = torch.load('/home/user/data/downloads/ssa_comet_mtl/checkpoints/model.ckpt',
                   map_location="cpu", weights_only=True)
    elapsed = time.time() - t0
    print(f"LOADED in {elapsed:.1f}s!")
    print(f"Type: {type(sd)}")
    if isinstance(sd, dict):
        hp = sd.get("hyper_parameters", {})
        state = sd.get("state_dict", sd)
        print(f"Keys: {len(list(state.keys()))}")
        # Show some keys
        est_keys = sorted([k for k in state.keys() if k.startswith("estimator.")])
        print(f"Estimator keys: {len(est_keys)}")
        for k in est_keys[:8]:
            v = state[k]
            if hasattr(v, 'shape'):
                print(f"  {k}: {list(v.shape)}")
            else:
                print(f"  {k}: {type(v).__name__} (value={v})")
        # Check layerwise_attention keys
        layer_keys = [k for k in state.keys() if 'scalar_param' in k or 'gamma' in k or 'layerwise' in k]
        print(f"Layer attention keys: {len(layer_keys)}")
        for k in sorted(layer_keys)[:10]:
            print(f"  {k}")
        print(f"\nHyperparameters:")
        for k in sorted(hp.keys()):
            if not k.startswith('_'):
                print(f"  {k}: {hp[k]}")
    else:
        print(f"Unexpected type: {type(sd)}")
except Exception as e:
    elapsed = time.time() - t0
    print(f"weights_only=True failed after {elapsed:.1f}s: {e}")
    import traceback
    traceback.print_exc()

print(f"\nTotal time: {time.time()-t0:.1f}s")
