#!/usr/bin/env python3
"""Quick test: how long does load_from_checkpoint take?"""
import sys, os, time
os.environ['HF_HOME'] = '/home/user/data/downloads/hf_cache'
os.environ['TRANSFORMERS_CACHE'] = '/home/user/data/downloads/hf_cache'

print("Testing comet load_from_checkpoint timing...")
t0 = time.time()
try:
    from comet import load_from_checkpoint
    print(f"  comet imported in {time.time()-t0:.2f}s")

    ckpt_path = '/home/user/data/downloads/ssa_comet_mtl/checkpoints/model.ckpt'
    print(f"  Loading model from {ckpt_path}...")
    t1 = time.time()
    model = load_from_checkpoint(ckpt_path)
    print(f"  Model loaded in {time.time()-t1:.2f}s")
    print(f"  Model type: {type(model).__name__}")
    print(f"  Total time: {time.time()-t0:.2f}s")

    # Quick test prediction
    print("  Quick test prediction...")
    test_sample = [{
        "src": "The patient was diagnosed with malaria.",
        "mt": "Umurwayi yarwaye indwara ya malariya.",
        "ref": "The patient was diagnosed with malaria.",
    }]
    preds = model.predict(test_sample)
    print(f"  Prediction: {preds}")
    print("SUCCESS")
except Exception as e:
    print(f"FAILED: {e}")
    import traceback
    traceback.print_exc()
