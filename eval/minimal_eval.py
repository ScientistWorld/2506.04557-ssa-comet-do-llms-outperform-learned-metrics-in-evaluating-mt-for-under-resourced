#!/usr/bin/env python3
"""Minimal COMET eval that avoids package conflicts."""
import os, json, sys, time

os.environ.setdefault("HF_HOME", "/home/user/shared/hf_cache")
os.environ.setdefault("TRANSFORMERS_CACHE", "/home/user/shared/hf_cache")

# Try to import numpy
try:
    import numpy as np
    print(f"numpy {np.__version__} at {np.__file__}")
except ImportError as e:
    print(f"numpy import failed: {e}")
    sys.exit(1)

try:
    from scipy.stats import spearmanr, pearsonr
    print(f"scipy loaded OK")
except ImportError as e:
    print(f"scipy import failed: {e}")
    sys.exit(1)

try:
    import torch
    print(f"torch {torch.__version__} at {torch.__file__}, CUDA: {torch.cuda.is_available()}")
except ImportError as e:
    print(f"torch import failed: {e}")
    sys.exit(1)

try:
    from transformers import AutoTokenizer, AutoModel
    print("transformers loaded OK")
except ImportError as e:
    print(f"transformers import failed: {e}")
    sys.exit(1)

# Run the actual eval
from eval.data_loader import load_ssa_mte_test
from eval.direct_comet import DirectComet

LPS = ["eng-amh", "eng-hau", "eng-kik", "eng-kin", "eng-luo",
       "eng-twi", "eng-yor", "fra-ewe", "fra-wol", "por-vmw", "por-nya"]

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Loading model on {device}...")

ckpt = '/home/user/checkpoints/ssa_comet_mtl/checkpoints/model.ckpt'
enc = '/home/user/checkpoints/afro_xlmr'
model = DirectComet(enc, ckpt, device=device)

print("Evaluating...")
all_results = {}
spearman_list = []

for lp in LPS:
    print(f"\n=== {lp} ===")
    try:
        test_data = load_ssa_mte_test(lp)
    except Exception as e:
        print(f"  ERROR loading: {e}")
        continue

    t0 = time.time()
    comet_data = [{"src": d["src"], "mt": d["mt"], "ref": d["ref"]} for d in test_data]
    scores_raw, _ = model.predict_batch(comet_data, batch_size=16)
    scores = np.array(scores_raw)
    human = np.array([d['z_score'] for d in test_data])
    spear = spearmanr(scores, human)[0]
    pear = pearsonr(scores, human)[0]
    elapsed = time.time() - t0

    print(f"  Spearman={spear:.3f}, Pearson={pear:.3f} ({elapsed:.0f}s)")
    all_results[lp] = {"spearman_r": float(spear), "pearson_r": float(pear)}
    spearman_list.append(spear)

    scores_out = {
        "experiments": {
            "ssa_mte_mte": {
                "results": {
                    f"ssa_comet_{lp}": {"type": "proposed", "spearman_r": float(spear), "pearson_r": float(pear)}
                }
            }
        }
    }
    with open('scoring/intermediate/comet_scores.json', 'w') as f:
        json.dump(scores_out, f, indent=2)

if spearman_list:
    avg_spear = float(np.mean(spearman_list))
    avg_pear = float(np.mean([all_results[lp]["pearson_r"] for lp in all_results]))
    print(f"\n=== FINAL: Avg Spearman={avg_spear:.3f} ===")
    print(f"Paper target: 0.639")
    print(f"Match: {'CLOSE' if abs(avg_spear - 0.639) < 0.15 else 'NOT CLOSE'}")
else:
    print("No results computed!")

print("\nDone.")