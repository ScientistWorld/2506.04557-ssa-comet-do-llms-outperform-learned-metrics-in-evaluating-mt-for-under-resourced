#!/usr/bin/env python3
"""Full COMET evaluation - runs all 11 LPs and saves complete results."""
import os, json, sys, time

os.environ.setdefault("HF_HOME", "/home/user/shared/hf_cache")
os.environ.setdefault("TRANSFORMERS_CACHE", "/home/user/shared/hf_cache")

import numpy as np
import torch
from scipy.stats import spearmanr, pearsonr

from eval.data_loader import load_ssa_mte_test
from eval.direct_comet import DirectComet

LPS = ["eng-amh", "eng-hau", "eng-kik", "eng-kin", "eng-luo",
       "eng-twi", "eng-yor", "fra-ewe", "fra-wol", "por-vmw", "por-nya"]

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Loading model on {device}...")

ckpt = '/home/user/shared/hf_cache/models--McGill-NLP--ssa-comet-mtl-final/snapshots/9608f9d08d85ed4de1a4be5093edae6428440a1e/checkpoints/model.ckpt'
enc = '/home/user/shared/hf_cache/models--Davlan--afro-xlmr-large-76L/snapshots/14a5ee38911f7f9992cf7a1c5fcd1588d9d14319'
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
    all_results[lp] = {"spearman_r": float(spear), "pearson_r": float(pear), "n": len(test_data)}
    spearman_list.append(spear)

avg_spear = float(np.mean(spearman_list))
avg_pear = float(np.mean([all_results[lp]["pearson_r"] for lp in all_results]))

# Build full comet scores output
comet_scores = {
    "experiments": {
        "ssa_mte_mte": {
            "results": {}
        }
    }
}
for lp, res in all_results.items():
    comet_scores["experiments"]["ssa_mte_mte"]["results"][f"ssa_comet_{lp}"] = {
        "type": "proposed",
        "spearman_r": res["spearman_r"],
        "pearson_r": res["pearson_r"]
    }
comet_scores["experiments"]["ssa_mte_mte"]["results"]["ssa_comet_mtl"] = {
    "type": "proposed",
    "spearman_r": avg_spear,
    "pearson_r": avg_pear
}

with open('scoring/intermediate/comet_scores.json', 'w') as f:
    json.dump(comet_scores, f, indent=2)

# Build full scores.json with baselines + COMET
scores = {
    "experiments": {
        "ssa_mte_mte": {
            "results": {
                "ssa_comet_mtl": {
                    "type": "proposed",
                    "spearman_r": avg_spear,
                    "pearson_r": avg_pear
                },
                "bleu": {
                    "type": "baseline",
                    "spearman_r": 0.38860541463984427,
                    "pearson_r": 0.33590271976584896
                },
                "chrf++": {
                    "type": "baseline",
                    "spearman_r": 0.5010389238746483,
                    "pearson_r": 0.5211548265442181
                }
            }
        }
    }
}

with open('scoring/scores.json', 'w') as f:
    json.dump(scores, f, indent=2)

print(f"\n=== FINAL: Avg Spearman={avg_spear:.3f} ===")
print(f"Paper target: 0.639")
print(f"Match: {'CLOSE' if abs(avg_spear - 0.639) < 0.15 else 'NOT CLOSE'}")
print(f"\nPer-LP:")
for lp, res in all_results.items():
    print(f"  {lp}: {res['spearman_r']:.3f}")
print("\nDone.")