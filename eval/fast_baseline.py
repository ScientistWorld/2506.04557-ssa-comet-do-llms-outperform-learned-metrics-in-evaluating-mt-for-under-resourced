#!/usr/bin/env python3
"""
Fast baseline evaluation (CPU, all 11 LPs) — runs quickly on login node.
This validates the baseline metrics and provides a sanity check
while the GPU job handles the full SSA-COMET evaluation.
"""
import sys, json, os, numpy as np
from scipy.stats import spearmanr, pearsonr

sys.path.insert(0, '/home/user/.local')
sys.path.insert(0, '/home/user')

from eval.data_loader import load_ssa_mte_test
from eval.baseline_metrics import compute_bleu, compute_chrf

LPS = ["eng-amh", "eng-hau", "eng-kik", "eng-kin", "eng-luo",
       "eng-twi", "eng-yor", "fra-ewe", "fra-wol", "por-vmw", "por-nya"]

def main():
    all_results = {}
    for lp in LPS:
        test_data = load_ssa_mte_test(lp)
        human_scores = np.array([d['z_score'] for d in test_data])

        bleu_scores = np.array([compute_bleu(d['mt'], d['ref']) for d in test_data])
        chrf_scores = np.array([compute_chrf(d['mt'], d['ref']) for d in test_data])

        bleu_spear = spearmanr(bleu_scores, human_scores)[0]
        chrf_spear = spearmanr(chrf_scores, human_scores)[0]
        bleu_pear = pearsonr(bleu_scores, human_scores)[0]
        chrf_pear = pearsonr(chrf_scores, human_scores)[0]

        print(f"{lp}: BLEU={bleu_spear:.3f}, ChrF++={chrf_spear:.3f}")
        all_results[lp] = {
            "bleu_spearman": float(bleu_spear),
            "bleu_pearson": float(bleu_pear),
            "chrf_spearman": float(chrf_spear),
            "chrf_pearson": float(chrf_pear),
            "n_samples": len(test_data),
        }

    # Averages
    bleu_avg = np.mean([all_results[lp]["bleu_spearman"] for lp in LPS])
    chrf_avg = np.mean([all_results[lp]["chrf_spearman"] for lp in LPS])
    print(f"\nBLEU avg: {bleu_avg:.3f} (paper: 0.387)")
    print(f"ChrF++ avg: {chrf_avg:.3f} (paper: 0.498)")

    # Write baseline scores
    scores = {
        "experiments": {
            "ssa_mte_mte": {
                "results": {
                    "bleu_baseline": {
                        "type": "baseline",
                        "spearman_r": float(bleu_avg),
                    },
                    "chrf_baseline": {
                        "type": "baseline",
                        "spearman_r": float(chrf_avg),
                    },
                }
            }
        }
    }
    os.makedirs('/home/user/scoring/intermediate', exist_ok=True)
    with open('/home/user/scoring/intermediate/baseline_scores.json', 'w') as f:
        json.dump(scores, f, indent=2)
    print("\nBaseline scores written to scoring/intermediate/baseline_scores.json")

if __name__ == "__main__":
    main()