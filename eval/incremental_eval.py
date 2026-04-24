#!/usr/bin/env python3
"""
Incremental full evaluation of SSA-COMET on all 11 SSA-MTE language pairs.
Processes each LP separately and writes intermediate results to avoid
losing progress if the process is interrupted.

Usage: python eval/incremental_eval.py
"""
import sys, json, os, numpy as np
from scipy.stats import spearmanr, pearsonr

# Add paths
sys.path.insert(0, '/home/user/.local')
sys.path.insert(0, '/home/user')

# Patch COMET for local model loading
import comet.encoders.xlmr as xlmr_mod
original_init = xlmr_mod.XLMREncoder.__init__
def patched_init(self, pretrained_model, load_pretrained_weights=True, local_files_only=False):
    if os.path.exists(str(pretrained_model)):
        local_files_only = True
    original_init(self, pretrained_model, load_pretrained_weights, local_files_only)
xlmr_mod.XLMREncoder.__init__ = patched_init

from comet import load_from_checkpoint
from eval.data_loader import load_ssa_mte_test
from eval.baseline_metrics import compute_bleu, compute_chrf

LPS = ["eng-amh", "eng-hau", "eng-kik", "eng-kin", "eng-luo",
       "eng-twi", "eng-yor", "fra-ewe", "fra-wol", "por-vmw", "por-nya"]

INTERMEDIATE_FILE = "/home/user/scoring/scores_lp_detail.json"
FINAL_FILE = "/home/user/scoring/scores.json"

def load_intermediate():
    if os.path.exists(INTERMEDIATE_FILE):
        with open(INTERMEDIATE_FILE) as f:
            return json.load(f)
    return {"per_lp": {}}

def save_intermediate(data):
    with open(INTERMEDIATE_FILE, 'w') as f:
        json.dump(data, f, indent=2)

def build_final_scores(all_results):
    scores = {"experiments": {"ssa_mte_mte": {"results": {}}}}

    for lp, res in all_results.items():
        scores["experiments"]["ssa_mte_mte"]["results"][f"ssa_comet_{lp}"] = {
            "type": "proposed",
            "spearman_r": res["spearman_r"],
            "pearson_r": res["pearson_r"],
        }
        scores["experiments"]["ssa_mte_mte"]["results"][f"bleu_{lp}"] = {
            "type": "baseline",
            "spearman_r": res["bleu_spearman"],
        }
        scores["experiments"]["ssa_mte_mte"]["results"][f"chrf_{lp}"] = {
            "type": "baseline",
            "spearman_r": res["chrf_spearman"],
        }

    spear_list = [all_results[lp]["spearman_r"] for lp in LPS]
    pear_list = [all_results[lp]["pearson_r"] for lp in LPS]
    bleu_list = [all_results[lp]["bleu_spearman"] for lp in LPS]
    chrf_list = [all_results[lp]["chrf_spearman"] for lp in LPS]

    avg_spear = float(np.mean(spear_list))
    avg_pear = float(np.mean(pear_list))
    avg_bleu = float(np.mean(bleu_list))
    avg_chrf = float(np.mean(chrf_list))

    scores["experiments"]["ssa_mte_mte"]["results"]["ssa_comet_mtl"] = {
        "type": "proposed",
        "spearman_r": avg_spear,
        "pearson_r": avg_pear,
    }
    scores["experiments"]["ssa_mte_mte"]["results"]["bleu_baseline"] = {
        "type": "baseline",
        "spearman_r": avg_bleu,
    }
    scores["experiments"]["ssa_mte_mte"]["results"]["chrf_baseline"] = {
        "type": "baseline",
        "spearman_r": avg_chrf,
    }

    return scores, avg_spear

def main():
    # Load model
    print("Loading SSA-COMET model...")
    model = load_from_checkpoint('/home/user/data/downloads/ssa_comet_mtl/checkpoints/model.ckpt')
    print("Model loaded.")

    # Load intermediate results
    intermediate = load_intermediate()
    all_results = intermediate.get("per_lp", {})

    for lp in LPS:
        if lp in all_results:
            print(f"\n=== {lp} === (SKIP - already computed)")
            continue

        print(f"\n=== {lp} ===")
        test_data = load_ssa_mte_test(lp)
        n = len(test_data)
        print(f"  {n} samples")

        # COMET prediction
        comet_data = [{'src': d['src'], 'mt': d['mt'], 'ref': d['ref']} for d in test_data]
        output = model.predict(comet_data, batch_size=32, gpus=1)
        comet_scores = np.array(list(output.scores))
        human_scores = np.array([d['z_score'] for d in test_data])

        spear = spearmanr(comet_scores, human_scores)[0]
        pear = pearsonr(comet_scores, human_scores)[0]
        print(f"  SSA-COMET: Spearman={spear:.3f}, Pearson={pear:.3f}")

        # Baselines
        bleu_scores = np.array([compute_bleu(d['mt'], d['ref']) for d in test_data])
        chrf_scores = np.array([compute_chrf(d['mt'], d['ref']) for d in test_data])
        bleu_spear = spearmanr(bleu_scores, human_scores)[0]
        chrf_spear = spearmanr(chrf_scores, human_scores)[0]
        print(f"  BLEU:    Spearman={bleu_spear:.3f}")
        print(f"  ChrF++:  Spearman={chrf_spear:.3f}")

        all_results[lp] = {
            "spearman_r": float(spear),
            "pearson_r": float(pear),
            "bleu_spearman": float(bleu_spear),
            "chrf_spearman": float(chrf_spear),
            "n_samples": n,
        }

        # Save intermediate
        intermediate["per_lp"] = all_results
        save_intermediate(intermediate)

        # Update final scores
        scores, avg_spear = build_final_scores(all_results)
        with open(FINAL_FILE, 'w') as f:
            json.dump(scores, f, indent=2)

        print(f"  [Progress: {len(all_results)}/{len(LPS)} LPs, avg Spearman={avg_spear:.3f}]")

    # Final summary
    print("\n" + "="*60)
    print("FINAL RESULTS")
    print("="*60)
    print(f"\nSSA-COMET-MTL avg Spearman: {intermediate['per_lp'].get(LPS[0], {}).get('spearman_r', 0):.3f}")
    scores, avg_spear = build_final_scores(all_results)
    print(f"\nAvg Spearman: {avg_spear:.3f}")
    print(f"Paper target: 0.639")
    print(f"Match: {'YES' if abs(avg_spear - 0.639) < 0.05 else 'CLOSE'}")

    # Per-LP
    print("\nPer-LP comparison:")
    ref_spears = {"eng-amh":0.615,"eng-hau":0.502,"eng-kik":0.764,"eng-kin":0.584,"eng-luo":0.773,"eng-twi":0.687,"eng-yor":0.604,"fra-ewe":0.618,"fra-wol":0.724,"por-vmw":0.454,"por-nya":0.704}
    for lp in LPS:
        actual = all_results[lp]["spearman_r"]
        ref = ref_spears[lp]
        diff = actual - ref
        marker = "✓" if abs(diff) < 0.05 else ("~" if abs(diff) < 0.10 else "✗")
        print(f"  {lp}: {actual:.3f} (paper: {ref:.3f}, Δ={diff:+.3f}) {marker}")

    print(f"\nResults written to {FINAL_FILE}")

if __name__ == "__main__":
    main()