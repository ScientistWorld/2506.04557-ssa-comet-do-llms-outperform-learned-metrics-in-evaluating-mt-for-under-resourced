#!/usr/bin/env python3
"""
Evaluation using unbabel-comet library with offline mode.
Uses venv Python 3.12 with transformers 4.57 (supports tokenizer.json).
"""
import sys, json, os, time, numpy as np
from scipy.stats import spearmanr, pearsonr

sys.path.insert(0, '/home/user')
os.environ['HF_HOME'] = '/home/user/shared/hf_cache'
os.environ['TRANSFORMERS_CACHE'] = '/home/user/shared/hf_cache'
os.environ['HF_HUB_OFFLINE'] = '1'

import torch
from transformers import XLMRobertaTokenizerFast, XLMRobertaModel, XLMRobertaConfig

# COMET model uses encoder_model="XLM-RoBERTa" but hparams say "Davlan/afro-xlmr-large-114L"
# We only have 76L in cache, use that instead
AFRO_XLMR_PATH = "/home/user/shared/hf_cache/models--Davlan--afro-xlmr-large-76L/snapshots/14a5ee38911f7f9992cf7a1c5fcd1588d9d14319"

# Load tokenizer and model once
print("Loading tokenizer from cache...")
tokenizer = XLMRobertaTokenizerFast.from_pretrained(AFRO_XLMR_PATH, local_files_only=True)
print(f"Tokenizer loaded: {type(tokenizer).__name__}")

print("Loading encoder model from cache...")
encoder_model = XLMRobertaModel.from_pretrained(AFRO_XLMR_PATH, add_pooling_layer=False, local_files_only=True)
encoder_model.encoder.output_hidden_states = True
print(f"Encoder model loaded: {type(encoder_model).__name__}")

# Patch COMET's XLMREncoder to use pre-loaded tokenizer/model
import comet.encoders.xlmr as xlmr_mod
_orig_xlmr_init = xlmr_mod.XLMREncoder.__init__

def _patched_xlmr_init(self, pretrained_model, load_pretrained_weights=True, local_files_only=False):
    super(xlmr_mod.Encoder, self).__init__()  # Initialize parent class
    # Use pre-loaded tokenizer and model instead of from_pretrained
    self.tokenizer = tokenizer
    self.model = encoder_model
    self.model.encoder.output_hidden_states = True
xlmr_mod.XLMREncoder.__init__ = _patched_xlmr_init

from comet import load_from_checkpoint
from eval.data_loader import load_ssa_mte_test
from eval.baseline_metrics import compute_bleu, compute_chrf

LPS = ["eng-amh", "eng-hau", "eng-kik", "eng-kin", "eng-luo",
       "eng-twi", "eng-yor", "fra-ewe", "fra-wol", "por-vmw", "por-nya"]

INTERMEDIATE_FILE = "/home/user/scoring/intermediate/comet_checkpoint_direct.json"
FINAL_FILE = "/home/user/scoring/scores.json"

CKPT = "/home/user/checkpoints/ssa_comet_mtl/checkpoints/hf_model.ckpt"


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
    completed_lps = [lp for lp in LPS if lp in all_results]
    if not completed_lps:
        return {"experiments": {"ssa_mte_mte": {"results": {}}}}, 0.0

    spear_list = [all_results[lp]["spearman_r"] for lp in completed_lps]
    pear_list = [all_results[lp]["pearson_r"] for lp in completed_lps]
    bleu_list = [all_results[lp]["bleu_spearman"] for lp in completed_lps]
    chrf_list = [all_results[lp]["chrf_spearman"] for lp in completed_lps]

    avg_spear = float(np.mean(spear_list))
    avg_pear = float(np.mean(pear_list))
    avg_bleu = float(np.mean(bleu_list))
    avg_chrf = float(np.mean(chrf_list))
    avg_bleu_pear = float(np.mean([all_results[lp]["bleu_pearson"] for lp in completed_lps]))
    avg_chrf_pear = float(np.mean([all_results[lp]["chrf_pearson"] for lp in completed_lps]))

    scores["experiments"]["ssa_mte_mte"]["results"]["ssa_comet_mtl"] = {
        "type": "proposed",
        "spearman_r": avg_spear,
        "pearson_r": avg_pear,
    }
    scores["experiments"]["ssa_mte_mte"]["results"]["bleu"] = {
        "type": "baseline",
        "spearman_r": avg_bleu,
        "pearson_r": avg_bleu_pear,
    }
    scores["experiments"]["ssa_mte_mte"]["results"]["chrf++"] = {
        "type": "baseline",
        "spearman_r": avg_chrf,
        "pearson_r": avg_chrf_pear,
    }
    return scores, avg_spear


def main():
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        gpu_name = torch.cuda.get_device_name(0)
        gpu_mem = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"GPU: {gpu_name} ({gpu_mem:.1f} GB)")
    else:
        print("WARNING: CUDA not available, using CPU")

    print("Loading SSA-COMET model via comet library (offline mode)...")
    try:
        model = load_from_checkpoint(CKPT)
        model.to(device)
        model.eval()
        print(f"Model loaded: {type(model).__name__}")
        print(f"  Encoder: {type(model.encoder).__name__}")
        print(f"  Has layerwise_attention: {hasattr(model, 'layerwise_attention')}")
        print(f"  Has estimator: {hasattr(model, 'estimator')}")
    except Exception as e:
        print(f"ERROR loading model: {e}")
        import traceback; traceback.print_exc()
        return

    intermediate = load_intermediate()
    all_results = intermediate.get("per_lp", {})

    for lp in LPS:
        if lp in all_results:
            print(f"\n=== {lp} === (SKIP - already computed)")
            continue

        print(f"\n=== {lp} ===")
        try:
            test_data = load_ssa_mte_test(lp)
        except Exception as e:
            print(f"  ERROR loading data: {e}")
            continue
        n = len(test_data)
        print(f"  {n} samples")

        try:
            t0 = time.time()
            comet_data = [{"src": d["src"], "mt": d["mt"], "ref": d["ref"]} for d in test_data]

            with torch.no_grad():
                prediction = model.predict(
                    samples=comet_data,
                    batch_size=16,
                    gpus=1 if device == "cuda" else 0,
                    progress_bar=False,
                    length_batching=False,
                )

            scores = prediction.scores
            if hasattr(scores, 'cpu'):
                scores = scores.cpu().numpy()
            elif isinstance(scores, list):
                scores = np.array(scores)
            comet_scores = np.array(scores).flatten()

            elapsed = time.time() - t0
            print(f"  Scores: mean={comet_scores.mean():.3f}, std={comet_scores.std():.3f}")

        except Exception as e:
            print(f"  ERROR during prediction: {e}")
            import traceback; traceback.print_exc()
            continue

        human_scores = np.array([d['z_score'] for d in test_data])

        spear = spearmanr(comet_scores, human_scores)[0]
        pear = pearsonr(comet_scores, human_scores)[0]
        print(f"  SSA-COMET: Spearman={spear:.3f}, Pearson={pear:.3f} (inference: {elapsed:.1f}s)")

        bleu_scores = np.array([compute_bleu(d['mt'], d['ref']) for d in test_data])
        chrf_scores = np.array([compute_chrf(d['mt'], d['ref']) for d in test_data])
        bleu_spear = spearmanr(bleu_scores, human_scores)[0]
        bleu_pear = pearsonr(bleu_scores, human_scores)[0]
        chrf_spear = spearmanr(chrf_scores, human_scores)[0]
        chrf_pear = pearsonr(chrf_scores, human_scores)[0]
        print(f"  BLEU:    Spearman={bleu_spear:.3f}")
        print(f"  ChrF++:  Spearman={chrf_spear:.3f}")

        all_results[lp] = {
            "spearman_r": float(spear),
            "pearson_r": float(pear),
            "bleu_spearman": float(bleu_spear),
            "bleu_pearson": float(bleu_pear),
            "chrf_spearman": float(chrf_spear),
            "chrf_pearson": float(chrf_pear),
            "n_samples": n,
        }

        intermediate["per_lp"] = all_results
        save_intermediate(intermediate)

        scores_out, avg_spear = build_final_scores(all_results)
        with open(FINAL_FILE, 'w') as f:
            json.dump(scores_out, f, indent=2)

        print(f"  [Progress: {len(all_results)}/{len(LPS)} LPs, avg Spearman={avg_spear:.3f}]")

    print("\n" + "="*60)
    print("FINAL RESULTS")
    print("="*60)
    scores_out, avg_spear = build_final_scores(all_results)
    print(f"\nAvg Spearman: {avg_spear:.3f}")
    print(f"Paper target: 0.639")

    print("\nPer-LP comparison:")
    ref_spears = {"eng-amh":0.615,"eng-hau":0.502,"eng-kik":0.764,"eng-kin":0.584,"eng-luo":0.773,"eng-twi":0.687,"eng-yor":0.604,"fra-ewe":0.618,"fra-wol":0.724,"por-vmw":0.454,"por-nya":0.704}
    for lp in LPS:
        if lp not in all_results:
            print(f"  {lp}: NOT COMPUTED")
            continue
        actual = all_results[lp]["spearman_r"]
        ref = ref_spears[lp]
        diff = actual - ref
        marker = "OK" if abs(diff) < 0.05 else ("~" if abs(diff) < 0.10 else "BIG")
        print(f"  {lp}: {actual:.3f} (paper: {ref:.3f}, delta={diff:+.3f}) [{marker}]")

    print(f"\nResults written to {FINAL_FILE}")


if __name__ == "__main__":
    main()
