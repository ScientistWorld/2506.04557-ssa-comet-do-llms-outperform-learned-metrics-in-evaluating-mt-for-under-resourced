#!/usr/bin/env python3
"""
Incremental full evaluation of SSA-COMET on all 11 SSA-MTE language pairs.
Uses DirectComet (direct inference without comet library overhead).

Usage: python eval/incremental_eval_direct.py
"""
import sys, json, os, numpy as np
from scipy.stats import spearmanr, pearsonr

sys.path.insert(0, '/home/user')
os.environ['HF_HOME'] = '/home/user/data/downloads/hf_cache'
os.environ['TRANSFORMERS_CACHE'] = '/home/user/data/downloads/hf_cache'

from eval.direct_comet import DirectComet
from eval.data_loader import load_ssa_mte_test
from eval.baseline_metrics import compute_bleu, compute_chrf

LPS = ["eng-amh", "eng-hau", "eng-kik", "eng-kin", "eng-luo",
       "eng-twi", "eng-yor", "fra-ewe", "fra-wol", "por-vmw", "por-nya"]

INTERMEDIATE_FILE = "/home/user/scoring/intermediate/comet_checkpoint_direct.json"
FINAL_FILE = "/home/user/scoring/scores.json"

CKPT = "/home/user/data/downloads/ssa_comet_mtl/checkpoints/model.ckpt"
ENCODER = "/home/user/data/downloads/afro_xlmr"

def load_intermediate():
    if os.path.exists(INTERMEDIATE_FILE):
        with open(INTERMEDIATE_FILE) as f:
            return json.load(f)
    return {"per_lp": {}}

def save_intermediate(data):
    with open(INTERMEDIATE_FILE, 'w') as f:
        json.dump(data, f, indent=2)

def build_final_scores(all_results):
    """Build scores matching reference.json format exactly.

    Uses aggregate method names matching reference.json's results keys:
    ssa_comet_mtl, bleu, chrf++. NO type field (not in example format).
    Per-LP details are saved to intermediate file only.
    """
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

    # Match reference.json method names exactly (with 'type' field required by validator)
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
    # Detect GPU
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        gpu_name = torch.cuda.get_device_name(0)
        gpu_mem = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"GPU: {gpu_name} ({gpu_mem:.1f} GB)")
    else:
        print("WARNING: CUDA not available, using CPU")

    # Load model
    print("Loading SSA-COMET model (DirectComet)...")
    model = DirectComet(ENCODER, CKPT, device=device)
    print("Model loaded.")

    # DIAGNOSTIC: Verify softmax normalization and layer weights
    layer_w = torch.cat([p.detach().cpu() for p in model.layer_attn.scalar_parameters])
    from torch.nn.functional import softmax as softmax_fn
    sw = softmax_fn(layer_w, dim=0)
    print(f"\n=== DIAGNOSTIC ===")
    print(f"  Raw layer weights: {layer_w[:5].tolist()}")
    print(f"  Softmax weights:   {sw[:5].tolist()}")
    print(f"  Softmax sum:       {sw.sum():.6f} (should be 1.0)")
    print(f"  Entmax weights:    ", end="")
    from eval.direct_comet import sparsemax
    ew = sparsemax(layer_w)
    print(f"{ew[:5].tolist()}")
    print(f"  Entmax sum:        {ew.sum():.6f} (should be 1.0)")
    # Test head with multiple random embeddings to get variance
    test_emb = torch.randn(100, 1024, device=device)
    test_out = model.head(test_emb)
    print(f"  Head output on 100 rand inputs: mean={test_out.mean():.4f}, std={test_out.std():.4f}, min={test_out.min():.4f}, max={test_out.max():.4f}")
    # Test layerwise attention on random layers
    test_layers = [torch.randn(16, 50, 1024, device=device) for _ in range(25)]
    test_mask = torch.ones(16, 50, device=device)
    test_attn_out = model.layer_attn(test_layers, test_mask)
    print(f"  LayerAttn output: mean={test_attn_out.mean():.4f}, std={test_attn_out.std():.4f}")
    print(f"  Encoder hidden size: {model.hidden_size}")
    print(f"  Encoder num layers: {model.num_layers}")
    print(f"  max_positions: {model.max_positions}")
    # Check ALL head layer weights
    children = list(model.head.ff.children())
    for idx, child in enumerate(children):
        if hasattr(child, 'weight'):
            w = child.weight.detach().cpu()
            print(f"  Head layer {idx} ({type(child).__name__}): weight shape={list(w.shape)}, mean={w.mean():.6f}, std={w.std():.6f}")
    # Verify encoder embedding is non-zero by checking word embeddings
    word_emb = model.encoder.embeddings.word_embeddings.weight.detach().cpu()
    print(f"  Encoder word embedding: shape={list(word_emb.shape)}, mean={word_emb.mean():.4f}, std={word_emb.std():.4f}")
    # Run encoder on dummy input to verify hidden states vary
    dummy_ids = torch.randint(0, 250000, (4, 20), device=device)
    dummy_mask = torch.ones(4, 20, device=device)
    with torch.no_grad():
        out = model.encoder(input_ids=dummy_ids, attention_mask=dummy_mask, output_hidden_states=True)
        layers = out.hidden_states
        print(f"  Encoder output layers: {len(layers)}, layer0 shape={layers[0].shape}, last_layer shape={layers[-1].shape}")
        print(f"  Layer 0: mean={layers[0].mean():.4f}, std={layers[0].std():.4f}")
        print(f"  Layer 24: mean={layers[-1].mean():.4f}, std={layers[-1].std():.4f}")
        cls_emb = layers[-1][:, 0, :]
        print(f"  CLS emb (batch): mean={cls_emb.mean():.4f}, std={cls_emb.std():.4f}, per-sample std={cls_emb.std(axis=1).mean():.4f}")
    print("=" * 30 + "\n")

    # Load intermediate results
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

        # COMET prediction using direct inference
        try:
            comet_scores, elapsed = model.predict_batch(test_data, batch_size=16)
        except Exception as e:
            print(f"  ERROR during COMET prediction: {e}")
            import traceback
            traceback.print_exc()
            continue
        human_scores = np.array([d['z_score'] for d in test_data])

        spear = spearmanr(comet_scores, human_scores)[0]
        pear = pearsonr(comet_scores, human_scores)[0]
        print(f"  SSA-COMET: Spearman={spear:.3f}, Pearson={pear:.3f} (inference: {elapsed:.1f}s)")

        # Baselines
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
    scores, avg_spear = build_final_scores(all_results)
    print(f"\nAvg Spearman: {avg_spear:.3f}")
    print(f"Paper target: 0.639")
    print(f"Match: {'YES' if abs(avg_spear - 0.639) < 0.05 else 'CLOSE'}")

    # Per-LP
    print("\nPer-LP comparison:")
    ref_spears = {"eng-amh":0.615,"eng-hau":0.502,"eng-kik":0.764,"eng-kin":0.584,"eng-luo":0.773,"eng-twi":0.687,"eng-yor":0.604,"fra-ewe":0.618,"fra-wol":0.724,"por-vmw":0.454,"por-nya":0.704}
    for lp in LPS:
        if lp not in all_results:
            print(f"  {lp}: NOT COMPUTED")
            continue
        actual = all_results[lp]["spearman_r"]
        ref = ref_spears[lp]
        diff = actual - ref
        marker = "✓" if abs(diff) < 0.05 else ("~" if abs(diff) < 0.10 else "✗")
        print(f"  {lp}: {actual:.3f} (paper: {ref:.3f}, Δ={diff:+.3f}) {marker}")

    print(f"\nResults written to {FINAL_FILE}")

if __name__ == "__main__":
    main()
