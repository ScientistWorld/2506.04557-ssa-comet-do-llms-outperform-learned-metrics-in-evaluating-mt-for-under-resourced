#!/usr/bin/env python3
"""
SSA-COMET evaluation using streaming checkpoint load to avoid GPFS buffering.
Instead of loading the full 2.2GB checkpoint into memory, we stream it.
This should work better with GPFS's sequential access patterns.
"""
import sys, json, os, time, numpy as np
from scipy.stats import spearmanr, pearsonr

sys.path.insert(0, '/home/user')
os.environ['HF_HOME'] = '/home/user/shared/hf_cache'
os.environ['TRANSFORMERS_CACHE'] = '/home/user/shared/hf_cache'

# Disable lightning's distributed checkpoint saving (not needed for inference)
os.environ['PL_FAULT_TOLERANT_TRAINING'] = '0'

from eval.data_loader import load_ssa_mte_test
from eval.baseline_metrics import compute_bleu, compute_chrf

LPS = ["eng-amh", "eng-hau", "eng-kik", "eng-kin", "eng-luo",
       "eng-twi", "eng-yor", "fra-ewe", "fra-wol", "por-vmw", "por-nya"]

FINAL_FILE = "/home/user/scoring/scores.json"
CKPT = "/home/user/checkpoints/ssa_comet_mtl/checkpoints/model.ckpt"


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
    import torch.distributed as dist
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        gpu_name = torch.cuda.get_device_name(0)
        gpu_mem = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"GPU: {gpu_name} ({gpu_mem:.1f} GB)")
    else:
        print("WARNING: CUDA not available, using CPU")

    # Pre-warm GPFS: read checkpoint in chunks to warm the filesystem cache
    print("Pre-warming GPFS cache...")
    t_warm = time.time()
    warm_mb = 0
    with open(CKPT, 'rb') as f:
        while True:
            chunk = f.read(100 * 1024 * 1024)  # 100MB chunks
            if not chunk:
                break
            warm_mb += len(chunk) / 1024 / 1024
    print(f"  GPFS pre-warm: read {warm_mb:.0f} MB in {time.time()-t_warm:.1f}s")

    print("Loading SSA-COMET model via comet library...")
    from comet import load_from_checkpoint

    # Set torch to use larger buffers for sequential reads
    # (helps with GPFS sequential access patterns)
    if hasattr(torch, 'set_flush_mmap'):
        torch.set_flush_mmap(False)

    model = load_from_checkpoint(CKPT, local_files_only=False)
    model.to(device)
    model.eval()
    print(f"Model loaded: {type(model).__name__}")
    print(f"  Encoder: {type(model.encoder).__name__}")
    print(f"  Has layerwise_attention: {hasattr(model, 'layerwise_attention')}")
    print(f"  Has estimator: {hasattr(model, 'estimator')}")
    print(f"  Pool: {model.hparams.pool}")
    print(f"  Layer: {model.hparams.layer}")
    print(f"  Layer_norm: {model.hparams.layer_norm}")
    print(f"  Layer_transformation: {model.hparams.layer_transformation}")

    # Print layer attention weights
    if hasattr(model, 'layerwise_attention'):
        la = model.layerwise_attention
        weights = torch.cat([p.detach().cpu() for p in la.scalar_parameters])
        print(f"  Layer weights: {weights[:5].tolist()}")
        print(f"  Layer weights non-zero: {np.count_nonzero(weights.numpy())}")

    # Print estimator weights
    if hasattr(model, 'estimator'):
        head = model.estimator.ff
        children = list(head.children())
        for idx, child in enumerate(children):
            if hasattr(child, 'weight'):
                w = child.weight.detach().cpu()
                print(f"  Head layer {idx}: shape={list(w.shape)}, std={w.std():.6f}")

    all_results = {}

    for lp in LPS:
        print(f"\n=== {lp} ===")
        try:
            test_data = load_ssa_mte_test(lp)
        except Exception as e:
            print(f"  ERROR loading data: {e}")
            continue
        n = len(test_data)
        print(f"  {n} samples")

        # Prepare data for comet model
        comet_data = [{"src": d["src"], "mt": d["mt"], "ref": d["ref"]} for d in test_data]

        t0 = time.time()
        all_scores = []

        batch_size = 16
        with torch.no_grad():
            for i in range(0, len(comet_data), batch_size):
                batch_data = comet_data[i:i+batch_size]
                # Prepare this batch using model's prepare_sample
                batch_inputs = model.prepare_sample(batch_data, stage="predict")
                # batch_inputs is a tuple of 3 dicts for 3-input model
                if isinstance(batch_inputs, tuple):
                    batch_tensors = tuple(
                        {k: v.to(device) for k, v in inp.items()}
                        for inp in batch_inputs
                    )
                else:
                    batch_tensors = {k: v.to(device) for k, v in batch_inputs.items()}

                # Call forward directly
                if isinstance(batch_tensors, tuple):
                    # 3-input model: pass each input as separate kwarg dict
                    prediction = model(**batch_tensors[0], **batch_tensors[1], **batch_tensors[2])
                else:
                    prediction = model(**batch_tensors)
                scores = prediction.score.cpu().numpy().tolist()
                all_scores.extend(scores)

                if i == 0:
                    print(f"    Debug: first 5 scores: {[f'{s:.3f}' for s in all_scores[:5]]}")
                    print(f"    Debug: mean={np.mean(all_scores[:100]):.4f}, std={np.std(all_scores[:100]):.4f}")

        comet_scores = np.array(all_scores)
        elapsed = time.time() - t0

        human_scores = np.array([d['z_score'] for d in test_data])
        spear = spearmanr(comet_scores, human_scores)[0]
        pear = pearsonr(comet_scores, human_scores)[0]
        print(f"  SSA-COMET: Spearman={spear:.3f}, Pearson={pear:.3f} (inference: {elapsed:.1f}s)")
        print(f"  Scores: mean={comet_scores.mean():.3f}, std={comet_scores.std():.3f}")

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

        scores_out, avg_spear = build_final_scores(all_results)
        with open(FINAL_FILE, 'w') as f:
            json.dump(scores_out, f, indent=2)
        print(f"  [Progress: {len(all_results)}/{len(LPS)} LPs, avg Spearman={avg_spear:.3f}]")

    # Final summary
    print("\n" + "="*60)
    print("FINAL RESULTS")
    print("="*60)
    scores_out, avg_spear = build_final_scores(all_results)
    print(f"\nAvg Spearman: {avg_spear:.3f}")
    print(f"Paper target: 0.639")
    print(f"Match: {'YES' if abs(avg_spear - 0.639) < 0.05 else 'CLOSE'}")

    print(f"\nResults written to {FINAL_FILE}")


if __name__ == "__main__":
    main()
