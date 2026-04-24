#!/usr/bin/env python3
"""Quick test: check tokenizer behavior and comet loading timing."""
import sys, os, time
sys.path.insert(0, '/home/user')
os.environ['HF_HOME'] = '/home/user/data/downloads/hf_cache'
os.environ['TRANSFORMERS_CACHE'] = '/home/user/data/downloads/hf_cache'

from transformers import AutoTokenizer
import torch

tokenizer = AutoTokenizer.from_pretrained(
    '/home/user/data/downloads/afro_xlmr',
    local_files_only=True,
    trust_remote_code=True
)

print(f"Tokenizer model_max_length: {tokenizer.model_max_length}")
print(f"CLS: {tokenizer.cls_token} (id={tokenizer.cls_token_id})")
print(f"SEP: {tokenizer.sep_token} (id={tokenizer.sep_token_id})")

# Test build_inputs_with_special_tokens
test = tokenizer.build_inputs_with_special_tokens(
    [100, 200], [300, 400]
)
print(f"build_inputs_with_special_tokens([100,200],[300,400]) = {test}")

# Test actual tokenization
mt = "Hello world test sequence"
src = "Bonjour monde test"
mt_enc = tokenizer(mt, return_tensors="pt")
src_enc = tokenizer(src, return_tensors="pt")
mt_ids = mt_enc["input_ids"][0].tolist()
src_ids = src_enc["input_ids"][0].tolist()
print(f"\nMT tokenized: {tokenizer.convert_ids_to_tokens(mt_ids)}")
print(f"SRC tokenized: {tokenizer.convert_ids_to_tokens(src_ids)}")

# Comet stripping approach
mt_len = mt_enc["attention_mask"][0].sum().item()
src_len = src_enc["attention_mask"][0].sum().item()
mt_comet = mt_ids[:mt_len]
src_comet = src_ids[1:src_len-1]
print(f"\nMT (comet strip): {tokenizer.convert_ids_to_tokens(mt_comet)}")
print(f"SRC (comet strip): {tokenizer.convert_ids_to_tokens(src_comet)}")

# 2-input sequence
seq2 = tokenizer.build_inputs_with_special_tokens(mt_comet, src_comet)
print(f"\n2-input seq: {tokenizer.convert_ids_to_tokens(seq2)}")
print(f"Length: {len(seq2)}")

# Test comet load_from_checkpoint
print("\n=== Comet Load Test ===")
t0 = time.time()
try:
    from comet import load_from_checkpoint
    print(f"  comet imported in {time.time()-t0:.2f}s")
    ckpt = '/home/user/data/downloads/ssa_comet_mtl/checkpoints/model.ckpt'
    t1 = time.time()
    model = load_from_checkpoint(ckpt)
    print(f"  Model loaded in {time.time()-t1:.2f}s")
    print(f"  Model type: {type(model).__name__}")
    print(f"  Total: {time.time()-t0:.2f}s")

    # Quick test
    test_data = [{
        "src": "The patient was diagnosed with malaria.",
        "mt": "Umurwayi yarwaye indwara ya malariya.",
        "ref": "The patient was diagnosed with malaria.",
    }]
    preds = model.predict(test_data)
    print(f"  Prediction: {preds}")
    print("SUCCESS")
except Exception as e:
    print(f"FAILED: {e}")
    import traceback
    traceback.print_exc()
