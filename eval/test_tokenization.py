#!/usr/bin/env python3
"""Test tokenizer behavior for sequence concatenation."""
import sys, os
sys.path.insert(0, '/home/user')
os.environ['HF_HOME'] = '/home/user/data/downloads/hf_cache'
os.environ['TRANSFORMERS_CACHE'] = '/home/user/data/downloads/hf_cache'

from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained(
    '/home/user/data/downloads/afro_xlmr',
    local_files_only=True,
    trust_remote_code=True
)

print(f"Tokenizer model max length: {tokenizer.model_max_length}")
print(f"CLS token: {tokenizer.cls_token} (id={tokenizer.cls_token_id})")
print(f"SEP token: {tokenizer.sep_token} (id={tokenizer.sep_token_id})")
print(f"PAD token: {tokenizer.pad_token} (id={tokenizer.pad_token_id})")

# Test 1: Tokenize individual texts
mt = "Neymar scored the winning goal in the final match."
src = "Neymar akayi ku bura babona injyana yuzuye."

mt_enc = tokenizer(mt, return_tensors="pt")
src_enc = tokenizer(src, return_tensors="pt")

print(f"\n=== Individual tokenization ===")
print(f"MT: ids={mt_enc['input_ids'][0].tolist()}")
print(f"    mask={mt_enc['attention_mask'][0].tolist()}")
print(f"MT tokens: {tokenizer.convert_ids_to_tokens(mt_enc['input_ids'][0])}")
print(f"SRC: ids={src_enc['input_ids'][0].tolist()}")
print(f"    mask={src_enc['attention_mask'][0].tolist()}")
print(f"SRC tokens: {tokenizer.convert_ids_to_tokens(src_enc['input_ids'][0])}")

# Check size_separator
print(f"\n=== Special token behavior ===")
# Does build_inputs_with_special_tokens use 1 or 2 SEP tokens?
test_ids = tokenizer.build_inputs_with_special_tokens(
    tokenizer.encode("hello", add_special_tokens=False),
    tokenizer.encode("world", add_special_tokens=False)
)
print(f"build_inputs_with_special_tokens(['hello'], ['world']): {test_ids}")
print(f"Tokens: {tokenizer.convert_ids_to_tokens(test_ids)}")

# Test 2: What does the comet stripping produce?
mt_ids_full = mt_enc["input_ids"][0].tolist()
mt_len = mt_enc["attention_mask"][0].sum().item()
print(f"\n=== Comet concat_sequences stripping ===")
print(f"mt_ids[:mt_len] = {mt_ids_full[:mt_len]}")
mt_ids_comet = mt_ids_full[:mt_len]
print(f"  tokens: {tokenizer.convert_ids_to_tokens(mt_ids_comet)}")

src_ids_full = src_enc["input_ids"][0].tolist()
src_len = src_enc["attention_mask"][0].sum().item()
src_ids_comet = src_ids_full[1:src_len-1]  # strip CLS and SEP
print(f"src_ids[1:src_len-1] = {src_ids_comet}")
print(f"  tokens: {tokenizer.convert_ids_to_tokens(src_ids_comet)}")

# Comet 2-input sequence
seq_comet = tokenizer.build_inputs_with_special_tokens(mt_ids_comet, src_ids_comet)
print(f"\nComet 2-input seq: {seq_comet}")
print(f"Tokens: {tokenizer.convert_ids_to_tokens(seq_comet)}")
print(f"Length: {len(seq_comet)}")

# Test 3: What my current code does (stripping differently)
mt_ids_mine = mt_ids_full[1:]  # strip CLS only
# Find last SEP
last_sep_idx = len([x for x in mt_ids_mine if x == tokenizer.sep_token_id])
last_sep_idx = next((len(mt_ids_mine) - 1 - i for i, x in enumerate(reversed(mt_ids_mine)) if x != tokenizer.sep_token_id), 0)
# Actually, strip trailing SEP too
mt_ids_mine_stripped = []
for k in mt_ids_mine:
    if k == tokenizer.sep_token_id:
        break
    mt_ids_mine_stripped.append(k)
print(f"\nMy MT stripping: {mt_ids_mine_stripped}")
print(f"  tokens: {tokenizer.convert_ids_to_tokens(mt_ids_mine_stripped)}")

src_ids_mine = src_ids_full[1:]  # strip CLS only
src_ids_mine_stripped = []
for k in src_ids_mine:
    if k == tokenizer.sep_token_id:
        break
    src_ids_mine_stripped.append(k)
print(f"My SRC stripping: {src_ids_mine_stripped}")
print(f"  tokens: {tokenizer.convert_ids_to_tokens(src_ids_mine_stripped)}")

# My 2-input sequence
seq_mine = [tokenizer.cls_token_id] + mt_ids_mine_stripped + [tokenizer.sep_token_id, tokenizer.sep_token_id] + src_ids_mine_stripped + [tokenizer.sep_token_id, tokenizer.sep_token_id]
print(f"\nMy 2-input seq: {seq_mine}")
print(f"Tokens: {tokenizer.convert_ids_to_tokens(seq_mine)}")
print(f"Length: {len(seq_mine)}")

# Compare
print(f"\n=== Comparison ===")
print(f"Comet: {seq_comet}")
print(f"Mine:  {seq_mine}")
print(f"Match: {seq_comet == seq_mine}")

# The correct 2-input
correct_2input = tokenizer.build_inputs_with_special_tokens(
    mt_ids_mine_stripped, src_ids_mine_stripped
)
print(f"\nCorrect 2-input (using my stripped + build_inputs): {correct_2input}")
print(f"Tokens: {tokenizer.convert_ids_to_tokens(correct_2input)}")

# The correct 3-input
ref = "Neymar scored the winning goal."
ref_enc = tokenizer(ref, return_tensors="pt")
ref_ids_full = ref_enc["input_ids"][0].tolist()
ref_ids_stripped = []
for k in ref_ids_full[1:]:
    if k == tokenizer.sep_token_id:
        break
    ref_ids_stripped.append(k)

seq1 = tokenizer.build_inputs_with_special_tokens(mt_ids_mine_stripped, src_ids_mine_stripped)
print(f"\n3-input step 1: {seq1}")
print(f"Tokens: {tokenizer.convert_ids_to_tokens(seq1)}")

# For 3-input, strip CLS and last SEP from seq1, then build with ref
seq1_inner = seq1[1:-1]  # strip CLS and last SEP
print(f"seq1[1:-1]: {seq1_inner}")
print(f"Tokens: {tokenizer.convert_ids_to_tokens(seq1_inner)}")

seq2 = tokenizer.build_inputs_with_special_tokens(seq1_inner, ref_ids_stripped)
print(f"\n3-input step 2: {seq2}")
print(f"Tokens: {tokenizer.convert_ids_to_tokens(seq2)}")
print(f"Length: {len(seq2)}")
