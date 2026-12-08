"""Smoke test: QuantizedKVCache with a real transformers model (GPT-2, CPU).

Verifies:
1. full_precision quantized cache reproduces a plain DynamicCache's
   outputs *exactly* (harness correctness).
2. fp8 / int8 / turboquant caches run end-to-end and produce finite,
   sane outputs (quality strictly bounded by the reconstructions).
3. Memory accounting: bits_per_channel matches each method's contract
   (16 / 8 / 8 / b), rows_quantized counts every (layer, K/V) append.
"""
import sys
sys.path.insert(0, ".")

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

from evaluation.kv_cache.kv_quantizer import (
    QuantizedKVCache,
    make_row_quantizer,
)

MODEL = "gpt2"
torch.manual_seed(0)

tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL)
model.eval()

input_ids = tok("The quick brown fox jumps over the lazy dog and", return_tensors="pt").input_ids


def run(model, ids, cache):
    # NOTE: transformers 5.x model forward still names this arg
    # ``past_key_values``; passing ``cache=`` is silently swallowed by
    # **kwargs, the model never writes, and every check below becomes
    # vacuous.  The seq-length assertion after the run guards exactly that
    # failure mode.
    with torch.no_grad():
        out = model(input_ids=ids, past_key_values=cache, use_cache=True)
    assert cache.get_seq_length() == ids.shape[1], (
        f"cache captured {cache.get_seq_length()} tokens, expected "
        f"{ids.shape[1]} -- the model did not write to the cache!"
    )
    return out.logits


# --- 1. full precision == plain DynamicCache, exactly ------------------- #
ref_cache = DynamicCache()
ref_logits = run(model, input_ids, ref_cache)

fp_cache = QuantizedKVCache(lambda d: make_row_quantizer("full_precision", d))
fp_logits = run(model, input_ids, fp_cache)

max_err = (ref_logits - fp_logits).abs().max().item()
assert max_err == 0.0, f"full_precision cache must be bit-exact, got {max_err}"
print(f"[1] full_precision == DynamicCache bit-exact: max|diff| = {max_err}")

# --- 2. quantized methods run end-to-end -------------------------------- #
def try_method(name, **kw):
    cache = QuantizedKVCache(
        lambda d: make_row_quantizer(name, d, seed=0, **kw)
    )
    logits = run(model, input_ids, cache)
    assert torch.isfinite(logits).all(), f"{name}: non-finite logits"
    bpc = cache.bits_per_channel()
    comp = cache.compression_ratio_vs_fp16()
    rows = cache.rows_quantized()
    print(
        f"[2] {name:<22} bits/ch={bpc:>5.2f}  x_fp16={comp:>6.2f}  "
        f"rows={rows}  max|dlogits|={ (logits - ref_logits).abs().max().item():.4f}"
    )
    return bpc


bpc_fp8 = try_method("fp8")
bpc_i8 = try_method("int8")
bpc_tq2 = try_method("turboquant", bit_width=2)
bpc_tq4 = try_method("turboquant", bit_width=4)
bpc_tq_mix = try_method(
    "turboquant", outlier_fraction=0.25, outlier_bit_width=4,
    regular_bit_width=2,
)  # paper's mixed 2.5-bit split

# --- 3. accounting contracts --------------------------------------------- #
assert bpc_fp8 == 8.0
assert bpc_i8 == 8.0
assert bpc_tq2 == 2.0
assert bpc_tq4 == 4.0
assert abs(bpc_tq_mix - 2.5) < 1e-9, bpc_tq_mix

# rows: one row per (layer, K/V, head, token) -- the paper's own KV unit:
# its "d=128 channels, 32 outliers" example is Llama's per-head KV row
# (head_dim=128), so the quantization unit here is the head_dim row too.
# GPT-2: 12 layers x 2 (K,V) x 12 heads x 10 tokens = 2880.
n_layers = model.config.n_layer
n_heads = model.config.n_head
n_tok = input_ids.shape[1]
expected_rows = n_layers * 2 * n_heads * n_tok
assert fp_cache.rows_quantized() == expected_rows, (
    fp_cache.rows_quantized(), expected_rows
)
print(f"[3] accounting contracts hold (rows = {expected_rows} = "
      f"{n_layers} layers x 2 x {n_heads} heads x {n_tok} tokens)")

# --- 4. degradation is monotone in bits ---------------------------------- #
def max_err_of(name, **kw):
    cache = QuantizedKVCache(lambda d: make_row_quantizer(name, d, seed=0, **kw))
    logits = run(model, input_ids, cache)
    return (logits - ref_logits).abs().max().item()

e2 = max_err_of("turboquant", bit_width=2)
e4 = max_err_of("turboquant", bit_width=4)
e8 = max_err_of("int8")
print(f"[4] max|dlogits|: tq_b2={e2:.4f}  tq_b4={e4:.4f}  int8={e8:.4f}")
assert e4 < e2, "higher bit-width must reduce error"
print("ALL KV-CACHE SMOKE CHECKS PASSED")
