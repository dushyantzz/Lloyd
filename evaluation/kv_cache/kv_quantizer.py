"""KV-cache quantization hooks for the transformers library (Track A).

The paper's KV-cache experiments (Sections 4.2-4.3) quantize each layer's
K/V states *per token per head* along the head dimension (head_dim = 128
for Llama-3.1-8B -- exactly the channel count in the paper's Section 4.3
outlier-split example).  This module implements that faithfully:

* :class:`TurboQuantRowQuantizer` quantizes each (batch, head, token) row
  of the cache with the same library quantizers used elsewhere in this
  project (``TurboQuantProd`` by default -- inner-product-unbiased, as the
  attention output is a linear function of cached values and keys -- or
  ``TurboQuantMSE``), with optional outlier-channel splitting.
* :class:`FP8RowQuantizer` -- the e4m3 FP8 KV-cache baseline the spec
  mandates must never be omitted.  Plain cast to ``torch.float8_e4m3fn``
  (no scaling): the standard "FP8 KV cache" configuration.
* :class:`Int8RowQuantizer` -- classic per-row min/max INT8.
* :class:`FullPrecisionRowQuantizer` -- the uncompressed reference.

Integration with transformers 5.x: :class:`QuantizedKVCache` subclasses
``DynamicCache``; every cache write goes through our
:class:`QuantizedKVLayer.update`, which quantizes the newly appended rows
(online/streaming -- previously quantized rows are never re-encoded) and
hands attention the reconstructed full-precision tensors.  Codes are kept
for honest memory accounting (``bits_per_channel``), which is the number
the paper's compression claims are made against (fp16 storage baseline).

Honest scope note: this is a *quality evaluation* hook, not a fused
inference kernel -- reconstruction is done in PyTorch so quality matches
what a production kernel would compute, but wall-clock speedup is not
claimed anywhere.
"""

from __future__ import annotations

from functools import partial

import numpy as np

try:
    import torch
    from transformers.cache_utils import DynamicCache, DynamicLayer
    _HAS_TORCH = True
except ImportError:  # pragma: no cover - torch is a hard dep of Track A
    _HAS_TORCH = False
    raise ImportError(
        "Track A (kv_cache) requires torch and transformers: "
        "pip install torch transformers"
    )

from turboquant import (
    OutlierSplitQuantizer,
    TurboQuantMSE,
    TurboQuantProd,
)

__all__ = [
    "FullPrecisionRowQuantizer",
    "FP8RowQuantizer",
    "Int8RowQuantizer",
    "TurboQuantRowQuantizer",
    "make_row_quantizer",
    "QuantizedKVLayer",
    "QuantizedKVCache",
]


class BaseRowQuantizer:
    """Quantizes cache rows ``(n, d)``; subclasses count honest memory."""

    name = "base"
    #: extra stored fp32 floats per row beyond the per-channel codes
    floats_per_row = 0.0

    def __init__(self, dim: int, seed: int = 0):
        self.dim = int(dim)
        self.seed = int(seed)
        self.rows_quantized = 0

    def quantize_rows(self, rows: "torch.Tensor") -> "torch.Tensor":
        """Quantize and reconstruct; updates the memory counters."""
        self.rows_quantized += rows.shape[0]
        return rows

    def bits_per_row(self) -> float:
        return self.bits_per_channel * self.dim + 32.0 * self.floats_per_row

    @property
    def bits_per_channel(self) -> float:
        raise NotImplementedError

    def memory_bits(self) -> float:
        """Total code storage for everything quantized so far."""
        return self.bits_per_row() * self.rows_quantized


class FullPrecisionRowQuantizer(BaseRowQuantizer):
    """Uncompressed fp16-cache reference (the storage baseline)."""

    name = "full_precision"

    @property
    def bits_per_channel(self) -> float:
        return 16.0  # fp16 production baseline


class FP8RowQuantizer(BaseRowQuantizer):
    """FP8 e4m3 KV cache -- the baseline the spec mandates must always be
    reported (Section 4.4).  Plain dtype cast, no per-head rescaling: the
    standard FP8 configuration; K/V magnitudes fit e4m3's +/-448 range."""

    name = "fp8"

    @property
    def bits_per_channel(self) -> float:
        return 8.0

    def quantize_rows(self, rows):
        self.rows_quantized += rows.shape[0]
        return rows.to(torch.float8_e4m3fn).to(rows.dtype)


class Int8RowQuantizer(BaseRowQuantizer):
    """Classic per-row min/max INT8 scalar quantization."""

    name = "int8"
    floats_per_row = 2.0  # scale + zero-point

    @property
    def bits_per_channel(self) -> float:
        return 8.0

    def quantize_rows(self, rows):
        self.rows_quantized += rows.shape[0]
        lo = rows.min(dim=-1, keepdim=True).values
        hi = rows.max(dim=-1, keepdim=True).values
        span = torch.where(hi > lo, hi - lo, torch.ones_like(hi))
        scale = 127.0 / span
        codes = torch.clamp(torch.rint((rows - lo) * scale), -127.0, 127.0)
        return codes / scale + lo

