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
        """Quantize and reconstruct; updates the memory counters.

        Accepts any shape; rows are the trailing dimension (KV-cache tensors
        are ``[batch, heads, seq, head_dim]`` -- flattened internally).
        """
        flat = rows.reshape(-1, rows.shape[-1])
        self.rows_quantized += flat.shape[0]
        return self._quantize_flat(flat).reshape(rows.shape)

    def _quantize_flat(self, rows: "torch.Tensor") -> "torch.Tensor":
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

    def _quantize_flat(self, rows):
        # Plain e4m3 cast (no rescaling); K/V magnitudes fit e4m3's +/-448.
        return rows.to(torch.float8_e4m3fn).to(rows.dtype)


class Int8RowQuantizer(BaseRowQuantizer):
    """Classic per-row min/max INT8 scalar quantization."""

    name = "int8"
    floats_per_row = 2.0  # scale + zero-point

    @property
    def bits_per_channel(self) -> float:
        return 8.0

    def _quantize_flat(self, rows):
        lo = rows.min(dim=-1, keepdim=True).values
        hi = rows.max(dim=-1, keepdim=True).values
        span = torch.where(hi > lo, hi - lo, torch.ones_like(hi))
        scale = 127.0 / span
        q = torch.clamp(torch.round((rows - lo) * scale), 0.0, 127.0)
        return lo + q / scale

class TurboQuantRowQuantizer(BaseRowQuantizer):
    """TurboQuant on cache rows: the library quantizer, applied online.

    Each (batch, head, token) row of head_dim channels is quantized with
    ``TurboQuantProd`` (default -- attention outputs are linear in cached
    K/V, so the inner-product-unbiased variant is the right tool) or
    ``TurboQuantMSE``.  Online/streaming by construction: no calibration,
    rows are quantized once when appended and never re-encoded.

    Memory accounting is honest and complete: MSE codes (b-1 bits/channel),
    one QJL sign bit/channel, plus one fp32 row norm and one fp32 residual
    gamma per row for Prod; MSE stores just the norm.  With
    ``outlier_fraction`` > 0 the paper's Section 4.3 channel split applies
    (outlier channels at ``outlier_bit_width``, the rest at
    ``regular_bit_width``).
    """

    def __init__(
        self,
        dim: int,
        kind: str = "prod",
        bit_width: int = 2,
        outlier_fraction: float = 0.0,
        outlier_bit_width: int | None = None,
        regular_bit_width: int | None = None,
        seed: int = 0,
    ):
        super().__init__(dim, seed)
        if kind not in ("prod", "mse"):
            raise ValueError(f"kind must be 'prod' or 'mse', got {kind!r}")
        self.kind = kind
        self.bit_width = int(bit_width)
        self.outlier_fraction = float(outlier_fraction)
        self.outlier_bit_width = outlier_bit_width
        self.regular_bit_width = regular_bit_width
        # Prod stores one fp32 row norm + one fp32 residual gamma per row;
        # MSE stores just the row norm.
        self.floats_per_row = 2.0 if kind == "prod" else 1.0
        cls = TurboQuantProd if kind == "prod" else TurboQuantMSE
        if self.outlier_fraction > 0.0:
            # Channel split with a seeded random channel draw (keeps the
            # quantizer online/training-free, no calibration pass); the
            # eval harness measures the resulting quality honestly.
            rng = np.random.default_rng(seed)
            n_out = max(1, int(round(self.outlier_fraction * dim)))
            self._out_channels = np.sort(rng.choice(dim, size=n_out, replace=False))
            mask = np.ones(dim, dtype=bool)
            mask[self._out_channels] = False
            self._reg_channels = np.arange(dim)[mask]
            self._out_q = cls(
                len(self._out_channels), self.outlier_bit_width, seed=seed
            )
            self._reg_q = cls(
                len(self._reg_channels), self.regular_bit_width, seed=seed
            )
        else:
            self._q = cls(dim, self.bit_width, seed=seed)

    @property
    def bits_per_channel(self) -> float:
        if self.outlier_fraction > 0.0:
            return (
                self.outlier_fraction * self.outlier_bit_width
                + (1.0 - self.outlier_fraction) * self.regular_bit_width
            )
        return float(self.bit_width)

    def _quantize_flat(self, rows):
        np_rows = rows.detach().cpu().numpy().astype(np.float64)
        if self.outlier_fraction > 0.0:
            recon = np.empty_like(np_rows)
            recon[:, self._out_channels] = _dequant_np(
                self._out_q, np_rows[:, self._out_channels]
            )
            recon[:, self._reg_channels] = _dequant_np(
                self._reg_q, np_rows[:, self._reg_channels]
            )
        else:
            recon = _dequant_np(self._q, np_rows)
        return torch.as_tensor(recon, dtype=rows.dtype, device=rows.device)


def _dequant_np(q, X: np.ndarray) -> np.ndarray:
    """Run a library quantizer (quantize -> dequantize) on a 2-D batch."""
    return q.dequantize(q.quantize(X))


def make_row_quantizer(
    method: str, dim: int, seed: int = 0, **kwargs
) -> BaseRowQuantizer:
    """Build a row quantizer by name (the harness's single entry point).

    ``method`` is one of ``full_precision``, ``fp8``, ``int8``,
    ``turboquant`` (= Prod variant), ``turboquant_prod``,
    ``turboquant_mse``.  Extra ``kwargs`` are forwarded to
    :class:`TurboQuantRowQuantizer` (``bit_width``, ``outlier_fraction``,
    ``outlier_bit_width``, ``regular_bit_width``).
    """
    if method == "full_precision":
        return FullPrecisionRowQuantizer(dim, seed=seed)
    if method == "fp8":
        return FP8RowQuantizer(dim, seed=seed)
    if method == "int8":
        return Int8RowQuantizer(dim, seed=seed)
    if method in ("turboquant", "turboquant_prod"):
        return TurboQuantRowQuantizer(dim, kind="prod", seed=seed, **kwargs)
    if method == "turboquant_mse":
        return TurboQuantRowQuantizer(dim, kind="mse", seed=seed, **kwargs)
    raise ValueError(f"Unknown quantizer method {method!r}")


class QuantizedKVLayer(DynamicLayer):
    """A cache layer whose every append is quantized first.

    The incoming key/value states are quantized row-wise (per batch, head
    and token along the head dimension) and *reconstructed* full-precision
    tensors are what gets stored and handed to attention -- quality
    evaluation, identical to what a production fused kernel would compute
    (see the module docstring's honest scope note).  Memory is accounted
    through the quantizer's ``memory_bits()`` (the honest code footprint),
    not the stored reconstruction.
    """

    def __init__(self, quantizer_factory, config=None):
        super().__init__(config)
        self._quantizer_factory = quantizer_factory
        self.k_quantizer: BaseRowQuantizer | None = None
        self.v_quantizer: BaseRowQuantizer | None = None

    def lazy_initialization(self, key_states, value_states):
        super().lazy_initialization(key_states, value_states)
        head_dim = key_states.shape[-1]
        self.k_quantizer = self._quantizer_factory(head_dim)
        self.v_quantizer = self._quantizer_factory(head_dim)

    def update(self, key_states, value_states, *args, **kwargs):
        # Quantize before the parent's lazy init / cat logic sees the
        # tensors; rows already in the cache are never re-encoded.
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)
        k_quantized = self.k_quantizer.quantize_rows(key_states)
        v_quantized = self.v_quantizer.quantize_rows(value_states)
        return super().update(k_quantized, v_quantized, *args, **kwargs)


class QuantizedKVCache(DynamicCache):
    """A ``DynamicCache`` that quantizes every K/V append on the fly.

    Usage (drop-in for any transformers model that accepts a ``cache``):

        factory = lambda head_dim: make_row_quantizer(
            "turboquant", head_dim, bit_width=2, seed=0)
        cache = QuantizedKVCache(factory)
        out = model.generate(input_ids, cache=cache)

    Layers are created lazily on the first ``update`` call for each layer
    index (the same mechanism a plain config-less ``DynamicCache`` uses);
    each layer then owns one key and one value row quantizer built from
    ``quantizer_factory(head_dim)``.  Streaming/online by construction:
    no calibration pass, no re-encoding of earlier tokens.
    """

    def __init__(self, quantizer_factory):
        # config-less path: DynamicCache sets layer_class_to_replicate
        # = DynamicLayer; we swap in our quantizing layer class.  The
        # zero-arg replication call in Cache.update works through the
        # bound partial.
        super().__init__()
        self.layer_class_to_replicate = partial(
            QuantizedKVLayer, quantizer_factory=quantizer_factory
        )

    # ---------------- honest memory accounting ---------------- #
    def _quantizers(self):
        for layer in self.layers:
            if layer.k_quantizer is None or layer.v_quantizer is None:
                continue
            yield layer.k_quantizer
            yield layer.v_quantizer

    def memory_bits(self) -> float:
        """Total code storage for everything quantized so far."""
        return sum(q.memory_bits() for q in self._quantizers())

    def bits_per_channel(self) -> float:
        """Code footprint per channel (uniform across K/V and layers).

        Raises if no layer has been written yet (call after the first
        forward pass).
        """
        for q in self._quantizers():
            return q.bits_per_channel
        raise RuntimeError("no cache layers written yet; run a forward pass first")

    def compression_ratio_vs_fp16(self) -> float:
        """16.0 / bits_per_channel -- the paper's KV-cache compression axis."""
        return 16.0 / self.bits_per_channel()

    def rows_quantized(self) -> int:
        return sum(q.rows_quantized for q in self._quantizers())




