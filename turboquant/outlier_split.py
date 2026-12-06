"""Outlier-channel splitting (Section 4.3 of arXiv:2504.19874).

The paper's strongest KV-cache results use *non-integer effective
bit-widths*: split the channels into two groups and run two independent
TurboQuant instances at different bit-widths.  The paper's own example:
128 total channels, 32 "outlier" channels at 3-bit + 96 regular channels at
2-bit gives an effective bit-width of (32*3 + 96*2)/128 = 2.5.

IMPORTANT IMPLEMENTATION CHOICE (explicitly flagged): the paper says the
outlier/non-outlier split is "consistent with prior work" (citing QJL
[63] and RotateKV [51]) but does *not* specify the exact rule for deciding
which channels are outliers.  :func:`select_outlier_channels` therefore
implements a documented heuristic -- top channels by mean absolute value
(or variance) over a calibration batch -- and this choice should not be
mistaken for a paper-specified detail.

The two sub-quantizers can be any mix of :class:`TurboQuantMSE` and
:class:`TurboQuantProd`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .mse_quantizer import TurboQuantMSE
from .prod_quantizer import TurboQuantProd

__all__ = ["select_outlier_channels", "SplitCodes", "OutlierSplitQuantizer", "make_split_quantizer"]


def select_outlier_channels(
    calibration_data: np.ndarray,
    num_outliers: int,
    method: str = "magnitude",
) -> np.ndarray:
    """Heuristically pick the indices of the ``num_outliers`` outlier channels.

    NOTE: heuristic -- the TurboQuant paper does not specify the outlier
    selection rule (see module docstring).  Two options are offered:

    * ``method="magnitude"`` (default): rank channels by the mean absolute
      value over the calibration batch.  Matches the common "outlier
      channels carry anomalously large activations" intuition used by prior
      work in KV-cache quantization.
    * ``method="variance"``: rank channels by empirical variance.

    Parameters
    ----------
    calibration_data: array ``(n, d)`` (a single vector is also accepted).

    Returns
    -------
    Sorted integer array of selected channel indices.
    """
    data = np.atleast_2d(np.asarray(calibration_data, dtype=np.float64))
    if num_outliers < 0 or num_outliers > data.shape[1]:
        raise ValueError(
            f"num_outliers must be in [0, {data.shape[1]}], got {num_outliers}"
        )
    if method == "magnitude":
        score = np.mean(np.abs(data), axis=0)
    elif method == "variance":
        score = np.var(data, axis=0)
    else:
        raise ValueError(
            f"Unknown method {method!r}; expected 'magnitude' or 'variance'"
        )
    # Top-k by score, returned sorted (ascending channel index) so the
    # channel subsets are deterministic and order-independent.
    top = np.argsort(score, kind="stable")[::-1][:num_outliers]
    return np.sort(top)


@dataclass
class SplitCodes:
    """Quantized representation produced by :class:`OutlierSplitQuantizer`."""

    outlier_codes: object  # MSECodes or ProdCodes for the outlier block
    regular_codes: object  # MSECodes or ProdCodes for the regular block
    single: bool = False


class OutlierSplitQuantizer:
    """Two-block, mixed-bit-width TurboQuant (Section 4.3 of the paper).

    Wraps one quantizer for the outlier channels (higher bit-width) and one
    for the regular channels (lower bit-width).  The effective bit-width is

        (n_out * b_out + n_reg * b_reg) / d

    e.g. the paper's example: (32*3 + 96*2)/128 = 2.5 for d=128 with
    32 outliers at 3-bit and 96 regular channels at 2-bit.
    """

    def __init__(
        self,
        outlier_channels: np.ndarray,
        outlier_quantizer: TurboQuantMSE | TurboQuantProd,
        regular_quantizer: TurboQuantMSE | TurboQuantProd,
    ):
        self.outlier_channels = np.sort(
            np.asarray(outlier_channels, dtype=np.int64).ravel()
        )
        if len(self.outlier_channels) > 0 and np.any(
            np.diff(self.outlier_channels) == 0
        ):
            raise ValueError("outlier_channels contains duplicates")
        self._out_q = outlier_quantizer
        self._reg_q = regular_quantizer
        if self._out_q.dim != len(self.outlier_channels):
            raise ValueError(
                "outlier_quantizer.dim must equal len(outlier_channels): "
                f"{self._out_q.dim} != {len(self.outlier_channels)}"
            )
        self.dim = self._out_q.dim + self._reg_q.dim
        mask = np.ones(self.dim, dtype=bool)
        mask[self.outlier_channels] = False
        self._regular_channels = np.arange(self.dim)[mask]
        if self._reg_q.dim != len(self._regular_channels):
            raise ValueError("regular_quantizer.dim does not match the remaining channels")

    @property
    def regular_channels(self) -> np.ndarray:
        return self._regular_channels.copy()

    @property
    def effective_bit_width(self) -> float:
        """Mixed bit-width, e.g. (32*3 + 96*2)/128 = 2.5."""
        return (
            self._out_q.bit_width * self._out_q.dim
            + self._reg_q.bit_width * self._reg_q.dim
        ) / self.dim

    # ------------------------------------------------------------------ #
    def quantize(self, x) -> SplitCodes:
        """Quantize a single vector ``(d,)`` or a batch ``(n, d)``."""
        X = np.asarray(x, dtype=np.float64)
        single = X.ndim == 1
        X = np.atleast_2d(X)
        if X.shape[-1] != self.dim:
            raise ValueError(
                f"Expected trailing dimension {self.dim}, got {X.shape[-1]}"
            )
        return SplitCodes(
            outlier_codes=self._out_q.quantize(X[:, self.outlier_channels]),
            regular_codes=self._reg_q.quantize(X[:, self._regular_channels]),
            single=single,
        )

    def dequantize(self, codes: SplitCodes) -> np.ndarray:
        """Reconstruct vectors from :meth:`quantize` output."""
        if not isinstance(codes, SplitCodes):
            raise TypeError(
                "dequantize expects the SplitCodes object returned by quantize"
            )
        n_rows = 1 if codes.single else codes.outlier_codes.norms.shape[0]
        Xhat = np.zeros((n_rows, self.dim), dtype=np.float64)
        Xhat[:, self.outlier_channels] = self._out_q.dequantize(codes.outlier_codes)
        Xhat[:, self._regular_channels] = self._reg_q.dequantize(codes.regular_codes)
        return Xhat[0] if codes.single else Xhat


def make_split_quantizer(
    calibration_data: np.ndarray,
    outlier_bit_width: int,
    regular_bit_width: int,
    outlier_channels: np.ndarray | None = None,
    num_outliers: int | None = None,
    method: str = "magnitude",
    seed: int | np.random.SeedSequence | None = 0,
    quantizer_cls: type = TurboQuantMSE,
) -> OutlierSplitQuantizer:
    """Convenience factory: pick outlier channels from calibration data
    (or use the explicitly provided ``outlier_channels``) and build the
    two-block quantizer with :class:`TurboQuantMSE` (default) or
    :class:`TurboQuantProd`.
    """
    data = np.atleast_2d(np.asarray(calibration_data, dtype=np.float64))
    dim = data.shape[1]
    if outlier_channels is None:
        if num_outliers is None:
            raise ValueError("Provide either outlier_channels or num_outliers")
        outlier_channels = select_outlier_channels(data, num_outliers, method=method)
    else:
        outlier_channels = np.asarray(outlier_channels, dtype=np.int64).ravel()
    n_regular = dim - len(outlier_channels)
    return OutlierSplitQuantizer(
        outlier_channels=outlier_channels,
        outlier_quantizer=quantizer_cls(len(outlier_channels), outlier_bit_width, seed=seed),
        regular_quantizer=quantizer_cls(n_regular, regular_bit_width, seed=seed),
    )

