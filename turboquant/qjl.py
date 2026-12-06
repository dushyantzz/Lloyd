"""QJL -- the Quantized Johnson-Lindenstrauss transform.

NOTE: this is *not* a TurboQuant contribution.  QJL is a separate, previously
published method (Zandieh, Daliri, Han, "QJL: 1-Bit Quantized JL Transform
for KV Cache Quantization with Zero Overhead", arXiv:2406.03482; cited as
reference [62] by the TurboQuant paper).  TurboQuant's inner-product quantizer
(Algorithm 2) *uses* QJL on the quantization residual, so it is implemented
here as its own clearly-named module per Definition 1 of the TurboQuant
paper:

    Q_qjl(x)     = sign(S @ x),            S in R^{d x d}, i.i.d. N(0,1)
    Q_qjl^{-1}(z) = sqrt(pi/2)/d * S^T z,  z in {-1,+1}^d

Lemma 4 of the paper: for any fixed x and y, over the randomness of S,

    E[<y, Q_qjl^{-1}(Q_qjl(x))>] = <y, x>              (unbiasedness)
    Var(...) <= (pi/(2d)) * ||y||_2^2 * ||x||_2^2       (variance bound)

The dequantizer below also takes the vector's norm ``gamma = ||x||_2`` and
returns an unbiased estimate of ``x`` itself (scaling the raw Definition-1
dequantizer by ``gamma`` makes it unbiased for the full vector, not just its
direction; this is exactly how Algorithm 2 uses QJL on the residual).
"""

from __future__ import annotations

from typing import Union

import numpy as np

__all__ = ["QJL"]


class QJL:
    """Quantized Johnson-Lindenstrauss sketch (Definition 1 / arXiv:2406.03482).

    Parameters
    ----------
    dim: vector dimensionality ``d``.
    seed: seed for the Gaussian projection matrix ``S``.
    """

    def __init__(self, dim: int, seed: int | np.random.SeedSequence | None = None):
        if dim <= 0:
            raise ValueError(f"dim must be positive, got {dim}")
        self.dim = int(dim)
        rng = np.random.default_rng(seed)
        self.S = rng.standard_normal((self.dim, self.dim))

    def _prepare(self, r: Union[np.ndarray, "list"]) -> tuple[np.ndarray, bool]:
        R = np.asarray(r, dtype=np.float64)
        single = R.ndim == 1
        R = np.atleast_2d(R)
        if R.shape[-1] != self.dim:
            raise ValueError(
                f"Expected trailing dimension {self.dim}, got {R.shape[-1]}"
            )
        return R, single

    def quantize(self, r: Union[np.ndarray, "list"]) -> tuple[np.ndarray, bool]:
        """Return ``(sign(S @ r), single)`` -- one sign bit per coordinate."""
        R, single = self._prepare(r)
        signs = np.sign(R @ self.S.T).astype(np.int8)
        return signs, single

    def dequantize(
        self,
        signs: np.ndarray,
        gamma: np.ndarray | None = None,
        single: bool = False,
    ) -> np.ndarray:
        """Unbiased reconstruction: ``sqrt(pi/2)/d * gamma * S^T z``.

        ``gamma`` is the L2 norm of the vector that was sketched (per
        Algorithm 2, the residual norm).  Passing ``gamma=None`` reproduces
        the raw Definition-1 dequantizer of the unit-scaled sketch.
        """
        Z = np.atleast_2d(np.asarray(signs, dtype=np.float64))
        # S^T z = z @ S
        out = np.sqrt(np.pi / 2.0) / self.dim * (Z @ self.S)
        if gamma is not None:
            out = out * np.asarray(gamma, dtype=np.float64)[..., None]
        return out[0] if single else out
