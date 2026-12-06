"""TurboQuant_prod -- the unbiased inner-product quantizer (Algorithm 2).

TurboQuant_mse is *biased* for inner products: the paper shows that at
b = 1 the bias factor is exactly 2/pi, i.e. inner products are shrunk toward
zero by a systematic amount.  Algorithm 2 fixes this by spending one bit
per coordinate on QJL (arXiv:2406.03482), applied to the *residual* left by
an MSE stage that runs at (b-1) bits:

    Quant:    idx <- Quant_mse(x)          # (b-1)-bit MSE stage
              r   <- x - DeQuant_mse(idx)  # residual
              z   <- sign(S r)             # QJL sketch, 1 bit / coordinate
              gamma <- ||r||_2             # one float per vector
    DeQuant:  x_hat <- DeQuant_mse(idx)
                    + sqrt(pi/2)/d * gamma * S^T z

Bit accounting: (b-1) bits/coordinate (MSE) + 1 bit/coordinate (QJL signs)
+ one float per vector for gamma (amortized, negligible for large d)
= effective bit-width b.  At b = 1 the MSE stage is empty (a single
centroid at the origin) and the quantizer degenerates to pure QJL with
distortion pi/(2d), matching the paper's D_prod * d = 1.57 at b = 1.

Non-unit vectors are handled per the paper's own note: the L2 norm is
stored in full float precision, the unit direction is coded, and the
reconstruction (and inner-product estimates) are rescaled by the norm.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .mse_quantizer import MSECodes, TurboQuantMSE
from .qjl import QJL

__all__ = ["TurboQuantProd", "ProdCodes"]


@dataclass
class ProdCodes:
    """Quantized representation produced by :class:`TurboQuantProd`.

    Attributes
    ----------
    mse_indices: (b-1)-bit MSE centroid indices, shape ``(n, d)``; empty
        ``(n, 0)`` when ``bit_width == 1`` (no MSE stage).
    signs: QJL sign bits, int8, shape ``(n, d)``.
    gamma: L2 norm of each residual, shape ``(n,)``.
    norms: L2 norm of each original vector, shape ``(n,)``.
    """

    mse_indices: np.ndarray
    signs: np.ndarray
    gamma: np.ndarray
    norms: np.ndarray
    bit_width: int
    dim: int
    single: bool = False


class TurboQuantProd:
    """Inner-product-optimal, unbiased TurboQuant quantizer (Algorithm 2).

    Parameters
    ----------
    dim: vector dimensionality ``d``.
    bit_width: target average bits per coordinate ``b`` (>= 1).  The MSE
        stage runs at ``b - 1`` bits and QJL contributes the final bit.
    seed: base seed; the MSE rotation and the QJL matrix use derived seeds.
    """

    def __init__(
        self,
        dim: int,
        bit_width: int,
        seed: int | np.random.SeedSequence | None = 0,
        codebook_cache: str | None = None,
    ):
        if dim <= 0:
            raise ValueError(f"dim must be positive, got {dim}")
        if bit_width < 1:
            raise ValueError(f"bit_width must be >= 1, got {bit_width}")
        self.dim = int(dim)
        self.bit_width = int(bit_width)
        # (b-1)-bit MSE stage; at b == 1 there is no MSE stage at all.
        self.mse: TurboQuantMSE | None = None
        if bit_width > 1:
            self.mse = TurboQuantMSE(
                dim, bit_width - 1, seed=seed, codebook_cache=codebook_cache
            )
        # Separate Gaussian matrix for the QJL step (fresh randomness).
        self.qjl = QJL(dim, seed=None if seed is None else int(seed) + 1)

    # ------------------------------------------------------------------ #
    def _prepare(self, x) -> tuple[np.ndarray, bool]:
        X = np.asarray(x, dtype=np.float64)
        single = X.ndim == 1
        X = np.atleast_2d(X)
        if X.shape[-1] != self.dim:
            raise ValueError(
                f"Expected trailing dimension {self.dim}, got {X.shape[-1]}"
            )
        return X, single

    # ------------------------------------------------------------------ #
    def quantize(self, x) -> ProdCodes:
        """Quantize a single vector ``(d,)`` or a batch ``(n, d)``."""
        X, single = self._prepare(x)
        norms = np.linalg.norm(X, axis=-1)
        safe = np.where(norms == 0.0, 1.0, norms)
        U = X / safe[..., None]

        mse_hat = np.zeros_like(U)
        mse_indices = np.zeros((U.shape[0], 0), dtype=np.uint16)
        if self.mse is not None:
            codes = self.mse.quantize(U)
            mse_hat = self.mse.dequantize(codes)
            mse_indices = codes.indices

        residual = U - mse_hat
        gamma = np.linalg.norm(residual, axis=-1)
        signs = np.sign(residual @ self.qjl.S.T).astype(np.int8)
        return ProdCodes(
            mse_indices=mse_indices,
            signs=signs,
            gamma=gamma,
            norms=norms,
            bit_width=self.bit_width,
            dim=self.dim,
            single=single,
        )

    # ------------------------------------------------------------------ #
    def _unit_dequantize(self, codes: ProdCodes) -> np.ndarray:
        """Reconstruct the *unit* vectors (norm scaling applied by caller)."""
        out = np.zeros((codes.signs.shape[0], self.dim), dtype=np.float64)
        if self.mse is not None:
            unit_codes = MSECodes(
                indices=codes.mse_indices,
                norms=np.ones(codes.mse_indices.shape[0]),
                bit_width=self.mse.bit_width,
                dim=self.dim,
            )
            out += self.mse.dequantize(unit_codes)
        out += self.qjl.dequantize(codes.signs, gamma=codes.gamma)
        return out

    def dequantize(self, codes: ProdCodes) -> np.ndarray:
        """Reconstruct vectors from :meth:`quantize` output."""
        if not isinstance(codes, ProdCodes):
            raise TypeError(
                "dequantize expects the ProdCodes object returned by quantize"
            )
        if codes.dim != self.dim or codes.bit_width != self.bit_width:
            raise ValueError(
                "codes were produced by a different quantizer configuration"
            )
        Xhat = self._unit_dequantize(codes)
        Xhat *= codes.norms[..., None]
        return Xhat[0] if codes.single else Xhat

    # ------------------------------------------------------------------ #
    def estimate_inner_product(self, codes: ProdCodes, y: np.ndarray) -> np.ndarray:
        """Unbiased estimate of ``<y, x>`` for every coded vector x.

        Never materializes the reconstructions: uses
        ``<y, Pi^T y_hat> = <Pi y, y_hat>`` and ``<y, S^T z> = <S y, z>``
        so each query costs one ``O(d^2)`` projection plus cheap gathers.

        ``y`` may be a single vector ``(d,)`` -> returns ``(n,)``, or a batch
        of queries ``(m, d)`` -> returns ``(n, m)``.
        """
        if not isinstance(codes, ProdCodes):
            raise TypeError(
                "estimate_inner_product expects the ProdCodes object "
                "returned by quantize"
            )
        Y = np.asarray(y, dtype=np.float64)
        single_query = Y.ndim == 1
        Y = np.atleast_2d(Y)
        if Y.shape[-1] != self.dim:
            raise ValueError(
                f"Expected trailing dimension {self.dim}, got {Y.shape[-1]}"
            )

        result = np.zeros((codes.signs.shape[0], Y.shape[0]), dtype=np.float64)
        if self.mse is not None:
            # <y, Pi^T y_hat> = <Pi y, y_hat>: rotate queries once.
            Yrot = Y @ self.mse.rotation.T
            centroid_vals = self.mse.centroids[codes.mse_indices]
            result += centroid_vals @ Yrot.T
        # QJL: <y, gamma * sqrt(pi/2)/d * S^T z>
        #    = sqrt(pi/2)/d * gamma * <S y, z>
        SY = Y @ self.qjl.S.T
        signs = codes.signs.astype(np.float64)
        result += np.sqrt(np.pi / 2.0) / self.dim * codes.gamma[:, None] * (
            signs @ SY.T
        )
        result *= codes.norms[:, None]

        if single_query:
            result = result[:, 0]
        if codes.single:
            result = result[0]
        return result

