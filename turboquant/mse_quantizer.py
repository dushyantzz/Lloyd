"""TurboQuant_mse -- the MSE-optimal quantizer (Algorithm 1, arXiv:2504.19874).

Quantize: rotate by a random orthogonal matrix ``Pi``, then scalar-quantize
each coordinate to the nearest centroid of a precomputed Lloyd-Max codebook.
Dequantize: look up centroids and rotate back (``Pi^T``).

The paper assumes unit-norm vectors.  Real vectors are not unit-norm, so per
the paper's own note we store each vector's L2 norm in full float precision,
quantize the normalized direction, and rescale the reconstruction by the
stored norm.

Vectorization notes: the codebook is sorted, so "nearest centroid" is a
binary search over the midpoints (``np.searchsorted``) instead of an
``O(n * d * 2^b)`` distance computation, and all batch operations are single
NumPy matrix multiplies.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Union

import numpy as np

from .codebook import get_codebook
from .rotation import random_rotation

__all__ = ["TurboQuantMSE", "MSECodes"]


@dataclass
class MSECodes:
    """Quantized representation produced by :class:`TurboQuantMSE`.

    Attributes
    ----------
    indices: integer centroid indices per coordinate, shape ``(n, d)``
        (``(d,)`` semantics are recovered via ``single``).
    norms: stored L2 norms of the original vectors, shape ``(n,)``.
    bit_width, dim: bookkeeping for validation.
    single: True if the caller passed a single 1-D vector.
    """

    indices: np.ndarray
    norms: np.ndarray
    bit_width: int
    dim: int
    single: bool = False

    @property
    def num_vectors(self) -> int:
        return 1 if self.single else self.indices.shape[0]


class TurboQuantMSE:
    """MSE-optimal TurboQuant quantizer (Algorithm 1).

    Parameters
    ----------
    dim: vector dimensionality ``d``.
    bit_width: average bits per coordinate ``b`` (1..16).
    seed: seed for the random rotation.
    distribution: ``"gaussian"`` (default, the paper's asymptotic regime)
        or ``"beta"`` (exact Lemma-1 sphere-coordinate density).
    codebook_cache: optional directory for on-disk codebook caching.
    """

    def __init__(
        self,
        dim: int,
        bit_width: int,
        seed: int | np.random.SeedSequence | None = 0,
        distribution: str = "gaussian",
        codebook_cache: str | None = None,
    ):
        if dim <= 0:
            raise ValueError(f"dim must be positive, got {dim}")
        if not 1 <= bit_width <= 16:
            raise ValueError(f"bit_width must be in [1, 16], got {bit_width}")
        self.dim = int(dim)
        self.bit_width = int(bit_width)
        self.distribution = distribution
        centroids = get_codebook(
            bit_width, distribution=distribution, dim=dim, cache_dir=codebook_cache
        )
        if distribution == "gaussian":
            # Standardized N(0,1) centroids -> coordinates of a unit vector,
            # which have std ~ 1/sqrt(d) in high dimensions.
            centroids = centroids / np.sqrt(dim)
        self.centroids = np.ascontiguousarray(centroids, dtype=np.float64)
        # Nearest-centroid lookup is a binary search over cell midpoints.
        self._mids = 0.5 * (self.centroids[:-1] + self.centroids[1:])
        self.rotation = random_rotation(dim, seed=seed)

    # ------------------------------------------------------------------ #
    # shape helpers
    # ------------------------------------------------------------------ #
    def _prepare(self, x: Union[np.ndarray, "list"]) -> tuple[np.ndarray, bool]:
        X = np.asarray(x, dtype=np.float64)
        single = X.ndim == 1
        X = np.atleast_2d(X)
        if X.shape[-1] != self.dim:
            raise ValueError(
                f"Expected trailing dimension {self.dim}, got {X.shape[-1]}"
            )
        return X, single

    # ------------------------------------------------------------------ #
    # Algorithm 1
    # ------------------------------------------------------------------ #
    def quantize(
        self, x: Union[np.ndarray, "list"]
    ) -> MSECodes:
        """Quantize a single vector ``(d,)`` or a batch ``(n, d)``."""
        X, single = self._prepare(x)
        norms = np.linalg.norm(X, axis=-1)
        safe = np.where(norms == 0.0, 1.0, norms)  # zero vectors stay zero
        U = X / safe[..., None]
        # Rotate: coordinates of Pi @ x.  For a batch: U @ Pi^T.
        Y = U @ self.rotation.T
        indices = np.searchsorted(self._mids, Y.ravel()).astype(np.uint16)
        indices = indices.reshape(Y.shape)
        return MSECodes(
            indices=indices,
            norms=norms,
            bit_width=self.bit_width,
            dim=self.dim,
            single=single,
        )

    def dequantize(self, codes: MSECodes) -> np.ndarray:
        """Reconstruct vectors from :meth:`quantize` output."""
        if not isinstance(codes, MSECodes):
            raise TypeError("dequantize expects the MSECodes object returned by quantize")
        if codes.dim != self.dim or codes.bit_width != self.bit_width:
            raise ValueError("codes were produced by a different quantizer configuration")
        # Look up centroids, rotate back (Pi^T y = y @ Pi), rescale by norms.
        Yhat = self.centroids[codes.indices]
        Xhat = Yhat @ self.rotation
        Xhat *= codes.norms[..., None]
        return Xhat[0] if codes.single else Xhat
