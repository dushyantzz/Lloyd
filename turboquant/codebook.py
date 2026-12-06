"""Scalar codebooks for TurboQuant, solved via the Lloyd-Max algorithm.

TurboQuant quantizes the coordinates of a *rotated* unit vector.  By Lemma 1
of the paper (arXiv:2504.19874), each coordinate of a uniformly random point
on the unit sphere in ``d`` dimensions follows the density

    f_X(x) = [Gamma(d/2) / (sqrt(pi) * Gamma((d-1)/2))] * (1 - x^2)^((d-3)/2)

on [-1, 1], which converges to N(0, 1/d) for moderately large ``d``.

The codebook for bit-width ``b`` is the set of ``2^b`` centroids
``c_1 < ... < c_{2^b}`` minimizing the continuous 1-D k-means cost
(Eq. 4 of the paper):

    C(f_X, b) = min_{c_1 <= ... <= c_{2^b}} sum_i
        int_{(c_{i-1}+c_i)/2}^{(c_i+c_{i+1})/2} |x - c_i|^2 f_X(x) dx

We solve it with the classic Lloyd-Max iteration: assign boundaries as
midpoints between adjacent sorted centroids, recompute each centroid as the
conditional mean of ``f_X`` over its cell, and repeat until convergence.

The paper precomputes these codebooks once per bit-width and stores them
("We solve Eq. (4) for a range of practically relevant bit-widths b once,
and store the results for future uses").  We do the same: solved codebooks
are cached to disk as ``.npy`` files.

Two source distributions are supported:

* ``"gaussian"`` -- standardized N(0, 1); the paper's asymptotic regime, and
  the one matching its closed-form reference values.  Cached centroids are
  dimension-independent and are rescaled by ``1/sqrt(d)`` at quantization
  time.  Exact distortions (1-D k-means cost of N(0, 1)) are the classic
  Lloyd-Max numbers: 0.3634, 0.1175, 0.03454, 0.00950 for b = 1..4 --
  matching the paper's reported 0.36, 0.117, 0.03, 0.009.
* ``"beta"`` -- the exact finite-dimension sphere-coordinate density from
  Lemma 1 (requires the dimension).  Provided for fidelity to the paper's
  exact statement; the difference is negligible for d >= 512, which is the
  regime the paper's experiments and this library's tests use.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import numpy as np

__all__ = [
    "DEFAULT_CACHE_DIR",
    "lloyd_max_centroids",
    "get_codebook",
    "codebook_distortion",
]

DEFAULT_CACHE_DIR = Path(
    os.environ.get(
        "TURBOQUANT_CACHE_DIR",
        str(Path(__file__).resolve().parents[1] / "codebooks_cache"),
    )
)

MAX_BIT_WIDTH = 16


def _standard_normal_pdf(x: np.ndarray) -> np.ndarray:
    return np.exp(-0.5 * x * x) / np.sqrt(2.0 * np.pi)


def _sphere_coordinate_pdf(x: np.ndarray, dim: int) -> np.ndarray:
    """Density of Lemma 1: coordinate of a uniform point on S^(d-1).

    Computed in log-space: gamma(d/2) overflows in floating point for
    d >~ 171, and (1 - x^2)^((d-3)/2) underflows near x = +/-1.
    """
    if dim < 2:
        raise ValueError(f"Beta/sphere density needs dim >= 2, got {dim}")
    from math import lgamma, log, pi as _pi

    log_coef = lgamma(dim / 2.0) - 0.5 * log(_pi) - lgamma((dim - 1) / 2.0)
    base = np.clip(1.0 - x * x, 0.0, None)
    log_base = np.zeros_like(base)
    positive = base > 0.0
    log_base[positive] = np.log(base[positive])
    # Exponent 0 <= (d-3)/2; underflow to 0 near |x| = 1 is the correct limit.
    with np.errstate(under="ignore"):
        pdf = np.exp(log_coef + ((dim - 3) / 2.0) * log_base)
    pdf[~positive] = 0.0
    return pdf



def _source_grid(distribution: str, dim: Optional[int], grid_size: int):
    """Return (grid points, normalized probability weights) for the source."""
    if distribution == "gaussian":
        x = np.linspace(-10.0, 10.0, grid_size)
        pdf = _standard_normal_pdf(x)
    elif distribution == "beta":
        if dim is None:
            raise ValueError("distribution='beta' requires dim")
        x = np.linspace(-1.0 + 1e-9, 1.0 - 1e-9, grid_size)
        pdf = _sphere_coordinate_pdf(x, dim)
    else:
        raise ValueError(
            f"Unknown distribution {distribution!r}; expected 'gaussian' or 'beta'"
        )
    w = pdf * (x[1] - x[0])
    s = w.sum()
    if s <= 0:
        raise ValueError("Degenerate source density")
    return x, w / s


def lloyd_max_centroids(
    num_levels: int,
    distribution: str = "gaussian",
    dim: Optional[int] = None,
    max_iter: int = 10_000,
    tol: float = 1e-13,
    grid_size: int = 200_001,
) -> np.ndarray:
    """Solve the continuous 1-D k-means problem (Eq. 4) by Lloyd-Max.

    Parameters
    ----------
    num_levels:
        Number of centroids ``2^b`` (must be >= 1).
    distribution:
        ``"gaussian"`` (standardized N(0,1), dimension-free) or ``"beta"``
        (exact Lemma-1 density, requires ``dim``).
    dim:
        Dimension for the ``"beta"`` source.
    tol:
        Convergence tolerance on the max centroid movement.

    Returns
    -------
    Sorted 1-D array of ``num_levels`` centroids (standardized units for
    ``"gaussian"``; units of the sphere coordinate in [-1, 1] for ``"beta"``).
    """
    if num_levels < 1:
        raise ValueError(f"num_levels must be >= 1, got {num_levels}")
    x, w = _source_grid(distribution, dim, grid_size)

    # Initialization: centroids at the conditional means of K equal-mass
    # segments of the source distribution (a standard Lloyd-Max warm start).
    cdf = np.cumsum(w)
    cdf /= cdf[-1]
    edges = np.interp(np.linspace(0.0, 1.0, num_levels + 1), cdf, x)
    centroids = np.empty(num_levels, dtype=np.float64)
    for k in range(num_levels):
        mask = (x >= edges[k]) & (x <= edges[k + 1])
        if np.any(mask):
            centroids[k] = np.sum(w[mask] * x[mask]) / np.sum(w[mask])
        else:
            centroids[k] = edges[k]
    centroids.sort()
    if num_levels == 1:
        return centroids

    for _ in range(max_iter):
        boundaries = 0.5 * (centroids[:-1] + centroids[1:])
        assignment = np.searchsorted(boundaries, x)
        wsum = np.bincount(assignment, weights=w, minlength=num_levels)
        wxsum = np.bincount(assignment, weights=w * x, minlength=num_levels)
        new = centroids.copy()
        nonempty = wsum > 0
        new[nonempty] = wxsum[nonempty] / wsum[nonempty]
        # Empty cells (degenerate for continuous densities) keep their
        # previous location; re-sorting maintains the ordering invariant.
        new.sort()
        shift = np.max(np.abs(new - centroids))
        centroids = new
        if shift < tol:
            break
    return centroids


def _cache_path(
    bit_width: int, distribution: str, dim: Optional[int], cache_dir: Path
) -> Path:
    suffix = "" if distribution == "gaussian" else f"_d{dim}"
    return cache_dir / f"codebook_{distribution}{suffix}_b{bit_width}.npy"


def get_codebook(
    bit_width: int,
    distribution: str = "gaussian",
    dim: Optional[int] = None,
    cache_dir: str | os.PathLike | None = None,
    max_iter: int = 10_000,
    tol: float = 1e-13,
    grid_size: int = 200_001,
) -> np.ndarray:
    """Return the (disk-cached) codebook for a given bit-width.

    For ``distribution="gaussian"`` the returned centroids are standardized
    (for N(0, 1)); the quantizer rescales them by ``1/sqrt(dim)``.  For
    ``distribution="beta"`` the centroids live in [-1, 1] and already carry
    the dimension.
    """
    if not 0 <= bit_width <= MAX_BIT_WIDTH:
        raise ValueError(f"bit_width must be in [0, {MAX_BIT_WIDTH}], got {bit_width}")
    if bit_width == 0:
        return np.zeros(1)
    if distribution == "beta" and (dim is None or dim < 2):
        raise ValueError("distribution='beta' requires dim >= 2")

    directory = Path(cache_dir) if cache_dir is not None else DEFAULT_CACHE_DIR
    path = _cache_path(bit_width, distribution, dim, directory)
    if path.exists():
        return np.load(path)

    centroids = lloyd_max_centroids(
        2 ** bit_width,
        distribution=distribution,
        dim=dim,
        max_iter=max_iter,
        tol=tol,
        grid_size=grid_size,
    )
    directory.mkdir(parents=True, exist_ok=True)
    np.save(path, centroids)
    return centroids


def codebook_distortion(
    centroids: np.ndarray,
    distribution: str = "gaussian",
    dim: Optional[int] = None,
    grid_size: int = 400_001,
) -> float:
    """Continuous k-means cost (Eq. 4) of a sorted codebook, on a fine grid."""
    centroids = np.sort(np.asarray(centroids, dtype=np.float64))
    x, w = _source_grid(distribution, dim, grid_size)
    mids = 0.5 * (centroids[:-1] + centroids[1:])
    assignment = np.searchsorted(mids, x)
    err2 = (x - centroids[assignment]) ** 2
    return float(np.sum(w * err2))
