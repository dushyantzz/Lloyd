"""Random orthogonal rotation matrices.

TurboQuant rotates every input vector by a random orthogonal matrix before
scalar quantization (Section 3.1 / Algorithm 1 setup of arXiv:2504.19874).
By Lemma 1 of the paper, the coordinates of a uniformly random point on the
unit sphere each follow a (scaled) Beta distribution which converges to
N(0, 1/d) in high dimensions -- so after rotation, *every* vector's
coordinates look like i.i.d. draws from that distribution, regardless of the
original data.  This is what makes the method data-oblivious (no
calibration/training per dataset).

Construction: QR decomposition of a matrix with i.i.d. N(0, 1) entries,
with the sign ambiguity of the QR factorization fixed so that the resulting
distribution is (approximately) Haar-uniform over O(d).
"""

from __future__ import annotations

import numpy as np

__all__ = ["random_rotation", "is_orthogonal"]


def random_rotation(
    dim: int,
    seed: int | np.random.SeedSequence | None = None,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Return a ``dim x dim`` random orthogonal matrix.

    Parameters
    ----------
    dim:
        Dimensionality of the rotation.
    seed:
        Seed for reproducibility (ignored if ``rng`` is given).
    rng:
        Optional pre-built NumPy generator.

    Returns
    -------
    numpy.ndarray of shape ``(dim, dim)`` with ``R @ R.T == I``.
    """
    if dim <= 0:
        raise ValueError(f"dim must be a positive integer, got {dim}")
    if rng is None:
        rng = np.random.default_rng(seed)
    A = rng.standard_normal((dim, dim))
    Q, R = np.linalg.qr(A)
    # Fix the sign ambiguity of QR (each column of Q is otherwise determined
    # only up to +/- 1): rescale column j by sign(R[j, j]).  This makes the
    # induced distribution on O(d) (approximately) Haar-uniform.
    signs = np.sign(np.diag(R))
    signs[signs == 0] = 1.0
    return Q * signs[np.newaxis, :]


def is_orthogonal(M: np.ndarray, atol: float = 1e-10) -> bool:
    """Check that ``M`` is orthogonal to within ``atol``."""
    M = np.asarray(M, dtype=np.float64)
    if M.ndim != 2 or M.shape[0] != M.shape[1]:
        return False
    return bool(
        np.allclose(M @ M.T, np.eye(M.shape[0]), atol=atol)
        and np.allclose(M.T @ M, np.eye(M.shape[0]), atol=atol)
    )
