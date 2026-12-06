"""Tests for random orthogonal rotation matrices (Section 3.1 / Algorithm 1 setup)."""

import numpy as np
import pytest

from turboquant.rotation import is_orthogonal, random_rotation


@pytest.mark.parametrize("dim", [2, 16, 128])
def test_rotation_is_orthogonal(dim):
    R = random_rotation(dim, seed=42)
    assert R.shape == (dim, dim)
    assert is_orthogonal(R, atol=1e-12)


def test_rotation_preserves_norms_and_inner_products():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((64, 32))
    R = random_rotation(32, seed=1)
    XR = X @ R.T
    # Orthogonal maps preserve inner products exactly.
    assert np.allclose(XR @ XR.T, X @ X.T, atol=1e-9)


def test_rotation_deterministic_given_seed():
    A = random_rotation(64, seed=123)
    B = random_rotation(64, seed=123)
    assert np.array_equal(A, B)


def test_rotation_differs_across_seeds():
    A = random_rotation(64, seed=1)
    B = random_rotation(64, seed=2)
    assert not np.allclose(A, B)


def test_rotation_accepts_generator():
    rng = np.random.default_rng(7)
    A = random_rotation(32, rng=rng)
    assert is_orthogonal(A)


def test_invalid_dim_raises():
    with pytest.raises(ValueError):
        random_rotation(0)
    with pytest.raises(ValueError):
        random_rotation(-3)


def test_is_orthogonal_rejects_non_orthogonal():
    rng = np.random.default_rng(3)
    assert not is_orthogonal(rng.standard_normal((8, 8)))
