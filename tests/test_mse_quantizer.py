"""Tests for TurboQuantMSE (Algorithm 1) -- Theorem 1 validation.

Empirical MSE on batches of random unit vectors must reproduce the paper's
reference values 0.36 / 0.117 / 0.03 / 0.009 for b = 1..4.

Note on tolerances: the paper's b=3 value "0.03" is the rounded form of the
exact Lloyd-Max distortion 0.03454 (the paper itself derives its numbers in
the N(0, 1/d) regime, where the exact k-means cost is 0.03454).  We assert
against both the exact theory values (tight tolerance) and the paper's
rounded values (wider tolerance at b=3 only).
"""

import numpy as np
import pytest

from turboquant import TurboQuantMSE

# Paper's stated values (Theorem 1 reference table).
PAPER_MSE = {1: 0.36, 2: 0.117, 3: 0.03, 4: 0.009}
# Exact Lloyd-Max distortions for N(0, 1/d) coordinates (unit vectors):
# the 4-bit value 0.0095 is the classic 20.22 dB Max codebook distortion.
EXACT_MSE = {1: 0.3634, 2: 0.1175, 3: 0.03454, 4: 0.00950}


def _random_unit(n, d, seed=1234):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, d))
    return X / np.linalg.norm(X, axis=1, keepdims=True)


@pytest.mark.parametrize("b", [1, 2, 3, 4])
def test_mse_matches_paper_reference_values(b):
    d, n = 512, 4096
    q = TurboQuantMSE(d, b, seed=7)
    X = _random_unit(n, d)
    codes = q.quantize(X)
    assert codes.indices.shape == (n, d)
    Xhat = q.dequantize(codes)
    mse = float(np.mean(np.sum((X - Xhat) ** 2, axis=1)))

    # Exact theoretical distortion (finite-sample/dimension slack included).
    assert abs(mse - EXACT_MSE[b]) / EXACT_MSE[b] < 0.10, (
        f"b={b}: empirical MSE {mse:.4f} vs exact {EXACT_MSE[b]:.4f}"
    )
    # Paper's stated value (b=3 is a rounded 0.03454 -> wider tolerance).
    paper_tol = 0.16 if b == 3 else 0.10
    assert abs(mse - PAPER_MSE[b]) / PAPER_MSE[b] < paper_tol, (
        f"b={b}: empirical MSE {mse:.4f} vs paper {PAPER_MSE[b]:.4f}"
    )


def test_roundtrip_improves_with_bit_width_and_converges():
    d, n = 256, 512
    X = _random_unit(n, d)
    mses = []
    for b in (1, 2, 4, 8):
        q = TurboQuantMSE(d, b, seed=11)
        Xhat = q.dequantize(q.quantize(X))
        mses.append(float(np.mean(np.sum((X - Xhat) ** 2, axis=1))))
    assert all(lo > hi for lo, hi in zip(mses, mses[1:]))
    # At b=8 quantization is near-lossless: distortion < 1e-3.
    assert mses[-1] < 1e-3


def test_non_unit_vectors_are_norm_rescaled():
    d, n = 256, 1000
    rng = np.random.default_rng(5)
    X = rng.standard_normal((n, d))
    norms = rng.uniform(0.1, 10.0, size=(n, 1))
    X = X / np.linalg.norm(X, axis=1, keepdims=True) * norms
    q = TurboQuantMSE(d, 2, seed=3)
    codes = q.quantize(X)
    assert np.allclose(codes.norms, norms.ravel())
    Xhat = q.dequantize(codes)
    rel = np.sum((X - Xhat) ** 2, axis=1) / norms.ravel() ** 2
    # Relative distortion matches the unit-vector regime (Theorem 1).
    assert abs(np.mean(rel) - EXACT_MSE[2]) / EXACT_MSE[2] < 0.15


def test_zero_vector_roundtrip():
    q = TurboQuantMSE(64, 2, seed=0)
    x = np.zeros(64)
    xhat = q.dequantize(q.quantize(x))
    assert np.allclose(xhat, 0.0)


def test_batch_matches_single_vector_semantics():
    d = 128
    rng = np.random.default_rng(8)
    X = _random_unit(16, d, seed=8) * rng.uniform(0.5, 2.0, size=(16, 1))
    q = TurboQuantMSE(d, 3, seed=1)
    batch_codes = q.quantize(X)
    batch_hat = q.dequantize(batch_codes)
    for i in range(X.shape[0]):
        single_codes = q.quantize(X[i])
        assert single_codes.single
        assert np.array_equal(single_codes.indices[0], batch_codes.indices[i])
        assert np.allclose(q.dequantize(single_codes), batch_hat[i])


def test_searchsorted_indexing_equals_nearest_centroid():
    # The fast path (binary search over midpoints) must equal brute-force
    # argmin |y - c_k|.
    d, b = 64, 3
    q = TurboQuantMSE(d, b, seed=2)
    rng = np.random.default_rng(2)
    Y = rng.standard_normal((100, d)) / np.sqrt(d)
    idx = np.searchsorted(q._mids, Y)
    brute = np.argmin(np.abs(Y[..., None] - q.centroids[None, None, :]), axis=-1)
    assert np.array_equal(idx, brute)


def test_dim_and_bit_width_validation():
    with pytest.raises(ValueError):
        TurboQuantMSE(0, 2)
    with pytest.raises(ValueError):
        TurboQuantMSE(64, 0)
    with pytest.raises(ValueError):
        TurboQuantMSE(64, 17)
    q = TurboQuantMSE(64, 2, seed=0)
    with pytest.raises(ValueError):
        q.quantize(np.zeros(63))
