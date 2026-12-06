"""Tests for the Lloyd-Max codebook solver (Eq. 4) and its disk cache."""

import numpy as np
import pytest

from turboquant.codebook import (
    codebook_distortion,
    get_codebook,
    lloyd_max_centroids,
)


def test_one_bit_centroids_match_closed_form():
    # For N(0, 1) the optimal 1-bit codebook is the pair +/-sqrt(2/pi):
    # conditional means of the positive/negative half of a Gaussian.
    c = lloyd_max_centroids(2, grid_size=200_001)
    assert c.shape == (2,)
    assert np.allclose(np.abs(c), np.sqrt(2.0 / np.pi), atol=1e-4)


def test_two_bit_centroids_close_to_classic_max_reference():
    # Classic Lloyd-Max 4-level codebook for N(0, 1): +/-0.4528, +/-1.5104.
    c = np.sort(lloyd_max_centroids(4, grid_size=200_001))
    positive = c[c > 0]
    assert np.allclose(positive, [0.4528, 1.5104], rtol=0.01)
    # Symmetric codebook (up to grid-discretization effects).
    assert np.allclose(c, -c[::-1], atol=1e-3)


# Classic Lloyd-Max distortions for a unit-variance Gaussian source
# (the grid solver reproduces these to <1%; the 4-bit value 0.0095 is the
# classic 20.22 dB-SQNR Max codebook, matching the paper's "0.009").
CLASSIC_DISTORTION = {
    1: 0.3634,  # = 1 - 2/pi
    2: 0.1175,
    3: 0.03454,
    4: 0.00950,
}


@pytest.mark.parametrize("b", [1, 2, 3, 4])
def test_distortion_matches_classic_lloyd_max_values(b):
    c = lloyd_max_centroids(2**b, grid_size=200_001)
    d = codebook_distortion(c)
    assert abs(d - CLASSIC_DISTORTION[b]) / CLASSIC_DISTORTION[b] < 0.01


@pytest.mark.parametrize("b", [1, 2, 3, 4, 8])
def test_distortion_decreases_with_bit_width(b):
    c = lloyd_max_centroids(2**b, grid_size=100_001)
    d_hi = codebook_distortion(c)
    c_lo = lloyd_max_centroids(2 ** (b - 1), grid_size=100_001)
    d_lo = codebook_distortion(c_lo)
    assert d_hi < d_lo


def test_centroids_are_sorted():
    for b in (1, 2, 3, 5):
        c = lloyd_max_centroids(2**b, grid_size=50_001)
        assert np.all(np.diff(c) > 0)


def test_codebook_caching_roundtrip(tmp_path):
    cache_file = tmp_path / "codebook_gaussian_b3.npy"
    c1 = get_codebook(3, cache_dir=tmp_path)
    assert cache_file.exists()
    c2 = get_codebook(3, cache_dir=tmp_path)
    assert np.array_equal(c1, c2)
    # Recomputation after cache invalidation is deterministic.
    cache_file.unlink()
    c3 = get_codebook(3, cache_dir=tmp_path)
    assert np.array_equal(c1, c3)


def test_beta_source_support_and_symmetry():
    # Lemma 1: sphere-coordinate density on [-1, 1], symmetric about 0.
    # (Symmetry holds up to grid-discretization effects, hence atol.)
    c = lloyd_max_centroids(8, distribution="beta", dim=512, grid_size=50_001)
    assert np.all(np.abs(c) <= 1.0)
    assert np.allclose(c, -c[::-1], atol=1e-3)


def test_beta_distortion_close_to_gaussian_in_high_dim():
    # Lemma 1's density converges to N(0, 1/d): for d = 2048 the Beta
    # codebook (rescaled) should nearly match the Gaussian one.
    c_beta = lloyd_max_centroids(4, distribution="beta", dim=2048, grid_size=50_001)
    d_beta = codebook_distortion(
        c_beta * np.sqrt(2048), distribution="gaussian"
    )
    assert abs(d_beta - CLASSIC_DISTORTION[2]) / CLASSIC_DISTORTION[2] < 0.05


def test_single_level_codebook_is_the_mean():
    c = lloyd_max_centroids(1)
    assert c.shape == (1,)
    assert c[0] == pytest.approx(0.0, abs=1e-12)


def test_invalid_arguments_raise():
    with pytest.raises(ValueError):
        lloyd_max_centroids(0)
    with pytest.raises(ValueError):
        get_codebook(17)
    with pytest.raises(ValueError):
        get_codebook(2, distribution="beta")  # missing dim
    with pytest.raises(ValueError):
        get_codebook(2, distribution="laplace")
