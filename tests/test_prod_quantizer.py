"""Tests for TurboQuantProd (Algorithm 2) -- Theorem 2 validation.

Two correctness bars from the paper:

1. Unbiasedness: E[<y, x_hat>] = <y, x>.  QJL's guarantee (Lemma 4) is a
   statement over the *randomness of the sketch matrices*, so the test draws
   fresh quantizer instances per trial.  In contrast, TurboQuantMSE has a
   persistent bias (exactly 2/pi at b=1) that does NOT vanish with samples.
2. Distortion: D_prod * d should reproduce the paper's 1.57 / 0.56 / 0.18 /
   0.047 at b = 1..4.

Tolerance note: the paper's D_prod values are (pi/2) times its *rounded* MSE
values, so at b=4 the exact expectation is (pi/2)*0.03454 = 0.0543 vs the
paper's 0.047 = (pi/2)*0.03; the b=4 tolerance is widened accordingly.
"""

import numpy as np
import pytest

from turboquant import TurboQuantMSE, TurboQuantProd

PAPER_PROD = {1: 1.57, 2: 0.56, 3: 0.18, 4: 0.047}
# Exact expectations: D_prod * d = (pi/2) * (exact Lloyd-Max MSE at b-1).
EXACT_PROD = {
    1: np.pi / 2,
    2: np.pi / 2 * 0.3634,
    3: np.pi / 2 * 0.1175,
    4: np.pi / 2 * 0.03454,
}


def _unit(rng, *shape):
    X = rng.standard_normal(shape)
    return X / np.linalg.norm(X, axis=-1, keepdims=True)


@pytest.mark.parametrize("b", [1, 3])
def test_prod_is_unbiased_over_random_sketches(b):
    # Lemma 4 holds over the draw of S (and Pi): average over fresh
    # instances and check the bias is statistically indistinguishable
    # from zero.
    d = 128
    rng = np.random.default_rng(0)
    x = _unit(rng, d)
    y = _unit(rng, d)
    true = float(x @ y)
    n = 1200
    est = np.empty(n)
    for i in range(n):
        qp = TurboQuantProd(d, b, seed=100 + i)
        est[i] = float(qp.estimate_inner_product(qp.quantize(x), y))
    err = est - true
    se = err.std() / np.sqrt(n)
    assert abs(err.mean()) < 4 * se, (
        f"b={b}: bias {err.mean():.5f} exceeds 4 standard errors ({4 * se:.5f})"
    )


def test_mse_quantizer_bias_is_persistent_at_one_bit():
    # The paper: TurboQuant_mse shrinks inner products by exactly 2/pi at
    # b=1 -- a bias that does NOT vanish with more samples.
    d = 128
    rng = np.random.default_rng(1)
    x = _unit(rng, d)
    n = 1200
    est = np.empty(n)
    for i in range(n):
        q = TurboQuantMSE(d, 1, seed=200 + i)
        est[i] = float(q.dequantize(q.quantize(x)) @ x)
    se = est.std() / np.sqrt(n)
    assert abs(est.mean() - 2.0 / np.pi) < 0.03
    assert abs(est.mean() - 1.0) > 10 * se  # non-vanishing bias


@pytest.mark.parametrize("b", [1, 2, 3, 4])
def test_prod_distortion_matches_paper(b):
    d, n_pairs, n_instances = 512, 1024, 4
    rng = np.random.default_rng(10 + b)
    X = _unit(rng, n_pairs, d)
    Y = _unit(rng, n_pairs, d)
    true = np.sum(X * Y, axis=1)
    mean_sq_err = 0.0
    for i in range(n_instances):
        qp = TurboQuantProd(d, b, seed=300 + 17 * i)
        codes = qp.quantize(X)
        Xhat = qp.dequantize(codes)
        err = np.sum(Xhat * Y, axis=1) - true
        mean_sq_err += np.mean(err**2) / n_instances
    dprod = mean_sq_err * d

    # Exact expectation (pi/2) * (Lloyd-Max MSE at b-1).
    assert abs(dprod - EXACT_PROD[b]) / EXACT_PROD[b] < 0.10, (
        f"b={b}: empirical D_prod*d {dprod:.4f} vs exact {EXACT_PROD[b]:.4f}"
    )
    # Paper's stated value (b=4 derives from the rounded 0.03).
    paper_tol = 0.25 if b == 4 else 0.12
    assert abs(dprod - PAPER_PROD[b]) / PAPER_PROD[b] < paper_tol, (
        f"b={b}: empirical D_prod*d {dprod:.4f} vs paper {PAPER_PROD[b]:.4f}"
    )


def test_bit_width_one_is_pure_qjl():
    # At b=1 the MSE stage is empty (single centroid at the origin): the
    # residual is the whole unit vector and the quantizer is pure QJL.
    d = 64
    qp = TurboQuantProd(d, 1, seed=3)
    assert qp.mse is None
    x = np.ones(d) / np.sqrt(d)
    codes = qp.quantize(x)
    assert codes.mse_indices.shape == (1, 0)
    assert codes.signs.shape == (1, d)
    assert np.all(np.isin(codes.signs, (-1, 0, 1)))
    # Residual norm is the full unit vector's norm.
    assert codes.gamma[0] == pytest.approx(1.0)


def test_estimate_inner_product_matches_explicit_dequantize():
    # The fast estimator must equal <y, dequantize(codes)> exactly.
    d = 256
    rng = np.random.default_rng(4)
    qp = TurboQuantProd(d, 3, seed=5)
    X = _unit(rng, 20, d)
    Y = _unit(rng, 7, d)
    codes = qp.quantize(X)
    ref = qp.dequantize(codes) @ Y.T
    assert np.allclose(qp.estimate_inner_product(codes, Y), ref, atol=1e-10)
    assert np.allclose(qp.estimate_inner_product(codes, Y[0]), ref[:, 0], atol=1e-10)
    single_codes = qp.quantize(X[0])
    assert qp.estimate_inner_product(single_codes, Y).shape == (7,)
    assert np.allclose(qp.estimate_inner_product(single_codes, Y), ref[0], atol=1e-10)


def test_prod_bit_accounting():
    # (b-1) bits/coordinate of MSE indices + 1 bit/coordinate of QJL signs
    # + one float for gamma per vector.
    d = 128
    for b in (1, 2, 4):
        qp = TurboQuantProd(d, b, seed=6)
        codes = qp.quantize(_unit(np.random.default_rng(b), 5, d))
        assert codes.signs.shape == (5, d)  # 1 bit/coordinate
        if b > 1:
            assert codes.mse_indices.shape == (5, d)  # (b-1) bits/coordinate
            assert codes.mse_indices.max() < 2 ** (b - 1)
        assert codes.gamma.shape == (5,)  # one float per vector


def test_figure1_trend_mse_bias_grows_with_inner_product():
    # Paper's Figure 1 finding: TurboQuant_mse's inner-product bias grows
    # with the average inner product (2/pi shrink at b=1), while
    # TurboQuant_prod stays unbiased with roughly constant variance
    # (Figure 2).
    d, n = 256, 3000
    rng = np.random.default_rng(9)
    q_mse = TurboQuantMSE(d, 1, seed=11)
    q_prod = TurboQuantProd(d, 2, seed=12)

    stats = {}
    for a in (0.0, 0.5, 0.95):
        X = _unit(rng, n, d)
        Z = rng.standard_normal((n, d))
        # Orthogonalize against X, then build unit Y with <Y, X> = a.
        Z -= np.sum(Z * X, axis=1, keepdims=True) * X
        Z /= np.linalg.norm(Z, axis=1, keepdims=True)
        Y = a * X + np.sqrt(1.0 - a**2) * Z

        Xh = q_mse.dequantize(q_mse.quantize(X))
        err_mse = np.sum(Xh * Y, axis=1) - a
        Xhp = q_prod.dequantize(q_prod.quantize(X))
        err_prod = np.sum(Xhp * Y, axis=1) - a
        stats[a] = dict(
            mse_bias=float(err_mse.mean()),
            prod_bias=float(err_prod.mean()),
            prod_std=float(err_prod.std()),
        )

    # MSE bias grows in magnitude with the average inner product and is a
    # systematic shrink toward zero at b=1 (factor 2/pi).
    assert abs(stats[0.95]["mse_bias"]) > abs(stats[0.0]["mse_bias"]) + 0.05
    assert stats[0.95]["mse_bias"] < -0.05

    # Prod stays unbiased at every level (within 4 standard errors) with
    # roughly constant variance.
    for a in (0.0, 0.5, 0.95):
        se = stats[a]["prod_std"] / np.sqrt(n)
        assert abs(stats[a]["prod_bias"]) < 4 * se, f"a={a}"
    stds = [stats[a]["prod_std"] for a in (0.0, 0.5, 0.95)]
    assert max(stds) / min(stds) < 2.0

