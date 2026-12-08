"""Correctness smoke tests for the vector-search methods (Track B).

These validate the ANN harness itself (not the TurboQuant core, which has
its own suite): every method's topk must rank exactly like the brute-force
oracle in the degenerate case, and recall@10 must be sane (monotone in
bit-width for TurboQuant, high for SQ8/full precision) on synthetic data.
"""

import numpy as np
import pytest

from evaluation.vector_search.algorithms import (
    BinaryQuantization,
    FullPrecision,
    ProductQuantization,
    ScalarQuantization8,
    TurboQuant,
)
from evaluation.vector_search.datasets import brute_force_topk
from evaluation.vector_search.outliers import top_magnitude_channels


def _recall_at_k(result, ground_truth, k):
    hits = 0
    for r, g in zip(result[:, :k], ground_truth[:, :k]):
        hits += len(set(r.tolist()) & set(g.tolist()))
    return hits / (result.shape[0] * k)


@pytest.fixture(scope="module")
def cosine_data():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((2000, 128))
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    Q = rng.standard_normal((50, 128))
    Q /= np.linalg.norm(Q, axis=1, keepdims=True)
    gt = brute_force_topk(X, Q, k=100, metric="cosine")
    return X, Q, gt


@pytest.fixture(scope="module")
def euclid_data():
    rng = np.random.default_rng(1)
    X = rng.standard_normal((2000, 128))
    Q = rng.standard_normal((50, 128)) * 1.1
    gt = brute_force_topk(X, Q, k=100, metric="euclidean")
    return X, Q, gt


def test_full_precision_matches_oracle_exactly(cosine_data, euclid_data):
    for data, metric in ((cosine_data, "cosine"), (euclid_data, "euclidean")):
        X, Q, gt = data
        fp = FullPrecision(metric=metric)
        fp.fit(X, seed=0)
        assert _recall_at_k(fp.topk(Q, 100), gt, 100) == 1.0


def test_turboquant_cosine_and_euclidean_run_and_rank(cosine_data, euclid_data):
    X, Q, gt = cosine_data
    tq = TurboQuant(metric="cosine", bit_width=4)
    t = tq.fit(X, seed=0)
    assert t >= 0.0
    r10 = _recall_at_k(tq.topk(Q, 10), gt, 10)
    assert r10 > 0.5  # 4-bit on d=128 should be far above 50% recall@10

    X, Q, gt = euclid_data
    tq = TurboQuant(metric="euclidean", bit_width=4)
    tq.fit(X, seed=0)
    assert _recall_at_k(tq.topk(Q, 10), gt, 10) > 0.5


def test_turboquant_recall_monotone_in_bits(cosine_data):
    X, Q, gt = cosine_data
    recalls = []
    for b in (1, 2, 4):
        tq = TurboQuant(metric="cosine", bit_width=b)
        tq.fit(X, seed=0)
        recalls.append(_recall_at_k(tq.topk(Q, 10), gt, 10))
    assert recalls[0] < recalls[1] < recalls[2]


def test_turboquant_mixed_split_runs_and_counts_bits(cosine_data, euclid_data):
    X, Q, gt = cosine_data
    tq = TurboQuant(
        metric="cosine",
        bit_width=2,
        outlier_fraction=0.25,
        outlier_bit_width=4,
        regular_bit_width=2,
    )
    tq.fit(X, seed=0)
    assert tq.effective_bits == pytest.approx(0.25 * 4 + 0.75 * 2)  # 2.5
    assert tq.bytes_per_vector(128) == pytest.approx(128 * 2.5 / 8 + 8)
    # Mixed 2.5-bit must beat plain 2-bit recall.
    tq2 = TurboQuant(metric="cosine", bit_width=2)
    tq2.fit(X, seed=0)
    assert _recall_at_k(tq.topk(Q, 10), gt, 10) > _recall_at_k(tq2.topk(Q, 10), gt, 10)

    X, Q, gt = euclid_data
    t = TurboQuant(
        metric="euclidean",
        bit_width=2,
        outlier_fraction=0.25,
        outlier_bit_width=4,
        regular_bit_width=2,
    )
    t.fit(X, seed=0)
    assert _recall_at_k(t.topk(Q, 10), gt, 10) > 0.0


def test_pq_runs_and_gets_decent_recall(cosine_data):
    X, Q, gt = cosine_data
    pq = ProductQuantization(bit_width=8, seed=0)  # m = d*b/8 = 128 subq
    t = pq.fit(X, seed=0)
    assert t >= 0.0
    # 8 bits per original dim -> m = 128*8/8 = 128 one-dim subquantizers.
    assert pq.m == 128
    # bytes/vector = m code bytes = 128 = 8 bits/dim.
    assert pq.bytes_per_vector(128) == 128.0
    assert _recall_at_k(pq.topk(Q, 10), gt, 10) > 0.3


def test_sq8_and_bq_run_and_count_bytes(cosine_data, euclid_data):
    X, Q, gt = cosine_data
    sq = ScalarQuantization8(metric="cosine")
    sq.fit(X, seed=0)
    assert sq.bytes_per_vector(128) == 128.0
    assert _recall_at_k(sq.topk(Q, 10), gt, 10) > 0.7

    bq = BinaryQuantization(metric="cosine")
    bq.fit(X, seed=0)
    assert bq.bytes_per_vector(128) == pytest.approx(128 / 8 + 4)
    assert 0.1 < _recall_at_k(bq.topk(Q, 10), gt, 10)

    X, Q, gt = euclid_data
    sq = ScalarQuantization8(metric="euclidean")
    sq.fit(X, seed=0)
    assert _recall_at_k(sq.topk(Q, 10), gt, 10) > 0.7


def test_bytes_per_vector_accounting_matches_paper_bit_math():
    tq = TurboQuant(metric="cosine", bit_width=4)
    # 4 bits * 1536 dims / 8 + norms(4B) + gamma(4B)
    assert tq.bytes_per_vector(1536) == pytest.approx(1536 * 4 / 8 + 8)
    tq1 = TurboQuant(metric="euclidean", bit_width=1)
    assert tq1.bytes_per_vector(1536) == pytest.approx(1536 / 8 + 4)


def test_top_magnitude_channels_picks_planted_outliers():
    rng = np.random.default_rng(2)
    X = rng.standard_normal((500, 64))
    X[:, [7, 30, 61]] *= 50.0
    sel = top_magnitude_channels(X, fraction=3 / 64)
    assert set(sel.tolist()) == {7, 30, 61}
    with pytest.raises(ValueError):
        top_magnitude_channels(X, fraction=0.0)
