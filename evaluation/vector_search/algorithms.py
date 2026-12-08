"""Quantization methods for the vector-search track.

Each method exposes the same three-part interface so every configuration
is measured identically (spec 2.4/3.2 rule: identical harness, no
per-method special-casing):

* ``fit(points)`` -- builds the index from the database (timed: this is the
  "indexing/quantization time" of the paper's Table 2);
* ``topk(queries, k)`` -- returns (nq, k) candidate indices ranked by the
  method's own scoring rule (timed: queries per second);
* ``bytes_per_vector`` -- actual memory footprint of the stored codes.

Methods
-------
``FullPrecision``   -- exact fp32 search, the reference for recall@k = 1.
``TurboQuant``      -- the algorithm under evaluation, for cosine datasets
    via ``TurboQuantProd`` (unbiased inner-product estimation, Algorithm 2)
    and for euclidean datasets via ``TurboQuantMSE`` (Algorithm 1).  Mixed
    outlier-split configurations (2.5/3.5-bit) use
    ``OutlierSplitQuantizer`` over two sub-quantizers.
``ProductQuantization`` -- the classical Jegou et al. PQ baseline with
    256 centroids per subquantizer (the standard industrial deployment).
    ``n_subquantizers`` is chosen so total bits-per-original-dimension
    matches the requested ``bit_width`` (m = d*b/8).
``ScalarQuantization8`` / ``BinaryQuantization`` -- SQ8 and BQ, the
    default compression ladder shipped by production vector databases
    (e.g. Qdrant) today.

Honest caveat documented in evaluation/README.md: query scoring here is
NumPy/BLAS based, so absolute QPS is *not* comparable to ANN-Benchmarks'
compiled-leaderboard numbers; recall@k, bytes/vector and relative
indexing-time comparisons are.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from turboquant import (
    OutlierSplitQuantizer,
    TurboQuantMSE,
    TurboQuantProd,
)


def timed(fn, *args, **kwargs) -> tuple[Any, float]:
    t0 = time.perf_counter()
    out = fn(*args, **kwargs)
    return out, time.perf_counter() - t0


def _topk_by_scores(scores: np.ndarray, k: int) -> np.ndarray:
    """Indices of the k largest scores per row, fully ranked (ties stable)."""
    neg = -scores
    part = np.argpartition(neg, k - 1, axis=1)[:, :k]
    rows = np.arange(scores.shape[0])[:, None]
    order = np.argsort(neg[rows, part], axis=1, kind="stable")
    return part[rows, order]


def _topk_by_neg_distance(neg: np.ndarray, k: int) -> np.ndarray:
    """Indices of the k smallest values per row, fully ranked (ties stable)."""
    part = np.argpartition(neg, k - 1, axis=1)[:, :k]
    rows = np.arange(neg.shape[0])[:, None]
    order = np.argsort(neg[rows, part], axis=1, kind="stable")
    return part[rows, order]


class BaseMethod:
    name = "base"

    @property
    def label(self) -> str:
        """Short unique label for this configuration (results-file key)."""
        return self.name

    def fit(self, points: np.ndarray, seed: int) -> float:
        """Build index; returns indexing time in seconds."""
        raise NotImplementedError

    def topk(self, queries: np.ndarray, k: int) -> np.ndarray:
        raise NotImplementedError

    def bytes_per_vector(self, dim: int) -> float:
        raise NotImplementedError


class FullPrecision(BaseMethod):
    """Exact fp32 search -- the uncompressed reference point."""

    name = "full_precision"

    def __init__(self, metric: str = "cosine"):
        self.metric = metric

    def fit(self, points, seed):
        self._points = np.ascontiguousarray(points, dtype=np.float32)
        self._x_sq = (self._points * self._points).sum(axis=1)
        return 0.0

    def topk(self, queries, k):
        Q = np.asarray(queries, dtype=np.float32)
        if self.metric == "cosine":
            # unit vectors: ranking by inner product == angular ranking
            neg = -(self._points @ Q.T).T
        else:
            # ascending squared L2 (relative order == exact L2)
            neg = self._x_sq[None, :] - 2.0 * (Q @ self._points.T)
        part = np.argpartition(neg, k - 1, axis=1)[:, :k]
        rows = np.arange(Q.shape[0])[:, None]
        order = np.argsort(neg[rows, part], axis=1, kind="stable")
        return part[rows, order]

    def bytes_per_vector(self, dim):
        return 4.0 * dim


class TurboQuant(BaseMethod):
    """TurboQuant as an ANN index.

    Cosine datasets: ``TurboQuantProd`` codes + the unbiased
    ``estimate_inner_product`` scoring (queries stay full precision --
    the standard asymmetric distance computation).  Euclidean datasets:
    ``TurboQuantMSE`` codes, scored by exact distance to the
    reconstruction.

    Mixed bit-widths (``outlier_fraction`` > 0) use the paper's
    outlier-split scheme: a fraction of channels at ``outlier_bit_width``
    and the rest at ``regular_bit_width``, effective bits =
    frac*b_out + (1-frac)*b_reg.  (The paper's prose "2.5-bit" example,
    frac=0.25 with 3-bit outliers + 2-bit regular, is arithmetically
    2.25 bits -- a slip in the paper's rendering; the harness's
    mixed configs use frac=0.25 with 4/2 bits for a true 2.5.)

    Honest memory accounting: stored float norms (and Prod's residual-norm
    ``gamma``) are counted in ``bytes_per_vector``.
    """

    name = "turboquant"

    @property
    def label(self) -> str:
        if self.outlier_fraction > 0.0:
            return f"turboquant_mixed{self.effective_bits:g}bit"
        return f"turboquant_b{self.bit_width}"

    def __init__(
        self,
        metric: str,
        bit_width: int,
        outlier_fraction: float = 0.0,
        outlier_bit_width: int | None = None,
        regular_bit_width: int | None = None,
        seed: int = 0,
    ):
        if metric not in ("cosine", "euclidean"):
            raise ValueError(f"metric must be cosine or euclidean, got {metric!r}")
        self.metric = metric
        self.bit_width = int(bit_width)
        self.outlier_fraction = float(outlier_fraction)
        self.outlier_bit_width = outlier_bit_width
        self.regular_bit_width = regular_bit_width
        self.seed = int(seed)

    @property
    def effective_bits(self) -> float:
        if self.outlier_fraction > 0.0:
            return (
                self.outlier_fraction * self.outlier_bit_width
                + (1.0 - self.outlier_fraction) * self.regular_bit_width
            )
        return float(self.bit_width)

    def fit(self, points, seed):
        self._points = np.asarray(points, dtype=np.float64)
        self.dim = self._points.shape[1]
        t0 = time.perf_counter()
        if self.outlier_fraction > 0.0:
            # Outlier channels from the database itself (calibration = the
            # indexed corpus), matching how a production index would select
            # them; selection cost is part of indexing time.
            from .outliers import top_magnitude_channels

            out_idx = top_magnitude_channels(self._points, self.outlier_fraction)
            n_out = len(out_idx)
            n_reg = self.dim - n_out
            cls = TurboQuantProd if self.metric == "cosine" else TurboQuantMSE
            self._split = OutlierSplitQuantizer(
                outlier_channels=out_idx,
                outlier_quantizer=cls(n_out, self.outlier_bit_width, seed=seed),
                regular_quantizer=cls(n_reg, self.regular_bit_width, seed=seed),
            )
            self._q = None
            self._codes = self._split.quantize(self._points)
            # Reconstruction-based scoring for the split path (two blocks /
            # two rotations): materialize once at fit in fp32.
            self._Xhat = self._split.dequantize(self._codes).astype(np.float32)
        elif self.metric == "cosine":
            self._split = None
            self._q = TurboQuantProd(self.dim, self.bit_width, seed=seed)
            self._codes = self._q.quantize(self._points)
            self._Xhat = None
        else:
            self._split = None
            self._q = TurboQuantMSE(self.dim, self.bit_width, seed=seed)
            self._codes = self._q.quantize(self._points)
            # No reconstruction materialization: euclidean scoring is done
            # in rotated space (see topk), which is O(n*d) instead of the
            # O(n*d^2) of a full dequantize.
            self._Xhat = None
            # Per-centroid squared norms: ||xhat_i||^2 = norms_i^2 *
            # cb_sq[indices_i].sum() because the rotation is orthogonal.
            # (centroids is the 1-D scalar codebook: one value per level.)
            self._cb_sq = self._q.centroids ** 2
        return time.perf_counter() - t0

    def topk(self, queries, k):
        Q = np.atleast_2d(np.asarray(queries, dtype=np.float64))
        if self._split is not None:
            # Cosine split path: ranking by inner product with the fp32
            # reconstruction.
            neg = -(self._Xhat.astype(np.float32) @ Q.astype(np.float32).T).T
        elif self.metric == "cosine":
            # Unbiased asymmetric scoring: full-precision queries against
            # ProdCodes, never materializing the reconstructions.
            # Batch codes x batch queries -> (n, nq) -> transpose to (nq, n).
            scores = self._q.estimate_inner_product(self._codes, Q)
            neg = -np.asarray(scores).T
        else:
            # Euclidean path in rotated space: for xhat = norms * (c @ Pi^T),
            #   ||q - xhat||^2 = ||q||^2 - 2*norms*(Pi q . c) + norms^2*||c||^2
            # (rotation is orthogonal, so ||xhat|| = norms*||c||).  The
            # ||q||^2 term is constant per query and dropped.
            Yrot = Q @ self._q.rotation.T                    # (nq, d)
            idx = self._codes.indices                        # (n, d) uint16
            norms = self._codes.norms                        # (n,)
            gathered = self._q.centroids[idx]                # (n, d) -- O(n*d)
            cross = (gathered * norms[:, None]) @ Yrot.T     # (n, nq)
            x_sq = (norms ** 2) * self._cb_sq[idx].sum(axis=1)  # (n,)
            neg = x_sq[None, :] - 2.0 * cross.T              # (nq, n)
        part = np.argpartition(neg, k - 1, axis=1)[:, :k]
        rows = np.arange(Q.shape[0])[:, None]
        order = np.argsort(neg[rows, part], axis=1, kind="stable")
        return part[rows, order]

    def bytes_per_vector(self, dim):
        if self.outlier_fraction > 0.0:
            bits = (
                self.outlier_fraction * dim * self.outlier_bit_width
                + (1.0 - self.outlier_fraction) * dim * self.regular_bit_width
            )
            return bits / 8.0 + 8.0  # + norms (+ gamma for the Prod blocks)
        bits = dim * self.bit_width
        if self.metric == "cosine":
            return bits / 8.0 + 8.0  # norms + gamma
        return bits / 8.0 + 4.0     # norms


class ProductQuantization(BaseMethod):
    """Classical Product Quantization (Jegou, Douze, Schmid, 2011).

    ``m`` subquantizers each with 256 centroids (8 bits/codes, the standard
    industrial configuration), ``m`` chosen so total stored bits match the
    requested bit-width per original dimension: m = d * b / 8.  Scoring is
    standard Asymmetric Distance Computation (ADC): the query stays full
    precision and distances are looked up in per-subquantizer tables.

    Training is k-means per subquantizer (sklearn MiniBatchKMeans, seeded) --
    this is the expensive indexing step the paper's Table 2 contrasts with
    TurboQuant's training-free indexing.
    """

    name = "pq"

    @property
    def label(self) -> str:
        return f"pq_b{self.bit_width:g}"

    def __init__(
        self,
        bit_width: float,
        metric: str = "cosine",
        seed: int = 0,
        n_centroids: int = 256,
    ):
        if metric not in ("cosine", "euclidean"):
            raise ValueError(f"metric must be cosine or euclidean, got {metric!r}")
        self.bit_width = float(bit_width)
        self.metric = metric
        self.seed = int(seed)
        self.n_centroids = int(n_centroids)

    def fit(self, points, seed):
        from sklearn.cluster import MiniBatchKMeans

        X = np.asarray(points, dtype=np.float32)
        self.dim = X.shape[1]
        m_float = self.dim * self.bit_width / 8.0
        self.m = max(1, int(round(m_float)))
        # Split dims as evenly as possible (np.array_split semantics).
        base, rem = divmod(self.dim, self.m)
        self._sizes = [base + (1 if i < rem else 0) for i in range(self.m)]
        self._offsets = np.cumsum([0] + self._sizes[:-1])
        t0 = time.perf_counter()
        self._centroids = []
        self._codes = np.empty((X.shape[0], self.m), dtype=np.uint8)
        for j, (off, size) in enumerate(zip(self._offsets, self._sizes)):
            sub = X[:, off:off + size]
            km = MiniBatchKMeans(
                n_clusters=min(self.n_centroids, X.shape[0]),
                batch_size=2048,
                n_init=3,
                max_iter=100,
                random_state=seed + j,
            )
            km.fit(sub)
            self._centroids.append(km.cluster_centers_.astype(np.float32))
            self._codes[:, j] = km.labels_.astype(np.uint8)
        # Keep as a list: sub-space sizes may differ by one dim when
        # d is not divisible by m, so the centroid tensors are ragged.
        return time.perf_counter() - t0

    def topk(self, queries, k):
        Q = np.asarray(queries, dtype=np.float32)
        nq = Q.shape[0]
        n = self._codes.shape[0]
        total = np.zeros((nq, n), dtype=np.float32)
        for j, (off, size) in enumerate(zip(self._offsets, self._sizes)):
            q_sub = Q[:, off:off + size]                    # (nq, sub)
            cents = self._centroids[j]                       # (256, sub)
            if size == 0:
                continue
            if self.metric == "cosine":
                # Cosine ADC: table[i, c] = <q_i, c>, summed over
                # subspaces = <q, xhat> -- the asymmetric inner-product
                # analogue of L2-ADC, matching how every other method in
                # this harness ranks cosine datasets.
                table = q_sub @ cents.T                       # (nq, 256)
                total += table[:, self._codes[:, j]]
            else:
                # Euclidean ADC: table[i, c] = squared L2 between query i
                # and centroid c (the ||q||^2 term is constant per query).
                diff = q_sub[:, None, :] - cents[None, :, :]
                table = (diff * diff).sum(axis=2)      # (nq, 256)
                total += table[:, self._codes[:, j]]
        if self.metric == "cosine":
            neg = -total
        else:
            neg = total
        part = np.argpartition(neg, k - 1, axis=1)[:, :k]
        rows = np.arange(nq)[:, None]
        order = np.argsort(neg[rows, part], axis=1, kind="stable")
        return part[rows, order]

    def bytes_per_vector(self, dim):
        return float(self.m)


class ScalarQuantization8(BaseMethod):
    """8-bit per-dimension scalar quantization (SQ8) with per-dimension
    min/max ranges -- the default scalar-quantization option production
    vector databases ship.  Scoring is exact distances between the
    full-precision query and the reconstruction (euclidean datasets) or
    inner products with the reconstruction (cosine datasets).
    """

    name = "sq8"

    def __init__(self, metric: str = "cosine"):
        if metric not in ("cosine", "euclidean"):
            raise ValueError(f"metric must be cosine or euclidean, got {metric!r}")
        self.metric = metric

    def fit(self, points, seed):
        X = np.asarray(points, dtype=np.float32)
        t0 = time.perf_counter()
        self._lo = X.min(axis=0)
        self._hi = X.max(axis=0)
        span = np.where(self._hi > self._lo, self._hi - self._lo, 1.0)
        self._scale = 255.0 / span
        self._codes = np.rint((X - self._lo) * self._scale).astype(np.uint8)
        return time.perf_counter() - t0

    def topk(self, queries, k):
        Q = np.asarray(queries, dtype=np.float32)
        # Reconstruct: (n, d) floats from uint8 codes.
        Xq = self._codes.astype(np.float32) / self._scale + self._lo
        if self.metric == "cosine":
            # Rank by <q, xhat> (higher better).  Points were unit-normalized
            # by the loader; the reconstruction is not exactly unit-norm, so
            # this is the honest asymmetric ranking for cosine data.
            neg = -(Q @ Xq.T)                    # (nq, n), ascending
        else:
            # Exact ||q - xhat||^2 between the full-precision query and the
            # reconstruction (the ||q||^2 term is constant per query).
            x_sq = (Xq * Xq).sum(axis=1)
            neg = x_sq[None, :] - 2.0 * (Q @ Xq.T)   # (nq, n)
        part = np.argpartition(neg, k - 1, axis=1)[:, :k]
        rows = np.arange(Q.shape[0])[:, None]
        order = np.argsort(neg[rows, part], axis=1, kind="stable")
        return part[rows, order]

    def bytes_per_vector(self, dim):
        return float(dim)


class BinaryQuantization(BaseMethod):
    """1-bit-per-dimension binary quantization (BQ).

    Codes are the dimension-wise signs; per-vector L2 norms are kept in
    full precision.  Scoring uses the standard asymmetric estimate
    ``<q, x> ~ ||x|| / sqrt(d) * <sign(x), q>`` (the classic binary
    embedding approximation, as shipped by production vector databases).
    For euclidean datasets the same reconstruction
    ``x_hat = ||x|| * sign(x) / sqrt(d)`` is ranked by exact squared
    distance instead, so BQ is measured under the dataset's own metric.
    """

    name = "bq"

    def __init__(self, metric: str = "cosine"):
        if metric not in ("cosine", "euclidean"):
            raise ValueError(f"metric must be cosine or euclidean, got {metric!r}")
        self.metric = metric

    def fit(self, points, seed):
        X = np.asarray(points, dtype=np.float64)
        t0 = time.perf_counter()
        self._norms = np.linalg.norm(X, axis=1)
        safe = np.where(self._norms == 0.0, 1.0, self._norms)
        self._signs = np.sign(X / safe[:, None]).astype(np.float32)
        self.dim = X.shape[1]
        return time.perf_counter() - t0

    def topk(self, queries, k):
        Q = np.asarray(queries, dtype=np.float32)
        if self.metric == "cosine":
            # score = ||x|| / sqrt(d) * <sign(x), q>   -> (nq, n)
            scores = (self._signs @ Q.T).T * (self._norms / np.sqrt(self.dim))[None, :]
            neg = -scores
        else:
            # Reconstruction x_hat = ||x|| * sign(x) / sqrt(d); rank by
            # ||q - x_hat||^2 = const(q) - 2<q, x_hat> + ||x||^2.
            xhat = self._signs * (self._norms / np.sqrt(self.dim))[:, None].astype(
                np.float32
            )
            neg = (self._norms**2)[None, :] - 2.0 * (Q @ xhat.T)
        part = np.argpartition(neg, k - 1, axis=1)[:, :k]
        rows = np.arange(Q.shape[0])[:, None]
        order = np.argsort(neg[rows, part], axis=1, kind="stable")
        return part[rows, order]

    def bytes_per_vector(self, dim):
        return dim / 8.0 + 4.0  # 1 bit/dim + float32 norm

