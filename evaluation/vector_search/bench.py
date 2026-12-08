"""Vector-search benchmark engine (spec Track B) -- the ONE shared harness.

Every entry point (``run_glove.py`` / ``run_sift.py`` / ``run_dbpedia.py``
via ``run_common.py``, and ``table2_indexing_time.py``) goes through this
module and no other, so every method x dataset x bit-width is measured
through an identical code path (spec 2.4: no per-method or per-dataset
special-casing beyond the dataset loader itself).

For each (method, seed) configuration on a dataset this module measures:

* **recall@k** for every configured k (default 1, 10, 100) against exact
  brute-force ground truth -- the standard ANN-Benchmarks metric.  Never
  a single cherry-picked k (spec 4.1).
* **QPS** -- queries/second of the method's own scoring path, measured
  after an untimed warm-up pass and in query chunks so allocator/BLAS
  setup and memory pressure do not distort the number.
* **indexing time** -- ``fit`` wall-clock (the paper's Table 2
  differentiator: training-free TurboQuant vs k-means-trained PQ).
* **bytes per vector / compression ratio** -- the honest stored-code
  footprint including auxiliary floats (norms, residual norms), always
  stored paired with quality metrics (enforced by ``ResultsFile.add_row``).

Statistical rigor (spec 4.2): every configuration is run over multiple
seeds (the rotation ``Pi`` and QJL matrix ``S`` are redrawn per seed) and
raw per-seed rows go to the results file; ``summarize`` collapses them via
``common.stats.aggregate_seeds`` and flags degradations against the
full-precision baseline via ``common.stats.flag_degradations``.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

from ..common.results import RunConfig, load_results, new_results_file
from ..common.stats import aggregate_seeds, flag_degradations
from .algorithms import (
    BinaryQuantization,
    FullPrecision,
    ProductQuantization,
    ScalarQuantization8,
    TurboQuant,
)
from .datasets import get_dataset  # noqa: F401  (re-exported for callers)

DEFAULT_KS = (1, 10, 100)
WARMUP_QUERIES = 32
QUERY_CHUNK = 512
BASELINE_LABEL = "full_precision"
RESULTS_DIR = Path(__file__).resolve().parent / "results"


def recall_at_k(candidates: np.ndarray, ground_truth: np.ndarray, k: int) -> float:
    """Standard ANN-Benchmarks recall@k: |topk(k) ∩ gt(k)| / k.

    Strict by design: if either array has fewer than ``k`` columns that is
    a harness bug, so we raise rather than silently score truncated lists.
    """
    if candidates.shape[1] < k or ground_truth.shape[1] < k:
        raise ValueError("need at least k columns in candidates and ground truth")
    gt = ground_truth[:, :k]
    found = candidates[:, :k]
    hits = 0
    for i in range(gt.shape[0]):
        hits += np.intersect1d(found[i], gt[i]).size
    return float(hits / (gt.shape[0] * k))


def evaluate_method(
    method: Any,
    data: dict[str, Any],
    ks: tuple[int, ...] = DEFAULT_KS,
    seed: int = 0,
) -> dict[str, Any]:
    """Fit one method instance, then measure recall/QPS/bytes/time.

    ``data`` is the dict returned by :func:`datasets.get_dataset` with keys
    ``points``, ``queries``, ``ground_truth``, ``metric``.  Returns a flat
    metrics dict; both ``indexing_time_s`` and its ``index_time_s`` alias
    are included so downstream consumers can use either name.
    """
    points = data["points"]
    queries = data["queries"]
    gt = data["ground_truth"]
    dim = points.shape[1]
    k_max = max(ks)

    index_time = method.fit(points, seed=seed)

    # Warm-up (not timed): BLAS threading, allocator, caches.
    method.topk(queries[: min(WARMUP_QUERIES, len(queries))], k=k_max)

    nq = queries.shape[0]
    t0 = time.perf_counter()
    found = np.empty((nq, k_max), dtype=np.int64)
    for start in range(0, nq, QUERY_CHUNK):
        stop = min(start + QUERY_CHUNK, nq)
        found[start:stop] = method.topk(queries[start:stop], k=k_max)
    query_time = time.perf_counter() - t0

    bytes_per_vector = float(method.bytes_per_vector(dim))
    metrics: dict[str, Any] = {
        "indexing_time_s": float(index_time),
        "index_time_s": float(index_time),  # alias used by table2 consumer
        "query_time_s": float(query_time),
        "qps": float(nq / query_time),
        "bytes_per_vector": bytes_per_vector,
        "compression_ratio": float(4.0 * dim / bytes_per_vector),
    }
    for k in ks:
        metrics[f"recall_at_{k}"] = recall_at_k(found, gt, k)
    return metrics


def evaluate_config(
    make: Callable[[], Any],
    data: dict[str, Any],
    seed: int = 0,
    ks: tuple[int, ...] = DEFAULT_KS,
) -> dict[str, Any]:
    """Evaluate one freshly-constructed method (used by table2_indexing_time)."""
    return evaluate_method(make(), data, ks=ks, seed=seed)


# Spec 4.1: full operating-point sweep, never a single favorable bit-width.
#
# Arithmetic note (flagged consistently with the TurboQuant library tests):
# the paper's prose example for 2.5 bits -- "32 channels at 3-bit + 96
# channels at 2-bit" -- is arithmetically (32*3 + 96*2)/128 = 2.25
# bits/coordinate; an arithmetic slip in the paper's rendering.  The mixed
# configurations below hit *exactly* the labeled effective bit-widths with
# a 25%-outlier channel split:
#   mixed 2.5-bit: 0.25*4 + 0.75*2 = 2.5
#   mixed 3.5-bit: 0.25*5 + 0.75*3 = 3.5
TQ_BIT_WIDTHS = (1, 2, 3, 4)
TQ_MIXED = ((2.5, 4, 2), (3.5, 5, 3))  # (effective_bits, outlier_bits, regular_bits)


def method_specs_for_dataset(metric: str, bit_widths=TQ_BIT_WIDTHS) -> list[dict]:
    """The full operating-point sweep (spec 4.1) for one dataset.

    Full precision (the recall@k = 1 reference), TurboQuant at every
    integer bit-width, the two mixed outlier-split configurations, PQ
    matched to the same effective bit-widths, and the production-default
    ladder SQ8 / BQ.  Returns a list of spec dicts consumed by
    ``build_method`` / ``run_suite``.
    """
    specs: list[dict] = [
        {"kind": "full_precision", "label": BASELINE_LABEL},
        {"kind": "sq8", "label": "sq8"},
        {"kind": "bq", "label": "bq"},
    ]
    for b in bit_widths:
        specs.append({"kind": "turboquant", "bit_width": b, "label": f"turboquant_b{b}"})
        specs.append({"kind": "pq", "bit_width": b, "label": f"pq_b{b:g}"})
    for eff, ob, rb in TQ_MIXED:
        specs.append(
            {
                "kind": "turboquant_split",
                "outlier_fraction": 0.25,
                "outlier_bit_width": ob,
                "regular_bit_width": rb,
                "label": f"turboquant_b{eff:g}_split",
            }
        )
    for spec in specs:
        spec["metric"] = metric
    return specs


def build_method(spec: dict) -> Any:
    """Construct the method instance for one spec dict."""
    metric = spec["metric"]
    kind = spec["kind"]
    if kind == "full_precision":
        return FullPrecision(metric=metric)
    if kind == "sq8":
        return ScalarQuantization8(metric=metric)
    if kind == "bq":
        # BinaryQuantization is metric-aware: cosine scores by sign-dot,
        # euclidean by asymmetric Hamming distance.
        return BinaryQuantization(metric=metric)
    if kind == "pq":
        return ProductQuantization(bit_width=spec["bit_width"])
    if kind == "turboquant":
        return TurboQuant(metric=metric, bit_width=spec["bit_width"])
    if kind == "turboquant_split":
        return TurboQuant(
            metric=metric,
            bit_width=spec["regular_bit_width"],
            outlier_fraction=spec["outlier_fraction"],
            outlier_bit_width=spec["outlier_bit_width"],
            regular_bit_width=spec["regular_bit_width"],
        )
    raise ValueError(f"Unknown method kind {kind!r}")


def _effective_bits(spec: dict) -> float | None:
    """The honest bits-per-coordinate a spec stores (None = not quantized)."""
    kind = spec["kind"]
    if kind == "turboquant":
        return float(spec["bit_width"])
    if kind == "turboquant_split":
        frac = spec["outlier_fraction"]
        return frac * spec["outlier_bit_width"] + (1.0 - frac) * spec["regular_bit_width"]
    if kind == "pq":
        return float(spec["bit_width"])
    if kind == "sq8":
        return 8.0
    if kind == "bq":
        return 1.0
    return None


def _run_config_for_spec(
    spec: dict,
    dataset_name: str,
    seed: int,
    n_points: int,
    n_queries: int,
    ks: tuple[int, ...],
) -> RunConfig:
    """Full configuration label for one (spec, seed) row (spec 4.4)."""
    return RunConfig(
        track="vector_search",
        method=spec["label"],
        bit_width=_effective_bits(spec),
        dataset=dataset_name,
        seed=seed,
        n_points=n_points,
        n_queries=n_queries,
        outlier_fraction=spec.get("outlier_fraction"),
        outlier_bit_width=spec.get("outlier_bit_width"),
        regular_bit_width=spec.get("regular_bit_width"),
        extra={"kind": spec["kind"], "metric": spec["metric"], "ks": list(ks)},
    )


def run_suite(
    data: dict[str, Any],
    dataset_name: str,
    specs: list[dict],
    seeds: list[int],
    results_path: Path,
    ks: tuple[int, ...] = DEFAULT_KS,
    meta: dict[str, Any] | None = None,
) -> None:
    """Run every (spec x seed) through the identical measurement path.

    Raw per-seed rows are appended to ``results_path`` (JSON + CSV mirror,
    flushed after every row so partial runs are never lost).  The file must
    not already exist -- ``ResultsFile`` refuses to overwrite so raw
    results are never silently clobbered; pass a fresh path instead.
    """
    points = data["points"]
    queries = data["queries"]
    rf = new_results_file(
        results_path,
        meta={
            "track": "vector_search",
            "dataset": dataset_name,
            "metric": data["metric"],
            "n_points": int(points.shape[0]),
            "dim": int(points.shape[1]),
            "n_queries": int(queries.shape[0]),
            "seeds": list(seeds),
            "ks": list(ks),
            **(meta or {}),
        },
    )
    for spec in specs:
        label = spec["label"]
        for seed in seeds:
            method = build_method(spec)
            metrics = evaluate_method(method, data, ks=ks, seed=seed)
            rf.add_row(
                _run_config_for_spec(
                    spec, dataset_name, seed, points.shape[0], queries.shape[0], ks
                ),
                metrics,
            )
            print(
                f"  {label:<28} seed={seed}: "
                + " ".join(f"R@{k}={metrics[f'recall_at_{k}']:.4f}" for k in ks)
                + f" qps={metrics['qps']:.0f} fit={metrics['indexing_time_s']:.3f}s",
                flush=True,
            )


def summarize(
    results_path: Path,
    quality_metrics: tuple[str, ...] = ("recall_at_1", "recall_at_10", "recall_at_100"),
) -> list[dict[str, Any]]:
    """Aggregate raw per-seed rows (mean +/- std) and flag degradations.

    Loads the raw results file written by :func:`run_suite`, groups rows by
    every config field except ``seed``, collapses scalar metrics to
    ``mean``/``_std``/``_seeds`` via ``common.stats.aggregate_seeds``, then
    marks every configuration whose quality dropped more than 1% relative
    to the full-precision baseline via ``common.stats.flag_degradations``
    (spec 2.2 threshold rule).  Returns the aggregated rows.
    """
    payload = load_results(results_path)
    rows = aggregate_seeds(payload["rows"])
    flag_degradations(rows, baseline_label=BASELINE_LABEL, quality_metrics=quality_metrics)
    return rows


def main(argv: list[str] | None = None) -> int:
    """Generic CLI entry (``run_glove.py`` etc. delegate here).

    Delegates to ``run_common.main_for_dataset`` so every dataset entry
    point shares one driver; the dataset key comes from ``--dataset``.
    The import is deferred to avoid a circular module dependency.
    ``argv`` is passed through so wrappers like ``run_dbpedia.py`` that
    build their argument lists programmatically (and default the
    dataset themselves) are honored; ``None`` means "read sys.argv".
    """
    from .run_common import main_for_dataset

    return main_for_dataset(None, argv=argv)



