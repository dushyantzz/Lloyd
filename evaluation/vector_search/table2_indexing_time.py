"""Reproduce the paper's Table 2: indexing/quantization time comparison.

Paper's Table 2 (Section 4.4) claims near-zero TurboQuant indexing time
vs. expensive codebook-training methods, across the paper's three
dimensions (200/1536/3072):

    TurboQuant : 0.0007 - 0.0021 s   (training-free)
    PQ         : 37    - 494    s    (k-means codebook training)
    RabitQ     : 597   - 3957   s    (reported in the paper)

This script *independently re-measures* TurboQuant and PQ with this
repository's own harness (fit-time on identical data, identical machine,
mean +/- std over seeds).  RabitQ is NOT re-implemented here: an
unofficial reimplementation could only weaken the comparison
(strawman risk), so its row carries the paper-reported values explicitly
labeled as such -- see evaluation/README.md for the official-code pointer.

Each row stores indexing time *paired with* recall@10 and bytes/vector
(the spec's never-compression-alone rule).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

from ..common.results import RunConfig, new_results_file
from ..common.stats import aggregate_seeds
from .algorithms import FullPrecision, ProductQuantization, TurboQuant
from .bench import RESULTS_DIR, evaluate_config
from .datasets import get_dataset

# Paper-reported Table 2 values (seconds), for side-by-side display only.
PAPER_TABLE2 = {
    "turboquant": {200: 0.0007, 1536: 0.0021, 3072: 0.0021},
    "pq": {200: 37.0, 1536: 220.0, 3072: 494.0},
    "rabitq": {200: 597.0, 1536: 1890.0, 3072: 3957.0},
}
RABITQ_NOTE = "paper-reported; NOT independently reproduced (see README)"


def run(
    dataset_name: str,
    seeds: list[int],
    results: str | None,
    max_points: int | None = None,
) -> dict:
    data = get_dataset(dataset_name, max_points=max_points)
    metric = data["metric"]
    n_points, dim = data["points"].shape

    if results is None:
        stamp = time.strftime("%Y%m%d-%H%M%S")
        results = str(RESULTS_DIR / f"table2-{dataset_name}-{stamp}.json")
    rf = new_results_file(
        results,
        meta={
            "track": "vector_search",
            "purpose": "table2_indexing_time_reproduction",
            "dataset": dataset_name,
            "dim": dim,
            "n_points": n_points,
            "seeds": seeds,
            "rabitq": "paper-reported values only; not reproduced here",
        },
    )
    configs = [
        ("turboquant", "b=2 (Prod for cosine / MSE for euclidean)",
         lambda: TurboQuant(metric, 2), 2),
        ("pq", "b=2 matched (256-centroid subquantizers)",
         lambda: ProductQuantization(2, metric), 2),
        ("full_precision", "reference", lambda: FullPrecision(metric), None),
    ]
    for method_name, desc, make, bits in configs:
        for seed in seeds:
            metrics = evaluate_config(make, data, seed=seed, ks=(10,))
            per_vector = metrics["index_time_s"] / n_points
            metrics["index_time_per_vector_s"] = float(per_vector)
            rf.add_row(
                RunConfig(
                    track="vector_search",
                    method=method_name,
                    bit_width=bits,
                    dataset=dataset_name,
                    seed=seed,
                    n_points=n_points,
                    n_queries=len(data["queries"]),
                    extra={"dim": dim, "metric": metric, "description": desc},
                ),
                metrics,
            )
            print(f"  {method_name:<14s} seed={seed}: "
                  f"index={metrics['index_time_s']:.3f}s "
                  f"({per_vector * 1e6:.1f} us/vector) "
                  f"R@10={metrics['recall_at_10']:.4f}")

    aggregated = aggregate_seeds(rf.rows)
    return {"results_file": results, "aggregated": aggregated,
            "dim": dim, "n_points": n_points}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="glove-200-angular",
                        help="glove-200-angular | sift-128-euclidean | "
                             "dbpedia-openai-1536 | dbpedia-openai-3072")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    parser.add_argument(
        "--max-points", type=int, default=50_000,
        help="database cap (keeps PQ training tractable on one machine; "
             "n_points is recorded in every results row)",
    )
    parser.add_argument("--results", type=str, default=None)
    args = parser.parse_args(argv)

    print(f"Table 2 indexing-time reproduction: {args.dataset}")
    out = run(args.dataset, args.seeds, args.results, max_points=args.max_points)
    dim = out["dim"]

    print(f"\n=== Indexing time (d={dim}, n={out['n_points']}, "
          f"mean over seeds {args.seeds}) ===")
    print(f"{'method':<14s} {'measured s':>12s} {'measured us/vec':>17s} "
          f"{'paper-reported s':>18s}")
    for row in out["aggregated"]:
        m = row["metrics"]
        method = row["config"]["method"]
        paper = PAPER_TABLE2.get(method, {}).get(dim)
        paper_s = f"{paper:.4g}" if paper is not None else "-"
        print(f"{method:<14s} {m['index_time_s']:>12.3f} "
              f"{m['index_time_per_vector_s'] * 1e6:>17.2f} {paper_s:>18s}")
    print(f"{'rabitq':<14s} {'-':>12s} {'-':>17s} "
          f"{PAPER_TABLE2['rabitq'][dim]:>18.4g}   <-- {RABITQ_NOTE}")
    print(f"\nRaw results: {out['results_file']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
