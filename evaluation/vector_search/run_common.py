"""Shared CLI driver for the per-dataset entry scripts.

All three entry points (``run_glove.py``, ``run_sift.py``,
``run_dbpedia.py``) use the identical harness and identical metrics
(spec 2.4 rule: no per-method or per-dataset special-casing beyond the
dataset loader itself).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ..common.results import _json_default  # noqa: F401  (shared serializer)
from .bench import DEFAULT_KS, method_specs_for_dataset, run_suite, summarize
from .datasets import get_dataset

RESULTS_DIR = Path(__file__).resolve().parent / "results"


def build_parser(dataset_help: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=dataset_help,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--dataset", required=True, help="dataset key to load")
    parser.add_argument(
        "--max-points", type=int, default=50_000,
        help="database size (cap; use --max-points 0 for the full file)",
    )
    parser.add_argument("--max-queries", type=int, default=500)
    parser.add_argument(
        "--seeds", type=int, nargs="+", default=[0, 1, 2],
        help="random seeds for Pi/S (spec 4.2: mean +/- std over seeds)",
    )
    parser.add_argument(
        "--ks", type=int, nargs="+", default=list(DEFAULT_KS),
        help="recall@k values to report",
    )
    parser.add_argument(
        "--methods", nargs="*", default=None,
        help="restrict to these method labels (default: the full sweep)",
    )
    parser.add_argument(
        "--results", default=None, help="output JSON path (default: results/<dataset>.json)",
    )
    parser.add_argument(
        "--no-summary-print", action="store_true",
        help="only write machine-readable files, no stdout table",
    )
    return parser


def main_for_dataset(
    dataset_key: str | None = None,
    argv: list[str] | None = None,
) -> int:
    parser = build_parser("Vector-search evaluation (ANN-Benchmarks style).")
    args = parser.parse_args(argv)
    if dataset_key is None and not args.dataset:
        parser.error("--dataset is required for this entry script")
    dataset_key = dataset_key or args.dataset

    max_points = None if (args.max_points is None or args.max_points <= 0) else args.max_points
    data = get_dataset(dataset_key, max_points=max_points, max_queries=args.max_queries)
    metric = data["metric"]

    specs = method_specs_for_dataset(metric)
    if args.methods:
        wanted = set(args.methods)
        specs = [s for s in specs if s["label"] in wanted]
        missing = wanted - {s["label"] for s in specs}
        if missing:
            sys.exit(f"Unknown method labels: {sorted(missing)}")

    results_path = (
        Path(args.results) if args.results
        else RESULTS_DIR / f"{dataset_key}_n{data['points'].shape[0]}.json"
    )
    print(
        f"dataset={dataset_key} metric={metric} "
        f"n={data['points'].shape[0]} d={data['points'].shape[1]} "
        f"n_queries={data['queries'].shape[0]} seeds={args.seeds}",
        flush=True,
    )
    run_suite(
        data,
        dataset_name=dataset_key,
        specs=specs,
        seeds=args.seeds,
        results_path=results_path,
        ks=tuple(args.ks),
        meta={"harness": "turboquant-eval vector_search bench.py"},
    )

    rows = summarize(results_path, quality_metrics=("recall_at_1", "recall_at_10", "recall_at_100"))
    summary_path = results_path.with_name(results_path.stem + "_summary.json")
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "results_file": str(results_path),
                "rows": [
                    {
                        "config": {k: v for k, v in r["config"].items() if v is not None},
                        "metrics": r["metrics"],
                    }
                    for r in rows
                ],
            },
            f,
            indent=2,
            default=_json_default,
        )

    if not args.no_summary_print:
        print(f"\n{'method':<28}{'bits':>6}{'bytes/vec':>11}{'R@1':>8}"
              f"{'R@10':>8}{'R@100':>8}{'QPS':>9}{'idx_s':>9}  flag")
        for r in rows:
            m = r["metrics"]
            bits = r["config"].get("bit_width")
            print(
                f"{r['config']['method']:<28}"
                f"{'' if bits is None else f'{bits:g}':>6}"
                f"{m.get('bytes_per_vector', float('nan')):>11.1f}"
                f"{m.get('recall_at_1', float('nan')):>8.4f}"
                f"{m.get('recall_at_10', float('nan')):>8.4f}"
                f"{m.get('recall_at_100', float('nan')):>8.4f}"
                f"{m.get('qps', float('nan')):>9.0f}"
                f"{m.get('indexing_time_s', float('nan')):>9.3f}"
                f"  {m.get('degradation_flag', '')}"
            )
        print(f"\nWrote {results_path} (+ .csv) and {summary_path}")
    return 0
