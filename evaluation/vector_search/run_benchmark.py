"""Backward-compatible entry point for the vector-search benchmark.

The full benchmark engine lives in :mod:`evaluation.vector_search.bench`
(the single shared harness, spec 2.4).  This module remains as the stable
import path used by the test suite (``recall_at_k``) and any older
scripts, and can also be executed directly to run the generic CLI::

    python -m evaluation.vector_search.run_benchmark --dataset glove-200-angular
"""

from __future__ import annotations

from .bench import (
    BASELINE_LABEL,
    DEFAULT_KS,
    RESULTS_DIR,
    build_method,
    evaluate_config,
    evaluate_method,
    main,
    method_specs_for_dataset,
    recall_at_k,
    run_suite,
    summarize,
)

__all__ = [
    "BASELINE_LABEL",
    "DEFAULT_KS",
    "RESULTS_DIR",
    "build_method",
    "evaluate_config",
    "evaluate_method",
    "main",
    "method_specs_for_dataset",
    "recall_at_k",
    "run_suite",
    "summarize",
]


if __name__ == "__main__":
    raise SystemExit(main())
