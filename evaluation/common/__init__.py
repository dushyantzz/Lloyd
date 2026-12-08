"""Shared utilities for the TurboQuant trust & evaluation layer.

Everything in this module exists to enforce the spec's cross-cutting rules:

* every run is fully scripted and produces machine-readable results
  (``results.py``);
* every metric is reported as mean +/- std over multiple random seeds
  (``stats.py``);
* every result row carries its full configuration label (``results.py``).
"""

from .results import RunConfig, ResultsFile, load_results, new_results_file
from .stats import aggregate_seeds

__all__ = [
    "RunConfig",
    "ResultsFile",
    "new_results_file",
    "load_results",
    "aggregate_seeds",
]
