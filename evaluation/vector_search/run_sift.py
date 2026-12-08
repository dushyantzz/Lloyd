"""Run the full Track-B sweep on SIFT-128 (euclidean).

SIFT-1M is one of ANN-Benchmarks' own standard datasets -- including it
(spec 3.1) makes results comparable to the public ANN-Benchmarks
leaderboard, not just the TurboQuant paper's chosen datasets.

    python evaluation/vector_search/run_sift.py [--max-points N]
"""

from __future__ import annotations

from .bench import main

if __name__ == "__main__":
    raise SystemExit(main())
