"""Run the full Track-B sweep on GloVe-200 (angular/cosine).

The paper's vector-search experiment uses GloVe 200-d (Section 4.4).
Dataset: ANN-Benchmarks official ``glove-200-angular.hdf5`` (~1.18M
database vectors, 10K queries, exact ground truth included in the file).

    python evaluation/vector_search/run_glove.py [--max-points N]

Full run uses the entire 1.18M-vector database; use --max-points for a
quicker sweep (ground truth is then recomputed exactly by the harness,
never inherited from the file).
"""

from __future__ import annotations

from .bench import main

if __name__ == "__main__":
    raise SystemExit(main())
