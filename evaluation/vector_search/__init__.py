"""Dataset loaders for the vector-search track.

All loaders return a dict with:

    ``points``: (n, d) float32/float64 database vectors
    ``queries``: (nq, d) query vectors
    ``metric``: "cosine" (inner product on unit vectors) or "euclidean"
    ``ground_truth``: (nq, k) int array of true top-k indices, or None
                      (then the runner computes brute-force ground truth)

Datasets:

* ``glove-200-angular`` and ``sift-128-euclidean`` are downloaded in the
  *official ANN-Benchmarks HDF5 format* from ann-benchmarks.com -- the same
  files the public leaderboard uses, including their precomputed ground
  truth, so results here are directly comparable in method.
* ``dbpedia-*-1536/3072`` loads the DBpedia-Entities corpus embedded with
  *OpenAI* embedding models (the Qdrant-published HF datasets -- the same
  corpus family the TurboQuant paper evaluates on); a subset is taken and
  ground truth computed by exact search.
"""
