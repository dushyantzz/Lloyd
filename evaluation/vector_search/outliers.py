"""Outlier-channel selection on raw (un-normalized) database coordinates.

The TurboQuant paper's KV-cache split (Section 4.3) is defined on channels
whose activations are anomalously large.  For vector databases the same
role is played by embedding dimensions with anomalously large magnitude in
the indexed corpus.  This helper selects the top ``fraction`` of channels
by mean absolute value over the corpus -- the documented heuristic from
``turboquant.outlier_split.select_outlier_channels``, exposed separately
here so the vector-search harness can time it as part of indexing.
"""

from __future__ import annotations

import numpy as np


def top_magnitude_channels(points: np.ndarray, fraction: float) -> np.ndarray:
    if not 0.0 < fraction < 1.0:
        raise ValueError(f"fraction must be in (0, 1), got {fraction}")
    d = points.shape[1]
    n_out = max(1, int(round(fraction * d)))
    score = np.mean(np.abs(np.asarray(points, dtype=np.float64)), axis=0)
    top = np.argsort(score, kind="stable")[::-1][:n_out]
    return np.sort(top)
