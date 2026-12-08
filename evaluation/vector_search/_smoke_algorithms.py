"""Ad-hoc smoke check for evaluation.vector_search.algorithms (not a pytest test)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from evaluation.vector_search.algorithms import (
    BinaryQuantization,
    FullPrecision,
    ProductQuantization,
    ScalarQuantization8,
    TurboQuant,
)

rng = np.random.default_rng(0)
X = rng.standard_normal((2000, 128))
Q = rng.standard_normal((50, 128))
Xn = X / np.linalg.norm(X, axis=1, keepdims=True)
Qn = Q / np.linalg.norm(Q, axis=1, keepdims=True)

ref = FullPrecision()
ref.fit(Xn, 0)
gt = ref.topk(Qn, 10)


def recall(a, b):
    return sum(len(set(r) & set(g)) / 10 for r, g in zip(a, b)) / len(a)


methods = [
    TurboQuant("cosine", 1),
    TurboQuant("cosine", 2),
    TurboQuant("cosine", 4),
    TurboQuant(
        "cosine",
        2,
        outlier_fraction=0.25,
        outlier_bit_width=3,
        regular_bit_width=2,
    ),
    ProductQuantization(2),
    ProductQuantization(4),
    ScalarQuantization8(),
    BinaryQuantization("cosine"),
]
for m in methods:
    t = m.fit(Xn, 0)
    idx = m.topk(Qn, 10)
    r = recall(idx, gt)
    bits = getattr(m, "effective_bits", getattr(m, "bit_width", "sq8"))
    print(
        f"{m.name:14s} bits={bits} fit={t * 1000:8.2f}ms "
        f"recall@10={r:.4f} bytes/vec={m.bytes_per_vector(128):.1f}"
    )
