"""TurboQuant: online vector quantization with near-optimal distortion rate.

Faithful NumPy reference implementation of

    Amir Zandieh, Majid Daliri, Majid Hadian, Vahab Mirrokni,
    "TurboQuant: Online Vector Quantization with Near-optimal Distortion
    Rate", arXiv:2504.19874 (ICLR 2026).

Public API:

    from turboquant import TurboQuantMSE, TurboQuantProd

    q = TurboQuantMSE(dim=1536, bit_width=4)
    codes = q.quantize(vector)
    reconstructed = q.dequantize(codes)

    qp = TurboQuantProd(dim=1536, bit_width=4)
    codes = qp.quantize(vector)
    reconstructed = qp.dequantize(codes)
    estimate = qp.estimate_inner_product(codes, query_vector)

The QJL component used by ``TurboQuantProd`` is from Zandieh, Daliri, Han,
"QJL: 1-Bit Quantized JL Transform for KV Cache Quantization with Zero
Overhead" (arXiv:2406.03482) and is implemented in ``turboquant.qjl``.
"""

from .codebook import get_codebook, lloyd_max_centroids, codebook_distortion
from .mse_quantizer import TurboQuantMSE, MSECodes
from .outlier_split import (
    OutlierSplitQuantizer,
    SplitCodes,
    make_split_quantizer,
    select_outlier_channels,
)
from .prod_quantizer import TurboQuantProd, ProdCodes
from .qjl import QJL
from .rotation import random_rotation, is_orthogonal

__version__ = "0.1.0"

__all__ = [
    "TurboQuantMSE",
    "TurboQuantProd",
    "MSECodes",
    "ProdCodes",
    "QJL",
    "OutlierSplitQuantizer",
    "SplitCodes",
    "make_split_quantizer",
    "select_outlier_channels",
    "get_codebook",
    "lloyd_max_centroids",
    "codebook_distortion",
    "random_rotation",
    "is_orthogonal",
    "__version__",
]
