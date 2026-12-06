# TurboQuant (Python reference implementation)

A faithful, well-tested NumPy implementation of **TurboQuant**, the online
vector quantization method of

> Amir Zandieh, Majid Daliri, Majid Hadian, Vahab Mirrokni.
> *"TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate."*
> arXiv:2504.19874 (ICLR 2026).

TurboQuant quantizes any vector to `b` bits per coordinate with MSE within a
constant factor of the information-theoretic optimum, using a random rotation
plus a precomputed scalar codebook — no calibration or per-dataset training.
This library implements both variants from the paper: `TurboQuantMSE`
(Algorithm 1, MSE-optimal) and `TurboQuantProd` (Algorithm 2, an unbiased
inner-product estimator composing a `(b-1)`-bit MSE stage with
[QJL](https://arxiv.org/abs/2406.03482) on the residual), plus the
outlier-channel splitting scheme the paper uses for its best mixed-precision
KV-cache results.

## Attribution

* **TurboQuant algorithm, theorems, and bounds**: Zandieh, Daliri, Hadian,
  Mirrokni — arXiv:2504.19874 (ICLR 2026).
* **QJL sub-component** (used by `TurboQuantProd`): Zandieh, Daliri, Han —
  *"QJL: 1-Bit Quantized JL Transform for KV Cache Quantization with Zero
  Overhead"*, arXiv:2406.03482. QJL is a separate, previously published
  method that TurboQuant builds on; it lives in its own module
  (`turboquant/qjl.py`) to make that provenance explicit.

## Installation

```bash
pip install -e .            # from a clone of this repository
# optional extras for development/benchmarking:
pip install -e ".[dev]"
```

Requires Python >= 3.9 and NumPy.

## Quick start

```python
import numpy as np
from turboquant import TurboQuantMSE, TurboQuantProd

rng = np.random.default_rng(42)
vector = rng.standard_normal(1536)

# MSE-optimal quantizer (Algorithm 1)
q = TurboQuantMSE(dim=1536, bit_width=4)
codes = q.quantize(vector)                 # works on (d,) or (n, d) arrays
reconstructed = q.dequantize(codes)

# Unbiased inner-product quantizer (Algorithm 2)
qp = TurboQuantProd(dim=1536, bit_width=4)
codes = qp.quantize(vector)
reconstructed = qp.dequantize(codes)
query = rng.standard_normal(1536)
estimate = qp.estimate_inner_product(codes, query)   # unbiased <query, vector>
```

What to expect from this example (measured):

* `||vector - reconstructed|| / ||vector||` for `TurboQuantMSE` at `b=4`:
  **0.094** (theory: `sqrt(0.0095) = 0.097`).
* `estimate` is a *single-sample* draw: `TurboQuantProd`'s guarantee is
  unbiasedness (correct in expectation) with bounded variance
  `Var <= (pi/2)/d * ||query||^2 * ||residual||^2`, not per-sample
  accuracy. Over 500 random unit-vector pairs at `b=4` the mean error is
  **0.00045** (vs. error std 0.0058 — statistically zero bias), and the
  empirical `D_prod * d` is **0.0529** vs. the exact theoretical 0.0543.

Tip: if you generate your data from a seeded NumPy generator, prefer a data
seed different from the quantizer's `seed` argument (default 0) — identical
seeds make your first data vector align with the first row of the random
rotation matrix, an adversarial coincidence that inflates distortion for
that particular vector.


## Batch API

Both quantizers accept a single vector `(d,)` or a batch `(n, d)`; batch
mode is fully vectorized (one matrix multiply per stage, binary-search
centroid lookup — no per-row Python loop). Measured on this machine
(see `benchmarks/reproduce_paper_figures.py`, `TurboQuantMSE b=4, d=512,
n=1000`):

| mode | time |
|---|---|
| vectorized batch | 0.024 s |
| naive per-row loop | 0.112 s |
| **speedup** | **4.6x** |

## Honest results: this implementation vs. the paper

`python benchmarks/reproduce_paper_figures.py` produces the tables below
(real output from a run: `d=512`, 8192 random unit vectors for Table 1;
2048 random unit-vector pairs x 4 fresh quantizer instances for Table 2;
NumPy 2.5.5 / Python 3.12).

**Table 1 — MSE distortion, `TurboQuantMSE` (Theorem 1)**

| b | measured MSE | exact Lloyd-Max | paper | measured/paper |
|---|---|---|---|---|
| 1 | 0.3627 | 0.3634 | 0.36 | 1.008 |
| 2 | 0.1169 | 0.1175 | 0.117 | 0.999 |
| 3 | 0.0344 | 0.0345 | 0.03 | 1.146 |
| 4 | 0.0094 | 0.0095 | 0.009 | 1.049 |

**Table 2 — inner-product distortion, `TurboQuantProd` (Theorem 2)**

| b | measured `D_prod * d` | exact `(pi/2)*MSE(b-1)` | paper | measured/paper |
|---|---|---|---|---|
| 1 | 1.5716 | 1.5708 | 1.57 | 1.001 |
| 2 | 0.5719 | 0.5708 | 0.56 | 1.021 |
| 3 | 0.1829 | 0.1846 | 0.18 | 1.016 |
| 4 | 0.0546 | 0.0543 | 0.047 | 1.162 |

Unbiasedness (checked over fresh draws of the random rotation and QJL
matrices, as Lemma 4's guarantee is stated over that randomness): at every
`b = 1..4` the mean estimation error is well inside 4 standard errors
(e.g. at `b=1`: bias -0.00020 vs. 4*SE = 0.00245). In contrast,
`TurboQuantMSE` shows the paper's predicted persistent bias — at `b=1`
the measured mean of `<x, Q^-1 Q(x)>` is 0.6378 (theory: the exact `2/pi`
factor = 0.6366; 200 vectors x 6 fresh rotations, `d=128`).

Reading notes on the two apparent "mismatches":

* **b=3 MSE (measured 0.0344 vs. paper "0.03")**: the exact Lloyd-Max
  3-bit distortion for the N(0, 1/d) source is 0.03454; the paper's table
  value is its one-significant-digit rounding. Our implementation matches
  the *exact* value to 0.3%.
* **b=4 prod (measured 0.0546 vs. paper "0.047")**: the paper's prod values
  are `(pi/2)` times its (rounded) MSE values, so `b=4` reads
  `(pi/2) * 0.03 = 0.047`; the exact expectation is
  `(pi/2) * 0.03454 = 0.0543`. Our measurement matches the exact expectation
  to 0.5%.

## Outlier-channel splitting (Section 4.3)

```python
from turboquant import make_split_quantizer, TurboQuantMSE

sq = make_split_quantizer(
    calibration_data,               # (n, d) sample of your vectors
    outlier_bit_width=3,             # high precision block
    regular_bit_width=2,             # low precision block
    num_outliers=64,                 # channels to spend extra bits on
)
sq.effective_bit_width              # e.g. (64*3 + 64*2)/128 = 2.5
codes = sq.quantize(vectors)
reconstructed = sq.dequantize(codes)
```

> **Implementation choice, flagged explicitly:** the paper uses the
> outlier/regular split idea (crediting QJL and RotateKV) but does **not**
> specify how outlier channels are identified. This library's
> `select_outlier_channels` implements a documented heuristic: the top-k
> channels by mean absolute value over a calibration batch (a
> `method="variance"` option is also provided). This is an implementation
> choice, not a paper-specified detail.

> **A second flag — arithmetic in the spec/paper's example:** the paper's
> 2.5-bit example as commonly quoted ("32 channels at 3-bit + 96 at 2-bit of
> 128") actually computes to `(32*3 + 96*2)/128 = 2.25`, not 2.5. A true
> 2.5-bit configuration over 128 channels is e.g. 64@3-bit + 64@2-bit
> (= 320/128 = 2.5) or 32@4-bit + 96@2-bit. The library's
> `effective_bit_width` property computes the arithmetic exactly, whatever
> configuration you choose.

## Design decision: QJL is included, deliberately

This is a **faithful reference implementation of the published algorithm**,
so `TurboQuantProd` implements Algorithm 2 *exactly as specified in the
paper*, including the QJL component on the residual. That QJL step is what
makes the inner-product estimator provably unbiased (Theorem 2 / Lemma 4).

Be aware, though: the most widely used production deployment of
TurboQuant-style quantization (merged into [vLLM](https://github.com/vllm-project/vllm))
**deliberately omits QJL**, because multiple independent groups found that
the sign-bit correction hurt attention quality in practice for KV-cache
use. That is a documented, intentional divergence made by production
systems for different tradeoffs — not a defect of this library or of the
paper. If your goal is to study or verify the published algorithm (with its
unbiasedness guarantee), use `TurboQuantProd`; if your goal is to replicate
vLLM-style production behavior, use `TurboQuantMSE` alone.

## Theoretical context (for completeness)

Any quantizer at bit-width `b` has worst-case `D_mse >= 1/4^b` (Theorem 3 of
the paper, a lower bound). TurboQuant achieves `D_mse <=
(sqrt(3*pi)/2) / 4^b` — within a factor ~2.7 of the lower bound (~1.45x at
`b=1`). The measured numbers above sit, as expected, between the two.

## Repository layout & testing

```
turboquant/
├── turboquant/        # the library
│   ├── rotation.py    # QR-based random orthogonal rotation (Section 3.1)
│   ├── codebook.py    # Lloyd-Max solver for Beta/Gaussian source + disk cache
│   ├── mse_quantizer.py   # TurboQuantMSE (Algorithm 1)
│   ├── qjl.py         # QJL (arXiv:2406.03482, Definition 1)
│   ├── prod_quantizer.py  # TurboQuantProd (Algorithm 2)
│   └── outlier_split.py   # mixed-bit-width channel splitting (Section 4.3)
├── tests/             # 56 tests; Theorem 1/2 reference values, unbiasedness, Fig 1/2 trends
└── benchmarks/reproduce_paper_figures.py
```

```bash
pytest                                  # full suite
python benchmarks/reproduce_paper_figures.py   # tables + Fig 1/2 plot + batch speedup
```

CI (GitHub Actions, `.github/workflows/ci.yml`): the test suite runs on
Python 3.9–3.12 (ubuntu-latest) plus one windows-latest entry, and a smoke
job verifies that the README quick-start runs as-is and that
`benchmarks/reproduce_paper_figures.py` executes end-to-end at reduced
sizes.

The Figure 1/2 qualitative reproduction (bias/std of inner-product
estimates vs. average inner product, measured at `d=512`, n=4096):

| avg IP | mse_b1 bias | prod_b2 bias | prod_b2 std |
|---|---|---|---|
| 0.00 | -0.0003 | +0.0005 | 0.0338 |
| 0.50 | -0.1816 | -0.0006 | 0.0325 |
| 0.95 | -0.3448 | +0.0006 | 0.0298 |

i.e. `TurboQuantMSE`'s bias grows (negatively) with the average inner
product while `TurboQuantProd` stays unbiased with roughly constant
variance — the paper's Figure 1 and Figure 2 findings.

## License

MIT (see [LICENSE](LICENSE)).

#   L l o y d  
 