"""Reproduce the paper's reported numbers (Theorems 1 & 2) and Figures 1/2.

Run from the repository root (or anywhere -- the script inserts the repo
root into sys.path so no installation is required):

    python benchmarks/reproduce_paper_figures.py

Outputs:
  * Table 1 -- empirical MSE of TurboQuantMSE at b = 1..4 vs the paper's
    Theorem-1 reference values (0.36 / 0.117 / 0.03 / 0.009).
  * Table 2 -- empirical D_prod * d of TurboQuantProd at b = 1..4 vs the
    paper's Theorem-2 values (1.57 / 0.56 / 0.18 / 0.047), plus an
    unbiasedness check (bias vs its standard error).
  * Figure 1/2 qualitative reproduction -- TurboQuant_mse's inner-product
    bias grows with the average inner product while TurboQuant_prod stays
    unbiased with roughly constant variance.
  * Vectorized-vs-naive-loop batch benchmark and speedup.

If matplotlib is installed, a plot of the Figure-1/2 reproduction is saved
to benchmarks/figure_reproduction.png; otherwise the table alone is printed.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from turboquant import TurboQuantMSE, TurboQuantProd

PAPER_MSE = {1: 0.36, 2: 0.117, 3: 0.03, 4: 0.009}
EXACT_MSE = {1: 0.3634, 2: 0.1175, 3: 0.03454, 4: 0.00950}
PAPER_PROD = {1: 1.57, 2: 0.56, 3: 0.18, 4: 0.047}
EXACT_PROD = {1: np.pi / 2, 2: np.pi / 2 * 0.3634, 3: np.pi / 2 * 0.1175,
              4: np.pi / 2 * 0.03454}


def _unit(rng, *shape):
    X = rng.standard_normal(shape)
    return X / np.linalg.norm(X, axis=-1, keepdims=True)


def reproduce_mse_table(dim: int, n: int) -> list[tuple]:
    """Theorem 1: empirical MSE for random unit vectors at b = 1..4."""
    rng = np.random.default_rng(1234)
    X = _unit(rng, n, dim)
    rows = []
    for b in (1, 2, 3, 4):
        q = TurboQuantMSE(dim, b, seed=7)
        Xhat = q.dequantize(q.quantize(X))
        mse = float(np.mean(np.sum((X - Xhat) ** 2, axis=1)))
        rows.append((b, mse, EXACT_MSE[b], PAPER_MSE[b]))
    return rows


def reproduce_prod_table(dim: int, n_pairs: int, n_instances: int) -> list[tuple]:
    """Theorem 2: empirical D_prod * d (and bias) at b = 1..4."""
    rows = []
    for b in (1, 2, 3, 4):
        rng = np.random.default_rng(1000 + b)
        X = _unit(rng, n_pairs, dim)
        Y = _unit(rng, n_pairs, dim)
        true = np.sum(X * Y, axis=1)
        sq_err, errs = [], []
        for i in range(n_instances):
            qp = TurboQuantProd(dim, b, seed=300 + 97 * i)
            codes = qp.quantize(X)
            Xhat = qp.dequantize(codes)
            err = np.sum(Xhat * Y, axis=1) - true
            sq_err.append(np.mean(err**2))
            errs.append(err)
        err = np.concatenate(errs)
        dpd = float(np.mean(sq_err) * dim)
        bias = float(err.mean())
        se = float(err.std() / np.sqrt(err.size))
        rows.append((b, dpd, EXACT_PROD[b], PAPER_PROD[b], bias, se))
    return rows


def reproduce_figure1(dim: int, n: int, a_grid) -> dict:
    """Figure 1/2 trend: estimator bias/std vs average inner product."""
    rng = np.random.default_rng(9)
    quantizers = {
        "mse_b1": TurboQuantMSE(dim, 1, seed=11),
        "mse_b4": TurboQuantMSE(dim, 4, seed=12),
        "prod_b2": TurboQuantProd(dim, 2, seed=13),
        "prod_b4": TurboQuantProd(dim, 4, seed=14),
    }
    results = {name: {} for name in quantizers}
    for a in a_grid:
        X = _unit(rng, n, dim)
        Z = rng.standard_normal((n, dim))
        Z -= np.sum(Z * X, axis=1, keepdims=True) * X
        Z /= np.linalg.norm(Z, axis=1, keepdims=True)
        Y = a * X + np.sqrt(1.0 - a**2) * Z
        for name, q in quantizers.items():
            Xhat = q.dequantize(q.quantize(X))
            err = np.sum(Xhat * Y, axis=1) - a
            results[name][a] = (float(err.mean()), float(err.std()))
    return results


def benchmark_batch(dim: int, n: int, b: int) -> tuple[float, float]:
    """Vectorized batch quantize+dequantize vs a naive per-row Python loop."""
    rng = np.random.default_rng(42)
    X = _unit(rng, n, dim)
    q = TurboQuantMSE(dim, b, seed=0)

    t0 = time.perf_counter()
    codes = q.quantize(X)
    Xhat = q.dequantize(codes)
    t_vec = time.perf_counter() - t0

    t0 = time.perf_counter()
    for i in range(n):
        row_codes = q.quantize(X[i])
        q.dequantize(row_codes)
    t_loop = time.perf_counter() - t0

    # Sanity: identical outputs.
    assert np.allclose(q.dequantize(q.quantize(X)), Xhat)
    return t_vec, t_loop


def _print_mse_table(rows, dim, n):
    print("\n=== Table 1: TurboQuantMSE (Theorem 1, MSE) ===")
    print(f"random unit vectors: d={dim}, n={n}")
    print(f"{'b':>3} {'empirical':>12} {'exact':>8} {'paper':>8} {'emp/paper':>10}")
    for b, mse, exact, paper in rows:
        print(f"{b:>3} {mse:>12.4f} {exact:>8.4f} {paper:>8.3f} "
              f"{mse / paper:>10.3f}")


def _print_prod_table(rows, dim, n_pairs, n_instances):
    print("\n=== Table 2: TurboQuantProd (Theorem 2, inner-product) ===")
    print(f"random unit x/y pairs: d={dim}, n_pairs={n_pairs} per instance, "
          f"{n_instances} quantizer instances")
    print(f"{'b':>3} {'D_prod*d':>10} {'exact':>8} {'paper':>8} {'emp/paper':>10} "
          f"{'bias':>10} {'4*SE':>10} {'unbiased?':>10}")
    for b, dpd, exact, paper, bias, se in rows:
        print(f"{b:>3} {dpd:>10.4f} {exact:>8.4f} {paper:>8.3f} {dpd / paper:>10.3f} "
              f"{bias:>10.5f} {4 * se:>10.5f} "
              f"{'yes' if abs(bias) < 4 * se else 'NO':>10}")


def _print_figure1(results, a_grid):
    print("\n=== Figure 1/2 reproduction: bias & std vs average inner product ===")
    print("(mse_* = TurboQuantMSE estimator, prod_* = TurboQuantProd estimator)")
    header = f"{'avg IP':>7}"
    for name in results:
        header += f" | {name + ' bias':>10} {'std':>7}"
    print(header)
    for a in a_grid:
        row = f"{a:>7.2f}"
        for name in results:
            bias, std = results[name][a]
            row += f" | {bias:>14.5f} {std:>7.4f}"
        print(row)
    print("\nExpected trend (paper): MSE bias grows (negatively) with the "
          "average inner\nproduct; Prod bias stays ~0 with ~constant std.")


def _maybe_plot(results, a_grid, out_path: Path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("\n(matplotlib not installed -- skipping the PNG plot)")
        return
    a = np.array(a_grid)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharex=True)
    for name in results:
        bias = np.array([results[name][v][0] for v in a_grid])
        std = np.array([results[name][v][1] for v in a_grid])
        style = "--" if name.startswith("mse") else "-"
        axes[0].plot(a, bias, style, marker="o", label=name)
        axes[1].plot(a, std, style, marker="o", label=name)
    axes[0].set_title("bias of <y, Q^-1 Q(x)> estimate")
    axes[0].set_xlabel("average inner product  <y, x>")
    axes[1].set_title("std of estimate error (Fig. 2 trend)")
    axes[1].set_xlabel("average inner product  <y, x>")
    for ax in axes:
        ax.legend()
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    print(f"\nSaved plot to {out_path}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dim", type=int, default=512)
    parser.add_argument("--n", type=int, default=8192, help="vectors for Table 1")
    parser.add_argument("--n-pairs", type=int, default=2048, help="pairs per instance for Table 2")
    parser.add_argument("--n-instances", type=int, default=4, help="quantizer instances for Table 2")
    parser.add_argument("--n-batch", type=int, default=1000, help="rows for the batch benchmark")
    parser.add_argument("--skip-batch-bench", action="store_true")
    args = parser.parse_args()

    print(f"TurboQuant paper reproduction "
          f"(dim={args.dim}; numpy {np.__version__})")

    mse_rows = reproduce_mse_table(args.dim, args.n)
    _print_mse_table(mse_rows, args.dim, args.n)

    prod_rows = reproduce_prod_table(args.dim, args.n_pairs, args.n_instances)
    _print_prod_table(prod_rows, args.dim, args.n_pairs, args.n_instances)

    a_grid = [0.0, 0.25, 0.5, 0.75, 0.95]
    results = reproduce_figure1(args.dim, 4096, a_grid)
    _print_figure1(results, a_grid)
    _maybe_plot(
        results, a_grid, Path(__file__).resolve().parent / "figure_reproduction.png"
    )

    if not args.skip_batch_bench:
        t_vec, t_loop = benchmark_batch(args.dim, args.n_batch, b=4)
        print(f"\n=== Batch API speedup (TurboQuantMSE b=4, d={args.dim}, "
              f"n={args.n_batch}) ===")
        print(f"vectorized batch : {t_vec:.3f} s")
        print(f"naive row loop   : {t_loop:.3f} s")
        print(f"speedup          : {t_loop / t_vec:.1f}x")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


