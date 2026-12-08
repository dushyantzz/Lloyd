"""Dataset loaders (see package docstring for the contract)."""

from __future__ import annotations

import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

DATA_DIR = Path(__file__).resolve().parent / "data"

ANN_BENCHMARKS_URLS = {
    "glove-200-angular": "http://ann-benchmarks.com/glove-200-angular.hdf5",
    "sift-128-euclidean": "http://ann-benchmarks.com/sift-128-euclidean.hdf5",
    "fashion-mnist-784-euclidean": (
        "http://ann-benchmarks.com/fashion-mnist-784-euclidean.hdf5"
    ),
}

# DBpedia-Entities embedded with OpenAI models (paper's dataset family).
DBPEDIA_HF = {
    "dbpedia-openai-1536": (
        "Qdrant/dbpedia-entities-openai3-text-embedding-3-small-1536-100K"
    ),
    "dbpedia-openai-3072": (
        "Qdrant/dbpedia-entities-openai3-text-embedding-3-large-3072-1M"
    ),
}


def _ensure_downloaded(name: str, url: str, data_dir: Path) -> Path:
    import sys

    target = data_dir / f"{name}.hdf5"
    if target.exists() and target.stat().st_size > 0:
        return target
    data_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {url} -> {target} ...", file=sys.stderr, flush=True)
    # curl handles resume; plain urllib does not.  Use curl if available.
    import shutil
    import subprocess

    if shutil.which("curl"):
        subprocess.run(
            ["curl", "-L", "-C", "-", "-o", str(target), url], check=True
        )
    else:
        urllib.request.urlretrieve(url, target)
    return target


def load_ann_benchmarks_dataset(
    name: str,
    *,
    max_points: int | None = None,
    max_queries: int | None = None,
    ground_truth_k: int = 100,
    data_dir: Path = DATA_DIR,
) -> dict[str, Any]:
    """Load an official ANN-Benchmarks HDF5 dataset (with its ground truth)."""
    import h5py

    if name not in ANN_BENCHMARKS_URLS:
        raise ValueError(f"Unknown ANN-Benchmarks dataset {name!r}")
    path = _ensure_downloaded(name, ANN_BENCHMARKS_URLS[name], Path(data_dir))
    with h5py.File(path, "r") as f:
        points = np.asarray(f["train"], dtype=np.float32)
        queries = np.asarray(f["test"], dtype=np.float32)
        neighbors = np.asarray(f["neighbors"]) if "neighbors" in f else None
        distances = np.asarray(f["distances"]) if "distances" in f else None

    if max_points is not None and max_points < len(points):
        points = points[:max_points].copy()
        # Re-derive ground truth for the subset if the file's neighbors
        # reference indices >= max_points (we do not trust them blindly).
        if neighbors is not None and neighbors.max() >= max_points:
            neighbors = None
    if max_queries is not None and max_queries < len(queries):
        queries = queries[:max_queries].copy()
        if neighbors is not None:
            neighbors = neighbors[:max_queries].copy()

    metric = "cosine" if "angular" in name else "euclidean"
    if metric == "cosine":
        # ANN-Benchmarks angular datasets are pre-normalized; enforce it.
        pn = np.linalg.norm(points, axis=1, keepdims=True)
        points = points / np.where(pn == 0, 1.0, pn)
        qn = np.linalg.norm(queries, axis=1, keepdims=True)
        queries = queries / np.where(qn == 0, 1.0, qn)

    gt = None
    if neighbors is not None:
        gt = neighbors[:, :ground_truth_k].astype(np.int64)
    else:
        # Subset invalidated the file's neighbor lists (or the file had
        # none): recompute exact ground truth ourselves -- never run a
        # benchmark without ground truth.
        gt = brute_force_topk(
            points, queries, k=ground_truth_k, metric=metric
        )
    return {
        "points": points,
        "queries": queries,
        "metric": metric,
        "ground_truth": gt,
        "source": ANN_BENCHMARKS_URLS[name],
    }


def _read_hf_parquet_embeddings(
    repo_id: str, total_needed: int, column: str = "openai"
) -> np.ndarray:
    """Stream the first ``total_needed`` embedding rows of a HF parquet repo.

    Reads row-group by row-group, selecting only the embedding column, so
    a subset costs a fraction of the full download.  Uses pyarrow +
    HfFileSystem directly instead of the ``datasets`` library: its
    streaming path probes for torch at IterableDataset construction, and a
    broken local torch install must not make the evaluation unrunnable.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    shards = sorted(fs.glob(f"datasets/{repo_id}/data/*.parquet"))
    if not shards:
        raise RuntimeError(f"No parquet shards under datasets/{repo_id}/data/")
    parts: list[np.ndarray] = []
    got = 0
    for shard in shards:
        if got >= total_needed:
            break
        with fs.open(shard, "rb") as fh:
            parquet = pq.ParquetFile(fh)
            for rg in range(parquet.num_row_groups):
                if got >= total_needed:
                    break
                table = parquet.read_row_group(rg, columns=[column])
                for chunk in table.column(column).chunks:
                    if not isinstance(chunk, pa.ListArray):
                        raise RuntimeError(
                            f"{repo_id}: column {column!r} in {shard} rg{rg} "
                            "is not a list<float> embedding column"
                        )
                    lengths = np.diff(np.asarray(chunk.offsets))
                    if lengths.size == 0 or np.any(lengths != lengths[0]):
                        raise RuntimeError(
                            f"{repo_id}: ragged embedding lists in {shard} "
                            f"row group {rg}"
                        )
                    dim = int(lengths[0])
                    values = np.asarray(
                        chunk.values.to_numpy(zero_copy_only=False),
                        dtype=np.float32,
                    )
                    parts.append(values.reshape(-1, dim))
                    got += len(lengths)
    X = np.concatenate(parts, axis=0)
    if len(X) < total_needed:
        raise RuntimeError(
            f"Only got {len(X)} vectors from {repo_id}, needed {total_needed}"
        )
    return X[:total_needed]


def load_dbpedia_openai(
    name: str = "dbpedia-openai-1536",
    *,
    max_points: int = 100_000,
    max_queries: int = 1000,
    ground_truth_k: int = 100,
) -> dict[str, Any]:
    """Load a subset of DBpedia-Entities OpenAI embeddings from HuggingFace.

    Streams the parquet shards so only the needed row groups are
    downloaded, then caches the extracted subset locally (npz) so repeated
    runs never touch the network again.  The database subset and the
    query subset are disjoint (queries are taken from the tail so no
    database vector leaks into a query), and ground truth is computed by
    exact fp32 search.
    """
    if name not in DBPEDIA_HF:
        raise ValueError(f"Unknown DBpedia dataset {name!r}")
    total_needed = max_points + max_queries
    cache = DATA_DIR / f"{name}_p{max_points}_q{max_queries}.npz"
    if cache.exists():
        blob = np.load(cache)
        points = np.ascontiguousarray(blob["points"], dtype=np.float32)
        queries = np.ascontiguousarray(blob["queries"], dtype=np.float32)
    else:
        X = _read_hf_parquet_embeddings(DBPEDIA_HF[name], total_needed)
        points = np.ascontiguousarray(X[:max_points])
        queries = np.ascontiguousarray(X[max_points:total_needed])
        # OpenAI embeddings should already be ~unit norm; normalize to be safe.
        for A in (points, queries):
            n = np.linalg.norm(A, axis=1, keepdims=True)
            A /= np.where(n == 0, 1.0, n)
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, points=points, queries=queries)
    gt = brute_force_topk(points, queries, k=ground_truth_k, metric="cosine")
    return {
        "points": points,
        "queries": queries,
        "metric": "cosine",
        "ground_truth": gt,
        "source": f"huggingface:{DBPEDIA_HF[name]}",
    }


def get_dataset(name: str, **kwargs) -> dict[str, Any]:
    """Dispatch by dataset name (spec Section 3.1 dataset list)."""
    if name in ANN_BENCHMARKS_URLS:
        return load_ann_benchmarks_dataset(name, **kwargs)
    if name in DBPEDIA_HF:
        return load_dbpedia_openai(name, **kwargs)
    raise ValueError(f"Unknown dataset {name!r}")


def brute_force_topk(
    points: np.ndarray,
    queries: np.ndarray,
    k: int,
    metric: str,
    chunk: int = 4096,
) -> np.ndarray:
    """Exact top-k by chunked fp32 search -- the ground-truth oracle.

    For "cosine" the ranking is by inner product on unit vectors
    (equivalent to ANN-Benchmarks' angular ranking); for "euclidean",
    by ascending L2 distance.
    """
    k = min(k, len(points))
    out = np.empty((len(queries), k), dtype=np.int64)
    pts32 = points.astype(np.float32, copy=False)
    for start in range(0, len(queries), chunk):
        Q = queries[start:start + chunk].astype(np.float32, copy=False)
        if metric == "cosine":
            scores = pts32 @ Q.T          # (n, chunk)
            scores = scores.T             # (chunk, n)
            part = np.argpartition(-scores, k - 1, axis=1)[:, :k]
            rows = np.arange(Q.shape[0])[:, None]
            order = np.argsort(-scores[rows, part], axis=1, kind="stable")
            out[start:start + chunk] = part[rows, order]
        else:
            # ||q - x||^2 = ||q||^2 - 2<q,x> + ||x||^2; only relative order matters.
            x_sq = (pts32 * pts32).sum(axis=1)
            d2 = x_sq[None, :] - 2.0 * (Q @ pts32.T)
            part = np.argpartition(d2, k - 1, axis=1)[:, :k]
            rows = np.arange(Q.shape[0])[:, None]
            order = np.argsort(d2[rows, part], axis=1, kind="stable")
            out[start:start + chunk] = part[rows, order]
    return out

