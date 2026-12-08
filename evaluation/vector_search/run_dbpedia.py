"""Run the full Track-B sweep on DBpedia-Entities with OpenAI embeddings.

The paper's headline vector-search dataset (Section 4.4): DBpedia entities
embedded with OpenAI text-embedding-3-small (1536-d) / 3-large (3072-d),
the Qdrant-published HuggingFace parquet collections.

    python evaluation/vector_search/run_dbpedia.py --dataset dbpedia-openai-1536 \
        --max-points 20000 --max-queries 200

Vectors stream from HuggingFace on first use and are cached by the
``datasets`` library.  The default database/query sizes below (20K / 200)
are a pragmatic full-quality subset that fits a single machine; scale up
with --max-points/--max-queries to approach the paper's full 1M setting.
"""

from __future__ import annotations

import argparse

from .bench import main as bench_main


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="dbpedia-openai-1536",
                        choices=["dbpedia-openai-1536", "dbpedia-openai-3072"])
    parser.add_argument("--max-points", type=int, default=20_000)
    parser.add_argument("--max-queries", type=int, default=200)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--results", type=str, default=None)
    args, rest = parser.parse_known_args(argv)
    return bench_main([
        "--dataset", args.dataset,
        "--max-points", str(args.max_points),
        "--max-queries", str(args.max_queries),
        "--seeds", *[str(s) for s in args.seeds],
        *(["--results", args.results] if args.results else []),
    ])


if __name__ == "__main__":
    raise SystemExit(main())
