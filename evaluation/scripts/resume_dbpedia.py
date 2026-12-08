"""Resume + repair the crashed dbpedia-openai-1536 vector-search run.

The original run died partway (joblib/loky failed to spawn a worker on
this machine) with 6 of 13 configurations complete, and two rows were
corrupted by the machine going to sleep mid-measurement:

  * turboquant_b2 seed=0: fit=19732s (other seeds: ~8s) -- sleep artifact
  * pq_b1         seed=2: qps=0                      -- sleep artifact

This script:
  1. holds a Windows execution-state lock so the machine cannot sleep
     mid-run (root cause of both the time blowup and the corrupted rows);
  2. forces the joblib *threading* backend (JOBLIB_MULTIPROCESSING=0) so
     sklearn's MiniBatchKMeans cannot crash on the loky spawn bug;
  3. reloads the existing raw results JSON, drops the two corrupted rows,
     and re-runs every missing (config, seed) pair through the exact same
     measurement path as ``bench.run_suite`` (``build_method`` +
     ``evaluate_method`` + ``_run_config_for_spec``), fast configs first
     so a re-crash loses the least;
  4. writes the complete raw file under the canonical name (the original
     is kept as ``.crashed_partial`` for provenance) plus the aggregated
     ``_summary.json`` exactly the way ``run_common.main_for_dataset``
     does, then prints the final table.
"""

import ctypes
import json
import os
import sys
import time
from pathlib import Path

# Must be set before sklearn/joblib import anywhere in the process.
os.environ["JOBLIB_MULTIPROCESSING"] = "0"

sys.path.insert(0, ".")

RESULTS_PATH = Path(
    "evaluation/vector_search/results/dbpedia-openai-1536_n20000.json"
)
DATASET_KEY = "dbpedia-openai-1536"
N_POINTS, N_QUERIES = 20_000, 200
SEEDS = [0, 1, 2]
KS = (1, 10, 100)

# Sleep-corrupted rows from the crashed run (label, seed).
CORRUPTED = {("turboquant_b2", 0), ("pq_b1", 2)}


def hold_execution_state() -> None:
    """Prevent Windows sleep/idle while this process runs (root-cause fix
    for the multi-hour 'fits' and qps=0 rows measured earlier)."""
    ES_CONTINUOUS = 0x80000000
    ES_SYSTEM_REQUIRED = 0x00000001
    ctypes.windll.kernel32.SetThreadExecutionState(
        ES_CONTINUOUS | ES_SYSTEM_REQUIRED
    )


def main() -> int:
    hold_execution_state()
    from evaluation.common.results import RunConfig, new_results_file
    from evaluation.vector_search.bench import (
        DEFAULT_KS,
        _run_config_for_spec,
        build_method,
        evaluate_method,
        method_specs_for_dataset,
        summarize,
    )
    from evaluation.vector_search.datasets import get_dataset

    assert KS == DEFAULT_KS
    old = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    meta = old["meta"]

    # Keep valid existing rows; drop the sleep-corrupted ones.
    keep = []
    for r in old["rows"]:
        cfg = r["config"]
        label, seed = cfg["method"], cfg["seed"]
        if (label, seed) in CORRUPTED:
            print(f"dropping corrupted row: {label} seed={seed}", flush=True)
            continue
        keep.append(r)
    present = {(r["config"]["method"], r["config"]["seed"]) for r in keep}

    specs = method_specs_for_dataset("cosine")
    by_label = {s["label"]: s for s in specs}
    todo = [
        (label, seed)
        for label in [s["label"] for s in specs]
        for seed in SEEDS
        if (label, seed) not in present
    ]

    # Fast (training-free) TurboQuant configs first; the slow k-means PQ
    # configs last so a re-crash loses the least work.
    def sort_key(item):
        label, seed = item
        return (0 if by_label[label]["kind"].startswith("turboquant") else 1, seed)

    todo.sort(key=sort_key)
    print(f"existing valid rows: {len(keep)}; to run: {len(todo)}", flush=True)

    data = get_dataset(DATASET_KEY, max_points=N_POINTS, max_queries=N_QUERIES)
    assert data["points"].shape[0] == N_POINTS, data["points"].shape

    # Preserve the crashed partial for provenance, start a fresh canonical
    # file with the same meta, and replay the kept rows into it.
    backup = RESULTS_PATH.with_suffix(".json.crashed_partial")
    backup.write_text(json.dumps(old, indent=2), encoding="utf-8")
    RESULTS_PATH.unlink()
    csv_path = RESULTS_PATH.with_suffix(".csv")
    csv_path.unlink(missing_ok=True)
    rf = new_results_file(RESULTS_PATH, meta=meta)
    for r in keep:
        rf.add_row(RunConfig(**r["config"]), r["metrics"])

    t_all = time.perf_counter()
    for i, (label, seed) in enumerate(todo):
        spec = by_label[label]
        t0 = time.perf_counter()
        method = build_method(spec)
        metrics = evaluate_method(method, data, ks=KS, seed=seed)
        rf.add_row(
            _run_config_for_spec(
                spec, DATASET_KEY, seed, N_POINTS, N_QUERIES, KS
            ),
            metrics,
        )
        print(
            f"  [{i + 1}/{len(todo)}] {label:<26} seed={seed}: "
            + " ".join(f"R@{k}={metrics[f'recall_at_{k}']:.4f}" for k in KS)
            + f" qps={metrics['qps']:.0f}"
            + f" fit={metrics['indexing_time_s']:.3f}s"
            + f" (wall {time.perf_counter() - t0:.0f}s)",
            flush=True,
        )
    print(f"all configs done in {(time.perf_counter() - t_all) / 60:.1f} min",
          flush=True)

    # Aggregate exactly like run_common.main_for_dataset does.
    rows = summarize(
        RESULTS_PATH,
        quality_metrics=("recall_at_1", "recall_at_10", "recall_at_100"),
    )
    summary_path = RESULTS_PATH.with_name(RESULTS_PATH.stem + "_summary.json")
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "results_file": str(RESULTS_PATH),
                "rows": [
                    {
                        "config": {k: v for k, v in r["config"].items()
                                   if v is not None},
                        "metrics": r["metrics"],
                    }
                    for r in rows
                ],
            },
            f,
            indent=2,
        )

    print(f"\n{'method':<28}{'bits':>6}{'bytes/vec':>11}{'R@1':>8}"
          f"{'R@10':>8}{'R@100':>8}{'QPS':>9}{'idx_s':>9}  flag")
    for r in rows:
        m = r["metrics"]
        bits = r["config"].get("bit_width")
        print(
            f"{r['config']['method']:<28}"
            f"{'' if bits is None else f'{bits:g}':>6}"
            f"{m.get('bytes_per_vector', float('nan')):>11.1f}"
            f"{m.get('recall_at_1', float('nan')):>8.4f}"
            f"{m.get('recall_at_10', float('nan')):>8.4f}"
            f"{m.get('recall_at_100', float('nan')):>8.4f}"
            f"{m.get('qps', float('nan')):>9.0f}"
            f"{m.get('indexing_time_s', float('nan')):>9.3f}"
            f"  {m.get('degradation_flag', '')}"
        )
    print(f"\nWrote {RESULTS_PATH} (+ .csv) and {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


