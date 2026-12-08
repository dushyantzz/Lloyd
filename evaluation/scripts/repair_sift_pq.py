"""One-off repair: re-measure the corrupted pq_b3/pq_b4 rows in the SIFT
results file.

During the overnight full sweep this machine went to sleep mid-run:
Windows QPC counts sleep time, so the pq_b3 seed=2 row recorded
fit=10893 s (vs ~37 s for seeds 0/1) and a throttled qps=21, and the
pq_b4 rows show the same throttling signature in their qps numbers.
This script re-runs exactly those two configurations on the identical
SIFT subset (50000 points / 500 queries / seeds 0-2) through the same
bench.evaluate_method path, replaces those rows' metrics in the raw
results JSON (recording the repair in the file's meta), and regenerates
the aggregated summary.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, ".")

from evaluation.vector_search.algorithms import ProductQuantization
from evaluation.vector_search.bench import (
    DEFAULT_KS,
    evaluate_method,
)
from evaluation.vector_search.datasets import get_dataset

RESULTS = Path("evaluation/vector_search/results/sift-128-euclidean_n50000.json")
REPAIR_METHODS = ("pq_b3", "pq_b4")


def main() -> int:
    data = get_dataset("sift-128-euclidean", max_points=50_000, max_queries=500)
    assert data["points"].shape == (50_000, 128), data["points"].shape
    assert data["queries"].shape == (500, 128), data["queries"].shape

    payload = json.loads(RESULTS.read_text())
    rows = payload["rows"]

    bit_for = {"pq_b3": 3, "pq_b4": 4}
    replaced = 0
    for label in REPAIR_METHODS:
        b = bit_for[label]
        for seed in (0, 1, 2):
            method = ProductQuantization(bit_width=b, metric="euclidean")
            metrics = evaluate_method(method, data, ks=DEFAULT_KS, seed=seed)
            print(
                f"  {label} seed={seed}: "
                + " ".join(f"R@{k}={metrics[f'recall_at_{k}']:.4f}" for k in DEFAULT_KS)
                + f" qps={metrics['qps']:.0f} fit={metrics['indexing_time_s']:.3f}s",
                flush=True,
            )
            match = [
                r for r in rows
                if r["config"]["method"] == label and r["config"]["seed"] == seed
            ]
            if len(match) != 1:
                raise RuntimeError(f"expected exactly one {label} seed={seed} row")
            old = match[0]["metrics"]
            match[0]["metrics"] = metrics
            match[0]["repaired"] = {
                "reason": "machine sleep/throttle corrupted the original fit/qps "
                          f"(fit was {old['indexing_time_s']:.1f}s, qps {old['qps']:.0f})",
                "repaired_at_utc": __import__("time").strftime("%Y%m%d-%H%M%S"),
            }
            replaced += 1

    payload.setdefault("meta", {})["repairs"] = {
        "methods": list(REPAIR_METHODS),
        "reason": "machine sleep mid-run corrupted fit/qps; re-measured through "
                   "the identical bench.evaluate_method path on the identical subset",
    }
    RESULTS.write_text(json.dumps(payload, indent=1))
    print(f"\nReplaced {replaced} rows in {RESULTS}")

    # Regenerate the aggregated summary exactly like bench.summarize.
    # (summarize already applies aggregate_seeds + flag_degradations.)
    from evaluation.vector_search.bench import summarize

    agg_rows = summarize(RESULTS)
    summary_path = RESULTS.with_name(RESULTS.stem + "_summary.json")
    summary_path.write_text(json.dumps(agg_rows, indent=1))
    print(f"Rewrote {summary_path}")

    for label in REPAIR_METHODS:
        row = next(r for r in agg_rows if r["config"]["method"] == label)
        m = row["metrics"]
        print(
            f"  {label}: fit={m['indexing_time_s']['mean']:.1f}"
            f"±{m['indexing_time_s']['std']:.1f}s "
            f"qps={m['qps']['mean']:.0f}±{m['qps']['std']:.0f} "
            f"R@10={m['recall_at_10']['mean']:.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
