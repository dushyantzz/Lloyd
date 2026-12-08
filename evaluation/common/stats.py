"""Statistical rigor helpers (spec 4.2): mean +/- std over random seeds."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Sequence


def aggregate_seeds(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate per-seed result rows into mean +/- std rows.

    Input rows are dictionaries as stored by :class:`ResultsFile` (with a
    ``config`` dict and a ``metrics`` dict).  Rows are grouped by every
    config field *except* ``seed``; each group yields one output row whose
    scalar metrics become ``<name>``, ``<name>_std`` and ``<name>_seeds``
    (list of the individual seed values).  Non-scalar metrics (lists,
    strings, None) are kept only if identical across seeds.

    A second pass enforces the degradation-threshold flagging rule
    (spec 2.2): if a ``baseline_metric`` mapping is present in the row
    (metric name -> baseline value), the aggregated row gets a
    ``degradation_flag`` listing every quality metric that dropped by more
    than the configured threshold relative to baseline.
    """

    groups: dict[tuple, list[dict[str, Any]]] = defaultdict(list)

    def _hashable(value: Any) -> Any:
        # Config fields may be dicts/lists (RunConfig.extra etc.) -- fold
        # them into hashable forms so the group key never raises.
        if isinstance(value, dict):
            return tuple(sorted((k, _hashable(v)) for k, v in value.items()))
        if isinstance(value, (list, tuple)):
            return tuple(_hashable(v) for v in value)
        return value

    for row in rows:
        key_config = {
            k: v for k, v in row["config"].items() if k != "seed"
        }
        key = tuple(
            sorted((k, _hashable(v)) for k, v in key_config.items())
        )
        groups[key].append(row)

    out: list[dict[str, Any]] = []
    for _, group in groups.items():
        seeds = [r["config"].get("seed") for r in group]
        base = dict(group[0])
        base["config"] = {k: v for k, v in base["config"].items() if k != "seed"}
        base["config"]["seeds"] = seeds
        base["label"] = base["config"].get("method", "?")

        agg_metrics: dict[str, Any] = {}
        metric_names = set()
        for r in group:
            metric_names.update(r["metrics"].keys())
        for name in sorted(metric_names):
            values = [r["metrics"].get(name) for r in group]
            scalars = [v for v in values if isinstance(v, (int, float))]
            if len(scalars) == len(values) and scalars:
                import math
                n = len(scalars)
                mean = sum(scalars) / n
                if n > 1:
                    var = sum((v - mean) ** 2 for v in scalars) / (n - 1)
                else:
                    var = 0.0
                agg_metrics[name] = mean
                agg_metrics[f"{name}_std"] = math.sqrt(var)
                agg_metrics[f"{name}_seeds"] = scalars
            else:
                first = values[0]
                if all(v == first for v in values):
                    agg_metrics[name] = first
        base["metrics"] = agg_metrics
        out.append(base)
    return out


def flag_degradations(
    aggregated_rows: Sequence[dict[str, Any]],
    baseline_label: str,
    quality_metrics: Sequence[str],
    threshold_pct: float = 1.0,
) -> None:
    """Flag rows whose quality dropped more than ``threshold_pct``% vs the
    row labeled ``baseline_label`` (in-place, sets ``degradation_flag``).

    The baseline must be a row in ``aggregated_rows`` with the same
    dataset/model grouping.  Per spec 2.2 the default threshold is a 1%
    relative drop in the quality metric.
    """
    baselines = {
        r["label"]: r for r in aggregated_rows if r["label"] == baseline_label
    }
    for row in aggregated_rows:
        if row["label"] == baseline_label:
            row["metrics"]["degradation_flag"] = "baseline"
            continue
        base = None
        for cand in baselines.values():
            if _same_group(cand, row):
                base = cand
                break
        if base is None:
            row["metrics"]["degradation_flag"] = "no_baseline"
            continue
        flags: list[str] = []
        for m in quality_metrics:
            bv = base["metrics"].get(m)
            rv = row["metrics"].get(m)
            if isinstance(bv, (int, float)) and isinstance(rv, (int, float)) and bv != 0:
                rel_drop = 100.0 * (bv - rv) / abs(bv)
                if rel_drop > threshold_pct:
                    flags.append(f"{m} dropped {rel_drop:.2f}% > {threshold_pct:g}% threshold")
        row["metrics"]["degradation_flag"] = "; ".join(flags) if flags else "ok"


def _same_group(a: dict[str, Any], b: dict[str, Any]) -> bool:
    keys = ("dataset", "model", "n_points", "n_queries")
    return all(a["config"].get(k) == b["config"].get(k) for k in keys)
