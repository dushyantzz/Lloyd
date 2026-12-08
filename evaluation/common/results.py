"""Machine-readable results I/O with mandatory configuration labeling.

Rule from the spec (4.3/4.4): every run must produce a machine-readable
results file alongside any human-readable output, every result must be
labeled with its exact configuration, and raw results must be publishable.
"""

from __future__ import annotations

import csv
import json
import platform
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class RunConfig:
    """Full label for one configuration under evaluation (spec 4.4).

    Any field left ``None`` must not appear in headline claims.  The
    ``bit_width`` field accepts floats for mixed/outlier-split configurations
    (e.g. 2.5 or 3.5).
    """

    track: str                    # "kv_cache" or "vector_search"
    method: str                   # e.g. "turboquant_mse", "fp8", "pq", "full_precision"
    bit_width: float | None = None
    dataset: str | None = None
    model: str | None = None       # HF model id for the kv_cache track
    outlier_fraction: float | None = None  # e.g. 0.25 for mixed 2.5/3.5-bit splits
    outlier_bit_width: int | None = None
    regular_bit_width: int | None = None
    seed: int | None = None
    n_points: int | None = None    # database size / eval sample size
    n_queries: int | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def label(self) -> str:
        """Human-readable one-line label with the *full* configuration."""
        parts = [self.method]
        if self.bit_width is not None:
            parts.append(f"b={self.bit_width:g}")
        if self.outlier_fraction is not None:
            parts.append(
                f"out={self.outlier_fraction:g}@{self.outlier_bit_width}b"
                f"/{self.regular_bit_width}b"
            )
        for name in ("dataset", "model"):
            v = getattr(self, name)
            if v:
                parts.append(f"{name}={v}")
        if self.n_points is not None:
            parts.append(f"n={self.n_points}")
        if self.seed is not None:
            parts.append(f"seed={self.seed}")
        return " | ".join(parts)


def _environment_header() -> dict[str, Any]:
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "processor": platform.processor() or "unknown",
        "numpy": np.__version__,
    }


class ResultsFile:
    """Append-style JSON results file + flat CSV mirror.

    JSON keeps full structure (nested extra metrics); the CSV keeps the
    scalar metrics flat so a reviewer can diff it in a spreadsheet.  Both
    are written on every :meth:`add_row` call, so partial runs are never
    lost.

    The spec's pairing rule is enforced in :meth:`add_row`: a compression
    metric is never stored without a paired quality metric and vice versa.
    """

    def __init__(self, path: Path, meta: dict[str, Any]):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.meta = {**_environment_header(), **meta}
        self.rows: list[dict[str, Any]] = []
        if self.path.exists():
            raise FileExistsError(
                f"Refusing to overwrite existing results file {self.path}; "
                "move it aside or pass a fresh --results path."
            )

    def add_row(
        self,
        config: RunConfig,
        metrics: dict[str, Any],
        *,
        seeds: list[int] | None = None,
    ) -> dict[str, Any]:
        has_compression = any(
            k in metrics
            for k in ("bytes_per_vector", "compression_ratio", "kv_cache_bits_per_channel")
        )
        has_quality = any(
            k in metrics
            for k in (
                "recall_at_1", "recall_at_10", "recall_at_100", "qps",
                "perplexity", "perplexity_delta_pct", "task_score", "recall",
            )
        )
        if has_compression and not has_quality:
            raise ValueError(
                f"Row {config.label()}: compression metric without a paired "
                "quality metric -- the spec forbids reporting compression alone."
            )
        if has_quality and not has_compression and config.method != "full_precision":
            raise ValueError(
                f"Row {config.label()}: quality metric without a paired "
                "compression/memory metric."
            )
        row = {
            "config": asdict(config),
            "label": config.label(),
            "metrics": metrics,
        }
        if seeds is not None:
            row["seeds"] = list(seeds)
        self.rows.append(row)
        self._flush()
        return row

    def _flat_rows(self) -> list[dict[str, Any]]:
        flat = []
        for row in self.rows:
            rec = {k: v for k, v in row["config"].items() if v is not None}
            rec["label"] = row["label"]
            rec.update(row["metrics"])
            flat.append(rec)
        return flat

    def _flush(self) -> None:
        payload = {"meta": self.meta, "rows": self.rows}
        with self.path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, default=_json_default)
        csv_path = self.path.with_suffix(".csv")
        flat = self._flat_rows()
        if flat:
            keys: list[str] = []
            for rec in flat:
                for k in rec:
                    if k not in keys:
                        keys.append(k)
            with csv_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=keys, restval="")
                writer.writeheader()
                for rec in flat:
                    writer.writerow({k: rec[k] for k in keys if k in rec})


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Cannot serialize {type(obj)}")


def new_results_file(path: str | Path, meta: dict[str, Any]) -> ResultsFile:
    return ResultsFile(Path(path), meta)


def load_results(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)

