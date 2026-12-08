"""Tests for the evaluation trust layer's common infrastructure.

Covers the spec's non-negotiable rules:
* ResultsFile refuses compression-without-quality rows (spec 2.2 pairing rule)
* aggregate_seeds produces mean +/- std over seeds (spec 4.2)
* flag_degradations flags >threshold quality drops vs the baseline (spec 2.2)
"""

import json

import pytest

from evaluation.common.results import RunConfig, new_results_file
from evaluation.common.stats import aggregate_seeds, flag_degradations


def _cfg(method="turboquant_mse", seed=None, bit_width=2, **kw):
    return RunConfig(track="vector_search", method=method, seed=seed,
                     bit_width=bit_width, **kw)


def test_results_file_enforces_quality_compression_pairing(tmp_path):
    rf = new_results_file(tmp_path / "r.json", {"track": "vector_search"})
    # Compression without quality -> refused.
    with pytest.raises(ValueError, match="paired"):
        rf.add_row(_cfg("turboquant_mse"), {"bytes_per_vector": 64.0})
    # Quality without compression (non-baseline) -> refused.
    with pytest.raises(ValueError, match="compression"):
        rf.add_row(_cfg("turboquant_mse"), {"recall_at_10": 0.5})
    # The baseline is allowed to be quality-only, and a valid paired row works.
    rf.add_row(_cfg("full_precision"), {"recall_at_10": 1.0})
    rf.add_row(_cfg("turboquant_mse"),
               {"recall_at_10": 0.5, "bytes_per_vector": 64.0})
    payload = json.loads((tmp_path / "r.json").read_text())
    assert len(payload["rows"]) == 2
    # CSV mirror written alongside.
    assert (tmp_path / "r.csv").exists()


def test_results_file_refuses_overwrite(tmp_path):
    p = tmp_path / "r.json"
    p.write_text("{}")
    with pytest.raises(FileExistsError):
        new_results_file(p, {})


def test_config_label_contains_full_configuration():
    label = _cfg("turboquant_mse", seed=3, dataset="glove-200-angular",
                 outlier_fraction=0.25, outlier_bit_width=4,
                 regular_bit_width=2).label()
    assert "turboquant_mse" in label
    assert "b=2" in label
    assert "out=0.25@4b/2b" in label
    assert "dataset=glove-200-angular" in label
    assert "seed=3" in label


def test_aggregate_seeds_produces_mean_and_std():
    rows = [
        {"config": {"method": "m", "seed": 0, "dataset": "d"},
         "metrics": {"recall_at_10": 0.8, "qps": 100.0}},
        {"config": {"method": "m", "seed": 1, "dataset": "d"},
         "metrics": {"recall_at_10": 0.9, "qps": 200.0}},
    ]
    out = aggregate_seeds(rows)
    assert len(out) == 1
    m = out[0]["metrics"]
    assert m["recall_at_10"] == pytest.approx(0.85)
    # Sample std over two seeds: |0.05| each -> sqrt(0.005).
    assert m["recall_at_10_std"] == pytest.approx((0.005 ** 0.5) * 1.0,
                                                  rel=1e-6) or \
           m["recall_at_10_std"] == pytest.approx(0.07071, rel=1e-3)
    assert m["recall_at_10_seeds"] == [0.8, 0.9]
    assert out[0]["config"]["seeds"] == [0, 1]


def test_aggregate_seeds_keeps_distinct_configs_separate():
    rows = [
        {"config": {"method": "m", "seed": 0, "bit_width": 2, "dataset": "d"},
         "metrics": {"recall_at_10": 0.8, "bytes_per_vector": 1.0}},
        {"config": {"method": "m", "seed": 1, "bit_width": 2, "dataset": "d"},
         "metrics": {"recall_at_10": 0.8, "bytes_per_vector": 1.0}},
        {"config": {"method": "m", "seed": 0, "bit_width": 4, "dataset": "d"},
         "metrics": {"recall_at_10": 0.95, "bytes_per_vector": 2.0}},
    ]
    out = aggregate_seeds(rows)
    assert len(out) == 2
    by_bw = {r["config"]["bit_width"]: r["metrics"]["recall_at_10"] for r in out}
    assert by_bw[2] == pytest.approx(0.8)
    assert by_bw[4] == pytest.approx(0.95)


def test_flag_degradations_flags_drops_and_passes_clean_rows():
    rows = [
        {"config": {"method": "FullPrecision", "dataset": "d", "model": None,
                    "n_points": 100, "n_queries": 10},
         "label": "FullPrecision", "metrics": {"recall_at_10": 1.0}},
        {"config": {"method": "turboquant", "bit_width": 4, "dataset": "d",
                    "model": None, "n_points": 100, "n_queries": 10},
         "label": "turboquant", "metrics": {"recall_at_10": 0.999}},
        {"config": {"method": "turboquant", "bit_width": 1, "dataset": "d",
                    "model": None, "n_points": 100, "n_queries": 10},
         "label": "turboquant", "metrics": {"recall_at_10": 0.50}},
    ]
    flag_degradations(rows, "FullPrecision", ["recall_at_10"], threshold_pct=1.0)
    assert rows[0]["metrics"]["degradation_flag"] == "baseline"
    assert rows[1]["metrics"]["degradation_flag"] == "ok"
    assert "recall_at_10 dropped 50.00% > 1% threshold" in \
        rows[2]["metrics"]["degradation_flag"]
