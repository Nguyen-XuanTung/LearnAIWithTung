"""Lời giải bài tập FND-01: Python thực dụng cho AI."""

from __future__ import annotations

import copy
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def analyze_python_snippet() -> dict[str, object]:
    return {
        "config_mutated": True,
        "missing_filtered": True,
        "fit_required_error": "RuntimeError",
        "learned_attr_suffix": "_",
    }


def summarize_large_houses(csv_path: str | Path) -> dict[str, dict[str, float]]:
    with Path(csv_path).open("r", encoding="utf-8") as f:
        large_rows = [r for r in csv.DictReader(f) if float(r["area_m2"]) >= 80.0]
    grouped: dict[str, list[float]] = {}
    for r in large_rows:
        grouped.setdefault(r["district"], []).append(float(r["price_billion"]))
    return {
        dist: {"count": len(vals), "mean_price": round(sum(vals) / len(vals), 3)}
        for dist, vals in sorted(grouped.items())
    }


def _safe_add_log(val: float, logs: list[float] | None = None) -> list[float]:
    if logs is None:
        logs = []
    logs.append(val)
    return logs


def fixed_experiment_runner(base_cfg: dict, records: list[dict]) -> dict[str, int]:
    exp_cfg = copy.deepcopy(base_cfg)
    exp_cfg["features"].append("house_age")
    run1 = _safe_add_log(0.55)
    run2 = _safe_add_log(0.48)
    valid_dists = [
        float(d)
        for r in records
        if (d := r.get("distance_km")) is not None and d != ""
    ]
    return {
        "base_features_len": len(base_cfg["features"]),
        "run1_len": len(run1),
        "run2_len": len(run2),
        "valid_count": len(valid_dists),
    }


if __name__ == "__main__":
    ex1 = analyze_python_snippet()
    ex2 = summarize_large_houses(ROOT / "datasets" / "housing_prices.csv")
    base_cfg = {"lr": 0.01, "features": ["area_m2", "bedrooms"]}
    records = [{"distance_km": 2.5}, {"distance_km": None}, {"distance_km": "4.0"}]
    ex3 = fixed_experiment_runner(base_cfg, records)

    assert ex1 == {
        "config_mutated": True,
        "missing_filtered": True,
        "fit_required_error": "RuntimeError",
        "learned_attr_suffix": "_",
    }
    assert ex2["Quan 1"] == {"count": 32, "mean_price": 11.806}
    assert ex3 == {"base_features_len": 2, "run1_len": 1, "run2_len": 1, "valid_count": 2}

    print("EX1:", ex1)
    print("EX2:", ex2)
    print("EX3:", ex3)
