"""The teaching datasets are reproducible: scripts/gen_datasets.py rebuilds every file exactly."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent.parent


def _gen():
    path = ROOT / "scripts" / "gen_datasets.py"
    spec = importlib.util.spec_from_file_location("gen_datasets", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["gen_datasets"] = mod
    spec.loader.exec_module(mod)
    return mod


GEN = _gen()


@pytest.mark.parametrize("name", list(GEN.MAKERS))
def test_dataset_regenerates_byte_for_byte(name: str) -> None:
    path = ROOT / "datasets" / f"{name}.csv"
    # Universal newlines: a Windows checkout with CRLF line endings still compares equal.
    assert path.read_text(encoding="utf-8") == GEN.render(name), f"run: python scripts/gen_datasets.py {name}"


def test_every_csv_in_datasets_has_a_generator() -> None:
    files = {p.stem for p in (ROOT / "datasets").glob("*.csv")}
    assert files == set(GEN.MAKERS)


def test_missing_values_match_the_readme() -> None:
    churn = pd.read_csv(ROOT / "datasets" / "telecom_churn.csv")
    house = pd.read_csv(ROOT / "datasets" / "housing_prices.csv")
    assert churn.isna().sum().to_dict() == {c: (15 if c == "usage_gb" else 0) for c in churn.columns}
    assert house[["distance_km", "house_age", "condition"]].isna().sum().tolist() == [12, 18, 10]
    sensor = pd.read_csv(ROOT / "datasets" / "sensor_telemetry.csv")
    assert int(sensor["is_anomaly"].sum()) == 27
