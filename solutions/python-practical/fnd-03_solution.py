"""Lời giải bài tập FND-03: pandas và đọc ghi CSV, JSON, Parquet."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


def top3_districts_by_ppm2(df: pd.DataFrame) -> dict[str, float]:
    work = df.copy()
    work["price_per_m2"] = (work["price_billion"] * 1000.0) / work["area_m2"]
    top3 = (
        work.groupby("district")["price_per_m2"]
        .median()
        .sort_values(ascending=False)
        .head(3)
        .round(2)
    )
    return {str(k): float(v) for k, v in top3.items()}


def fixed_pandas_cleaning(df: pd.DataFrame) -> dict[str, int | bool]:
    work = df.copy()
    work.loc[work["condition"].isna(), "condition"] = "Trung binh"
    first3 = work.iloc[0:3]
    with tempfile.TemporaryDirectory() as td:
        pq_path = Path(td) / "clean.parquet"
        work.to_parquet(pq_path, engine="pyarrow", index=False)
        df_back = pd.read_parquet(pq_path, engine="pyarrow")
        same_shape = bool(df_back.shape == work.shape)
    return {
        "null_condition_after": int(work["condition"].isna().sum()),
        "first3_len": len(first3),
        "parquet_same_shape": same_shape,
    }


def compare_io_formats(df: pd.DataFrame) -> dict[str, int | str]:
    with tempfile.TemporaryDirectory() as td:
        p = Path(td)
        csv_p = p / "data.csv"
        json_p = p / "data.jsonl"
        pq_p = p / "data.parquet"
        df.to_csv(csv_p, index=False)
        df.to_json(json_p, orient="records", lines=True, force_ascii=False)
        df.to_parquet(pq_p, engine="pyarrow", index=False)
        csv_b = int(csv_p.stat().st_size)
        json_b = int(json_p.stat().st_size)
        pq_b = int(pq_p.stat().st_size)
    smallest = min([("csv", csv_b), ("json", json_b), ("parquet", pq_b)], key=lambda item: item[1])[0]
    return {
        "csv_bytes": csv_b,
        "json_bytes": json_b,
        "parquet_bytes": pq_b,
        "smallest_format": smallest,
    }


if __name__ == "__main__":
    df_house = pd.read_csv(ROOT / "datasets" / "housing_prices.csv")
    ex1 = top3_districts_by_ppm2(df_house)
    ex2 = fixed_pandas_cleaning(df_house)
    ex3 = compare_io_formats(df_house)

    assert ex1 == {"Quan 1": 124.31, "Quan 3": 111.04, "Binh Thanh": 93.83}
    assert ex2 == {"null_condition_after": 0, "first3_len": 3, "parquet_same_shape": True}
    assert ex3 == {"csv_bytes": 25103, "json_bytes": 91754, "parquet_bytes": 16774, "smallest_format": "parquet"}

    print("EX1:", ex1)
    print("EX2:", ex2)
    print("EX3:", ex3)
