"""Lời giải tham khảo OPS-01 (Dạng A-D): Serialization với joblib, Schema Guard và Model Testing."""

from __future__ import annotations

import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[2]
SEED = 42
FEATURE_COLS = ["area_m2", "bedrooms", "bathrooms", "distance_km", "house_age", "floor", "district", "condition"]


def audit_serialization_risks() -> dict[str, object]:
    """Dạng A: Kiểm tra rủi ro Train-Serve Skew và bảo mật khi lưu/nạp artifact."""
    return {
        "prevents_train_serve_skew": True,
        "safe_for_untrusted_files": False,
        "recommended_bundle_keys": ["pipeline", "feature_columns", "sklearn_version"],
    }


def serialize_and_verify_parity(df: pd.DataFrame) -> dict[str, object]:
    """Dạng B: Lưu Pipeline + metadata bằng joblib trong TemporaryDirectory và kiểm chứng parity 1e-12."""
    X = df[FEATURE_COLS]
    y = df["price_billion"]
    X_tr, X_te, y_tr, _ = train_test_split(X, y, test_size=0.20, random_state=SEED)
    num_cols = ["area_m2", "bedrooms", "bathrooms", "distance_km", "house_age", "floor"]
    cat_cols = ["district", "condition"]
    prep = ColumnTransformer(
        [
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
            ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat_cols),
        ]
    )
    pipe = Pipeline([("prep", prep), ("model", Ridge(alpha=1.0))]).fit(X_tr, y_tr)
    orig_pred = pipe.predict(X_te)

    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "bundle.joblib"
        joblib.dump({"pipeline": pipe, "feature_columns": FEATURE_COLS, "sklearn_version": sklearn.__version__}, path, compress=3)
        loaded = joblib.load(path)
        new_pred = loaded["pipeline"].predict(X_te)
        max_diff = float(np.max(np.abs(orig_pred - new_pred)))
        return {"parity_ok": bool(np.allclose(orig_pred, new_pred, atol=1e-12)), "max_diff": round(max_diff, 12), "size_kb": round(path.stat().st_size / 1024.0, 2)}


def schema_guard_and_monotonic_test(df: pd.DataFrame) -> dict[str, bool]:
    """Dạng C/D: Cài đặt Schema Guard chống thiếu cột/giá trị âm và kiểm thử tính đơn điệu diện tích."""
    X = df[FEATURE_COLS]
    y = df["price_billion"]
    X_tr, _, y_tr, _ = train_test_split(X, y, test_size=0.20, random_state=SEED)
    prep = ColumnTransformer(
        [
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), ["area_m2", "bedrooms", "bathrooms", "distance_km", "house_age", "floor"]),
            ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), ["district", "condition"]),
        ]
    )
    pipe = Pipeline([("prep", prep), ("model", Ridge(alpha=1.0))]).fit(X_tr, y_tr)

    def safe_predict(in_df: pd.DataFrame) -> np.ndarray:
        missing = [c for c in FEATURE_COLS if c not in in_df.columns]
        if missing:
            raise ValueError(f"Thiếu cột: {missing}")
        if (in_df["area_m2"].dropna() <= 0).any():
            raise ValueError("area_m2 phải dương.")
        return pipe.predict(in_df[FEATURE_COLS])

    rejected = False
    try:
        safe_predict(pd.DataFrame([{"area_m2": -10.0, "bedrooms": 2, "bathrooms": 1, "distance_km": 4.0, "house_age": 5.0, "floor": 3, "district": "Quan 1", "condition": "Tot"}]))
    except ValueError:
        rejected = True

    s1 = pd.DataFrame([{"area_m2": 50.0, "bedrooms": 2, "bathrooms": 2, "distance_km": 4.0, "house_age": 5.0, "floor": 5, "district": "Binh Thanh", "condition": "Tot"}])
    s2 = pd.DataFrame([{"area_m2": 120.0, "bedrooms": 2, "bathrooms": 2, "distance_km": 4.0, "house_age": 5.0, "floor": 5, "district": "Binh Thanh", "condition": "Tot"}])
    monotonic = bool(safe_predict(s2)[0] > safe_predict(s1)[0])
    return {"rejected_negative_area": rejected, "monotonic_area_ok": monotonic}


if __name__ == "__main__":
    df_h = pd.read_csv(ROOT / "datasets" / "housing_prices.csv")
    print("EX1:", audit_serialization_risks())
    print("EX2:", serialize_and_verify_parity(df_h))
    print("EX3:", schema_guard_and_monotonic_test(df_h))
