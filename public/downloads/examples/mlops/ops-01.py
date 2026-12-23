"""OPS-01: Model Serialization với joblib, Inference Pipeline và Model Testing."""

from __future__ import annotations

import os
import tempfile
import time
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
DATA_PATH = Path(__file__).resolve().parents[2] / "datasets" / "housing_prices.csv"
GITHUB_RAW_URL = "https://raw.githubusercontent.com/Nguyen-XuanTung/LearnAIWithTung/main/datasets/housing_prices.csv"

NUM_COLS = ["area_m2", "bedrooms", "bathrooms", "distance_km", "house_age", "floor"]
CAT_COLS = ["district", "condition"]
FEATURE_COLS = NUM_COLS + CAT_COLS


# === SNIPPET: train_and_serialize | Huấn luyện Pipeline hoàn chỉnh và lưu gói artifact bằng joblib ===
def train_and_save_bundle(df: pd.DataFrame, bundle_path: Path) -> tuple[dict[str, object], pd.DataFrame, pd.Series]:
    """Đóng gói preprocessing + mô hình + metadata phiên bản và lưu bằng joblib."""
    X = df[FEATURE_COLS]
    y = df["price_billion"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=SEED)

    prep = ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), NUM_COLS),
            ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), CAT_COLS),
        ]
    )
    pipe = Pipeline(steps=[("prep", prep), ("model", Ridge(alpha=1.0))])
    pipe.fit(X_train, y_train)

    pred_test = pipe.predict(X_test)
    bundle = {
        "pipeline": pipe,
        "metadata": {
            "model_name": "housing_ridge",
            "model_version": "1.0.0",
            "feature_columns": FEATURE_COLS,
            "target_col": "price_billion",
            "sklearn_version": sklearn.__version__,
            "test_mae": round(float(mean_absolute_error(y_test, pred_test)), 4),
            "test_rmse": round(float(root_mean_squared_error(y_test, pred_test)), 4),
        },
    }
    joblib.dump(bundle, bundle_path, compress=3)
    return bundle, X_test, y_test


# === SNIPPET: schema_guard_predict | Bảo vệ suy luận bằng kiểm tra schema và ràng buộc giá trị ===
def predict_with_schema_guard(bundle: dict[str, object], input_df: pd.DataFrame) -> np.ndarray:
    """Kiểm tra đủ cột, thứ tự cột và miền giá trị hợp lệ trước khi chạy inference."""
    meta = bundle["metadata"]
    required_cols: list[str] = meta["feature_columns"]  # type: ignore[index]
    missing = [c for c in required_cols if c not in input_df.columns]
    if missing:
        raise ValueError(f"Thiếu cột bắt buộc: {missing}")

    work = input_df[required_cols].copy()
    # JSON null thành None trong Python; SimpleImputer chỉ điền np.nan, nên đổi mọi ô thiếu về NaN trước
    work = work.astype(object).where(work.notna(), np.nan).infer_objects()
    if (work["area_m2"].dropna() <= 0).any():
        raise ValueError("area_m2 phải dương (> 0).")
    if (work["bedrooms"].dropna() < 0).any():
        raise ValueError("bedrooms không được âm.")

    preds = bundle["pipeline"].predict(work)  # type: ignore[attr-defined]
    if np.isnan(preds).any() or np.isinf(preds).any():
        raise RuntimeError("Pipeline sinh ra dự đoán NaN hoặc Inf.")
    return np.asarray(preds, dtype=np.float64)


# === SNIPPET: model_testing_suite | Bộ Unit Test cho mô hình: Parity, Unknown, Schema và Monotonicity ===
def run_model_unit_tests(
    orig_bundle: dict[str, object],
    loaded_bundle: dict[str, object],
    X_test: pd.DataFrame,
) -> tuple[dict[str, bool], dict[str, float]]:
    """Kiểm thử tự động 4 bất biến quan trọng của Pipeline sau khi deserialized."""
    # 1. Parity test: dự đoán trước và sau joblib.dump/load phải trùng khớp tuyệt đối
    orig_pred = orig_bundle["pipeline"].predict(X_test)  # type: ignore[attr-defined]
    loaded_pred = predict_with_schema_guard(loaded_bundle, X_test)
    assert np.allclose(orig_pred, loaded_pred, atol=1e-12), "Sai lệch sau serialization!"

    # 2. Resilience test: xử lý NaN ở cột số/phân loại và danh mục lạ chưa gặp ở Train
    edge_case = pd.DataFrame(
        [
            {
                "area_m2": 80.0,
                "bedrooms": 3,
                "bathrooms": 2,
                "distance_km": np.nan,
                "house_age": np.nan,
                "floor": 5,
                "district": "Quan Moi Chua Gap",
                "condition": None,
            }
        ]
    )
    edge_pred = predict_with_schema_guard(loaded_bundle, edge_case)
    assert edge_pred.shape == (1,) and np.isfinite(edge_pred[0])

    # 3. Schema rejection test: thiếu cột hoặc dữ liệu phi lý phải ném ValueError
    rejected_missing = False
    try:
        predict_with_schema_guard(loaded_bundle, edge_case.drop(columns=["district"]))
    except ValueError:
        rejected_missing = True
    assert rejected_missing

    rejected_negative = False
    bad_area = edge_case.copy()
    bad_area["area_m2"] = -15.0
    try:
        predict_with_schema_guard(loaded_bundle, bad_area)
    except ValueError:
        rejected_negative = True
    assert rejected_negative

    # 4. Monotonicity invariant test: giữ nguyên mọi biến, tăng area_m2 phải tăng giá; tăng distance_km phải giảm giá
    base_house = {
        "area_m2": 50.0, "bedrooms": 2, "bathrooms": 2,
        "distance_km": 4.0, "house_age": 5.0, "floor": 5,
        "district": "Binh Thanh", "condition": "Tot",
    }
    bigger_house = {**base_house, "area_m2": 120.0}
    farther_house = {**base_house, "distance_km": 12.0}
    p_base = float(predict_with_schema_guard(loaded_bundle, pd.DataFrame([base_house]))[0])
    p_bigger = float(predict_with_schema_guard(loaded_bundle, pd.DataFrame([bigger_house]))[0])
    p_farther = float(predict_with_schema_guard(loaded_bundle, pd.DataFrame([farther_house]))[0])
    assert p_bigger > p_base, "Tăng diện tích nhưng giá dự đoán không tăng!"
    assert p_farther < p_base, "Tăng khoảng cách trung tâm nhưng giá dự đoán không giảm!"

    # 5. None phải được điền như NaN: so dự đoán đi thẳng qua pipeline và qua guard
    none_house = pd.DataFrame([{**base_house, "district": None}])
    p_none_raw = float(loaded_bundle["pipeline"].predict(none_house)[0])  # type: ignore[attr-defined]
    p_none_guard = float(predict_with_schema_guard(loaded_bundle, none_house)[0])
    p_nan = float(predict_with_schema_guard(loaded_bundle, pd.DataFrame([{**base_house, "district": np.nan}]))[0])
    assert p_none_guard == p_nan, "Guard chưa đổi None thành NaN!"

    gates = {
        "parity_exact": True,
        "edge_nan_unknown_ok": True,
        "schema_rejection_ok": True,
        "monotonicity_ok": True,
        "none_imputed_ok": True,
    }
    probes = {"base": p_base, "area_120": p_bigger, "dist_12": p_farther, "none_raw": p_none_raw, "none_guard": p_none_guard}
    return gates, probes


# === SNIPPET: latency_benchmark | Đo độ trễ suy luận đơn lẻ (p50/p95) và theo lô ===
def benchmark_inference_latency(bundle: dict[str, object], X_test: pd.DataFrame, n_single: int = 100) -> dict[str, float]:
    """Đo p50, p95 độ trễ từng request đơn và thời gian suy luận toàn lô."""
    single_row = X_test.iloc[[0]].copy()
    latencies_ms: list[float] = []
    for _ in range(n_single):
        t0 = time.perf_counter()
        _ = predict_with_schema_guard(bundle, single_row)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    t_batch0 = time.perf_counter()
    _ = predict_with_schema_guard(bundle, X_test)
    batch_ms = (time.perf_counter() - t_batch0) * 1000.0

    return {
        "single_p50_ms": round(float(np.percentile(latencies_ms, 50)), 3),
        "single_p95_ms": round(float(np.percentile(latencies_ms, 95)), 3),
        "batch_120_ms": round(float(batch_ms), 3),
    }


# === SNIPPET: main_run | Chạy toàn bộ ví dụ ===
def main() -> None:
    source = DATA_PATH if DATA_PATH.exists() else GITHUB_RAW_URL
    df = pd.read_csv(source)

    with tempfile.TemporaryDirectory() as tmpdir:
        bundle_path = Path(tmpdir) / "housing_pipeline_v1.joblib"
        orig_bundle, X_test, y_test = train_and_save_bundle(df, bundle_path)
        size_kb = bundle_path.stat().st_size / 1024.0

        print("=== 1. SERIALIZATION VỚI JOBLIB ===")
        print(f"Artifact file: {bundle_path.name} ({size_kb:.2f} KB)")
        print("Metadata:", orig_bundle["metadata"])

        loaded_bundle = joblib.load(bundle_path)
        test_results, probes = run_model_unit_tests(orig_bundle, loaded_bundle, X_test)
        print("\n=== 2. KẾT QUẢ MODEL UNIT TESTS ===")
        print("Các cổng đều qua:", ", ".join(test_results))
        print(f"Nhà 50 m2, cách 4 km: {probes['base']:.3f} tỷ")
        print(f"Đổi thành 120 m2: {probes['area_120']:.3f} tỷ")
        print(f"Đổi thành cách 12 km: {probes['dist_12']:.3f} tỷ")
        print(f"district=None, đi thẳng: {probes['none_raw']:.3f} tỷ")
        print(f"district=None, qua guard: {probes['none_guard']:.3f} tỷ")

        bench = benchmark_inference_latency(loaded_bundle, X_test, n_single=100)
        print("\n=== 3. BENCHMARK ĐỘ TRỄ SUY LUẬN ===")
        print(bench)


if __name__ == "__main__":
    main()
