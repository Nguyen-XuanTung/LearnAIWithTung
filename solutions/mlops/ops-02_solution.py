"""Lời giải tham khảo OPS-02 (Dạng A-D): FastAPI, Pydantic Schema Validation và TestClient."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import BaseModel, Field
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[2]
SEED = 42
FEATURE_COLS = ["tenure_months", "monthly_fee", "usage_gb", "support_tickets", "is_vip", "contract_type", "payment_method"]


class ChurnPayload(BaseModel):
    tenure_months: int = Field(..., ge=0, le=120)
    monthly_fee: float = Field(..., gt=0.0, le=5000.0)
    usage_gb: float | None = Field(default=None, ge=0.0, le=1000.0)
    support_tickets: int = Field(..., ge=0, le=50)
    is_vip: Literal[0, 1] = 0
    contract_type: Literal["Month-to-month", "One year", "Two year"]
    payment_method: str = Field(..., min_length=2)


def build_test_churn_app(df: pd.DataFrame) -> FastAPI:
    """Dạng B/D: Tạo FastAPI app với /health và /predict kèm Pydantic validation."""
    X = df[FEATURE_COLS]
    y = df["churn"].to_numpy(dtype=np.int64)
    X_tr, _, y_tr, _ = train_test_split(X, y, test_size=0.20, stratify=y, random_state=SEED)
    prep = ColumnTransformer(
        [
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), ["tenure_months", "monthly_fee", "usage_gb", "support_tickets", "is_vip"]),
            ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), ["contract_type", "payment_method"]),
        ]
    )
    pipe = Pipeline([("prep", prep), ("clf", LogisticRegression(max_iter=1000, random_state=SEED))]).fit(X_tr, y_tr)

    app = FastAPI()

    @app.get("/health")
    def health() -> dict[str, object]:
        return {"status": "ok", "model_loaded": True}

    @app.post("/predict")
    def predict(payload: ChurnPayload) -> dict[str, object]:
        row = pd.DataFrame([payload.model_dump()])[FEATURE_COLS]
        prob = round(float(pipe.predict_proba(row)[0, 1]), 4)
        return {"churn_probability": prob, "will_churn": prob >= 0.5}

    return app


def verify_api_with_testclient(df: pd.DataFrame) -> dict[str, object]:
    """Dạng C/D: Kiểm thử /health, /predict hợp lệ, usage_gb=None và payload sai bị chặn 422."""
    app = build_test_churn_app(df)
    client = TestClient(app)
    r_h = client.get("/health")
    r_ok = client.post(
        "/predict",
        json={
            "tenure_months": 2, "monthly_fee": 350.0, "usage_gb": 18.5,
            "support_tickets": 4, "is_vip": 0,
            "contract_type": "Month-to-month", "payment_method": "E-wallet",
        },
    )
    r_null = client.post(
        "/predict",
        json={
            "tenure_months": 24, "monthly_fee": 200.0, "usage_gb": None,
            "support_tickets": 0, "is_vip": 1,
            "contract_type": "Two year", "payment_method": "Cash",
        },
    )
    r_bad = client.post(
        "/predict",
        json={
            "tenure_months": 2, "monthly_fee": -50.0, "usage_gb": 10.0,
            "support_tickets": 1, "is_vip": 0,
            "contract_type": "Invalid", "payment_method": "Cash",
        },
    )
    return {
        "health_status": r_h.status_code,
        "valid_status": r_ok.status_code,
        "valid_prob": r_ok.json()["churn_probability"],
        "null_usage_status": r_null.status_code,
        "null_usage_prob": r_null.json()["churn_probability"],
        "invalid_status": r_bad.status_code,
    }


def explain_sync_vs_async_route() -> dict[str, object]:
    """Dạng A: Đánh giá thiết kế route FastAPI cho CPU-bound scikit-learn inference."""
    return {
        "prefer_sync_def_for_sklearn": True,
        "blocks_event_loop_if_async_def": True,
        "load_model_per_request": False,
    }


if __name__ == "__main__":
    df_c = pd.read_csv(ROOT / "datasets" / "telecom_churn.csv")
    print("EX1:", explain_sync_vs_async_route())
    app_test = build_test_churn_app(df_c)
    print("EX2_app_health:", TestClient(app_test).get("/health").json())
    print("EX3:", verify_api_with_testclient(df_c))
