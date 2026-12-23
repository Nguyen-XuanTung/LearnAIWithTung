"""OPS-02: Xây dựng ML API với FastAPI, API Testing bằng TestClient và Demo UI."""

from __future__ import annotations

import os
import tempfile
import time
from pathlib import Path
from typing import Literal

os.environ.setdefault("MPLBACKEND", "Agg")

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import BaseModel, Field
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
DATA_PATH = Path(__file__).resolve().parents[2] / "datasets" / "telecom_churn.csv"
GITHUB_RAW_URL = "https://raw.githubusercontent.com/Nguyen-XuanTung/LearnAIWithTung/main/datasets/telecom_churn.csv"

FEATURE_COLS = [
    "tenure_months", "monthly_fee", "usage_gb", "support_tickets",
    "is_vip", "contract_type", "payment_method",
]


# === SNIPPET: train_churn_artifact | Huấn luyện và lưu Pipeline phân loại Churn bằng joblib ===
def train_and_export_churn_model(artifact_path: Path) -> dict[str, object]:
    """Huấn luyện LogisticRegression Pipeline trên telecom_churn.csv và lưu bundle."""
    src = DATA_PATH if DATA_PATH.exists() else GITHUB_RAW_URL
    df = pd.read_csv(src)
    X = df[FEATURE_COLS]
    y = df["churn"].to_numpy(dtype=np.int64)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, stratify=y, random_state=SEED)

    num_cols = ["tenure_months", "monthly_fee", "usage_gb", "support_tickets", "is_vip"]
    cat_cols = ["contract_type", "payment_method"]
    prep = ColumnTransformer(
        [
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
            ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat_cols),
        ]
    )
    pipe = Pipeline([("prep", prep), ("clf", LogisticRegression(max_iter=1000, random_state=SEED))])
    pipe.fit(X_tr, y_tr)
    test_auc = round(float(roc_auc_score(y_te, pipe.predict_proba(X_te)[:, 1])), 4)

    bundle = {
        "pipeline": pipe,
        "version": "churn-lr-1.0.0",
        "feature_columns": FEATURE_COLS,
        "threshold": 0.50,
        "test_auc": test_auc,
    }
    joblib.dump(bundle, artifact_path, compress=3)
    return bundle


# === SNIPPET: pydantic_and_fastapi_app | Định nghĩa Pydantic Schema và ứng dụng FastAPI (/health, /predict) ===
class ChurnRequest(BaseModel):
    tenure_months: int = Field(..., ge=0, le=120)
    monthly_fee: float = Field(..., gt=0.0, le=5000.0)
    usage_gb: float | None = Field(default=None, ge=0.0, le=1000.0)
    support_tickets: int = Field(..., ge=0, le=50)
    is_vip: Literal[0, 1] = 0
    contract_type: Literal["Month-to-month", "One year", "Two year"]
    # Chỉ nhận đúng các giá trị có trong dữ liệu học: chuỗi lạ sẽ bị one-hot bỏ qua mà không báo
    payment_method: Literal["Auto bank", "Bank transfer", "Cash", "E-wallet"]


class ChurnResponse(BaseModel):
    churn_probability: float
    will_churn: bool
    risk_tier: str
    model_version: str


class BatchChurnRequest(BaseModel):
    records: list[ChurnRequest] = Field(..., min_length=1, max_length=100)


class BatchChurnResponse(BaseModel):
    predictions: list[ChurnResponse]
    count: int


def build_ml_api(artifact_path: Path) -> FastAPI:
    """Khởi tạo FastAPI service nạp sẵn model bundle và phục vụ /health, /predict."""
    bundle = joblib.load(artifact_path)
    pipe: Pipeline = bundle["pipeline"]
    feat_cols: list[str] = bundle["feature_columns"]
    threshold: float = float(bundle["threshold"])
    version: str = str(bundle["version"])

    app = FastAPI(title="Telecom Churn Scoring API", version=version)

    @app.get("/health")
    def health() -> dict[str, object]:
        return {
            "status": "ok",
            "model_loaded": True,
            "model_version": version,
            "test_auc": bundle["test_auc"],
        }

    def _score_rows(items: list[ChurnRequest]) -> list[ChurnResponse]:
        df_in = pd.DataFrame([item.model_dump() for item in items])[feat_cols]
        probs = pipe.predict_proba(df_in)[:, 1]
        responses = []
        for p in probs:
            prob = round(float(p), 4)
            tier = "HIGH" if prob >= 0.65 else ("MEDIUM" if prob >= 0.35 else "LOW")
            responses.append(
                ChurnResponse(
                    churn_probability=prob,
                    will_churn=prob >= threshold,
                    risk_tier=tier,
                    model_version=version,
                )
            )
        return responses

    @app.post("/predict", response_model=ChurnResponse)
    def predict_one(payload: ChurnRequest) -> ChurnResponse:
        return _score_rows([payload])[0]

    @app.post("/predict/batch", response_model=BatchChurnResponse)
    def predict_batch(payload: BatchChurnRequest) -> BatchChurnResponse:
        preds = _score_rows(payload.records)
        return BatchChurnResponse(predictions=preds, count=len(preds))

    return app


# === SNIPPET: testclient_api_suite | Kiểm thử API tự động không cần mở cổng mạng bằng TestClient ===
def run_api_tests(app: FastAPI) -> dict[str, object]:
    """Chạy kiểm thử tích hợp qua TestClient: health, predict hợp lệ, missing, validation 422 và batch."""
    client = TestClient(app)

    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["model_loaded"] is True

    valid_high_risk = {
        "tenure_months": 2,
        "monthly_fee": 350.0,
        "usage_gb": 18.5,
        "support_tickets": 4,
        "is_vip": 0,
        "contract_type": "Month-to-month",
        "payment_method": "E-wallet",
    }
    t0 = time.perf_counter()
    r_pred = client.post("/predict", json=valid_high_risk)
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    assert r_pred.status_code == 200
    pred_json = r_pred.json()
    assert 0.0 <= pred_json["churn_probability"] <= 1.0

    # Payload có usage_gb = null vẫn chạy ổn nhờ SimpleImputer trong Pipeline
    null_usage = {**valid_high_risk, "usage_gb": None, "contract_type": "Two year", "support_tickets": 0}
    r_null = client.post("/predict", json=null_usage)
    assert r_null.status_code == 200

    # Payload sai ràng buộc (monthly_fee âm, contract_type không hợp lệ) bị Pydantic chặn 422
    bad_payload = {**valid_high_risk, "monthly_fee": -100.0, "contract_type": "Lifetime"}
    r_bad = client.post("/predict", json=bad_payload)
    assert r_bad.status_code == 422
    bad_fields = [err["loc"][-1] for err in r_bad.json()["detail"]]

    # Sai chính tả một giá trị phân loại cũng phải bị chặn, không được chấm như một nhóm lạ
    r_typo = client.post("/predict", json={**valid_high_risk, "payment_method": "E-Wallet"})
    assert r_typo.status_code == 422

    # Batch inference
    r_batch = client.post("/predict/batch", json={"records": [valid_high_risk, null_usage]})
    assert r_batch.status_code == 200 and r_batch.json()["count"] == 2

    return {
        "health": r_health.json(),
        "high_risk_pred": pred_json,
        "low_risk_null_usage_pred": r_null.json(),
        "invalid_status_code": r_bad.status_code,
        "invalid_fields": bad_fields,
        "typo_status_code": r_typo.status_code,
        "batch_count": r_batch.json()["count"],
        "api_latency_ms": latency_ms,
    }


# === SNIPPET: demo_ui_snippets | Mẫu giao diện demo Streamlit và Gradio gọi API/Pipeline ===
STREAMLIT_DEMO_SNIPPET = '''import httpx
import streamlit as st

st.title("Dự báo Churn Khách hàng")
with st.form("churn_form"):
    tenure = st.slider("Thâm niên (tháng)", 1, 72, 12)
    fee = st.number_input("Cước tháng", min_value=50.0, max_value=1000.0, value=280.0)
    tickets = st.number_input("Số ticket hỗ trợ", min_value=0, max_value=10, value=2)
    contract = st.selectbox("Loại hợp đồng", ["Month-to-month", "One year", "Two year"])
    submitted = st.form_submit_button("Dự đoán")
if submitted:
    resp = httpx.post("http://localhost:8000/predict", json={
        "tenure_months": tenure, "monthly_fee": fee, "usage_gb": 30.0,
        "support_tickets": tickets, "is_vip": 0,
        "contract_type": contract, "payment_method": "E-wallet"
    }, timeout=5.0)
    st.json(resp.json())'''

GRADIO_DEMO_SNIPPET = '''import gradio as gr
import httpx

def score_customer(tenure, fee, tickets, contract):
    resp = httpx.post("http://localhost:8000/predict", json={
        "tenure_months": int(tenure), "monthly_fee": float(fee), "usage_gb": 30.0,
        "support_tickets": int(tickets), "is_vip": 0,
        "contract_type": contract, "payment_method": "E-wallet"
    }, timeout=5.0)
    return resp.json()

demo = gr.Interface(fn=score_customer, inputs=["slider", "number", "number", "text"], outputs="json")'''


# === SNIPPET: main_run | Chạy toàn bộ ví dụ ===
def main() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        artifact_path = Path(tmpdir) / "churn_bundle.joblib"
        train_and_export_churn_model(artifact_path)
        app = build_ml_api(artifact_path)
        report = run_api_tests(app)

        print("=== 1. KIỂM THỬ FASTAPI VỚI TESTCLIENT ===")
        print("Health check:", report["health"])
        print("Khách rủi ro cao:", report["high_risk_pred"])
        print("usage_gb = null:", report["low_risk_null_usage_pred"])
        print(f"Payload sai: {report['invalid_status_code']}, các trường lỗi {report['invalid_fields']}")
        print(f"payment_method 'E-Wallet': {report['typo_status_code']}")
        print(f"Batch: {report['batch_count']} dự đoán")
        print(f"Độ trễ một yêu cầu qua TestClient: {report['api_latency_ms']} ms")
        print("\n=== 2. CẤU HÌNH DEMO UI (STREAMLIT / GRADIO) ===")
        print(f"Streamlit snippet lines: {len(STREAMLIT_DEMO_SNIPPET.splitlines())} | Gradio snippet lines: {len(GRADIO_DEMO_SNIPPET.splitlines())}")


if __name__ == "__main__":
    main()
