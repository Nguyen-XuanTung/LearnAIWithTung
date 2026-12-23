"""OPS-03: Experiment Tracking (SQLite/JSON chuẩn MLflow) và đóng gói Docker."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import tempfile
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
DATA_PATH = Path(__file__).resolve().parents[2] / "datasets" / "telecom_churn.csv"
GITHUB_RAW_URL = "https://raw.githubusercontent.com/Nguyen-XuanTung/LearnAIWithTung/main/datasets/telecom_churn.csv"


# === SNIPPET: local_experiment_tracker | Hệ thống Experiment Tracking & Model Registry nhẹ bằng SQLite ===
class LocalExperimentTracker:
    """Bộ theo dõi thí nghiệm và Model Registry cục bộ bằng SQLite + JSON, mô phỏng API MLflow."""

    def __init__(self, tracking_dir: Path, experiment_name: str = "churn-classification") -> None:
        self.tracking_dir = tracking_dir
        self.artifacts_dir = tracking_dir / "artifacts"
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = tracking_dir / "tracking.db"
        self.experiment_name = experiment_name
        self._init_db()

    def _init_db(self) -> None:
        with closing(sqlite3.connect(self.db_path)) as conn:
            with conn:
                conn.execute(
                    """CREATE TABLE IF NOT EXISTS runs (
                        run_id TEXT PRIMARY KEY,
                        experiment_name TEXT,
                        run_name TEXT,
                        params_json TEXT,
                        metrics_json TEXT,
                        artifact_path TEXT,
                        artifact_sha256 TEXT,
                        artifact_kb REAL,
                        created_at TEXT
                    )"""
                )
                conn.execute(
                    """CREATE TABLE IF NOT EXISTS model_registry (
                        model_name TEXT,
                        version INTEGER,
                        run_id TEXT,
                        stage TEXT,
                        artifact_path TEXT,
                        PRIMARY KEY (model_name, version)
                    )"""
                )

    def log_run(
        self,
        run_name: str,
        params: dict[str, object],
        metrics: dict[str, float],
        model_obj: object,
    ) -> str:
        run_id = hashlib.md5(f"{run_name}_{len(os.listdir(self.artifacts_dir))}".encode()).hexdigest()[:12]
        art_file = self.artifacts_dir / f"{run_id}_model.joblib"
        joblib.dump(model_obj, art_file, compress=3)
        sha = hashlib.sha256(art_file.read_bytes()).hexdigest()[:16]
        size_kb = round(art_file.stat().st_size / 1024.0, 2)
        now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

        with closing(sqlite3.connect(self.db_path)) as conn:
            with conn:
                conn.execute(
                    "INSERT INTO runs VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        run_id,
                        self.experiment_name,
                        run_name,
                        json.dumps(params, ensure_ascii=False),
                        json.dumps(metrics, ensure_ascii=False),
                        str(art_file),
                        sha,
                        size_kb,
                        now,
                    ),
                )
        return run_id

    def search_runs(self) -> pd.DataFrame:
        with closing(sqlite3.connect(self.db_path)) as conn:
            rows = conn.execute(
                "SELECT run_id, run_name, params_json, metrics_json, artifact_sha256, artifact_kb FROM runs"
            ).fetchall()
        records = []
        for r_id, name, p_json, m_json, sha, kb in rows:
            m = json.loads(m_json)
            records.append(
                {
                    "run_id": r_id,
                    "run_name": name,
                    "cv_auc": m.get("cv_auc"),
                    "cv_logloss": m.get("cv_logloss"),
                    "test_auc": m.get("test_auc"),
                    "sha256": sha,
                    "size_kb": kb,
                }
            )
        return pd.DataFrame(records).sort_values("cv_auc", ascending=False).reset_index(drop=True)

    def register_model(self, model_name: str, run_id: str, stage: str = "Staging") -> int:
        with closing(sqlite3.connect(self.db_path)) as conn:
            with conn:
                cur = conn.execute(
                    "SELECT COALESCE(MAX(version), 0) FROM model_registry WHERE model_name = ?",
                    (model_name,),
                )
                next_ver = int(cur.fetchone()[0]) + 1
                art_path = conn.execute("SELECT artifact_path FROM runs WHERE run_id = ?", (run_id,)).fetchone()[0]
                conn.execute(
                    "INSERT INTO model_registry VALUES (?, ?, ?, ?, ?)",
                    (model_name, next_ver, run_id, stage, art_path),
                )
        return next_ver

    def promote_to_production(self, model_name: str, version: int) -> Path:
        with closing(sqlite3.connect(self.db_path)) as conn:
            with conn:
                conn.execute(
                    "UPDATE model_registry SET stage = 'Archived' WHERE model_name = ? AND stage = 'Production'",
                    (model_name,),
                )
                conn.execute(
                    "UPDATE model_registry SET stage = 'Production' WHERE model_name = ? AND version = ?",
                    (model_name, version),
                )
                art_path = conn.execute(
                    "SELECT artifact_path FROM model_registry WHERE model_name = ? AND version = ?",
                    (model_name, version),
                ).fetchone()[0]
        return Path(art_path)


def build_pipeline(estimator) -> Pipeline:
    num_cols = ["tenure_months", "monthly_fee", "usage_gb", "support_tickets", "is_vip"]
    cat_cols = ["contract_type", "payment_method"]
    prep = ColumnTransformer(
        [
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
            ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat_cols),
        ]
    )
    return Pipeline([("prep", prep), ("model", estimator)])


# === SNIPPET: run_tracked_experiments | Chạy chuỗi thí nghiệm và ghi nhận vào Tracker ===
def run_experiment_suite(tracker: LocalExperimentTracker) -> tuple[pd.DataFrame, Path]:
    """Huấn luyện 4 cấu hình mô hình, lưu log vào SQLite và thăng hạng mô hình tốt nhất lên Production."""
    src = DATA_PATH if DATA_PATH.exists() else GITHUB_RAW_URL
    df = pd.read_csv(src)
    X = df.drop(columns=["churn"])
    y = df["churn"].to_numpy(dtype=np.int64)
    X_dev, X_test, y_dev, y_test = train_test_split(X, y, test_size=0.20, stratify=y, random_state=SEED)

    configs = [
        ("logreg_c01", {"model": "LogisticRegression", "C": 0.1}, lambda: LogisticRegression(C=0.1, max_iter=1000, random_state=SEED)),
        ("logreg_c10", {"model": "LogisticRegression", "C": 1.0}, lambda: LogisticRegression(C=1.0, max_iter=1000, random_state=SEED)),
        ("rf_depth5", {"model": "RandomForest", "n_estimators": 100, "max_depth": 5}, lambda: RandomForestClassifier(n_estimators=100, max_depth=5, random_state=SEED)),
        ("lgbm_d4", {"model": "LightGBM", "n_estimators": 80, "max_depth": 4, "lr": 0.05}, lambda: lgb.LGBMClassifier(n_estimators=80, max_depth=4, num_leaves=15, learning_rate=0.05, random_state=SEED, n_jobs=2, verbose=-1)),
    ]

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    for run_name, params, factory in configs:
        oof = np.zeros(len(X_dev), dtype=np.float64)
        for tr_idx, va_idx in skf.split(X_dev, y_dev):
            m = build_pipeline(factory()).fit(X_dev.iloc[tr_idx], y_dev[tr_idx])
            oof[va_idx] = m.predict_proba(X_dev.iloc[va_idx])[:, 1]

        full_pipe = build_pipeline(factory()).fit(X_dev, y_dev)
        test_auc = float(roc_auc_score(y_test, full_pipe.predict_proba(X_test)[:, 1]))
        metrics = {
            "cv_auc": round(float(roc_auc_score(y_dev, oof)), 4),
            "cv_logloss": round(float(log_loss(y_dev, oof)), 4),
            "test_auc": round(test_auc, 4),
        }
        tracker.log_run(run_name, params, metrics, full_pipe)

    runs_df = tracker.search_runs()
    v1 = tracker.register_model("churn_classifier", str(runs_df.iloc[1]["run_id"]), stage="Staging")
    v2 = tracker.register_model("churn_classifier", str(runs_df.iloc[0]["run_id"]), stage="Staging")
    prod_path = tracker.promote_to_production("churn_classifier", v2)
    assert v1 == 1 and v2 == 2 and prod_path.exists()
    return runs_df, prod_path


# === SNIPPET: mlflow_and_docker_configs | Cấu hình chuẩn MLflow Tracking và Multi-stage Dockerfile ===
MLFLOW_WORKFLOW_SNIPPET = '''import mlflow
import mlflow.sklearn
from mlflow import MlflowClient
from mlflow.models import infer_signature

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("churn-classification")
with mlflow.start_run(run_name=run_name):
    mlflow.log_params(params)
    mlflow.log_metrics(metrics)  # đúng dict metrics vừa tính, không gõ số tay
    sig = infer_signature(X_dev, full_pipe.predict_proba(X_dev))
    mlflow.sklearn.log_model(full_pipe, name="model", signature=sig,
                             registered_model_name="churn_classifier")

# Từ MLflow 2.9, stage bị thay bằng alias: gắn "champion" cho phiên bản đã chọn
client = MlflowClient()
client.set_registered_model_alias("churn_classifier", "champion", 1)
champion = mlflow.sklearn.load_model("models:/churn_classifier@champion")'''

DOCKERFILE_TEMPLATE = '''# Multi-stage Dockerfile cho ML FastAPI Service
FROM python:3.11-slim AS builder
WORKDIR /build
COPY requirements.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt

FROM python:3.11-slim AS runtime
RUN useradd --create-home --shell /bin/bash appuser
WORKDIR /app
COPY --from=builder /install /usr/local
COPY app/ ./app/
COPY artifacts/ ./artifacts/
USER appuser
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]'''

DOCKERIGNORE_TEMPLATE = """.venv/
.git/
__pycache__/
*.pyc
notebooks/
datasets/
tests/
*.ipynb"""


def validate_docker_artifacts() -> dict[str, bool]:
    """Kiểm tra các thực hành tốt trong Dockerfile và .dockerignore."""
    return {
        "has_multi_stage": "AS builder" in DOCKERFILE_TEMPLATE and "AS runtime" in DOCKERFILE_TEMPLATE,
        "has_no_cache_dir": "--no-cache-dir" in DOCKERFILE_TEMPLATE,
        "has_non_root_user": "USER appuser" in DOCKERFILE_TEMPLATE,
        "has_healthcheck": "HEALTHCHECK" in DOCKERFILE_TEMPLATE,
        "ignores_venv_and_git": ".venv/" in DOCKERIGNORE_TEMPLATE and ".git/" in DOCKERIGNORE_TEMPLATE,
    }


# === SNIPPET: main_run | Chạy toàn bộ ví dụ ===
def main() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        tracker = LocalExperimentTracker(Path(tmpdir))
        runs_df, prod_path = run_experiment_suite(tracker)
        prod_pipe = joblib.load(prod_path)

        print("=== 1. BẢNG THEO DÕI THÍ NGHIỆM (LOCAL TRACKER DB) ===")
        # sha256 và kích thước file phụ thuộc phiên bản thư viện và máy, nên in riêng
        print(runs_df.drop(columns=["sha256", "size_kb"]).to_string(index=False))
        print(f"sha256 rút gọn của bản production: {runs_df.iloc[0]['sha256']} ({runs_df.iloc[0]['size_kb']} KB)")

        print("\n=== 2. MODEL REGISTRY & PRODUCTION ARTIFACT ===")
        print(f"Production model promoted: {runs_df.iloc[0]['run_name']} (cv_auc={runs_df.iloc[0]['cv_auc']})")
        print(f"Loaded artifact type: {type(prod_pipe).__name__} | Steps: {list(prod_pipe.named_steps.keys())}")

        print("\n=== 3. KIỂM TRA CẤU HÌNH MLFLOW & DOCKERFILE ===")
        print("Docker best-practice checks:", validate_docker_artifacts())
        compile(MLFLOW_WORKFLOW_SNIPPET, "mlflow_snippet", "exec")  # mẫu MLflow ít nhất phải đúng cú pháp
        print(f"Mẫu MLflow: {len(MLFLOW_WORKFLOW_SNIPPET.splitlines())} dòng, đúng cú pháp | Dockerfile: {len(DOCKERFILE_TEMPLATE.splitlines())} dòng")


if __name__ == "__main__":
    main()
