"""KAG-02: Feature Engineering, Ensemble, Experiment Tracking và Tối ưu Notebook."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.optimize import minimize
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
DATA_PATH = Path(__file__).resolve().parents[2] / "datasets" / "telecom_churn.csv"
GITHUB_RAW_URL = "https://raw.githubusercontent.com/Nguyen-XuanTung/LearnAIWithTung/main/datasets/telecom_churn.csv"


# === SNIPPET: memory_optimization | Tối ưu RAM DataFrame bằng downcast kiểu số và category ===
def optimize_dataframe_memory(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, float]]:
    """Giảm dung lượng RAM của DataFrame bằng float32, int nhỏ hơn và category."""
    before_bytes = float(df.memory_usage(deep=True).sum())
    opt = df.copy()
    for col in opt.columns:
        if pd.api.types.is_float_dtype(opt[col]):
            opt[col] = opt[col].astype(np.float32)
        elif pd.api.types.is_integer_dtype(opt[col]):
            c_min, c_max = opt[col].min(), opt[col].max()
            if c_min >= -128 and c_max <= 127:
                opt[col] = opt[col].astype(np.int8)
            else:
                opt[col] = opt[col].astype(np.int32)
        elif opt[col].dtype == object or isinstance(opt[col].dtype, pd.StringDtype):
            if opt[col].nunique() / max(len(opt), 1) < 0.5:
                opt[col] = opt[col].astype("category")
    after_bytes = float(opt.memory_usage(deep=True).sum())
    saved_pct = 100.0 * (before_bytes - after_bytes) / before_bytes
    return opt, {"before_kb": round(before_bytes / 1024.0, 2), "after_kb": round(after_bytes / 1024.0, 2), "saved_pct": round(saved_pct, 2)}


# === SNIPPET: leak_free_fe_and_oof_encoding | Feature Engineering và OOF Target/Freq Encoding trong fold ===
class ChurnFeatureEngineer(BaseEstimator, TransformerMixin):
    """Tạo đặc trưng miền viễn thông kèm OOF Smoothed Target Encoding và Frequency Encoding an toàn."""

    def __init__(self, smoothing: float = 15.0, n_splits: int = 5, random_state: int = SEED) -> None:
        self.smoothing = smoothing
        self.n_splits = n_splits
        self.random_state = random_state

    def _add_stateless_features(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        usage = out["usage_gb"].fillna(out["usage_gb"].median() if hasattr(self, "usage_median_") is False else self.usage_median_)
        out["fee_per_gb"] = out["monthly_fee"] / (usage + 1.0)
        out["tickets_per_month"] = out["support_tickets"] / (out["tenure_months"] + 1.0)
        out["high_risk_short_m2m"] = (
            (out["contract_type"].astype(str) == "Month-to-month") & (out["tenure_months"] <= 12)
        ).astype(np.float32)
        out["contract_payment"] = out["contract_type"].astype(str) + "__" + out["payment_method"].astype(str)
        return out

    def _fit_encodings(self, pair_series: pd.Series, y_arr: np.ndarray):
        global_mean = float(np.mean(y_arr))
        tmp = pd.DataFrame({"pair": pair_series.to_numpy(), "y": y_arr})
        stats = tmp.groupby("pair")["y"].agg(["count", "sum"])
        te_map = ((stats["sum"] + self.smoothing * global_mean) / (stats["count"] + self.smoothing)).to_dict()
        freq_map = (stats["count"] / float(len(tmp))).to_dict()
        return te_map, freq_map, global_mean

    def fit(self, X: pd.DataFrame, y: np.ndarray | pd.Series) -> "ChurnFeatureEngineer":
        self.usage_median_ = float(X["usage_gb"].median())
        tmp = self._add_stateless_features(X)
        y_arr = np.asarray(y, dtype=np.float64)
        self.te_map_, self.freq_map_, self.global_mean_ = self._fit_encodings(tmp["contract_payment"], y_arr)
        return self

    def fit_transform(self, X: pd.DataFrame, y: np.ndarray | pd.Series | None = None) -> pd.DataFrame:
        if y is None:
            raise ValueError("Cần truyền nhãn y vào fit_transform.")
        self.usage_median_ = float(X["usage_gb"].median())
        out = self._add_stateless_features(X)
        y_arr = np.asarray(y, dtype=np.float64)

        oof_te = np.zeros(len(out), dtype=np.float64)
        oof_freq = np.zeros(len(out), dtype=np.float64)
        skf = StratifiedKFold(n_splits=self.n_splits, shuffle=True, random_state=self.random_state)
        pairs = out["contract_payment"].to_numpy()
        for tr_idx, va_idx in skf.split(out, y_arr):
            te_m, fr_m, g_mean = self._fit_encodings(pd.Series(pairs[tr_idx]), y_arr[tr_idx])
            oof_te[va_idx] = pd.Series(pairs[va_idx]).map(te_m).fillna(g_mean).to_numpy()
            oof_freq[va_idx] = pd.Series(pairs[va_idx]).map(fr_m).fillna(0.0).to_numpy()

        out["pair_te"] = oof_te
        out["pair_freq"] = oof_freq
        self.fit(X, y_arr)
        return out

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = self._add_stateless_features(X)
        out["pair_te"] = out["contract_payment"].map(self.te_map_).fillna(self.global_mean_)
        out["pair_freq"] = out["contract_payment"].map(self.freq_map_).fillna(0.0)
        return out


def build_pipeline(estimator, use_fe: bool = True) -> Pipeline:
    """Đóng gói FE + ColumnTransformer + mô hình vào cùng một Pipeline."""
    base_num = ["tenure_months", "monthly_fee", "usage_gb", "support_tickets", "is_vip"]
    fe_num = base_num + ["fee_per_gb", "tickets_per_month", "high_risk_short_m2m", "pair_te", "pair_freq"]
    num_cols = fe_num if use_fe else base_num
    cat_cols = ["contract_type", "payment_method"]

    prep = ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
            ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat_cols),
        ]
    )
    steps: list[tuple[str, object]] = []
    if use_fe:
        steps.append(("fe", ChurnFeatureEngineer(smoothing=15.0)))
    steps.append(("prep", prep))
    steps.append(("model", estimator))
    return Pipeline(steps)


# === SNIPPET: experiment_ledger | Chạy thí nghiệm có sổ theo dõi và tạo ma trận OOF ===
def run_oof_experiment(factory, X_dev: pd.DataFrame, y_dev: np.ndarray, X_test: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Đánh giá 5-fold StratifiedKFold và trả về OOF + trung bình dự đoán Test."""
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof = np.zeros(len(X_dev), dtype=np.float64)
    test_pred = np.zeros(len(X_test), dtype=np.float64)
    for tr_idx, va_idx in skf.split(X_dev, y_dev):
        pipe = factory()
        pipe.fit(X_dev.iloc[tr_idx], y_dev[tr_idx])
        oof[va_idx] = pipe.predict_proba(X_dev.iloc[va_idx])[:, 1]
        test_pred += pipe.predict_proba(X_test)[:, 1] / 5.0
    return oof, test_pred, float(roc_auc_score(y_dev, oof)), float(log_loss(y_dev, oof))


# === SNIPPET: oof_blending | Tối ưu trọng số Blending và Meta-Stacker từ OOF ===
def optimize_oof_blend_weights(oof_list: list[np.ndarray], y_true: np.ndarray) -> np.ndarray:
    """Tìm bộ trọng số không âm có tổng bằng 1 tối thiểu hóa OOF LogLoss."""
    oof_mat = np.column_stack(oof_list)
    n_models = oof_mat.shape[1]

    def loss_fn(weights: np.ndarray) -> float:
        w = weights / np.sum(weights)
        blend = np.clip(oof_mat @ w, 1e-6, 1.0 - 1e-6)
        return float(log_loss(y_true, blend))

    init_w = np.ones(n_models) / n_models
    bounds = [(0.0, 1.0)] * n_models
    res = minimize(loss_fn, init_w, method="SLSQP", bounds=bounds, constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0})
    w_opt = res.x / np.sum(res.x)
    return w_opt


# === SNIPPET: te_leak_demo | Cột nhiễu mã hóa trên cả bảng và trong fold ===
def te_leak_demo(y: np.ndarray, n_codes: int, smoothing: float = 15.0, repeats: int = 20) -> tuple[float, float]:
    """Một cột mã ngẫu nhiên, không liên quan tới nhãn, được Target Encoding hai cách.
    Trả về OOF AUC trung bình qua `repeats` lần gieo mã: bảng mã học trên cả tập, và học trong từng fold."""
    enc = ChurnFeatureEngineer(smoothing=smoothing)
    auc_all, auc_fold = [], []
    for rep in range(repeats):
        rng = np.random.default_rng(SEED + rep)
        codes = pd.Series(rng.integers(0, n_codes, size=len(y)).astype(str))
        te_all, _, _ = enc._fit_encodings(codes, y)
        auc_all.append(roc_auc_score(y, codes.map(te_all).to_numpy()))
        in_fold = np.zeros(len(y), dtype=np.float64)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED + rep)
        for tr_idx, va_idx in skf.split(codes, y):
            te_m, _, g_mean = enc._fit_encodings(codes.iloc[tr_idx], y[tr_idx])
            in_fold[va_idx] = codes.iloc[va_idx].map(te_m).fillna(g_mean).to_numpy()
        auc_fold.append(roc_auc_score(y, in_fold))
    return float(np.mean(auc_all)), float(np.mean(auc_fold))


# === SNIPPET: main_run | Chạy toàn bộ ví dụ ===
def main() -> None:
    source = DATA_PATH if DATA_PATH.exists() else GITHUB_RAW_URL
    df = pd.read_csv(source)

    print("=== 1. TỐI ƯU BỘ NHỚ NOTEBOOK ===")
    df_opt, mem_stats = optimize_dataframe_memory(df)
    print(f"RAM DataFrame: {mem_stats['before_kb']} KB -> {mem_stats['after_kb']} KB (giảm {mem_stats['saved_pct']}%)")

    X = df.drop(columns=["churn"])
    y = df["churn"].to_numpy(dtype=np.int64)
    X_dev, X_test, y_dev, y_test = train_test_split(X, y, test_size=0.20, stratify=y, random_state=SEED)

    experiments = [
        ("E01_LogReg_Raw", lambda: build_pipeline(LogisticRegression(max_iter=1000, random_state=SEED), use_fe=False)),
        ("E02_LGBM_Raw", lambda: build_pipeline(lgb.LGBMClassifier(n_estimators=70, learning_rate=0.05, max_depth=4, num_leaves=12, min_child_samples=20, random_state=SEED, n_jobs=2, verbose=-1), use_fe=False)),
        ("E03_LogReg_FE", lambda: build_pipeline(LogisticRegression(max_iter=1000, C=0.5, random_state=SEED), use_fe=True)),
        ("E04_LGBM_FE", lambda: build_pipeline(lgb.LGBMClassifier(n_estimators=70, learning_rate=0.05, max_depth=4, num_leaves=12, min_child_samples=20, subsample=0.85, subsample_freq=1, colsample_bytree=0.85, random_state=SEED, n_jobs=2, verbose=-1), use_fe=True)),
        ("E05_XGB_FE", lambda: build_pipeline(xgb.XGBClassifier(n_estimators=70, learning_rate=0.05, max_depth=3, subsample=0.85, colsample_bytree=0.85, reg_lambda=2.0, eval_metric="logloss", random_state=SEED, n_jobs=2), use_fe=True)),
    ]

    ledger_rows = []
    oof_store: dict[str, np.ndarray] = {}
    test_store: dict[str, np.ndarray] = {}
    best_prev_auc = 0.0

    for exp_id, factory in experiments:
        oof, t_pred, auc, ll = run_oof_experiment(factory, X_dev, y_dev, X_test)
        oof_store[exp_id] = oof
        test_store[exp_id] = t_pred
        delta = auc - best_prev_auc if best_prev_auc > 0 else 0.0
        decision = "KEEP" if auc >= best_prev_auc else "REFERENCE"
        if auc > best_prev_auc:
            best_prev_auc = auc
        ledger_rows.append(
            {
                "exp_id": exp_id,
                "oof_auc": round(auc, 4),
                "oof_logloss": round(ll, 4),
                "test_auc": round(float(roc_auc_score(y_test, t_pred)), 4),
                "delta_best": round(delta, 4),
                "status": decision,
            }
        )

    print("\n=== 2. EXPERIMENT LEDGER (5-FOLD STRATIFIED OOF) ===")
    ledger_df = pd.DataFrame(ledger_rows)
    print(ledger_df.to_string(index=False))

    print("\n=== 3. ENSEMBLE BLENDING & STACKING TỪ OOF ===")
    blend_names = ["E03_LogReg_FE", "E04_LGBM_FE", "E05_XGB_FE"]
    w_opt = optimize_oof_blend_weights([oof_store[n] for n in blend_names], y_dev)
    oof_blend = sum(w * oof_store[n] for w, n in zip(w_opt, blend_names))
    test_blend = sum(w * test_store[n] for w, n in zip(w_opt, blend_names))

    # Meta-stacking sạch bằng Nested OOF trên ma trận 3 mô hình
    oof_mat = np.column_stack([oof_store[n] for n in blend_names])
    test_mat = np.column_stack([test_store[n] for n in blend_names])
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof_stack = np.zeros(len(y_dev), dtype=np.float64)
    test_stack = np.zeros(len(y_test), dtype=np.float64)
    for tr_idx, va_idx in skf.split(oof_mat, y_dev):
        meta = LogisticRegression(C=1.0, random_state=SEED).fit(oof_mat[tr_idx], y_dev[tr_idx])
        oof_stack[va_idx] = meta.predict_proba(oof_mat[va_idx])[:, 1]
        test_stack += meta.predict_proba(test_mat)[:, 1] / 5.0

    print("Trọng số blend tối ưu (LogReg_FE, LGBM_FE, XGB_FE):", [round(float(x), 4) for x in w_opt])
    print(
        f"Weighted Blend | OOF AUC={roc_auc_score(y_dev, oof_blend):.4f} | "
        f"OOF LogLoss={log_loss(y_dev, oof_blend):.4f} | Test AUC={roc_auc_score(y_test, test_blend):.4f}"
    )
    print(
        f"Meta Stacker   | OOF AUC={roc_auc_score(y_dev, oof_stack):.4f} | "
        f"OOF LogLoss={log_loss(y_dev, oof_stack):.4f} | Test AUC={roc_auc_score(y_test, test_stack):.4f}"
    )

    print("\n=== 4. CỘT NHIỄU VỚI TARGET ENCODING (AUC TRUNG BÌNH 20 LẦN GIEO) ===")
    for n_codes in (10, 40, 160, 320):
        auc_all, auc_fold = te_leak_demo(y_dev, n_codes)
        print(f"{len(y_dev) / n_codes:.0f} dòng/mã: cả bảng {auc_all:.3f}, trong fold {auc_fold:.3f}")


if __name__ == "__main__":
    main()
