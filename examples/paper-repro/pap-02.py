"""PAP-02: Phân tích Ablation Study, Baseline công bằng và Limitations."""

from __future__ import annotations

import os
import time
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import VotingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
DATA_PATH = Path(__file__).resolve().parents[2] / "datasets" / "telecom_churn.csv"
GITHUB_RAW_URL = "https://raw.githubusercontent.com/Nguyen-XuanTung/LearnAIWithTung/main/datasets/telecom_churn.csv"


class DomainFeatureAdder(BaseEstimator, TransformerMixin):
    """Thêm đặc trưng tỷ lệ và OOF Target Encoding có kiểm soát cho thí nghiệm Ablation."""

    def __init__(self, use_ratios: bool = True, use_te: bool = True, smoothing: float = 15.0) -> None:
        self.use_ratios = use_ratios
        self.use_te = use_te
        self.smoothing = smoothing

    def _add_ratios(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        med = self.usage_med_ if hasattr(self, "usage_med_") else float(out["usage_gb"].median())
        usage = out["usage_gb"].fillna(med)
        if self.use_ratios:
            out["fee_per_gb"] = out["monthly_fee"] / (usage + 1.0)
            out["tickets_per_month"] = out["support_tickets"] / (out["tenure_months"] + 1.0)
        return out

    def fit(self, X: pd.DataFrame, y: np.ndarray | pd.Series) -> "DomainFeatureAdder":
        self.usage_med_ = float(X["usage_gb"].median())
        y_arr = np.asarray(y, dtype=np.float64)
        self.global_mean_ = float(np.mean(y_arr))
        tmp = pd.DataFrame({"cat": X["contract_type"].astype(str), "y": y_arr})
        st = tmp.groupby("cat")["y"].agg(["count", "sum"])
        self.te_map_ = ((st["sum"] + self.smoothing * self.global_mean_) / (st["count"] + self.smoothing)).to_dict()
        return self

    def fit_transform(self, X: pd.DataFrame, y: np.ndarray | pd.Series | None = None) -> pd.DataFrame:
        self.usage_med_ = float(X["usage_gb"].median())
        out = self._add_ratios(X)
        y_arr = np.asarray(y, dtype=np.float64)
        if self.use_te:
            oof_te = np.zeros(len(out), dtype=np.float64)
            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
            cats = out["contract_type"].astype(str).to_numpy()
            for tr, va in skf.split(out, y_arr):
                g = float(np.mean(y_arr[tr]))
                st = pd.DataFrame({"c": cats[tr], "y": y_arr[tr]}).groupby("c")["y"].agg(["count", "sum"])
                m = ((st["sum"] + self.smoothing * g) / (st["count"] + self.smoothing)).to_dict()
                oof_te[va] = pd.Series(cats[va]).map(m).fillna(g).to_numpy()
            out["contract_te"] = oof_te
        self.fit(X, y_arr)
        return out

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = self._add_ratios(X)
        if self.use_te:
            out["contract_te"] = out["contract_type"].astype(str).map(self.te_map_).fillna(self.global_mean_)
        return out


def build_ablation_pipeline(estimator, use_ratios: bool = True, use_te: bool = True) -> Pipeline:
    num_cols = ["tenure_months", "monthly_fee", "usage_gb", "support_tickets", "is_vip"]
    if use_ratios:
        num_cols = num_cols + ["fee_per_gb", "tickets_per_month"]
    if use_te:
        num_cols = num_cols + ["contract_te"]
    cat_cols = ["contract_type", "payment_method"]

    prep = ColumnTransformer(
        [
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
            ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat_cols),
        ]
    )
    return Pipeline([("fe", DomainFeatureAdder(use_ratios=use_ratios, use_te=use_te)), ("prep", prep), ("model", estimator)])


def make_proposed_hybrid():
    """Mô hình đề xuất kết hợp LogReg + LightGBM nhẹ (Voting soft)."""
    lr = LogisticRegression(C=0.5, max_iter=1000, random_state=SEED)
    lgbm = lgb.LGBMClassifier(
        n_estimators=70, max_depth=4, num_leaves=12, learning_rate=0.05,
        min_child_samples=20, random_state=SEED, n_jobs=2, verbose=-1
    )
    return VotingClassifier(estimators=[("lr", lr), ("lgbm", lgbm)], voting="soft", weights=[0.7, 0.3])


def fold_aucs_and_oof(factory, X: pd.DataFrame, y: np.ndarray) -> tuple[list[float], np.ndarray]:
    """AUC của từng fold (cùng 5 fold cho mọi biến thể) và xác suất out-of-fold."""
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof = np.zeros(len(X), dtype=np.float64)
    aucs = []
    for tr, va in skf.split(X, y):
        m = factory().fit(X.iloc[tr], y[tr])
        oof[va] = m.predict_proba(X.iloc[va])[:, 1]
        aucs.append(float(roc_auc_score(y[va], oof[va])))
    return aucs, oof


# === SNIPPET: unfair_vs_fair_baseline | Chứng minh Baseline được tune công bằng thu hẹp khoảng cách ảo ===
def compare_unfair_vs_fair_baseline(X: pd.DataFrame, y: np.ndarray) -> pd.DataFrame:
    """So sánh khoảng cách khi dùng baseline yếu (under-tuned) so với baseline tune công bằng."""
    configs = [
        ("Weak_Baseline (LogReg C=0.002)", lambda: build_ablation_pipeline(LogisticRegression(C=0.002, max_iter=1000, random_state=SEED), False, False)),
        ("Fair_Tuned_Baseline (LogReg C=0.5)", lambda: build_ablation_pipeline(LogisticRegression(C=0.5, max_iter=1000, random_state=SEED), False, False)),
        ("Proposed_Complex (FE+TE+Hybrid)", lambda: build_ablation_pipeline(make_proposed_hybrid(), True, True)),
    ]

    rows = []
    for name, factory in configs:
        fold_aucs, _ = fold_aucs_and_oof(factory, X, y)
        rows.append(
            {
                "variant": name,
                "cv_auc_mean": round(float(np.mean(fold_aucs)), 4),
                "cv_auc_std": round(float(np.std(fold_aucs)), 4),
            }
        )
    df_res = pd.DataFrame(rows)
    prop_auc = float(df_res.loc[df_res["variant"].str.startswith("Proposed"), "cv_auc_mean"].iloc[0])
    df_res["claimed_gap_vs_this"] = (prop_auc - df_res["cv_auc_mean"]).round(4)
    return df_res


# === SNIPPET: ablation_study_runner | Chạy Ablation Study có kiểm soát từng thành phần ===
def run_ablation_study(X: pd.DataFrame, y: np.ndarray) -> tuple[pd.DataFrame, np.ndarray, dict[str, list[float]], dict[str, float]]:
    """Đo đóng góp biên (delta) của từng thành phần trong Ablation Study trên cùng 5 fold.
    Trả về bảng, xác suất OOF của bản đầy đủ, AUC từng fold và thời gian chạy (đổi theo máy, không in trong bảng)."""
    variants = [
        ("Full_Proposed (FE+TE+Hybrid)", lambda: build_ablation_pipeline(make_proposed_hybrid(), True, True)),
        ("w/o_Domain_Ratios", lambda: build_ablation_pipeline(make_proposed_hybrid(), False, True)),
        ("w/o_OOF_TE", lambda: build_ablation_pipeline(make_proposed_hybrid(), True, False)),
        ("w/o_LGBM_Branch (Only LogReg+FE)", lambda: build_ablation_pipeline(LogisticRegression(C=0.5, max_iter=1000, random_state=SEED), True, True)),
        ("Fair_Tuned_Baseline (Raw LogReg)", lambda: build_ablation_pipeline(LogisticRegression(C=0.5, max_iter=1000, random_state=SEED), False, False)),
    ]

    rows = []
    full_oof = np.zeros(len(X), dtype=np.float64)
    full_auc = 0.0
    per_fold: dict[str, list[float]] = {}
    times_ms: dict[str, float] = {}
    for idx, (name, factory) in enumerate(variants):
        t0 = time.perf_counter()
        fold_aucs, oof = fold_aucs_and_oof(factory, X, y)
        times_ms[name] = round((time.perf_counter() - t0) * 1000.0, 1)
        per_fold[name] = fold_aucs
        mean_auc = float(np.mean(fold_aucs))
        if idx == 0:
            full_auc = mean_auc
            full_oof = oof
        rows.append(
            {
                "ablation_row": name,
                "cv_auc_mean": round(mean_auc, 4),
                "cv_auc_std": round(float(np.std(fold_aucs)), 4),
                "oof_logloss": round(float(log_loss(y, oof)), 4),
                "delta_vs_full": round(mean_auc - full_auc, 4),
            }
        )
    return pd.DataFrame(rows), full_oof, per_fold, times_ms


# === SNIPPET: paired_fold_check | So hai biến thể trên cùng từng fold thay vì so hai trung bình ===
def paired_fold_check(a_aucs: list[float], b_aucs: list[float]) -> dict[str, object]:
    """Hiệu AUC từng fold (a - b). Các fold khó dễ khác nhau làm cả hai cùng lên xuống,
    nên std của hiệu nhỏ hơn nhiều so với std của từng mô hình."""
    diff = np.asarray(a_aucs) - np.asarray(b_aucs)
    return {
        "diff_per_fold": [round(float(d), 4) for d in diff],
        "a_wins": int((diff > 0).sum()),
        "mean_diff": round(float(diff.mean()), 4),
        "std_diff": round(float(diff.std()), 4),
        "std_a": round(float(np.std(a_aucs)), 4),
    }


# === SNIPPET: limitations_slice_audit | Phát hiện Limitations theo phân khúc con và độ trễ ===
def audit_subgroup_limitations(X: pd.DataFrame, y: np.ndarray, oof_probs: np.ndarray) -> pd.DataFrame:
    """Đánh giá hiệu năng theo từng phân khúc hợp đồng để chỉ ra giới hạn thực tế."""
    work = X.copy()
    work["y"] = y
    work["prob"] = oof_probs
    rows = []
    for ctype, grp in work.groupby("contract_type"):
        rows.append(
            {
                "contract_type": ctype,
                "n_samples": len(grp),
                "churn_rate": round(float(grp["y"].mean()), 4),
                "subgroup_auc": round(float(roc_auc_score(grp["y"], grp["prob"])), 4),
                "subgroup_logloss": round(float(log_loss(grp["y"], grp["prob"])), 4),
                # Đoán hằng số bằng tỉ lệ rời mạng của chính nhóm: mốc để biết LogLoss thấp là nhờ mô hình hay nhờ tỉ lệ nền.
                "logloss_base_rate": round(float(log_loss(grp["y"], np.full(len(grp), grp["y"].mean()))), 4),
            }
        )
    return pd.DataFrame(rows)


# === SNIPPET: main_run | Chạy toàn bộ ví dụ ===
def main() -> None:
    src = DATA_PATH if DATA_PATH.exists() else GITHUB_RAW_URL
    df = pd.read_csv(src)
    X = df.drop(columns=["churn"])
    y = df["churn"].to_numpy(dtype=np.int64)

    print("=== 1. ĐỐI CHỨNG BASELINE YẾU VS BASELINE TUNE CÔNG BẰNG ===")
    print(compare_unfair_vs_fair_baseline(X, y).to_string(index=False))

    print("\n=== 2. BẢNG ABLATION STUDY (5-FOLD STRATIFIED CV) ===")
    abl_df, full_oof, per_fold, times_ms = run_ablation_study(X, y)
    print(abl_df.to_string(index=False))
    print("Thời gian CV (ms, đổi theo máy): " + ", ".join(f"{k.split(' ')[0]} {v}" for k, v in times_ms.items()))

    print("\n=== 2b. SO TỪNG FOLD: BASELINE CHỈNH ĐÚNG TRỪ BẢN ĐẦY ĐỦ ===")
    base, full = per_fold["Fair_Tuned_Baseline (Raw LogReg)"], per_fold["Full_Proposed (FE+TE+Hybrid)"]
    print(f"AUC từng fold, baseline: {[round(v, 4) for v in base]}")
    print(f"AUC từng fold, đầy đủ:   {[round(v, 4) for v in full]}")
    check = paired_fold_check(base, full)
    print(f"Hiệu từng fold: {check['diff_per_fold']} | baseline hơn ở {check['a_wins']}/5 fold")
    print(f"Hiệu trung bình {check['mean_diff']}, std của hiệu {check['std_diff']}, std AUC của baseline {check['std_a']}")

    print("\n=== 3. PHÂN TÍCH LIMITATIONS THEO PHÂN KHÚC HỢP ĐỒNG ===")
    print(audit_subgroup_limitations(X, y, full_oof).to_string(index=False))


if __name__ == "__main__":
    main()
