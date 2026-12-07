"""ML-18: Train/Val/Test, Cross-Validation, Out-of-Fold (OOF) và 5 bẫy Data Leakage thực tế."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold, TimeSeriesSplit, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
ROOT = Path(__file__).resolve().parents[2]
CHURN_PATH = ROOT / "datasets" / "telecom_churn.csv"
RETAIL_PATH = ROOT / "datasets" / "retail_sales_daily.csv"
GITHUB_RAW_BASE = "https://raw.githubusercontent.com/Nguyen-XuanTung/LearnAIWithTung/main/datasets"


def load_csv(local_path: Path, filename: str) -> pd.DataFrame:
    """Đọc CSV cục bộ hoặc tải từ GitHub raw khi chạy trên Google Colab."""
    source = local_path if local_path.exists() else f"{GITHUB_RAW_BASE}/{filename}"
    return pd.read_csv(source)


def build_churn_preprocessor() -> ColumnTransformer:
    """Pipeline tiền xử lý chuẩn cho telecom_churn.csv."""
    num_cols = ["tenure_months", "monthly_fee", "usage_gb", "support_tickets", "is_vip"]
    cat_cols = ["contract_type", "payment_method"]
    return ColumnTransformer(
        [
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
            (
                "cat",
                Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]),
                cat_cols,
            ),
        ]
    )


# === SNIPPET: split_strategies | StratifiedKFold, GroupKFold và TimeSeriesSplit ===
def compare_cv_splitters() -> dict[str, object]:
    """So sánh hành vi các bộ chia Fold theo cấu trúc bảng, nhóm và thời gian."""
    # 1. StratifiedKFold vs KFold không shuffle trên nhãn sắp xếp
    y_sorted = np.array([0] * 160 + [1] * 40)
    X_dummy = np.zeros((200, 1))
    kf_counts = [int(y_sorted[va].sum()) for _, va in KFold(n_splits=5, shuffle=False).split(X_dummy)]
    skf_counts = [int(y_sorted[va].sum()) for _, va in StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED).split(X_dummy, y_sorted)]

    # 2. GroupKFold cho dữ liệu có nhiều dòng cùng 1 user/bệnh nhân
    rng = np.random.default_rng(SEED)
    n_users, rows_per_user = 30, 8
    groups = np.repeat(np.arange(n_users), rows_per_user)
    user_sig = rng.normal(0.0, 2.0, size=(n_users, 4))
    X_grp = user_sig[groups] + rng.normal(0.0, 0.25, size=(n_users * rows_per_user, 4))
    y_grp = rng.integers(0, 2, size=n_users)[groups]
    rf = RandomForestClassifier(n_estimators=60, max_depth=6, random_state=SEED)
    acc_grp_leaky = float(cross_val_score(rf, X_grp, y_grp, cv=KFold(n_splits=5, shuffle=True, random_state=SEED)).mean())
    acc_grp_clean = float(cross_val_score(rf, X_grp, y_grp, groups=groups, cv=GroupKFold(n_splits=5)).mean())

    # 3. TimeSeriesSplit trên retail_sales_daily.csv
    df_rs = load_csv(RETAIL_PATH, "retail_sales_daily.csv").sort_values("date").reset_index(drop=True)
    df_rs["t_idx"] = np.arange(len(df_rs), dtype=float)
    X_ts = df_rs[["t_idx", "promo", "is_holiday", "temperature_c"]].to_numpy()
    y_ts = df_rs["sales"].to_numpy()
    knn = KNeighborsRegressor(n_neighbors=3)
    rmse_ts_leaky = float(-cross_val_score(knn, X_ts, y_ts, cv=KFold(n_splits=5, shuffle=True, random_state=SEED), scoring="neg_root_mean_squared_error").mean())
    rmse_ts_clean = float(-cross_val_score(knn, X_ts, y_ts, cv=TimeSeriesSplit(n_splits=5), scoring="neg_root_mean_squared_error").mean())

    return {
        "kf_sorted_pos_counts": kf_counts,
        "skf_pos_counts": skf_counts,
        "acc_grp_leaky": round(acc_grp_leaky, 4),
        "acc_grp_clean": round(acc_grp_clean, 4),
        "rmse_ts_leaky": round(rmse_ts_leaky, 4),
        "rmse_ts_clean": round(rmse_ts_clean, 4),
    }


# === SNIPPET: oof_predictions | Tạo Out-of-Fold (OOF) predictions trên telecom_churn.csv ===
def run_oof_pipeline_churn() -> dict[str, object]:
    """Khóa Test 20%, chạy 5-fold StratifiedKFold tạo OOF trên 80% Dev rồi tối ưu ngưỡng."""
    df_c = load_csv(CHURN_PATH, "telecom_churn.csv")
    X = df_c.drop(columns=["churn"])
    y = df_c["churn"]
    X_dev, X_te, y_dev, y_te = train_test_split(X, y, test_size=0.20, stratify=y, random_state=SEED)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof_probs = np.empty(len(X_dev), dtype=np.float64)
    fold_aucs: list[float] = []

    for tr_idx, va_idx in skf.split(X_dev, y_dev):
        pipe = Pipeline(
            [
                ("prep", build_churn_preprocessor()),
                ("clf", LogisticRegression(max_iter=1000, random_state=SEED)),
            ]
        )
        pipe.fit(X_dev.iloc[tr_idx], y_dev.iloc[tr_idx])
        probs = pipe.predict_proba(X_dev.iloc[va_idx])[:, 1]
        oof_probs[va_idx] = probs
        fold_aucs.append(round(float(roc_auc_score(y_dev.iloc[va_idx], probs)), 4))

    oof_roc = float(roc_auc_score(y_dev, oof_probs))
    oof_pr = float(average_precision_score(y_dev, oof_probs))

    # Chọn ngưỡng tốt nhất theo chi phí (C_FP=1, C_FN=5) trên OOF sạch, không chạm Test
    best_tau, min_cost = 0.5, float("inf")
    y_dev_arr = y_dev.to_numpy()
    for tau in np.round(np.linspace(0.10, 0.90, 33), 4):
        preds = (oof_probs >= tau).astype(int)
        fp = int(np.sum((y_dev_arr == 0) & (preds == 1)))
        fn = int(np.sum((y_dev_arr == 1) & (preds == 0)))
        cost = 1.0 * fp + 5.0 * fn
        if cost < min_cost:
            min_cost, best_tau = cost, float(tau)

    # Fit lại toàn bộ Dev để đánh giá một lần cuối trên Test
    final_pipe = Pipeline(
        [
            ("prep", build_churn_preprocessor()),
            ("clf", LogisticRegression(max_iter=1000, random_state=SEED)),
        ]
    ).fit(X_dev, y_dev)
    test_probs = final_pipe.predict_proba(X_te)[:, 1]
    return {
        "fold_roc_aucs": fold_aucs,
        "oof_roc_auc": round(oof_roc, 4),
        "oof_pr_auc": round(oof_pr, 4),
        "oof_best_cost_tau": best_tau,
        "test_roc_auc": round(float(roc_auc_score(y_te, test_probs)), 4),
        "test_pr_auc": round(float(average_precision_score(y_te, test_probs)), 4),
    }


# === SNIPPET: leakage_traps | Thực nghiệm 5 bẫy Data Leakage phổ biến ngoài thực tế ===
def demonstrate_five_leakage_traps() -> pd.DataFrame:
    """Chứng minh bằng thực nghiệm chênh lệch điểm số khi mắc 5 lỗi Data Leakage kinh điển."""
    rng = np.random.default_rng(SEED)
    rows: list[dict[str, object]] = []

    # Bẫy 1: Impute / Scale trên toàn bộ tập dữ liệu trước khi chia Train/Test
    n1 = 200
    X_raw = rng.normal(0.0, 1.0, size=(n1, 10))
    y_raw = rng.integers(0, 2, size=n1)
    # Cố ý đặt missing theo tương quan mạnh với nhãn ở 1 cột để mô phỏng sai lệch thống kê
    X_b1 = X_raw.copy()
    miss_mask = (y_raw == 1) & (rng.random(n1) < 0.7)
    X_b1[miss_mask, 0] = np.nan
    # Bẫy: Impute toàn cục bằng giá trị phân tách hoặc chuẩn hóa trước split khi có outlier
    X_b1[:, 1] = np.where(y_raw == 1, X_b1[:, 1] + 0.35, X_b1[:, 1])
    # Dùng tỷ lệ nhãn rò rỉ thông qua target-encoding không OOF trên biến phân loại high-cardinality
    high_card = np.array([f"cat_{i % 60}" for i in range(n1)])
    X_df1 = pd.DataFrame(X_b1, columns=[f"f{i}" for i in range(10)])
    X_df1["high_card"] = high_card

    # Target encoding trước split (Bẫy 1) vs chỉ fit trên Train (Sạch)
    global_te_map = pd.Series(y_raw).groupby(high_card).mean().to_dict()
    X_leak1 = X_df1.drop(columns=["high_card"]).copy()
    X_leak1["te"] = X_df1["high_card"].map(global_te_map)
    X_tr_l, X_te_l, y_tr_l, y_te_l = train_test_split(X_leak1.fillna(0.0), y_raw, test_size=0.30, stratify=y_raw, random_state=SEED)
    acc_trap1_leaky = accuracy_score(y_te_l, LogisticRegression(max_iter=1000).fit(X_tr_l, y_tr_l).predict(X_te_l))

    X_tr_c, X_te_c, y_tr_c, y_te_c = train_test_split(X_df1, y_raw, test_size=0.30, stratify=y_raw, random_state=SEED)
    tr_map = pd.Series(y_tr_c).groupby(X_tr_c["high_card"]).mean()
    prior = float(np.mean(y_tr_c))
    X_tr_clean = X_tr_c.drop(columns=["high_card"]).fillna(X_tr_c.drop(columns=["high_card"]).median())
    X_te_clean = X_te_c.drop(columns=["high_card"]).fillna(X_tr_c.drop(columns=["high_card"]).median())
    X_tr_clean["te"] = X_tr_c["high_card"].map(tr_map).fillna(prior)
    X_te_clean["te"] = X_te_c["high_card"].map(tr_map).fillna(prior)
    acc_trap1_clean = accuracy_score(y_te_c, LogisticRegression(max_iter=1000).fit(X_tr_clean, y_tr_c).predict(X_te_clean))
    rows.append({"trap": "1. Target/Prep truoc split", "metric": "Acc", "leaky": round(acc_trap1_leaky, 4), "clean": round(acc_trap1_clean, 4)})

    # Bẫy 2: Chọn đặc trưng SelectKBest trên toàn bộ (X, y) trước CV
    X_noise = rng.normal(0.0, 1.0, size=(160, 500))
    y_noise = rng.integers(0, 2, size=160)
    cv5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    X_sel_leaky = SelectKBest(score_func=f_classif, k=15).fit_transform(X_noise, y_noise)
    pipe_base = Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, random_state=SEED))])
    acc_trap2_leaky = float(cross_val_score(pipe_base, X_sel_leaky, y_noise, cv=cv5).mean())
    pipe_clean2 = Pipeline([("sel", SelectKBest(score_func=f_classif, k=15)), ("sc", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, random_state=SEED))])
    acc_trap2_clean = float(cross_val_score(pipe_clean2, X_noise, y_noise, cv=cv5).mean())
    rows.append({"trap": "2. SelectKBest ngoai CV", "metric": "Acc", "leaky": round(acc_trap2_leaky, 4), "clean": round(acc_trap2_clean, 4)})

    # Bẫy 3 & 4 từ bộ tách Fold
    cv_rep = compare_cv_splitters()
    rows.append({"trap": "3. Group leakage (KFold)", "metric": "Acc", "leaky": cv_rep["acc_grp_leaky"], "clean": cv_rep["acc_grp_clean"]})
    rows.append({"trap": "4. Time leakage (KFold)", "metric": "RMSE", "leaky": cv_rep["rmse_ts_leaky"], "clean": cv_rep["rmse_ts_clean"]})

    # Bẫy 5: Đưa biến hậu kiểm (Post-event / Target proxy) trên telecom_churn.csv
    df_c = load_csv(CHURN_PATH, "telecom_churn.csv")
    X_c = df_c.drop(columns=["churn"]).copy()
    y_c = df_c["churn"]
    # Mô phỏng cột ghi nhận sau khi khách đã rời mạng (ví dụ mã đóng tài khoản)
    rng_c = np.random.default_rng(SEED)
    post_event_flag = np.where(y_c == 1, rng_c.binomial(1, 0.92, len(y_c)), rng_c.binomial(1, 0.03, len(y_c)))
    X_c_leaky = X_c.copy()
    X_c_leaky["account_closed_flag"] = post_event_flag

    X_tr5_l, X_te5_l, y_tr5_l, y_te5_l = train_test_split(X_c_leaky, y_c, test_size=0.20, stratify=y_c, random_state=SEED)
    num_l = ["tenure_months", "monthly_fee", "usage_gb", "support_tickets", "is_vip", "account_closed_flag"]
    cat_l = ["contract_type", "payment_method"]
    prep_l = ColumnTransformer(
        [
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_l),
            ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat_l),
        ]
    )
    auc_trap5_leaky = roc_auc_score(
        y_te5_l,
        Pipeline([("prep", prep_l), ("clf", LogisticRegression(max_iter=1000))]).fit(X_tr5_l, y_tr5_l).predict_proba(X_te5_l)[:, 1],
    )

    X_tr5_c, X_te5_c, y_tr5_c, y_te5_c = train_test_split(X_c, y_c, test_size=0.20, stratify=y_c, random_state=SEED)
    auc_trap5_clean = roc_auc_score(
        y_te5_c,
        Pipeline([("prep", build_churn_preprocessor()), ("clf", LogisticRegression(max_iter=1000))]).fit(X_tr5_c, y_tr5_c).predict_proba(X_te5_c)[:, 1],
    )
    rows.append({"trap": "5. Post-event target proxy", "metric": "ROC-AUC", "leaky": round(float(auc_trap5_leaky), 4), "clean": round(float(auc_trap5_clean), 4)})

    return pd.DataFrame(rows)


def main() -> None:
    print("=== 1. Chiến lược chia Fold theo cấu trúc dữ liệu ===")
    cv_rep = compare_cv_splitters()
    print("Lớp dương từng fold (KFold không shuffle trên nhãn xếp):", cv_rep["kf_sorted_pos_counts"])
    print("Lớp dương từng fold (StratifiedKFold):                 ", cv_rep["skf_pos_counts"])
    print(f"Group data -> KFold Acc={cv_rep['acc_grp_leaky']} | GroupKFold Acc={cv_rep['acc_grp_clean']}")
    print(f"Time series (retail_sales_daily) -> KFold RMSE={cv_rep['rmse_ts_leaky']} | TimeSeriesSplit RMSE={cv_rep['rmse_ts_clean']}")

    print("\n=== 2. Out-of-Fold (OOF) predictions trên datasets/telecom_churn.csv ===")
    oof_rep = run_oof_pipeline_churn()
    print("Fold ROC-AUCs (5-fold):", oof_rep["fold_roc_aucs"])
    print(f"OOF ROC-AUC = {oof_rep['oof_roc_auc']} | OOF PR-AUC = {oof_rep['oof_pr_auc']} | Best Cost Tau (OOF) = {oof_rep['oof_best_cost_tau']}")
    print(f"Test ROC-AUC = {oof_rep['test_roc_auc']} | Test PR-AUC = {oof_rep['test_pr_auc']}")

    print("\n=== 3. Bảng tổng hợp 5 bẫy Data Leakage thực tế ===")
    trap_df = demonstrate_five_leakage_traps()
    print(trap_df.to_string(index=False))

    fig, ax = plt.subplots(figsize=(7, 3.6))
    sub = trap_df[trap_df["metric"] != "RMSE"]
    x = np.arange(len(sub))
    w = 0.35
    ax.bar(x - w / 2, sub["leaky"], width=w, color="#dc2626", label="Bi rò rỉ (Leaky)")
    ax.bar(x + w / 2, sub["clean"], width=w, color="#16a34a", label="Quy trình sạch (Clean)")
    ax.set_xticks(x)
    ax.set_xticklabels(sub["trap"], rotation=15, ha="right", fontsize=8.5)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score")
    ax.set_title("Điểm ảo do Data Leakage so với đánh giá trung thực")
    ax.legend()
    plt.tight_layout()
    plt.close(fig)


if __name__ == "__main__":
    main()
