"""ML-26: Dự án Machine Learning hoàn chỉnh - Phát hiện gian lận thẻ tín dụng."""

from __future__ import annotations

import os

os.environ.setdefault("MPLBACKEND", "Agg")

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

optuna.logging.set_verbosity(optuna.logging.WARNING)

SEED = 42
COST_FN = 200.0
COST_FP = 10.0


# === SNIPPET: synthetic_fraud_data | Sinh dữ liệu giao dịch thẻ tín dụng mất cân bằng (~1.5% gian lận) ===
def generate_fraud_transactions(
    n_samples: int = 5000,
    seed: int = SEED,
) -> pd.DataFrame:
    """Sinh tập dữ liệu giao dịch tổng hợp với tỷ lệ gian lận khoảng 1.5%."""
    rng = np.random.default_rng(seed)

    user_avg_amount = np.exp(rng.normal(loc=3.7, scale=0.55, size=n_samples))
    amount_multiplier = np.exp(rng.normal(loc=-0.1, scale=0.65, size=n_samples))
    amount = np.clip(user_avg_amount * amount_multiplier, 1.5, 5000.0)

    hour = rng.integers(0, 24, size=n_samples)
    tx_count_1h = rng.poisson(lam=1.0, size=n_samples)
    is_international = rng.binomial(1, 0.14, size=n_samples)
    card_age_months = rng.integers(1, 96, size=n_samples)
    distance_from_home_km = np.clip(np.exp(rng.normal(loc=1.8, scale=1.35, size=n_samples)), 0.1, 3000.0)

    merchants = np.array(["grocery", "dining", "utilities", "travel", "electronics", "gaming"])
    merchant_probs = [0.30, 0.24, 0.14, 0.12, 0.12, 0.08]
    merchant_category = rng.choice(merchants, size=n_samples, p=merchant_probs)

    channels = np.array(["pos", "online", "mobile_app"])
    channel = rng.choice(channels, size=n_samples, p=[0.48, 0.34, 0.18])

    v1_anom = rng.normal(0.0, 1.0, size=n_samples)
    v2_anom = rng.normal(0.0, 1.0, size=n_samples)

    # Kết hợp tín hiệu tuyến tính và các cụm tương tác phi tuyến đặc trưng cho gian lận
    ratio = amount / (user_avg_amount + 1e-6)
    is_night = ((hour >= 0) & (hour <= 5)).astype(np.float64)
    risky_merchant = np.isin(merchant_category, ["electronics", "gaming", "travel"]).astype(np.float64)
    is_online = (channel == "online").astype(np.float64)

    logit = (
        -6.95
        + 0.42 * np.log1p(ratio)
        + 0.32 * tx_count_1h
        + 0.65 * is_international
        + 0.60 * is_night
        + 0.80 * risky_merchant
        + 0.40 * is_online
        - 0.015 * card_age_months
        + 0.22 * np.log1p(distance_from_home_km)
        # Các mẫu gian lận phi tuyến rõ rệt (tốc độ cao + quốc tế, chi tiêu vọt ban đêm, vùng dị thường v1-v2)
        + 4.70 * ((tx_count_1h >= 3) & (is_international == 1)).astype(np.float64)
        + 4.50 * ((ratio >= 2.6) & (is_night == 1) & (is_online == 1)).astype(np.float64)
        + 5.20 * ((v1_anom > 1.15) & (v2_anom < -1.10)).astype(np.float64)
        + 3.90 * ((risky_merchant == 1) & (distance_from_home_km > 120.0) & (ratio >= 1.8)).astype(np.float64)
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    is_fraud = rng.binomial(1, prob)

    return pd.DataFrame(
        {
            "amount": np.round(amount, 2),
            "user_avg_amount": np.round(user_avg_amount, 2),
            "hour": hour,
            "tx_count_1h": tx_count_1h,
            "is_international": is_international,
            "card_age_months": card_age_months,
            "distance_from_home_km": np.round(distance_from_home_km, 2),
            "merchant_category": merchant_category,
            "channel": channel,
            "v1_anom": np.round(v1_anom, 4),
            "v2_anom": np.round(v2_anom, 4),
            "is_fraud": is_fraud,
        }
    )


def verify_hand_worked_example() -> None:
    """Kiểm chứng ví dụ tính tay về feature engineering, target encoding và chi phí ngưỡng."""
    print("=== 1. KIỂM CHỨNG VÍ DỤ TÍNH BẰNG TAY ===")
    val_amount = 999.0
    val_user_avg = 125.0
    log_amount = float(np.log1p(val_amount))
    amount_ratio = float(val_amount / val_user_avg)

    # Trong train fold: 3 giao dịch nhóm 'electronics' với nhãn [1, 0, 0], tỷ lệ nền = 0.015, m = 10
    n_c, s_c = 3, 1.0
    global_prior, m_smooth = 0.015, 10.0
    te_electronics = (s_c + m_smooth * global_prior) / (n_c + m_smooth)
    print(
        f"Hand FE & TE: log_amount={log_amount:.4f}, amount_ratio={amount_ratio:.4f}, "
        f"TE(electronics)={te_electronics:.4f}"
    )

    no_model_cost = 2 * COST_FN
    for name, tp, fn, fp in [("tau_1=0.50", 1, 1, 1), ("tau_2=0.25", 2, 0, 5)]:
        prec = tp / (tp + fp)
        rec = tp / (tp + fn)
        f1 = 2 * prec * rec / (prec + rec)
        f2 = 5 * prec * rec / (4 * prec + rec)
        cost = fn * COST_FN + fp * COST_FP
        savings = no_model_cost - cost
        print(
            f"Hand {name}: Prec={prec:.4f}, Rec={rec:.4f}, F1={f1:.4f}, "
            f"F2={f2:.4f}, Cost=${cost:.0f}, Savings=${savings:.0f}"
        )


def run_eda_summary(df: pd.DataFrame) -> None:
    """In tóm tắt EDA về phân phối mất cân bằng và tín hiệu rủi ro."""
    print("\n=== 2. KHÁM PHÁ DỮ LIỆU (EDA) ===")
    n_total = len(df)
    n_fraud = int(df["is_fraud"].sum())
    fraud_rate = n_fraud / n_total
    print(f"Tổng giao dịch: {n_total} | Gian lận: {n_fraud} ({fraud_rate:.2%})")
    print(
        f"Amount trung vị - Hợp lệ: ${df.loc[df['is_fraud'] == 0, 'amount'].median():.2f} | "
        f"Gian lận: ${df.loc[df['is_fraud'] == 1, 'amount'].median():.2f}"
    )
    print(
        f"Tỷ lệ quốc tế - Hợp lệ: {df.loc[df['is_fraud'] == 0, 'is_international'].mean():.2%} | "
        f"Gian lận: {df.loc[df['is_fraud'] == 1, 'is_international'].mean():.2%}"
    )
    cat_rates = df.groupby("merchant_category")["is_fraud"].mean().sort_values(ascending=False)
    top_cats = ", ".join(f"{k}={v:.2%}" for k, v in cat_rates.items())
    print(f"Tỷ lệ gian lận theo danh mục: {top_cats}")


# === SNIPPET: domain_feature_engineering | Tạo đặc trưng miền tài chính và Target Encoding an toàn theo fold ===
class FraudFeatureEngineer(BaseEstimator, TransformerMixin):
    """Tạo đặc trưng hành vi giao dịch và Smoothed Target Encoding an toàn theo fold (kèm OOF nội bộ)."""

    def __init__(self, smoothing: float = 10.0, n_splits: int = 5, random_state: int = SEED) -> None:
        self.smoothing = smoothing
        self.n_splits = n_splits
        self.random_state = random_state

    def _compute_te_map(self, cats: pd.Series | np.ndarray, y_arr: np.ndarray) -> tuple[dict[object, float], float]:
        global_mean = float(np.mean(y_arr))
        df_tmp = pd.DataFrame({"cat": np.asarray(cats), "y": y_arr})
        stats = df_tmp.groupby("cat")["y"].agg(["count", "sum"])
        # Làm mịn Bayesian để nhóm ít mẫu kéo về tỷ lệ nền toàn tập train
        te = (stats["sum"] + self.smoothing * global_mean) / (stats["count"] + self.smoothing)
        return te.to_dict(), global_mean

    def fit(self, X: pd.DataFrame, y: np.ndarray | pd.Series) -> "FraudFeatureEngineer":
        y_arr = np.asarray(y, dtype=np.float64)
        self.merchant_te_map_, self.global_mean_ = self._compute_te_map(X["merchant_category"].values, y_arr)
        return self

    def _add_stateless_features(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        out["log_amount"] = np.log1p(out["amount"])
        out["amount_ratio"] = out["amount"] / (out["user_avg_amount"] + 1e-6)
        out["log_distance"] = np.log1p(out["distance_from_home_km"])
        out["is_night"] = ((out["hour"] >= 0) & (out["hour"] <= 5)).astype(np.int64)
        out["high_velocity_intl"] = ((out["tx_count_1h"] >= 3) & (out["is_international"] == 1)).astype(np.int64)
        out["night_online_ratio"] = (
            (out["amount_ratio"] >= 2.8) & (out["is_night"] == 1) & (out["channel"] == "online")
        ).astype(np.int64)
        return out

    def fit_transform(self, X: pd.DataFrame, y: np.ndarray | pd.Series | None = None) -> pd.DataFrame:
        if y is None:
            raise ValueError("FraudFeatureEngineer.fit_transform yêu cầu truyền nhãn y.")
        y_arr = np.asarray(y, dtype=np.float64)
        out = self._add_stateless_features(X)

        # Tính OOF Target Encoding nội bộ (K=n_splits) trên tập huấn luyện để không rò rỉ nhãn của chính mẫu đó
        oof_te = np.empty(len(X), dtype=np.float64)
        skf = StratifiedKFold(n_splits=self.n_splits, shuffle=True, random_state=self.random_state)
        cats = X["merchant_category"].values
        for tr_idx, val_idx in skf.split(X, y_arr):
            te_map, g_mean = self._compute_te_map(cats[tr_idx], y_arr[tr_idx])
            oof_te[val_idx] = pd.Series(cats[val_idx]).map(te_map).fillna(g_mean).to_numpy()
        out["merchant_te"] = oof_te

        # Lưu bảng ánh xạ trên toàn bộ train fold để transform() tập validation / test
        self.fit(X, y_arr)
        return out

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = self._add_stateless_features(X)
        out["merchant_te"] = out["merchant_category"].map(self.merchant_te_map_).fillna(self.global_mean_)
        return out


def build_logreg_pipeline(use_fe: bool = False) -> Pipeline:
    """Xây dựng Pipeline Hồi quy Logistic có chuẩn hóa số và One-Hot hạng mục."""
    base_num = [
        "amount",
        "user_avg_amount",
        "hour",
        "tx_count_1h",
        "is_international",
        "card_age_months",
        "distance_from_home_km",
        "v1_anom",
        "v2_anom",
    ]
    fe_num = base_num + [
        "log_amount",
        "amount_ratio",
        "log_distance",
        "is_night",
        "high_velocity_intl",
        "night_online_ratio",
        "merchant_te",
    ]
    cat_cols = ["merchant_category", "channel"]
    num_cols = fe_num if use_fe else base_num

    prep = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ]
    )
    steps: list[tuple[str, object]] = []
    if use_fe:
        steps.append(("fe", FraudFeatureEngineer(smoothing=10.0)))
    steps.append(("prep", prep))
    steps.append(("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED)))
    return Pipeline(steps)


def build_lgbm_pipeline(lgb_params: dict[str, object] | None = None) -> Pipeline:
    """Xây dựng Pipeline LightGBM kèm Feature Engineering không rò rỉ dữ liệu."""
    num_cols = [
        "amount",
        "user_avg_amount",
        "hour",
        "tx_count_1h",
        "is_international",
        "card_age_months",
        "distance_from_home_km",
        "v1_anom",
        "v2_anom",
        "log_amount",
        "amount_ratio",
        "log_distance",
        "is_night",
        "high_velocity_intl",
        "night_online_ratio",
        "merchant_te",
    ]
    cat_cols = ["merchant_category", "channel"]

    prep = ColumnTransformer(
        transformers=[
            ("num", "passthrough", num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ]
    )
    params: dict[str, object] = {
        "n_estimators": 80,
        "learning_rate": 0.05,
        "max_depth": 4,
        "num_leaves": 15,
        "min_child_samples": 25,
        "subsample": 0.85,
        "subsample_freq": 1,
        "colsample_bytree": 0.85,
        "reg_lambda": 2.0,
        "random_state": SEED,
        "n_jobs": 2,
        "verbose": -1,
    }
    if lgb_params:
        params.update(lgb_params)
    return Pipeline([("fe", FraudFeatureEngineer(smoothing=10.0)), ("prep", prep), ("clf", lgb.LGBMClassifier(**params))])


# === SNIPPET: oof_cv_and_cost_threshold | Đánh giá StratifiedKFold OOF và tối ưu ngưỡng chi phí ===
def compute_oof_probabilities(
    pipeline_factory,
    X_dev: pd.DataFrame,
    y_dev: np.ndarray,
    n_splits: int = 5,
) -> np.ndarray:
    """Tính vector xác suất out-of-fold đầy đủ trên toàn bộ tập Dev."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    oof_probs = np.zeros(len(X_dev), dtype=np.float64)
    for train_idx, val_idx in skf.split(X_dev, y_dev):
        model = pipeline_factory()
        model.fit(X_dev.iloc[train_idx], y_dev[train_idx])
        oof_probs[val_idx] = model.predict_proba(X_dev.iloc[val_idx])[:, 1]
    return oof_probs


def find_cost_optimal_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    cost_fn: float = COST_FN,
    cost_fp: float = COST_FP,
) -> dict[str, float]:
    """Quét đường cong Precision-Recall để chọn ngưỡng tối thiểu hóa tổng chi phí nghiệp vụ."""
    _, _, thresholds = precision_recall_curve(y_true, y_prob)
    if len(thresholds) == 0:
        return {"threshold": 0.5, "cost": float(np.sum(y_true == 1) * cost_fn), "savings": 0.0}

    no_model_cost = float(np.sum(y_true == 1) * cost_fn)
    best_tau = 0.5
    best_cost = float("inf")
    cand_thresholds = thresholds if len(thresholds) <= 200 else np.quantile(thresholds, np.linspace(0.0, 1.0, 200))
    for tau in cand_thresholds:
        y_pred = (y_prob >= tau).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        cost = float(fn * cost_fn + fp * cost_fp)
        if cost < best_cost:
            best_cost = cost
            best_tau = float(tau)
    return {
        "threshold": best_tau,
        "cost": best_cost,
        "savings": no_model_cost - best_cost,
    }


def evaluate_at_threshold(y_true: np.ndarray, y_prob: np.ndarray, tau: float) -> dict[str, float]:
    """Tính tập chỉ số đầy đủ tại một ngưỡng cố định."""
    y_pred = (y_prob >= tau).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    cost = float(fn * COST_FN + fp * COST_FP)
    no_model_cost = float((tp + fn) * COST_FN)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "f2": float(fbeta_score(y_true, y_pred, beta=2.0, zero_division=0)),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
        "cost": cost,
        "savings": no_model_cost - cost,
    }


def tune_lightgbm_with_optuna(
    X_dev: pd.DataFrame,
    y_dev: np.ndarray,
    n_trials: int = 8,
) -> tuple[dict[str, object], float]:
    """Tối ưu siêu tham số LightGBM theo OOF PR-AUC trên Dev mà không chạm vào Test."""
    # Tiền xử lý từng fold một lần để Optuna chạy nhanh trong vài giây trên CPU
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    prepped_folds: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    fe_prep = build_lgbm_pipeline()
    prep_only = Pipeline(fe_prep.steps[:-1])

    for train_idx, val_idx in skf.split(X_dev, y_dev):
        X_tr_p = prep_only.fit_transform(X_dev.iloc[train_idx], y_dev[train_idx])
        X_va_p = prep_only.transform(X_dev.iloc[val_idx])
        prepped_folds.append((X_tr_p, y_dev[train_idx], X_va_p, y_dev[val_idx]))

    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 60, 160),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.12, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 6),
            "num_leaves": trial.suggest_int("num_leaves", 8, 31),
            "min_child_samples": trial.suggest_int("min_child_samples", 15, 50),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 8.0, log=True),
            "subsample": 0.85,
            "subsample_freq": 1,
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.65, 1.0),
            "random_state": SEED,
            "n_jobs": 2,
            "verbose": -1,
        }
        oof = np.zeros(len(X_dev), dtype=np.float64)
        for fold_idx, (_, val_idx) in enumerate(skf.split(X_dev, y_dev)):
            X_tr_p, y_tr, X_va_p, _ = prepped_folds[fold_idx]
            clf = lgb.LGBMClassifier(**params)
            clf.fit(X_tr_p, y_tr)
            oof[val_idx] = clf.predict_proba(X_va_p)[:, 1]
        return float(average_precision_score(y_dev, oof))

    sampler = optuna.samplers.TPESampler(seed=SEED)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials)
    return dict(study.best_params), float(study.best_value)


def run_error_analysis(
    X_dev: pd.DataFrame,
    y_dev: np.ndarray,
    oof_probs: np.ndarray,
    tau: float,
) -> None:
    """Phân tích đặc trưng của các ca bỏ sót (FN) và cảnh báo giả (FP) trên OOF."""
    print("\n=== 5. PHÂN TÍCH SAI SỐ TRÊN OOF ===")
    y_pred = (oof_probs >= tau).astype(int)
    fn_mask = (y_dev == 1) & (y_pred == 0)
    fp_mask = (y_dev == 0) & (y_pred == 1)
    tp_mask = (y_dev == 1) & (y_pred == 1)

    for label, mask in [("True Positive (TP)", tp_mask), ("False Negative (FN)", fn_mask), ("False Positive (FP)", fp_mask)]:
        sub = X_dev.loc[mask]
        if len(sub) == 0:
            print(f"{label}: 0 mẫu")
            continue
        ratio = sub["amount"] / (sub["user_avg_amount"] + 1e-6)
        print(
            f"{label}: n={len(sub)} | median_amount=${sub['amount'].median():.2f} | "
            f"median_ratio={ratio.median():.2f} | intl={sub['is_international'].mean():.2%} | "
            f"mean_tx1h={sub['tx_count_1h'].mean():.2f}"
        )


# === SNIPPET: main_run | Chạy toàn bộ ví dụ ===
def main() -> None:
    verify_hand_worked_example()
    df = generate_fraud_transactions(n_samples=5000, seed=SEED)
    run_eda_summary(df)

    # Tách tập phát triển (Dev 80%) và kiểm tra độc lập (Test 20%) có phân tầng
    X = df.drop(columns=["is_fraud"])
    y = df["is_fraud"].to_numpy()
    X_dev, X_test, y_dev, y_test = train_test_split(X, y, test_size=0.20, stratify=y, random_state=SEED)
    print(f"\n=== 3. TÁCH DỮ LIỆU PHÂN TẦNG ===")
    print(f"Dev shape: {X_dev.shape}, fraud={int(y_dev.sum())} ({y_dev.mean():.2%})")
    print(f"Test shape: {X_test.shape}, fraud={int(y_test.sum())} ({y_test.mean():.2%})")

    # Minh họa bẫy Accuracy với DummyClassifier
    dummy = DummyClassifier(strategy="most_frequent").fit(X_dev, y_dev)
    dummy_probs = dummy.predict_proba(X_dev)[:, 1]
    m_dummy = evaluate_at_threshold(y_dev, dummy_probs, tau=0.50)
    print("\n=== 3B. BẪY ACCURACY TRÊN DỮ LIỆU MẤT CÂN BẰNG ===")
    print(
        f"Dummy(most_freq)   | Accuracy={m_dummy['accuracy']:.4f} | PR-AUC={m_dummy['pr_auc']:.4f} | "
        f"Recall={m_dummy['recall']:.4f} | Cost=${m_dummy['cost']:.0f} | Savings=${m_dummy['savings']:.0f}"
    )

    # So sánh mô hình trên cùng 5-fold StratifiedKFold OOF
    print("\n=== 4. SO SÁNH MÔ HÌNH TRÊN OOF 5-FOLD ===")
    pos_weight = float((y_dev == 0).sum() / max((y_dev == 1).sum(), 1))
    oof_lr_base = compute_oof_probabilities(lambda: build_logreg_pipeline(use_fe=False), X_dev, y_dev)
    oof_lr_fe = compute_oof_probabilities(lambda: build_logreg_pipeline(use_fe=True), X_dev, y_dev)
    oof_lgb_base = compute_oof_probabilities(lambda: build_lgbm_pipeline(), X_dev, y_dev)
    oof_lgb_spw = compute_oof_probabilities(lambda: build_lgbm_pipeline({"scale_pos_weight": pos_weight}), X_dev, y_dev)

    for name, oof in [
        ("LogReg Baseline", oof_lr_base),
        ("LogReg + FE/TE", oof_lr_fe),
        ("LightGBM + FE/TE", oof_lgb_base),
        ("LGBM scale_pos_w", oof_lgb_spw),
    ]:
        opt = find_cost_optimal_threshold(y_dev, oof)
        m = evaluate_at_threshold(y_dev, oof, opt["threshold"])
        m_05 = evaluate_at_threshold(y_dev, oof, 0.50)
        print(
            f"{name:18s} | OOF PR-AUC={m['pr_auc']:.4f} | ROC-AUC={m['roc_auc']:.4f} | "
            f"Rec@0.5={m_05['recall']:.4f} | tau*={opt['threshold']:.3f} | F2={m['f2']:.4f} | Savings=${m['savings']:.0f}"
        )

    # Tinh chỉnh LightGBM bằng Optuna chỉ trên Dev OOF
    best_params, best_cv_ap = tune_lightgbm_with_optuna(X_dev, y_dev, n_trials=8)
    oof_lgb_tuned = compute_oof_probabilities(lambda: build_lgbm_pipeline(best_params), X_dev, y_dev)
    opt_tuned = find_cost_optimal_threshold(y_dev, oof_lgb_tuned)
    m_oof_tuned = evaluate_at_threshold(y_dev, oof_lgb_tuned, opt_tuned["threshold"])
    print(f"LightGBM Optuna    | OOF PR-AUC={best_cv_ap:.4f} | best_params={best_params}")
    print(
        f"Ngưỡng tối ưu OOF  | tau*={opt_tuned['threshold']:.4f} | Prec={m_oof_tuned['precision']:.4f} | "
        f"Rec={m_oof_tuned['recall']:.4f} | F2={m_oof_tuned['f2']:.4f} | Cost=${m_oof_tuned['cost']:.0f} | "
        f"Savings=${m_oof_tuned['savings']:.0f}"
    )

    run_error_analysis(X_dev, y_dev, oof_lgb_tuned, opt_tuned["threshold"])

    # Đánh giá một lần duy nhất trên tập Test với mô hình đã fit lại trên toàn bộ Dev
    print("\n=== 6. ĐÁNH GIÁ CUỐI CÙNG TRÊN TẬP TEST ĐỘC LẬP ===")
    final_model = build_lgbm_pipeline(best_params)
    final_model.fit(X_dev, y_dev)
    test_probs = final_model.predict_proba(X_test)[:, 1]
    m_default = evaluate_at_threshold(y_test, test_probs, tau=0.50)
    m_final = evaluate_at_threshold(y_test, test_probs, tau=opt_tuned["threshold"])
    print(
        f"Test (tau=0.5000)  | PR-AUC={m_default['pr_auc']:.4f} | Prec={m_default['precision']:.4f} | "
        f"Rec={m_default['recall']:.4f} | F1={m_default['f1']:.4f} | Cost=${m_default['cost']:.0f} | "
        f"Savings=${m_default['savings']:.0f}"
    )
    print(
        f"Test (tau*={opt_tuned['threshold']:.4f}) | PR-AUC={m_final['pr_auc']:.4f} | ROC-AUC={m_final['roc_auc']:.4f} | "
        f"Prec={m_final['precision']:.4f} | Rec={m_final['recall']:.4f} | F1={m_final['f1']:.4f} | F2={m_final['f2']:.4f}"
    )
    print(
        f"Test Confusion Matrix: TP={m_final['tp']}, FP={m_final['fp']}, FN={m_final['fn']}, TN={m_final['tn']} | "
        f"Cost=${m_final['cost']:.0f}, Savings=${m_final['savings']:.0f}"
    )


if __name__ == "__main__":
    main()
