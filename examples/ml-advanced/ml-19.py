"""ML-19: Hyperparameter Optimization với Optuna trong StratifiedKFold CV trên telecom_churn.csv."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
from scipy.stats import randint, uniform
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

optuna.logging.set_verbosity(optuna.logging.WARNING)

SEED = 42
DATA_PATH = Path(__file__).resolve().parents[2] / "datasets" / "telecom_churn.csv"
GITHUB_RAW_URL = "https://raw.githubusercontent.com/Nguyen-XuanTung/LearnAIWithTung/main/datasets/telecom_churn.csv"


# === SNIPPET: prep | Khóa kín tập Test và cấu hình Pipeline trong StratifiedKFold ===
def load_and_split_churn(csv_path: Path = DATA_PATH):
    """Đọc telecom_churn.csv và tách 80% Dev / 20% Test phân tầng từ đầu."""
    source = csv_path if csv_path.exists() else GITHUB_RAW_URL
    df = pd.read_csv(source)
    X = df.drop(columns=["churn"])
    y = df["churn"].astype(int)
    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=SEED
    )
    return df, X_dev, X_test, y_dev, y_test


def build_lgbm_pipeline(**lgb_params) -> Pipeline:
    """Bọc SimpleImputer và OneHotEncoder trong Pipeline để tránh leakage giữa các fold CV."""
    num_cols = ["tenure_months", "monthly_fee", "usage_gb", "support_tickets", "is_vip"]
    cat_cols = ["contract_type", "payment_method"]
    prep = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ]
    )
    params = {
        "random_state": SEED,
        "n_jobs": 1,
        "verbose": -1,
        **lgb_params,
    }
    return Pipeline([("prep", prep), ("clf", lgb.LGBMClassifier(**params))])


# === SNIPPET: optuna_pruning | Hàm mục tiêu Optuna với không gian tìm kiếm hợp lý và Pruning ===
def run_optuna_study(
    X_dev: pd.DataFrame,
    y_dev: pd.Series,
    n_trials: int = 30,
    seed: int = SEED,
) -> optuna.Study:
    """Chạy Optuna TPESampler + MedianPruner đánh giá bằng StratifiedKFold trên X_dev."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 40, 260),
            "learning_rate": trial.suggest_float("learning_rate", 0.004, 0.30, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 4, 63),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 55),
            "subsample": trial.suggest_float("subsample", 0.60, 1.0),
            "subsample_freq": 1,
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.60, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 15.0, log=True),
        }
        fold_scores: list[float] = []
        for step, (tr_idx, val_idx) in enumerate(cv.split(X_dev, y_dev)):
            pipe = build_lgbm_pipeline(**params)
            pipe.fit(X_dev.iloc[tr_idx], y_dev.iloc[tr_idx])
            val_probs = pipe.predict_proba(X_dev.iloc[val_idx])[:, 1]
            fold_scores.append(float(roc_auc_score(y_dev.iloc[val_idx], val_probs)))

            # Báo cáo trung bình tạm thời theo từng fold để cắt sớm cấu hình kém
            trial.report(float(np.mean(fold_scores)), step=step)
            if trial.should_prune():
                raise optuna.TrialPruned()

        return float(np.mean(fold_scores))

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=seed),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=0),
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    return study


# === SNIPPET: refit_and_eval | Refit tham số tốt nhất trên toàn X_dev và so sánh trên Test ===
def compare_tuning_strategies(
    X_dev: pd.DataFrame,
    y_dev: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    n_trials: int = 30,
) -> tuple[pd.DataFrame, optuna.Study]:
    """Đối chiếu Baseline, RandomizedSearchCV và Optuna TPE trên cùng ngân sách trial."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    rows: list[dict[str, object]] = []

    # 1. Baseline mặc định (có kiểm soát lá cơ bản)
    base_pipe = build_lgbm_pipeline(n_estimators=100, learning_rate=0.08, num_leaves=31)
    base_cv = float(np.mean(cross_val_score(base_pipe, X_dev, y_dev, cv=cv, scoring="roc_auc")))
    base_pipe.fit(X_dev, y_dev)
    p_base = base_pipe.predict_proba(X_test)[:, 1]
    rows.append(
        {
            "strategy": "Baseline LGBM",
            "cv_roc_auc": round(base_cv, 4),
            "test_roc_auc": round(float(roc_auc_score(y_test, p_base)), 4),
            "test_logloss": round(float(log_loss(y_test, p_base)), 4),
        }
    )

    # 2. RandomizedSearchCV cùng ngân sách 30 thử nghiệm
    param_dist = {
        "clf__n_estimators": randint(50, 261),
        "clf__learning_rate": uniform(0.015, 0.185),
        "clf__num_leaves": randint(7, 46),
        "clf__min_child_samples": randint(8, 41),
        "clf__subsample": uniform(0.65, 0.35),
        "clf__colsample_bytree": uniform(0.65, 0.35),
    }
    rs = RandomizedSearchCV(
        build_lgbm_pipeline(subsample_freq=1),
        param_distributions=param_dist,
        n_iter=n_trials,
        cv=cv,
        scoring="roc_auc",
        random_state=SEED,
        n_jobs=1,
    )
    rs.fit(X_dev, y_dev)
    p_rs = rs.best_estimator_.predict_proba(X_test)[:, 1]
    rows.append(
        {
            "strategy": f"RandomizedSearchCV ({n_trials})",
            "cv_roc_auc": round(float(rs.best_score_), 4),
            "test_roc_auc": round(float(roc_auc_score(y_test, p_rs)), 4),
            "test_logloss": round(float(log_loss(y_test, p_rs)), 4),
        }
    )

    # 3. Optuna TPESampler + MedianPruner
    study = run_optuna_study(X_dev, y_dev, n_trials=n_trials, seed=SEED)
    best_optuna_pipe = build_lgbm_pipeline(**study.best_params, subsample_freq=1)
    best_optuna_pipe.fit(X_dev, y_dev)
    p_opt = best_optuna_pipe.predict_proba(X_test)[:, 1]
    rows.append(
        {
            "strategy": f"Optuna TPE + Pruner ({n_trials})",
            "cv_roc_auc": round(float(study.best_value), 4),
            "test_roc_auc": round(float(roc_auc_score(y_test, p_opt)), 4),
            "test_logloss": round(float(log_loss(y_test, p_opt)), 4),
        }
    )

    return pd.DataFrame(rows), study


# === SNIPPET: overtune_check | Kiểm tra dấu hiệu over-tuning và bẫy leakage khi chạm Test ===
def demonstrate_overtuning_and_leakage(
    X_dev: pd.DataFrame,
    y_dev: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    study_full: optuna.Study,
) -> pd.DataFrame:
    """Theo dõi điểm CV vs Test theo số trial để nhận diện điểm bão hòa (over-tuning)."""
    checkpoints = [10, 20, 30]
    rows: list[dict[str, object]] = []
    completed = [t for t in study_full.trials if t.state == optuna.trial.TrialState.COMPLETE]
    for budget in checkpoints:
        sub = [t for t in completed if t.number < budget]
        if not sub:
            continue
        best_t = max(sub, key=lambda t: float(t.value))
        pipe = build_lgbm_pipeline(**best_t.params, subsample_freq=1).fit(X_dev, y_dev)
        p_te = pipe.predict_proba(X_test)[:, 1]
        rows.append(
            {
                "trials_budget": budget,
                "best_trial_id": best_t.number,
                "best_cv_auc": round(float(best_t.value), 4),
                "test_auc": round(float(roc_auc_score(y_test, p_te)), 4),
                "cv_minus_test": round(float(best_t.value) - float(roc_auc_score(y_test, p_te)), 4),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    df, X_dev, X_test, y_dev, y_test = load_and_split_churn()
    print("=== 1. Thiết lập Optuna trên tập Dev (khóa kín 160 mẫu Test) ===")
    print(f"Dataset: {df.shape} | Dev={len(X_dev)} | Test={len(X_test)}")

    cmp_df, study = compare_tuning_strategies(X_dev, y_dev, X_test, y_test, n_trials=30)
    pruned_cnt = sum(1 for t in study.trials if t.state == optuna.trial.TrialState.PRUNED)
    complete_cnt = sum(1 for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE)
    print(f"Optuna 30 trials: hoàn thành={complete_cnt}, bị cắt tỉa (Pruned)={pruned_cnt}")
    print("\n=== 2. Đối chiếu Baseline vs RandomizedSearchCV vs Optuna ===")
    print(cmp_df.to_string(index=False))

    print("\nBộ siêu tham số tốt nhất từ Optuna:")
    for k, v in study.best_params.items():
        print(f"  {k}: {round(v, 5) if isinstance(v, float) else v}")

    print("\n=== 3. Theo dõi CV vs Test theo ngân sách trial ===")
    ot_df = demonstrate_overtuning_and_leakage(X_dev, y_dev, X_test, y_test, study)
    print(ot_df.to_string(index=False))

    fig, ax = plt.subplots(figsize=(6, 3.5))
    vals = [t.value for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    nums = [t.number for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    ax.plot(nums, vals, marker="o", linestyle="-", color="#2563eb", label="Trial CV AUC")
    ax.plot(nums, np.maximum.accumulate(vals), color="#16a34a", linewidth=2, label="Best so far")
    ax.set_xlabel("Trial")
    ax.set_ylabel("5-Fold CV ROC-AUC")
    ax.set_title("Lịch sử tối ưu Optuna trên telecom_churn.csv")
    ax.legend()
    plt.close(fig)


if __name__ == "__main__":
    main()
