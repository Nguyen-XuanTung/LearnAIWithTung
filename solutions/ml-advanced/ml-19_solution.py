"""Lời giải tham khảo ML-19 (Dạng A, B, C, E): Optuna Hyperparameter Optimization trong StratifiedKFold."""

from __future__ import annotations

from pathlib import Path

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

optuna.logging.set_verbosity(optuna.logging.WARNING)
ROOT = Path(__file__).resolve().parents[2]
SEED = 42


def analyze_optuna_design() -> dict[str, object]:
    return {
        "leakage_safe": True,
        "log_scale_params": ["learning_rate", "reg_lambda"],
        "pruner_used": "MedianPruner",
        "post_study_required_step": "Khởi tạo mô hình mới với study.best_params và gọi .fit(X_dev, y_dev) trước khi đánh giá X_test.",
    }


def tune_histgb_with_optuna(df: pd.DataFrame) -> dict[str, float]:
    X = df.drop(columns=["churn"])
    y = df["churn"].astype(int)
    X_dev, X_test, y_dev, y_test = train_test_split(X, y, test_size=0.20, stratify=y, random_state=SEED)

    for col in ["contract_type", "payment_method"]:
        cats = sorted(X_dev[col].dropna().unique().tolist())
        X_dev[col] = pd.Categorical(X_dev[col], categories=cats)
        X_test[col] = pd.Categorical(X_test[col], categories=cats)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    def objective(trial: optuna.Trial) -> float:
        params = {
            "max_iter": trial.suggest_int("max_iter", 60, 220),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.20, log=True),
            "max_leaf_nodes": trial.suggest_int("max_leaf_nodes", 7, 35),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 8, 40),
            "l2_regularization": trial.suggest_float("l2_regularization", 1e-3, 10.0, log=True),
            "categorical_features": "from_dtype",
            "random_state": SEED,
        }
        fold_aucs = []
        for step, (tr_i, val_i) in enumerate(cv.split(X_dev, y_dev)):
            clf = HistGradientBoostingClassifier(**params).fit(X_dev.iloc[tr_i], y_dev.iloc[tr_i])
            auc = float(roc_auc_score(y_dev.iloc[val_i], clf.predict_proba(X_dev.iloc[val_i])[:, 1]))
            fold_aucs.append(auc)
            trial.report(float(np.mean(fold_aucs)), step=step)
            if trial.should_prune():
                raise optuna.TrialPruned()
        return float(np.mean(fold_aucs))

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=SEED),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=4, n_warmup_steps=1),
    )
    study.optimize(objective, n_trials=12, show_progress_bar=False)

    best_clf = HistGradientBoostingClassifier(
        **study.best_params, categorical_features="from_dtype", random_state=SEED
    ).fit(X_dev, y_dev)
    test_auc = float(roc_auc_score(y_test, best_clf.predict_proba(X_test)[:, 1]))
    return {
        "best_cv_auc": round(float(study.best_value), 4),
        "test_roc_auc": round(test_auc, 4),
    }


def fixed_optuna_logreg_cv(df: pd.DataFrame) -> dict[str, float]:
    X = df.drop(columns=["churn"])
    y = df["churn"].astype(int)
    X_dev, X_test, y_dev, y_test = train_test_split(X, y, test_size=0.20, stratify=y, random_state=SEED)

    num_cols = ["tenure_months", "monthly_fee", "usage_gb", "support_tickets", "is_vip"]
    cat_cols = ["contract_type", "payment_method"]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    def make_pipe(c_val: float) -> Pipeline:
        prep = ColumnTransformer(
            [
                ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
                ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
            ]
        )
        return Pipeline([("prep", prep), ("clf", LogisticRegression(C=c_val, max_iter=1000, random_state=SEED))])

    def objective(trial: optuna.Trial) -> float:
        c_val = trial.suggest_float("C", 1e-3, 50.0, log=True)
        scores = cross_val_score(make_pipe(c_val), X_dev, y_dev, cv=cv, scoring="roc_auc")
        return float(np.mean(scores))

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(objective, n_trials=15, show_progress_bar=False)
    best_pipe = make_pipe(float(study.best_params["C"])).fit(X_dev, y_dev)
    return {
        "best_cv_auc": round(float(study.best_value), 4),
        "test_roc_auc": round(float(roc_auc_score(y_test, best_pipe.predict_proba(X_test)[:, 1])), 4),
    }


def improve_lgbm_with_optuna(df: pd.DataFrame) -> dict[str, float]:
    X = df.drop(columns=["churn"])
    y = df["churn"].astype(int)
    X_dev, X_test, y_dev, y_test = train_test_split(X, y, test_size=0.20, stratify=y, random_state=SEED)
    num_cols = ["tenure_months", "monthly_fee", "usage_gb", "support_tickets", "is_vip"]
    cat_cols = ["contract_type", "payment_method"]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    def make_pipe(**kw) -> Pipeline:
        prep = ColumnTransformer(
            [
                ("num", SimpleImputer(strategy="median"), num_cols),
                ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
            ]
        )
        return Pipeline([("prep", prep), ("clf", lgb.LGBMClassifier(random_state=SEED, n_jobs=1, verbose=-1, **kw))])

    base_pipe = make_pipe(n_estimators=100, learning_rate=0.08, num_leaves=31)
    base_cv = float(np.mean(cross_val_score(base_pipe, X_dev, y_dev, cv=cv, scoring="roc_auc")))

    def objective(trial: optuna.Trial) -> float:
        pipe = make_pipe(
            n_estimators=trial.suggest_int("n_estimators", 50, 220),
            learning_rate=trial.suggest_float("learning_rate", 0.01, 0.20, log=True),
            num_leaves=trial.suggest_int("num_leaves", 5, 31),
            min_child_samples=trial.suggest_int("min_child_samples", 12, 45),
        )
        return float(np.mean(cross_val_score(pipe, X_dev, y_dev, cv=cv, scoring="roc_auc")))

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(objective, n_trials=15, show_progress_bar=False)
    best_pipe = make_pipe(**study.best_params).fit(X_dev, y_dev)
    return {
        "baseline_cv_auc": round(base_cv, 4),
        "tuned_cv_auc": round(float(study.best_value), 4),
        "test_roc_auc": round(float(roc_auc_score(y_test, best_pipe.predict_proba(X_test)[:, 1])), 4),
    }


if __name__ == "__main__":
    df_churn = pd.read_csv(ROOT / "datasets" / "telecom_churn.csv")
    print("EX1:", analyze_optuna_design())
    print("EX2:", tune_histgb_with_optuna(df_churn))
    print("EX3:", fixed_optuna_logreg_cv(df_churn))
    print("EX4:", improve_lgbm_with_optuna(df_churn))
