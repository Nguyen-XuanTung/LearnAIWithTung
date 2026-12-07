"""Lời giải tham khảo ML-14 (Dạng A, B, C, F): XGBoost, LightGBM, CatBoost và HistGradientBoosting."""

from __future__ import annotations

from pathlib import Path

import lightgbm as lgb
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
SEED = 42


def analyze_gbdt_snippet() -> dict[str, object]:
    return {
        "leakage_safe": True,
        "cat_sync_source": "X_train",
        "lgbm_early_stop_api": "eval_X/eval_y + lgb.early_stopping",
        "nan_handling": "Giữ nguyên NaN để GBDT tự học hướng rẽ tối ưu theo Gain",
    }


def run_histgb_churn(df: pd.DataFrame) -> dict[str, float]:
    work = df.copy()
    X = work.drop(columns=["churn"])
    y = work["churn"].astype(int)
    X_dev, X_test, y_dev, y_test = train_test_split(X, y, test_size=0.20, stratify=y, random_state=SEED)

    cat_cols = ["contract_type", "payment_method"]
    for col in cat_cols:
        cats = sorted(X_dev[col].dropna().unique().tolist())
        X_dev[col] = pd.Categorical(X_dev[col], categories=cats)
        X_test[col] = pd.Categorical(X_test[col], categories=cats)

    clf = HistGradientBoostingClassifier(
        max_iter=200,
        learning_rate=0.05,
        max_leaf_nodes=15,
        min_samples_leaf=15,
        categorical_features="from_dtype",
        early_stopping=True,
        validation_fraction=0.20,
        n_iter_no_change=15,
        random_state=SEED,
    )
    clf.fit(X_dev, y_dev)
    probs = clf.predict_proba(X_test)[:, 1]
    return {
        "n_iter": int(clf.n_iter_),
        "test_roc_auc": round(float(roc_auc_score(y_test, probs)), 4),
        "test_logloss": round(float(log_loss(y_test, probs)), 4),
    }


def fixed_lgbm_early_stopping(df: pd.DataFrame) -> dict[str, float]:
    X = df.drop(columns=["churn"])
    y = df["churn"].astype(int)
    X_dev, X_test, y_dev, y_test = train_test_split(X, y, test_size=0.20, stratify=y, random_state=SEED)
    X_train, X_val, y_train, y_val = train_test_split(X_dev, y_dev, test_size=0.25, stratify=y_dev, random_state=SEED)

    for col in ["contract_type", "payment_method"]:
        cats = sorted(X_train[col].dropna().unique().tolist())
        for frame in (X_train, X_val, X_test):
            frame[col] = pd.Categorical(frame[col], categories=cats)

    clf = lgb.LGBMClassifier(
        n_estimators=250,
        learning_rate=0.05,
        num_leaves=15,
        min_child_samples=15,
        random_state=SEED,
        n_jobs=1,
        verbose=-1,
    )
    clf.fit(
        X_train,
        y_train,
        eval_X=X_val,
        eval_y=y_val,
        callbacks=[lgb.early_stopping(stopping_rounds=20, verbose=False)],
    )
    p_tr = clf.predict_proba(X_train)[:, 1]
    p_te = clf.predict_proba(X_test)[:, 1]
    return {
        "train_logloss": round(float(log_loss(y_train, p_tr)), 4),
        "test_logloss": round(float(log_loss(y_test, p_te)), 4),
        "test_roc_auc": round(float(roc_auc_score(y_test, p_te)), 4),
    }


def compare_gbdt_native_auc(df: pd.DataFrame) -> dict[str, float]:
    X = df.drop(columns=["churn"])
    y = df["churn"].astype(int)
    X_dev, X_test, y_dev, y_test = train_test_split(X, y, test_size=0.20, stratify=y, random_state=SEED)
    X_train, X_val, y_train, y_val = train_test_split(X_dev, y_dev, test_size=0.25, stratify=y_dev, random_state=SEED)

    for col in ["contract_type", "payment_method"]:
        cats = sorted(X_train[col].dropna().unique().tolist())
        for frame in (X_train, X_val, X_test):
            frame[col] = pd.Categorical(frame[col], categories=cats)

    xgb_clf = xgb.XGBClassifier(
        n_estimators=250,
        learning_rate=0.05,
        max_depth=4,
        tree_method="hist",
        enable_categorical=True,
        early_stopping_rounds=20,
        eval_metric="logloss",
        random_state=SEED,
        n_jobs=1,
    ).fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

    lgb_clf = lgb.LGBMClassifier(
        n_estimators=250,
        learning_rate=0.05,
        num_leaves=15,
        min_child_samples=15,
        random_state=SEED,
        n_jobs=1,
        verbose=-1,
    ).fit(
        X_train,
        y_train,
        eval_X=X_val,
        eval_y=y_val,
        callbacks=[lgb.early_stopping(stopping_rounds=20, verbose=False)],
    )

    X_dev_cat = pd.concat([X_train, X_val], axis=0)
    y_dev_cat = pd.concat([y_train, y_val], axis=0)
    hgb_clf = HistGradientBoostingClassifier(
        max_iter=250,
        learning_rate=0.05,
        max_leaf_nodes=15,
        min_samples_leaf=15,
        categorical_features="from_dtype",
        early_stopping=True,
        validation_fraction=0.25,
        n_iter_no_change=20,
        random_state=SEED,
    ).fit(X_dev_cat, y_dev_cat)

    return {
        "XGBoost": round(float(roc_auc_score(y_test, xgb_clf.predict_proba(X_test)[:, 1])), 4),
        "LightGBM": round(float(roc_auc_score(y_test, lgb_clf.predict_proba(X_test)[:, 1])), 4),
        "HistGB": round(float(roc_auc_score(y_test, hgb_clf.predict_proba(X_test)[:, 1])), 4),
    }


if __name__ == "__main__":
    df_churn = pd.read_csv(ROOT / "datasets" / "telecom_churn.csv")
    print("EX1:", analyze_gbdt_snippet())
    print("EX2:", run_histgb_churn(df_churn))
    print("EX3:", fixed_lgbm_early_stopping(df_churn))
    print("EX4:", compare_gbdt_native_auc(df_churn))
