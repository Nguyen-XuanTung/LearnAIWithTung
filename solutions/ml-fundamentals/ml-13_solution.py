"""Lời giải tham khảo ML-13 (Dạng A-E): Gradient Boosting cơ bản."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, r2_score, roc_auc_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[2]
SEED = 42


def _make_ins_pipe(est) -> Pipeline:
    prep = ColumnTransformer(
        [
            ("num", StandardScaler(), ["age", "bmi", "children"]),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["smoker", "region"]),
        ]
    )
    return Pipeline([("prep", prep), ("model", est)])


def analyze_boosting_behavior() -> dict[str, object]:
    return {
        "lr_0.5_diagnosis": "overfitting",
        "trees_built_sequentially": True,
        "outlier_robust_loss": "absolute_error",
        "early_stop_param": "n_iter_no_change",
    }


def evaluate_staged_gbr(df: pd.DataFrame) -> dict[str, float]:
    X = df.drop(columns=["charges_million"])
    y = df["charges_million"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, random_state=SEED)
    pipe = _make_ins_pipe(
        GradientBoostingRegressor(n_estimators=150, learning_rate=0.05, max_depth=3, random_state=SEED)
    ).fit(X_tr, y_tr)

    X_te_proc = pipe.named_steps["prep"].transform(X_te)
    staged = [float(root_mean_squared_error(y_te, p)) for p in pipe.named_steps["model"].staged_predict(X_te_proc)]
    return {
        "rmse_tree_20": round(staged[19], 4),
        "rmse_tree_80": round(staged[79], 4),
        "rmse_tree_150": round(staged[149], 4),
        "final_r2": round(float(r2_score(y_te, pipe.predict(X_te))), 4),
    }


def fix_overfitting_with_early_stopping(df: pd.DataFrame) -> dict[str, float | int]:
    X = df.drop(columns=["charges_million"])
    y = df["charges_million"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, random_state=SEED)

    overfit = _make_ins_pipe(
        GradientBoostingRegressor(n_estimators=300, learning_rate=0.5, max_depth=6, random_state=SEED)
    ).fit(X_tr, y_tr)

    early = _make_ins_pipe(
        GradientBoostingRegressor(
            n_estimators=400,
            learning_rate=0.05,
            max_depth=3,
            subsample=0.8,
            validation_fraction=0.15,
            n_iter_no_change=15,
            random_state=SEED,
        )
    ).fit(X_tr, y_tr)

    return {
        "overfit_test_rmse": round(float(root_mean_squared_error(y_te, overfit.predict(X_te))), 4),
        "early_stop_trees": int(early.named_steps["model"].n_estimators_),
        "early_stop_test_rmse": round(float(root_mean_squared_error(y_te, early.predict(X_te))), 4),
    }


def train_high_cost_gbc(df: pd.DataFrame) -> dict[str, float]:
    X = df.drop(columns=["charges_million"])
    y_bin = (df["charges_million"] >= 20.0).astype(int)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y_bin, test_size=0.20, stratify=y_bin, random_state=SEED)

    pipe = _make_ins_pipe(
        GradientBoostingClassifier(n_estimators=120, learning_rate=0.05, max_depth=3, random_state=SEED)
    ).fit(X_tr, y_tr)
    pred = pipe.predict(X_te)
    prob = pipe.predict_proba(X_te)[:, 1]
    return {
        "test_acc": round(float(accuracy_score(y_te, pred)), 4),
        "test_f1": round(float(f1_score(y_te, pred)), 4),
        "test_roc_auc": round(float(roc_auc_score(y_te, prob)), 4),
    }


def compare_outlier_losses(df: pd.DataFrame) -> dict[str, float]:
    X = df.drop(columns=["charges_million"])
    y = df["charges_million"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, random_state=SEED)

    rng = np.random.default_rng(SEED)
    y_tr_out = y_tr.copy()
    idx = rng.choice(len(y_tr_out), size=12, replace=False)
    y_tr_out.iloc[idx] += 60.0

    out: dict[str, float] = {}
    for loss_name in ("squared_error", "huber", "absolute_error"):
        pipe = _make_ins_pipe(
            GradientBoostingRegressor(loss=loss_name, n_estimators=150, learning_rate=0.05, max_depth=3, random_state=SEED)
        ).fit(X_tr, y_tr_out)
        out[loss_name] = round(float(mean_absolute_error(y_te, pipe.predict(X_te))), 4)
    return out


if __name__ == "__main__":
    df_ins = pd.read_csv(ROOT / "datasets" / "medical_insurance.csv")
    print("EX1:", analyze_boosting_behavior())
    print("EX2:", evaluate_staged_gbr(df_ins))
    print("EX3:", fix_overfitting_with_early_stopping(df_ins))
    print("EX4:", train_high_cost_gbc(df_ins))
    print("EX5:", compare_outlier_losses(df_ins))
