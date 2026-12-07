"""Lời giải tham khảo ML-07 (Dạng A-E): K-Nearest Neighbors (KNN)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.datasets import load_wine
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, root_mean_squared_error
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[2]
SEED = 42


def _make_churn_prep() -> ColumnTransformer:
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


def analyze_knn_behavior() -> dict[str, object]:
    return {
        "k1_risk": "overfitting",
        "large_k_risk": "underfitting",
        "distance_weight_formula": "1 / d",
        "requires_scaling": True,
    }


def compare_wine_knn_scaling() -> dict[str, float]:
    wine = load_wine(as_frame=True)
    X_tr, X_te, y_tr, y_te = train_test_split(wine.data, wine.target, test_size=0.25, stratify=wine.target, random_state=SEED)

    unscaled = KNeighborsClassifier(n_neighbors=5).fit(X_tr, y_tr)
    scaled = Pipeline([("sc", StandardScaler()), ("knn", KNeighborsClassifier(n_neighbors=5))]).fit(X_tr, y_tr)

    acc_un = float(accuracy_score(y_te, unscaled.predict(X_te)))
    acc_sc = float(accuracy_score(y_te, scaled.predict(X_te)))
    return {
        "unscaled_acc": round(acc_un, 4),
        "scaled_acc": round(acc_sc, 4),
        "acc_gain": round(acc_sc - acc_un, 4),
    }


def fixed_churn_knn_pipeline(df: pd.DataFrame) -> dict[str, float]:
    X = df.drop(columns=["churn"])
    y = df["churn"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, stratify=y, random_state=SEED)
    pipe = Pipeline(
        [("prep", _make_churn_prep()), ("knn", KNeighborsClassifier(n_neighbors=15, weights="distance"))]
    ).fit(X_tr, y_tr)
    pred = pipe.predict(X_te)
    prob = pipe.predict_proba(X_te)[:, 1]
    return {
        "test_acc": round(float(accuracy_score(y_te, pred)), 4),
        "test_f1": round(float(f1_score(y_te, pred)), 4),
        "test_roc_auc": round(float(roc_auc_score(y_te, prob)), 4),
    }


def select_best_knn_cv(df: pd.DataFrame) -> dict[str, object]:
    X = df.drop(columns=["churn"])
    y = df["churn"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, stratify=y, random_state=SEED)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    best_k = 3
    best_w = "uniform"
    best_cv = -1.0
    for w in ("uniform", "distance"):
        for k in (3, 7, 15, 21):
            pipe = Pipeline([("prep", _make_churn_prep()), ("knn", KNeighborsClassifier(n_neighbors=k, weights=w))])
            score = float(cross_val_score(pipe, X_tr, y_tr, cv=cv, scoring="roc_auc").mean())
            if score > best_cv:
                best_cv = score
                best_k = k
                best_w = w

    best_pipe = Pipeline(
        [("prep", _make_churn_prep()), ("knn", KNeighborsClassifier(n_neighbors=best_k, weights=best_w))]
    ).fit(X_tr, y_tr)
    test_auc = round(float(roc_auc_score(y_te, best_pipe.predict_proba(X_te)[:, 1])), 4)
    return {
        "best_k": int(best_k),
        "best_weights": best_w,
        "best_cv_auc": round(best_cv, 4),
        "test_auc": test_auc,
    }


def compare_knn_vs_ridge_extrapolation(df: pd.DataFrame) -> dict[str, float]:
    X = df.drop(columns=["price_billion"])
    y = df["price_billion"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, random_state=SEED)

    num_cols = ["area_m2", "bedrooms", "bathrooms", "distance_km", "house_age", "floor"]
    cat_cols = ["district", "condition"]

    def make_pipe(est) -> Pipeline:
        prep = ColumnTransformer(
            [
                ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
                ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat_cols),
            ]
        )
        return Pipeline([("prep", prep), ("model", est)])

    knn = make_pipe(KNeighborsRegressor(n_neighbors=7, weights="distance")).fit(X_tr, y_tr)
    ridge = make_pipe(Ridge(alpha=1.0)).fit(X_tr, y_tr)

    extreme_house = pd.DataFrame(
        [
            {
                "area_m2": 450.0,
                "bedrooms": 6,
                "bathrooms": 5,
                "distance_km": 1.0,
                "house_age": 1.0,
                "floor": 4,
                "district": "Quan 1",
                "condition": "Moi",
            }
        ]
    )
    return {
        "knn_test_rmse": round(float(root_mean_squared_error(y_te, knn.predict(X_te))), 4),
        "ridge_test_rmse": round(float(root_mean_squared_error(y_te, ridge.predict(X_te))), 4),
        "knn_extreme_pred": round(float(knn.predict(extreme_house)[0]), 4),
        "ridge_extreme_pred": round(float(ridge.predict(extreme_house)[0]), 4),
    }


if __name__ == "__main__":
    df_churn = pd.read_csv(ROOT / "datasets" / "telecom_churn.csv")
    df_house = pd.read_csv(ROOT / "datasets" / "housing_prices.csv")
    print("EX1:", analyze_knn_behavior())
    print("EX2:", compare_wine_knn_scaling())
    print("EX3:", fixed_churn_knn_pipeline(df_churn))
    print("EX4:", select_best_knn_cv(df_churn))
    print("EX5:", compare_knn_vs_ridge_extrapolation(df_house))
