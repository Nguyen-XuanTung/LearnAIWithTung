"""ML-14: XGBoost, LightGBM và CatBoost cho dữ liệu dạng bảng."""

from __future__ import annotations

import os
import time
import warnings

os.environ.setdefault("MPLBACKEND", "Agg")

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostClassifier
from sklearn.compose import ColumnTransformer
from sklearn.datasets import make_classification
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder

SEED = 42


# === SNIPPET: xgb_split_gain_math | Kiểm chứng công thức Split Gain và trọng số lá XGBoost ===
def verify_xgb_hand_example() -> dict[str, object]:
    """Đối chiếu phép tính tay Gradient/Hessian bậc hai của XGBoost với XGBRegressor."""
    X_hand = np.array([[10.0], [20.0], [30.0], [40.0]], dtype=np.float64)
    y_hand = np.array([1.0, 2.0, 4.0, 5.0], dtype=np.float64)
    base_score = 3.0
    reg_lambda = 1.0

    # Với L(y, y_hat) = 0.5 * (y - y_hat)^2: g_i = y_hat - y, h_i = 1.0
    y_hat0 = np.full_like(y_hand, base_score)
    g = y_hat0 - y_hand  # [2.0, 1.0, -1.0, -2.0]
    h = np.ones_like(y_hand)  # [1.0, 1.0, 1.0, 1.0]

    # Xét phép chia tại x <= 25: trái = {0, 1}, phải = {2, 3}
    G_L, H_L = float(np.sum(g[:2])), float(np.sum(h[:2]))
    G_R, H_R = float(np.sum(g[2:])), float(np.sum(h[2:]))
    G_tot, H_tot = G_L + G_R, H_L + H_R

    w_L = -G_L / (H_L + reg_lambda)
    w_R = -G_R / (H_R + reg_lambda)
    raw_gain = (G_L**2) / (H_L + reg_lambda) + (G_R**2) / (H_R + reg_lambda) - (G_tot**2) / (H_tot + reg_lambda)
    paper_gain = 0.5 * raw_gain  # Công thức bài báo Chen & Guestrin (2016) có hệ số 1/2

    # Kiểm chứng với XGBRegressor khi gamma < raw_gain (chia nhánh) và gamma > raw_gain (cắt tỉa)
    model_split = xgb.XGBRegressor(
        n_estimators=1,
        max_depth=1,
        learning_rate=1.0,
        reg_lambda=reg_lambda,
        gamma=5.9,
        min_child_weight=0.0,
        base_score=base_score,
        tree_method="exact",
        random_state=SEED,
    ).fit(X_hand, y_hand)

    model_pruned = xgb.XGBRegressor(
        n_estimators=1,
        max_depth=1,
        learning_rate=1.0,
        reg_lambda=reg_lambda,
        gamma=6.1,
        min_child_weight=0.0,
        base_score=base_score,
        tree_method="exact",
        random_state=SEED,
    ).fit(X_hand, y_hand)

    pred_split = model_split.predict(X_hand)
    pred_pruned = model_pruned.predict(X_hand)
    assert np.allclose(pred_split, [base_score + w_L, base_score + w_L, base_score + w_R, base_score + w_R], atol=1e-6)
    assert np.allclose(pred_pruned, [base_score] * 4, atol=1e-6)

    return {
        "g": g.tolist(),
        "G_L": G_L,
        "H_L": H_L,
        "w_L": w_L,
        "G_R": G_R,
        "H_R": H_R,
        "w_R": w_R,
        "paper_gain": paper_gain,
        "xgb_raw_gain": raw_gain,
        "pred_gamma_5_9": np.round(pred_split, 4).tolist(),
        "pred_gamma_6_1": np.round(pred_pruned, 4).tolist(),
    }


# === SNIPPET: catboost_ordered_te_scratch | Ordered Target Statistics chống rò rỉ nhãn ===
def ordered_target_encoding(
    categories: list[str] | np.ndarray,
    targets: np.ndarray,
    prior: float | None = None,
    smoothing: float = 1.0,
    permutation: list[int] | np.ndarray | None = None,
) -> np.ndarray:
    """Tính Ordered Target Statistics chỉ dựa trên các mẫu đứng trước trong hoán vị."""
    cats = np.asarray(categories)
    y = np.asarray(targets, dtype=np.float64)
    if cats.shape[0] != y.shape[0] or cats.shape[0] == 0:
        raise ValueError("categories và targets phải cùng độ dài khác 0.")
    if smoothing <= 0.0:
        raise ValueError("smoothing (tham số a) phải > 0.")

    n = y.shape[0]
    p_prior = float(np.mean(y)) if prior is None else float(prior)
    order = np.arange(n) if permutation is None else np.asarray(permutation, dtype=int)

    encoded = np.zeros(n, dtype=np.float64)
    sum_by_cat: dict[object, float] = {}
    cnt_by_cat: dict[object, int] = {}

    for idx in order:
        key = cats[idx]
        # Chỉ dùng thống kê của các mẫu đứng trước idx nhằm ngăn target leakage
        prev_sum = sum_by_cat.get(key, 0.0)
        prev_cnt = cnt_by_cat.get(key, 0)
        encoded[idx] = (prev_sum + smoothing * p_prior) / (prev_cnt + smoothing)

        sum_by_cat[key] = prev_sum + float(y[idx])
        cnt_by_cat[key] = prev_cnt + 1

    return encoded


# === SNIPPET: gbdt_hist_vs_exact_and_growth | So sánh Histogram và cơ chế mọc cây ===
def compare_hist_and_tree_growth(seed: int = SEED) -> dict[str, object]:
    """Khảo sát Exact vs Histogram (XGBoost) và Depth-wise vs Leaf-wise vs Oblivious."""
    X_num, y_num = make_classification(
        n_samples=3500,
        n_features=12,
        n_informative=7,
        n_redundant=2,
        random_state=seed,
    )
    X_tmp, X_te, y_tmp, y_te = train_test_split(X_num, y_num, test_size=0.2, stratify=y_num, random_state=seed)
    X_tr, X_val, y_tr, y_val = train_test_split(X_tmp, y_tmp, test_size=0.25, stratify=y_tmp, random_state=seed)

    hist_rows: list[dict[str, object]] = []
    for method, max_bin in [("exact", 256), ("hist", 256), ("hist", 64)]:
        t0 = time.perf_counter()
        clf = xgb.XGBClassifier(
            n_estimators=120,
            learning_rate=0.08,
            max_depth=5,
            tree_method=method,
            max_bin=max_bin,
            eval_metric="logloss",
            random_state=seed,
            n_jobs=1,
        )
        clf.fit(X_tr, y_tr)
        dt = time.perf_counter() - t0
        probs = clf.predict_proba(X_te)[:, 1]
        hist_rows.append({
            "method": f"{method}(bin={max_bin})",
            "time_s": round(dt, 4),
            "test_auc": round(float(roc_auc_score(y_te, probs)), 4),
            "test_logloss": round(float(log_loss(y_te, probs)), 4),
        })

    # So sánh độ phức tạp mọc cây: LightGBM leaf-wise vừa phải vs quá nhiều lá
    growth_rows: list[dict[str, object]] = []
    for label, num_leaves, min_child in [("LGBM leaf-wise (leaves=15)", 15, 20), ("LGBM leaf-wise (leaves=63, overfit)", 63, 5)]:
        clf = lgb.LGBMClassifier(
            n_estimators=120,
            learning_rate=0.08,
            num_leaves=num_leaves,
            min_child_samples=min_child,
            random_state=seed,
            n_jobs=1,
            verbose=-1,
        )
        clf.fit(X_tr, y_tr)
        tr_loss = float(log_loss(y_tr, clf.predict_proba(X_tr)[:, 1]))
        te_loss = float(log_loss(y_te, clf.predict_proba(X_te)[:, 1]))
        te_auc = float(roc_auc_score(y_te, clf.predict_proba(X_te)[:, 1]))
        growth_rows.append({
            "label": label,
            "train_logloss": round(tr_loss, 4),
            "test_logloss": round(te_loss, 4),
            "test_auc": round(te_auc, 4),
        })

    # CatBoost Symmetric (Oblivious) trees: depth=4 tương ứng tối đa 16 lá cân bằng
    cb_obliv = CatBoostClassifier(
        iterations=80,
        learning_rate=0.10,
        depth=4,
        eval_metric="Logloss",
        random_seed=seed,
        allow_writing_files=False,
        verbose=0,
        thread_count=4,
    )
    cb_obliv.fit(X_tr, y_tr, eval_set=(X_val, y_val), use_best_model=False)
    growth_rows.append({
        "label": "CatBoost oblivious (depth=4)",
        "train_logloss": round(float(log_loss(y_tr, cb_obliv.predict_proba(X_tr)[:, 1])), 4),
        "test_logloss": round(float(log_loss(y_te, cb_obliv.predict_proba(X_te)[:, 1])), 4),
        "test_auc": round(float(roc_auc_score(y_te, cb_obliv.predict_proba(X_te)[:, 1])), 4),
    })

    return {"hist_rows": hist_rows, "growth_rows": growth_rows}


# === SNIPPET: gbdt_categorical_early_stopping | Xử lý biến phân loại và Early Stopping ===
def make_tabular_categorical_dataset(n_samples: int = 1800, seed: int = SEED) -> tuple[pd.DataFrame, np.ndarray, list[str]]:
    """Tạo dữ liệu dạng bảng có biến số bị thiếu (NaN) và biến phân loại tương tác phi tuyến."""
    rng = np.random.default_rng(seed)
    region = rng.choice(["North", "Central", "South", "Highland"], size=n_samples, p=[0.35, 0.25, 0.30, 0.10])
    plan = rng.choice(["Basic", "Plus", "Pro", "Enterprise"], size=n_samples, p=[0.40, 0.30, 0.20, 0.10])
    channel = rng.choice(["App", "Web", "Branch", "Partner"], size=n_samples, p=[0.45, 0.30, 0.15, 0.10])
    merchant_codes = np.array([f"M{idx:02d}" for idx in range(20)])
    merchant = rng.choice(merchant_codes, size=n_samples)
    high_risk_merchants = {"M01", "M05", "M09", "M13", "M17"}

    age = rng.normal(34.0, 9.0, size=n_samples).clip(18.0, 70.0)
    income = rng.lognormal(mean=2.8, sigma=0.55, size=n_samples)
    tenure = rng.exponential(scale=24.0, size=n_samples).clip(0.5, 120.0)
    usage = rng.normal(50.0, 18.0, size=n_samples).clip(0.0, 120.0)
    tickets = rng.poisson(lam=1.8, size=n_samples).astype(np.float64)

    # Mô phỏng giá trị thiếu tự nhiên trong dữ liệu thực tế
    income[rng.random(n_samples) < 0.06] = np.nan
    usage[rng.random(n_samples) < 0.05] = np.nan

    inc_clean = np.where(np.isnan(income), 16.0, income)
    usg_clean = np.where(np.isnan(usage), 50.0, usage)
    region_eff = np.where(region == "Highland", 0.85, np.where(region == "Central", 0.30, -0.35))
    plan_eff = np.where(plan == "Basic", 0.70, np.where(plan == "Enterprise", -0.85, -0.15))
    channel_eff = np.where((channel == "Partner") & (plan == "Basic"), 1.05, np.where(channel == "App", -0.30, 0.10))
    merchant_eff = np.where(np.isin(merchant, list(high_risk_merchants)), 0.95, -0.25)

    logits = (
        -0.55
        + 0.45 * (tickets - 1.8)
        - 0.03 * (tenure - 24.0)
        - 0.04 * (inc_clean - 16.0)
        + 0.025 * (usg_clean - 50.0) * (plan == "Basic")
        + 0.35 * np.sin(age / 10.0)
        + region_eff
        + plan_eff
        + channel_eff
        + merchant_eff
    )
    probs = 1.0 / (1.0 + np.exp(-logits))
    y = rng.binomial(1, probs)

    df = pd.DataFrame({
        "age": age,
        "income": income,
        "tenure": tenure,
        "usage": usage,
        "tickets": tickets,
        "region": region,
        "plan": plan,
        "channel": channel,
        "merchant": merchant,
    })
    cat_cols = ["region", "plan", "channel", "merchant"]
    return df, y, cat_cols


def compare_categorical_and_early_stopping(seed: int = SEED) -> list[dict[str, object]]:
    """So sánh XGBoost (OHE vs Native), LightGBM Native và CatBoost Native kèm Early Stopping."""
    df, y, cat_cols = make_tabular_categorical_dataset(n_samples=1800, seed=seed)
    num_cols = [c for c in df.columns if c not in cat_cols]

    X_tmp, X_te, y_tmp, y_te = train_test_split(df, y, test_size=0.2, stratify=y, random_state=seed)
    X_tr, X_val, y_tr, y_val = train_test_split(X_tmp, y_tmp, test_size=0.25, stratify=y_tmp, random_state=seed)

    # 1. XGBoost với One-Hot Encoding (số cột tăng từ 9 lên 37)
    ohe = ColumnTransformer(
        transformers=[
            ("num", "passthrough", num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ]
    )
    X_tr_ohe = ohe.fit_transform(X_tr)
    X_val_ohe = ohe.transform(X_val)
    X_te_ohe = ohe.transform(X_te)

    t0 = time.perf_counter()
    xgb_ohe = xgb.XGBClassifier(
        n_estimators=250,
        learning_rate=0.06,
        max_depth=4,
        tree_method="hist",
        early_stopping_rounds=15,
        eval_metric="logloss",
        random_state=seed,
        n_jobs=1,
    )
    xgb_ohe.fit(X_tr_ohe, y_tr, eval_set=[(X_val_ohe, y_val)], verbose=False)
    t_xgb_ohe = time.perf_counter() - t0
    p_xgb_ohe = xgb_ohe.predict_proba(X_te_ohe)[:, 1]

    # Chuẩn bị pandas.Categorical nhất quán danh mục từ tập train cho XGBoost Native và LightGBM Native
    X_tr_cat, X_val_cat, X_te_cat = X_tr.copy(), X_val.copy(), X_te.copy()
    for col in cat_cols:
        cats = sorted(X_tr[col].unique().tolist())
        for frame in (X_tr_cat, X_val_cat, X_te_cat):
            frame[col] = pd.Categorical(frame[col], categories=cats)

    # 2. XGBoost Native Categorical
    t0 = time.perf_counter()
    xgb_nat = xgb.XGBClassifier(
        n_estimators=250,
        learning_rate=0.06,
        max_depth=4,
        tree_method="hist",
        enable_categorical=True,
        early_stopping_rounds=15,
        eval_metric="logloss",
        random_state=seed,
        n_jobs=1,
    )
    xgb_nat.fit(X_tr_cat, y_tr, eval_set=[(X_val_cat, y_val)], verbose=False)
    t_xgb_nat = time.perf_counter() - t0
    p_xgb_nat = xgb_nat.predict_proba(X_te_cat)[:, 1]

    # 3. LightGBM Native Categorical + Early Stopping
    t0 = time.perf_counter()
    lgb_nat = lgb.LGBMClassifier(
        n_estimators=250,
        learning_rate=0.06,
        num_leaves=15,
        random_state=seed,
        n_jobs=1,
        verbose=-1,
    )
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*eval_set.*deprecated.*")
        lgb_nat.fit(
            X_tr_cat,
            y_tr,
            eval_set=[(X_val_cat, y_val)],
            callbacks=[lgb.early_stopping(stopping_rounds=15, verbose=False)],
        )
    t_lgb_nat = time.perf_counter() - t0
    p_lgb_nat = lgb_nat.predict_proba(X_te_cat)[:, 1]

    # 4. CatBoost Native Ordered Target Statistics + Oblivious Trees + Early Stopping
    # Đồng bộ ngân sách iterations=250, learning_rate=0.06 với XGBoost/LightGBM; dùng boosting_type="Plain" cho tập nhỏ trên CPU
    t0 = time.perf_counter()
    cb_nat = CatBoostClassifier(
        iterations=250,
        learning_rate=0.06,
        depth=4,
        boosting_type="Plain",
        one_hot_max_size=2,
        max_ctr_complexity=1,
        early_stopping_rounds=15,
        eval_metric="Logloss",
        random_seed=seed,
        allow_writing_files=False,
        verbose=0,
        thread_count=4,
    )
    cb_nat.fit(X_tr, y_tr, cat_features=cat_cols, eval_set=(X_val, y_val), use_best_model=True)
    t_cb_nat = time.perf_counter() - t0
    p_cb_nat = cb_nat.predict_proba(X_te)[:, 1]

    return [
        {
            "model": f"XGBoost + OHE ({X_tr_ohe.shape[1]} cols)",
            "best_iter": int(xgb_ohe.best_iteration) + 1,
            "time_s": round(t_xgb_ohe, 3),
            "test_logloss": round(float(log_loss(y_te, p_xgb_ohe)), 4),
            "test_auc": round(float(roc_auc_score(y_te, p_xgb_ohe)), 4),
        },
        {
            "model": f"XGBoost Native ({X_tr_cat.shape[1]} cols)",
            "best_iter": int(xgb_nat.best_iteration) + 1,
            "time_s": round(t_xgb_nat, 3),
            "test_logloss": round(float(log_loss(y_te, p_xgb_nat)), 4),
            "test_auc": round(float(roc_auc_score(y_te, p_xgb_nat)), 4),
        },
        {
            "model": f"LightGBM Native ({X_tr_cat.shape[1]} cols)",
            "best_iter": int(lgb_nat.best_iteration_),
            "time_s": round(t_lgb_nat, 3),
            "test_logloss": round(float(log_loss(y_te, p_lgb_nat)), 4),
            "test_auc": round(float(roc_auc_score(y_te, p_lgb_nat)), 4),
        },
        {
            "model": f"CatBoost Native ({X_tr.shape[1]} cols)",
            "best_iter": int(cb_nat.get_best_iteration()) + 1,
            "time_s": round(t_cb_nat, 3),
            "test_logloss": round(float(log_loss(y_te, p_cb_nat)), 4),
            "test_auc": round(float(roc_auc_score(y_te, p_cb_nat)), 4),
        },
    ]


def main() -> None:
    print("=== 1. Kiểm chứng tính tay XGBoost Split Gain và trọng số lá ===")
    xgb_math = verify_xgb_hand_example()
    print(f"g = {xgb_math['g']} | G_L={xgb_math['G_L']}, H_L={xgb_math['H_L']} -> w_L={xgb_math['w_L']:.4f}")
    print(f"G_R={xgb_math['G_R']}, H_R={xgb_math['H_R']} -> w_R={xgb_math['w_R']:.4f}")
    print(f"Gain (công thức bài báo) = {xgb_math['paper_gain']:.4f} | Gain nội bộ XGBoost = {xgb_math['xgb_raw_gain']:.4f}")
    print(f"gamma=5.9 -> dự đoán = {xgb_math['pred_gamma_5_9']} | gamma=6.1 (bị cắt tỉa) -> {xgb_math['pred_gamma_6_1']}")

    print("\n=== 2. Kiểm chứng tính tay Ordered Target Encoding (CatBoost) ===")
    cities = ["HN", "HCM", "HN", "DN", "HN"]
    y_city = np.array([1, 0, 1, 0, 0])
    enc_ordered = ordered_target_encoding(cities, y_city, prior=0.4, smoothing=1.0, permutation=[0, 1, 2, 3, 4])
    # So sánh với naive target encoding (rò rỉ nhãn chính hàng đó)
    naive_map = {c: float(np.mean(y_city[np.array(cities) == c])) for c in set(cities)}
    enc_naive = [round(naive_map[c], 4) for c in cities]
    print(f"Dữ liệu: cities={cities}, y={y_city.tolist()}, prior=0.4, a=1.0")
    print(f"Naive Target Encoding (rò rỉ nhãn): {enc_naive}")
    print(f"Ordered Target Encoding (an toàn):  {np.round(enc_ordered, 4).tolist()}")

    print("\n=== 3. So sánh Histogram Splitting và cơ chế mọc cây ===")
    growth_report = compare_hist_and_tree_growth(SEED)
    for row in growth_report["hist_rows"]:  # type: ignore[attr-defined]
        print(f"{row['method']:<18} | time={row['time_s']:<6}s | Test AUC={row['test_auc']:<6} | Test LogLoss={row['test_logloss']}")
    print("---")
    for row in growth_report["growth_rows"]:  # type: ignore[attr-defined]
        print(
            f"{row['label']:<36} | Train LogLoss={row['train_logloss']:<6} | "
            f"Test LogLoss={row['test_logloss']:<6} | Test AUC={row['test_auc']}"
        )

    print("\n=== 4. Xử lý biến phân loại gốc và Early Stopping trên dữ liệu bảng ===")
    cat_rows = compare_categorical_and_early_stopping(SEED)
    for row in cat_rows:
        print(
            f"{row['model']:<28} | best_trees={row['best_iter']:<3} | time={row['time_s']:<5}s | "
            f"Test LogLoss={row['test_logloss']:<6} | Test AUC={row['test_auc']}"
        )


if __name__ == "__main__":
    main()
