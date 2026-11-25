"""ML-21: Feature Engineering và Feature Selection (Out-of-Fold Target Encoding, Permutation Importance và Causal vs Predictive)."""

from __future__ import annotations

import os

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import mean_squared_error, r2_score, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder

SEED = 42


# === SNIPPET: oof_target_encoder | Cài đặt Out-of-Fold Smoothed Target Encoding ===
class OutOfFoldTargetEncoder(BaseEstimator, TransformerMixin):
    """Mã hóa biến phân loại theo kỳ vọng mục tiêu có làm trơn và chống rò rỉ ngoài fold.

    Trong fit_transform(X, y): dùng K-fold nội bộ để mỗi mẫu chỉ được mã hóa từ
    các mẫu nằm ngoài fold chứa nó, tránh nhãn y của chính mẫu đó lọt vào đặc trưng.
    Trong transform(X): dùng thống kê toàn bộ tập fit (an toàn cho val/test).
    """

    def __init__(self, smoothing: float = 10.0, n_splits: int = 5, random_state: int = SEED) -> None:
        if smoothing < 0.0:
            raise ValueError("smoothing phải không âm (>= 0).")
        if n_splits < 2:
            raise ValueError("n_splits phải >= 2.")
        self.smoothing = float(smoothing)
        self.n_splits = int(n_splits)
        self.random_state = int(random_state)

    @staticmethod
    def _compute_mapping(col: np.ndarray, y: np.ndarray, smoothing: float) -> tuple[dict[object, float], float]:
        global_mean = float(np.mean(y))
        series = pd.Series(y).groupby(col, sort=False)
        counts = series.count()
        means = series.mean()
        # Làm trơn Bayes: kéo giá trị của nhãn ít mẫu về trung bình toàn cục
        smoothed = (counts * means + smoothing * global_mean) / (counts + smoothing)
        return smoothed.to_dict(), global_mean

    def fit(self, X: np.ndarray | pd.DataFrame, y: np.ndarray) -> "OutOfFoldTargetEncoder":
        X_arr = np.asarray(X, dtype=object)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(-1, 1)
        y_arr = np.asarray(y, dtype=np.float64)
        self.mappings_: list[dict[object, float]] = []
        self.global_mean_ = float(np.mean(y_arr))
        for j in range(X_arr.shape[1]):
            mapping, _ = self._compute_mapping(X_arr[:, j], y_arr, self.smoothing)
            self.mappings_.append(mapping)
        return self

    def transform(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        X_arr = np.asarray(X, dtype=object)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(-1, 1)
        n_samples, n_cols = X_arr.shape
        out = np.empty((n_samples, n_cols), dtype=np.float64)
        for j in range(n_cols):
            mapping = self.mappings_[j]
            default_val = self.global_mean_
            out[:, j] = [mapping.get(val, default_val) for val in X_arr[:, j]]
        return out

    def fit_transform(self, X: np.ndarray | pd.DataFrame, y: np.ndarray | None = None) -> np.ndarray:
        if y is None:
            raise ValueError("Cần truyền biến mục tiêu y khi fit_transform.")
        X_arr = np.asarray(X, dtype=object)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(-1, 1)
        y_arr = np.asarray(y, dtype=np.float64)
        n_samples, n_cols = X_arr.shape
        oof_encoded = np.empty((n_samples, n_cols), dtype=np.float64)

        is_binary = len(np.unique(y_arr)) <= 2 and set(np.unique(y_arr)).issubset({0.0, 1.0})
        if is_binary:
            min_class_count = int(np.min(np.unique(y_arr, return_counts=True)[1]))
            eff_splits = min(self.n_splits, max(2, min_class_count))
            splitter = StratifiedKFold(n_splits=eff_splits, shuffle=True, random_state=self.random_state)
            split_iter = list(splitter.split(X_arr, y_arr))
        else:
            eff_splits = min(self.n_splits, n_samples)
            splitter = KFold(n_splits=eff_splits, shuffle=True, random_state=self.random_state)
            split_iter = list(splitter.split(X_arr))

        for tr_idx, val_idx in split_iter:
            for j in range(n_cols):
                fold_map, fold_global = self._compute_mapping(X_arr[tr_idx, j], y_arr[tr_idx], self.smoothing)
                oof_encoded[val_idx, j] = [fold_map.get(val, fold_global) for val in X_arr[val_idx, j]]

        # Lưu bảng ánh xạ trên toàn tập train để dùng sau này cho val/test
        self.fit(X_arr, y_arr)
        return oof_encoded


def verify_hand_worked_example() -> None:
    """Kiểm chứng ví dụ tính bằng tay về OOF Target Encoding và Permutation Importance."""
    print("=== 1. KIỂM CHỨNG VÍ DỤ TÍNH BẰNG TAY ===")

    # Phần A: Out-of-Fold Smoothed Target Encoding trên 6 mẫu, 2 fold, smoothing m = 2.0
    cities = np.array(["HN", "HN", "HCM", "HN", "HCM", "DN"], dtype=object).reshape(-1, 1)
    y_hand = np.array([1.0, 0.0, 1.0, 1.0, 0.0, 0.0])
    folds = [(np.array([3, 4, 5]), np.array([0, 1, 2])), (np.array([0, 1, 2]), np.array([3, 4, 5]))]

    oof_hand = np.zeros(len(y_hand), dtype=np.float64)
    for tr_idx, va_idx in folds:
        f_map, f_global = OutOfFoldTargetEncoder._compute_mapping(cities[tr_idx, 0], y_hand[tr_idx], smoothing=2.0)
        oof_hand[va_idx] = [f_map.get(v, f_global) for v in cities[va_idx, 0]]

    full_map, full_global = OutOfFoldTargetEncoder._compute_mapping(cities[:, 0], y_hand, smoothing=2.0)
    print(f"OOF Target Encoding (m=2.0): {np.round(oof_hand, 4).tolist()}")
    print(
        f"Test mapping (global={full_global:.4f}): HN={full_map['HN']:.4f}, "
        f"HCM={full_map['HCM']:.4f}, DN={full_map['DN']:.4f}, Unknown={full_global:.4f}"
    )

    # Phần B: Permutation Importance với mô hình f(x1, x2) = 2 * x1 trên 4 mẫu validation
    X_val_hand = np.array([[1.0, 5.0], [2.0, 3.0], [3.0, 8.0], [4.0, 2.0]])
    y_val_hand = np.array([2.0, 4.0, 6.0, 8.0])

    def predict_fn(X_in: np.ndarray) -> np.ndarray:
        return 2.0 * X_in[:, 0]

    base_score = -float(mean_squared_error(y_val_hand, predict_fn(X_val_hand)))
    # Hoán vị cột 1 thành [3, 1, 4, 2] và cột 2 thành [8, 5, 2, 3]
    X_perm_1 = X_val_hand.copy()
    X_perm_1[:, 0] = np.array([3.0, 1.0, 4.0, 2.0])
    score_perm_1 = -float(mean_squared_error(y_val_hand, predict_fn(X_perm_1)))

    X_perm_2 = X_val_hand.copy()
    X_perm_2[:, 1] = np.array([8.0, 5.0, 2.0, 3.0])
    score_perm_2 = -float(mean_squared_error(y_val_hand, predict_fn(X_perm_2)))

    print(
        f"Hand Permutation Importance (-MSE): base={base_score:.2f}, "
        f"PI_1={base_score - score_perm_1:.2f}, PI_2={base_score - score_perm_2:.2f}"
    )


def build_tabular_dataset(n_samples: int = 2400, seed: int = SEED) -> tuple[pd.DataFrame, np.ndarray]:
    """Tạo bộ dữ liệu bảng tổng hợp có biến lệch phải, chu kỳ, biến phân loại nhiều nhãn và biến nhiễu."""
    rng = np.random.default_rng(seed)

    income = rng.lognormal(mean=2.5, sigma=0.75, size=n_samples)
    debt_ratio_true = np.clip(rng.beta(2.0, 4.5, size=n_samples), 0.02, 0.95)
    debt = income * debt_ratio_true * (1.0 + rng.normal(0.0, 0.08, size=n_samples))
    hour = rng.integers(0, 24, size=n_samples)

    # 20 khu vực thật có tỷ lệ rủi ro khác nhau + 160 mã giao dịch nhiễu thuần túy
    n_regions = 20
    region_probs = rng.uniform(-1.5, 1.5, size=n_regions)
    region_weights = np.exp(-0.08 * np.arange(n_regions))
    region_weights /= np.sum(region_weights)
    region_ids = rng.choice(n_regions, size=n_samples, p=region_weights)
    region_col = np.array([f"REG_{r:02d}" for r in region_ids], dtype=object)

    # Biến phân loại có cardinality cao (160 nhãn) nhưng hoàn toàn ngẫu nhiên, không mang thông tin thật
    noise_cat = np.array([f"ID_{k:03d}" for k in rng.integers(0, 160, size=n_samples)], dtype=object)

    # Hai biến tương quan mạnh với nhau (đa cộng tuyến) đều chứa cùng một tín hiệu
    latent_credit = rng.normal(0.0, 1.0, size=n_samples)
    corr_a = latent_credit + rng.normal(0.0, 0.15, size=n_samples)
    corr_b = latent_credit + rng.normal(0.0, 0.15, size=n_samples)
    noise_num = rng.normal(0.0, 1.0, size=n_samples)

    # Quy luật sinh nhãn y: phụ thuộc vào log(income), debt/income, giờ ban đêm (cos đạt đỉnh tại nửa đêm), region, latent_credit
    night_risk = 0.8 * np.cos(2.0 * np.pi * hour / 24.0)
    logit = (
        -1.1
        - 0.75 * np.log1p(income)
        + 2.8 * (debt / np.maximum(income, 1e-3))
        + night_risk
        + 1.15 * region_probs[region_ids]
        - 0.9 * latent_credit
        + rng.normal(0.0, 0.45, size=n_samples)
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    y = rng.binomial(1, prob).astype(int)

    df = pd.DataFrame(
        {
            "income": income,
            "debt": debt,
            "hour": hour,
            "corr_a": corr_a,
            "corr_b": corr_b,
            "noise_num": noise_num,
            "region": region_col,
            "noise_cat": noise_cat,
        }
    )
    return df, y


# === SNIPPET: leakage_and_encoding_comparison | So sánh Target Encoding rò rỉ và Out-of-Fold Target Encoding ===
def compare_target_encoding(df_dev: pd.DataFrame, y_dev: np.ndarray, df_test: pd.DataFrame, y_test: np.ndarray) -> None:
    """Chứng minh sai lệch do Naive Target Encoding không OOF so với OOF Target Encoding sạch."""
    print("\n=== 2. SO SÁNH TARGET ENCODING: NAIVE (RÒ RỈ) VS OOF VS ONE-HOT ===")
    num_cols = ["income", "debt", "hour", "corr_a", "corr_b", "noise_num"]
    cat_cols = ["region", "noise_cat"]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    # 1. Naive In-Fold Target Encoding (smoothing=0.5): fit và transform trên chính train_fold (rò rỉ y)
    train_scores_naive, val_scores_naive = [], []
    for tr_idx, va_idx in skf.split(df_dev, y_dev):
        te = OutOfFoldTargetEncoder(smoothing=0.5)
        te.fit(df_dev.iloc[tr_idx][cat_cols], y_dev[tr_idx])
        X_tr = np.hstack([df_dev.iloc[tr_idx][num_cols].to_numpy(), te.transform(df_dev.iloc[tr_idx][cat_cols])])
        X_va = np.hstack([df_dev.iloc[va_idx][num_cols].to_numpy(), te.transform(df_dev.iloc[va_idx][cat_cols])])
        clf = HistGradientBoostingClassifier(max_depth=4, max_iter=60, random_state=SEED).fit(X_tr, y_dev[tr_idx])
        train_scores_naive.append(roc_auc_score(y_dev[tr_idx], clf.predict_proba(X_tr)[:, 1]))
        val_scores_naive.append(roc_auc_score(y_dev[va_idx], clf.predict_proba(X_va)[:, 1]))

    # 2. One-Hot Encoding (drop hiếm) trong ColumnTransformer
    val_scores_ohe = []
    for tr_idx, va_idx in skf.split(df_dev, y_dev):
        pre = ColumnTransformer(
            [
                ("num", StandardScaler(), num_cols),
                ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=5, sparse_output=False), cat_cols),
            ]
        )
        pipe = Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=1000, random_state=SEED))])
        pipe.fit(df_dev.iloc[tr_idx], y_dev[tr_idx])
        val_scores_ohe.append(roc_auc_score(y_dev[va_idx], pipe.predict_proba(df_dev.iloc[va_idx])[:, 1]))

    # 3. Out-of-Fold Target Encoding tự cài đặt (smoothing=10.0) bên trong từng fold
    train_scores_oof, val_scores_oof = [], []
    for tr_idx, va_idx in skf.split(df_dev, y_dev):
        te = OutOfFoldTargetEncoder(smoothing=10.0, n_splits=5, random_state=SEED)
        cat_tr = te.fit_transform(df_dev.iloc[tr_idx][cat_cols], y_dev[tr_idx])
        cat_va = te.transform(df_dev.iloc[va_idx][cat_cols])
        X_tr = np.hstack([df_dev.iloc[tr_idx][num_cols].to_numpy(), cat_tr])
        X_va = np.hstack([df_dev.iloc[va_idx][num_cols].to_numpy(), cat_va])
        clf = HistGradientBoostingClassifier(max_depth=4, max_iter=60, random_state=SEED).fit(X_tr, y_dev[tr_idx])
        train_scores_oof.append(roc_auc_score(y_dev[tr_idx], clf.predict_proba(X_tr)[:, 1]))
        val_scores_oof.append(roc_auc_score(y_dev[va_idx], clf.predict_proba(X_va)[:, 1]))

    # 4. Đối chiếu sklearn.preprocessing.TargetEncoder (tích hợp OOF cross-fitting)
    val_scores_sk = []
    for tr_idx, va_idx in skf.split(df_dev, y_dev):
        pre = ColumnTransformer(
            [
                ("num", "passthrough", num_cols),
                ("cat", TargetEncoder(cv=5, smooth="auto", random_state=SEED), cat_cols),
            ]
        )
        pipe = Pipeline([("pre", pre), ("clf", HistGradientBoostingClassifier(max_depth=4, max_iter=60, random_state=SEED))])
        pipe.fit(df_dev.iloc[tr_idx], y_dev[tr_idx])
        val_scores_sk.append(roc_auc_score(y_dev[va_idx], pipe.predict_proba(df_dev.iloc[va_idx])[:, 1]))

    # Đánh giá cuối trên Test sạch
    te_naive_fin = OutOfFoldTargetEncoder(smoothing=0.5).fit(df_dev[cat_cols], y_dev)
    X_dev_naive = np.hstack([df_dev[num_cols].to_numpy(), te_naive_fin.transform(df_dev[cat_cols])])
    X_test_naive = np.hstack([df_test[num_cols].to_numpy(), te_naive_fin.transform(df_test[cat_cols])])
    test_auc_naive = roc_auc_score(
        y_test,
        HistGradientBoostingClassifier(max_depth=4, max_iter=60, random_state=SEED)
        .fit(X_dev_naive, y_dev)
        .predict_proba(X_test_naive)[:, 1],
    )

    te_oof_fin = OutOfFoldTargetEncoder(smoothing=10.0, n_splits=5, random_state=SEED)
    X_dev_oof = np.hstack([df_dev[num_cols].to_numpy(), te_oof_fin.fit_transform(df_dev[cat_cols], y_dev)])
    X_test_oof = np.hstack([df_test[num_cols].to_numpy(), te_oof_fin.transform(df_test[cat_cols])])
    test_auc_oof = roc_auc_score(
        y_test,
        HistGradientBoostingClassifier(max_depth=4, max_iter=60, random_state=SEED)
        .fit(X_dev_oof, y_dev)
        .predict_proba(X_test_oof)[:, 1],
    )

    print(
        f"Naive In-Fold TE (rò rỉ) | Train AUC={np.mean(train_scores_naive):.4f} | "
        f"CV Val AUC={np.mean(val_scores_naive):.4f} | Test AUC={test_auc_naive:.4f}"
    )
    print(f"One-Hot + LogReg         | CV Val AUC={np.mean(val_scores_ohe):.4f}")
    print(
        f"OOF Smoothed TE (tự viết)| Train AUC={np.mean(train_scores_oof):.4f} | "
        f"CV Val AUC={np.mean(val_scores_oof):.4f} | Test AUC={test_auc_oof:.4f}"
    )
    print(f"sklearn TargetEncoder    | CV Val AUC={np.mean(val_scores_sk):.4f}")


# === SNIPPET: feature_engineering_and_selection | Tạo đặc trưng phi tuyến và Permutation Importance ===
def engineer_numeric_features(df: pd.DataFrame) -> pd.DataFrame:
    """Tạo đặc trưng mới phản ánh quy luật nghiệp vụ mà không chạm vào biến mục tiêu."""
    out = pd.DataFrame(index=df.index)
    out["log_income"] = np.log1p(df["income"])
    out["debt_to_income"] = df["debt"] / np.maximum(df["income"], 1e-3)
    out["sin_hour"] = np.sin(2.0 * np.pi * df["hour"] / 24.0)
    out["cos_hour"] = np.cos(2.0 * np.pi * df["hour"] / 24.0)
    out["corr_a"] = df["corr_a"]
    out["corr_b"] = df["corr_b"]
    out["noise_num"] = df["noise_num"]
    return out


def demo_feature_engineering_and_permutation(
    df_dev: pd.DataFrame, y_dev: np.ndarray, df_test: pd.DataFrame, y_test: np.ndarray
) -> None:
    """Minh họa tác dụng của Feature Engineering, Permutation Importance và ảnh hưởng đa cộng tuyến."""
    print("\n=== 3. FEATURE ENGINEERING VÀ PERMUTATION IMPORTANCE ===")
    df_dev_eng = engineer_numeric_features(df_dev)
    df_test_eng = engineer_numeric_features(df_test)

    # Tách một tập validation sạch (25% của Dev) để đo Permutation Importance
    idx_tr, idx_va = train_test_split(
        np.arange(len(df_dev)), test_size=0.25, stratify=y_dev, random_state=SEED
    )

    # 1. Pipeline chưa tạo đặc trưng (chỉ dùng biến thô + OOF TE)
    te_raw = OutOfFoldTargetEncoder(smoothing=10.0, n_splits=5, random_state=SEED)
    raw_num_cols = ["income", "debt", "hour", "corr_a", "corr_b", "noise_num"]
    cat_cols = ["region", "noise_cat"]
    X_tr_raw = np.hstack([df_dev.iloc[idx_tr][raw_num_cols].to_numpy(), te_raw.fit_transform(df_dev.iloc[idx_tr][cat_cols], y_dev[idx_tr])])
    X_va_raw = np.hstack([df_dev.iloc[idx_va][raw_num_cols].to_numpy(), te_raw.transform(df_dev.iloc[idx_va][cat_cols])])

    scaler_raw = StandardScaler()
    clf_raw = LogisticRegression(max_iter=1000, random_state=SEED).fit(scaler_raw.fit_transform(X_tr_raw), y_dev[idx_tr])
    auc_raw = roc_auc_score(y_dev[idx_va], clf_raw.predict_proba(scaler_raw.transform(X_va_raw))[:, 1])

    # 2. Pipeline đã tạo đặc trưng (log_income, debt_to_income, sin/cos hour + OOF TE)
    te_eng = OutOfFoldTargetEncoder(smoothing=10.0, n_splits=5, random_state=SEED)
    X_tr_eng = np.hstack([df_dev_eng.iloc[idx_tr].to_numpy(), te_eng.fit_transform(df_dev.iloc[idx_tr][cat_cols], y_dev[idx_tr])])
    X_va_eng = np.hstack([df_dev_eng.iloc[idx_va].to_numpy(), te_eng.transform(df_dev.iloc[idx_va][cat_cols])])
    feat_names = list(df_dev_eng.columns) + ["te_region", "te_noise_cat"]

    pipe_eng = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, random_state=SEED))])
    pipe_eng.fit(X_tr_eng, y_dev[idx_tr])
    auc_eng = roc_auc_score(y_dev[idx_va], pipe_eng.predict_proba(X_va_eng)[:, 1])
    print(f"LogReg Val ROC-AUC (trước FE): {auc_raw:.4f} -> (sau FE): {auc_eng:.4f}")

    # Huấn luyện RandomForest trên đặc trưng sau FE để đối chiếu MDI (trên train) với Permutation Importance (trên validation)
    rf_all = RandomForestClassifier(n_estimators=80, max_depth=6, random_state=SEED).fit(X_tr_eng, y_dev[idx_tr])
    auc_rf_all = roc_auc_score(y_dev[idx_va], rf_all.predict_proba(X_va_eng)[:, 1])
    perm = permutation_importance(
        rf_all, X_va_eng, y_dev[idx_va], scoring="roc_auc", n_repeats=10, random_state=SEED
    )
    order = np.argsort(perm.importances_mean)[::-1]
    print(f"RandomForest Val ROC-AUC (đủ 9 đặc trưng): {auc_rf_all:.4f}")
    print("So sánh MDI (trên Train) và Permutation Importance (trên Validation):")
    for idx in order:
        print(
            f"  {feat_names[idx]:<15} | MDI(train)={rf_all.feature_importances_[idx]:.4f} | "
            f"PI(val)={perm.importances_mean[idx]:+.4f} +/- {perm.importances_std[idx]:.4f}"
        )

    # Bỏ các biến nhiễu và 1 biến trùng lặp (corr_b, noise_num, te_noise_cat, sin_hour) để kiểm tra độ gọn và đa cộng tuyến
    keep_cols = ["log_income", "debt_to_income", "cos_hour", "corr_a", "te_region"]
    keep_idx = [feat_names.index(c) for c in keep_cols]
    rf_sel = RandomForestClassifier(n_estimators=80, max_depth=6, random_state=SEED).fit(
        X_tr_eng[:, keep_idx], y_dev[idx_tr]
    )
    perm_sel = permutation_importance(
        rf_sel, X_va_eng[:, keep_idx], y_dev[idx_va], scoring="roc_auc", n_repeats=10, random_state=SEED
    )
    auc_rf_sel = roc_auc_score(y_dev[idx_va], rf_sel.predict_proba(X_va_eng[:, keep_idx])[:, 1])
    print(f"Sau chọn đặc trưng ({len(keep_cols)}/{len(feat_names)} cột): Val AUC={auc_rf_sel:.4f}")
    print(
        f"  corr_a khi bỏ corr_b: PI(val)={perm_sel.importances_mean[keep_cols.index('corr_a')]:+.4f} "
        f"(tăng mạnh so với lúc chia sẻ thông tin với corr_b!)"
    )

    # Đánh giá cuối trên Test sạch
    te_fin = OutOfFoldTargetEncoder(smoothing=10.0, n_splits=5, random_state=SEED)
    X_dev_fin = np.hstack([df_dev_eng.to_numpy(), te_fin.fit_transform(df_dev[cat_cols], y_dev)])
    X_test_fin = np.hstack([df_test_eng.to_numpy(), te_fin.transform(df_test[cat_cols])])
    rf_all_fin = RandomForestClassifier(n_estimators=80, max_depth=6, random_state=SEED).fit(X_dev_fin, y_dev)
    rf_sel_fin = RandomForestClassifier(n_estimators=80, max_depth=6, random_state=SEED).fit(
        X_dev_fin[:, keep_idx], y_dev
    )
    auc_test_all = roc_auc_score(y_test, rf_all_fin.predict_proba(X_test_fin)[:, 1])
    auc_test_sel = roc_auc_score(y_test, rf_sel_fin.predict_proba(X_test_fin[:, keep_idx])[:, 1])
    print(f"Test sạch: Đầy đủ 9 đặc trưng AUC={auc_test_all:.4f} | Chọn 5 đặc trưng AUC={auc_test_sel:.4f}")


# === SNIPPET: predictive_vs_causal | Phân biệt Predictive Importance và Causal Importance ===
def demo_predictive_vs_causal_importance(seed: int = SEED) -> None:
    """Chứng minh một đặc trưng có Predictive Importance rất cao có thể có Causal Effect bằng 0."""
    print("\n=== 4. PREDICTIVE FEATURE IMPORTANCE VS CAUSAL IMPORTANCE ===")
    rng = np.random.default_rng(seed)
    n = 2000

    # Mô hình nhân quả cấu trúc (SCM) với biến nhiễu chung ẩn U không quan sát được
    U = rng.normal(0.0, 1.0, size=n)
    x_causal = rng.normal(0.0, 1.0, size=n)
    # x_proxy chỉ phản ánh biến ẩn U, hoàn toàn KHÔNG gây ra Y
    x_proxy = 1.2 * U + rng.normal(0.0, 0.25, size=n)
    x_noise = rng.normal(0.0, 1.0, size=n)
    y = 2.0 * x_causal + 3.0 * U + rng.normal(0.0, 0.5, size=n)

    X_obs = np.column_stack([x_causal, x_proxy, x_noise])
    names = ["x_causal", "x_proxy", "x_noise"]
    X_tr, X_va, y_tr, y_va = train_test_split(X_obs, y, test_size=0.3, random_state=seed)

    reg_rf = RandomForestRegressor(n_estimators=80, max_depth=8, random_state=seed).fit(X_tr, y_tr)
    reg_lin = Ridge(alpha=1.0).fit(X_tr, y_tr)
    perm_rf = permutation_importance(reg_rf, X_va, y_va, scoring="r2", n_repeats=10, random_state=seed)

    # Can thiệp thật theo toán tử do(X_j <- X_j + 1) trong SCM để đo hiệu ứng nhân quả thực sự
    y_do_causal = 2.0 * (x_causal + 1.0) + 3.0 * U
    y_do_proxy = 2.0 * x_causal + 3.0 * U  # Tăng x_proxy không thay đổi U hay Y!
    y_base_scm = 2.0 * x_causal + 3.0 * U

    causal_effects = {
        "x_causal": float(np.mean(y_do_causal - y_base_scm)),
        "x_proxy": float(np.mean(y_do_proxy - y_base_scm)),
        "x_noise": 0.0,
    }

    print(f"R2 trên Validation: Ridge={r2_score(y_va, reg_lin.predict(X_va)):.4f}, RF={r2_score(y_va, reg_rf.predict(X_va)):.4f}")
    for i, name in enumerate(names):
        corr = float(np.corrcoef(X_obs[:, i], y)[0, 1])
        print(
            f"  {name:<10} | Corr(X,Y)={corr:+.4f} | Ridge coef={reg_lin.coef_[i]:+.4f} | "
            f"RF PermImp={perm_rf.importances_mean[i]:+.4f} | True Causal do(+1)={causal_effects[name]:+.4f}"
        )


def main() -> None:
    verify_hand_worked_example()
    df, y = build_tabular_dataset(n_samples=2400, seed=SEED)
    df_dev, df_test, y_dev, y_test = train_test_split(df, y, test_size=0.25, stratify=y, random_state=SEED)
    print(f"\nDataset: shape={df.shape}, positive rate={np.mean(y)*100:.2f}% | Dev={len(df_dev)}, Test={len(df_test)}")

    compare_target_encoding(df_dev, y_dev, df_test, y_test)
    demo_feature_engineering_and_permutation(df_dev, y_dev, df_test, y_test)
    demo_predictive_vs_causal_importance(seed=SEED)


if __name__ == "__main__":
    main()
