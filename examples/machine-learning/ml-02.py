"""ML-02: Dataset và tiền xử lý dữ liệu."""

from __future__ import annotations

import os

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.datasets import load_breast_cancer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler

SEED = 42


def build_loan_toy_dataset() -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
    """Tạo tập dữ liệu nhỏ (5 train, 2 test) để đối chiếu tính tay và thư viện."""
    df_train = pd.DataFrame(
        {
            "income": [14.0, 18.0, np.nan, 22.0, 26.0],
            "age": [23.0, 25.0, 26.0, 27.0, 29.0],
            "city": ["HN", "HCM", "HN", "DN", "HCM"],
        }
    )
    y_train = np.array([0, 0, 1, 1, 1], dtype=np.int64)

    df_test = pd.DataFrame(
        {
            "income": [16.0, np.nan],
            "age": [28.0, 30.0],
            "city": ["HCM", "DN"],
        }
    )
    y_test = np.array([0, 1], dtype=np.int64)
    return df_train, df_test, y_train, y_test


# === SNIPPET: scratch | Tự cài đặt tiền xử lý từ đầu bằng NumPy ===
class ScratchTabularPreprocessor:
    """Tiền xử lý bảng gồm Mean Imputation, StandardScaler và One-Hot Encoding."""

    def __init__(self) -> None:
        self.num_means_: np.ndarray | None = None
        self.scale_mean_: np.ndarray | None = None
        self.scale_std_: np.ndarray | None = None
        self.cat_fill_value_: str | None = None
        self.categories_: list[str] = []

    def fit(self, df: pd.DataFrame, num_cols: list[str], cat_col: str) -> "ScratchTabularPreprocessor":
        """Học mọi tham số thống kê và từ điển danh mục chỉ trên tập huấn luyện."""
        if df.empty:
            raise ValueError("Tập huấn luyện không được rỗng.")

        X_num = df[num_cols].to_numpy(dtype=np.float64)
        # Bỏ qua NaN khi tính trung bình điền khuyết trên tập train (phòng trường hợp cột rỗng hoàn toàn)
        means = np.nanmean(X_num, axis=0)
        self.num_means_ = np.where(np.isnan(means), 0.0, means)

        X_imputed = self._impute_numeric(X_num)
        self.scale_mean_ = np.mean(X_imputed, axis=0)
        # Dùng ddof=0 để khớp với công thức MLE và StandardScaler của scikit-learn
        std = np.std(X_imputed, axis=0, ddof=0)
        # Tránh chia cho 0 nếu một đặc trưng là hằng số trên tập train
        self.scale_std_ = np.where(std == 0.0, 1.0, std)

        # Học giá trị phổ biến nhất cho cột phân loại và sắp xếp danh mục theo bảng chữ cái
        modes = df[cat_col].dropna().astype(str).mode()
        self.cat_fill_value_ = str(modes.iloc[0]) if not modes.empty else "missing"
        filled_cats = df[cat_col].fillna(self.cat_fill_value_).astype(str)
        self.categories_ = sorted(filled_cats.unique().tolist())
        return self

    def _impute_numeric(self, X_num: np.ndarray) -> np.ndarray:
        assert self.num_means_ is not None
        out = X_num.copy()
        nan_mask = np.isnan(out)
        if nan_mask.any():
            col_indices = np.where(nan_mask)[1]
            out[nan_mask] = self.num_means_[col_indices]
        return out

    def transform(self, df: pd.DataFrame, num_cols: list[str], cat_col: str) -> np.ndarray:
        """Biến đổi dữ liệu mới dựa hoàn toàn trên tham số đã học từ tập train."""
        if (
            self.num_means_ is None
            or self.scale_mean_ is None
            or self.scale_std_ is None
            or self.cat_fill_value_ is None
        ):
            raise RuntimeError("Cần gọi fit() trên tập huấn luyện trước khi transform().")

        X_num = self._impute_numeric(df[num_cols].to_numpy(dtype=np.float64))
        X_scaled = (X_num - self.scale_mean_) / self.scale_std_

        # Điền khuyết phân loại bằng mode của tập train; giá trị lạ ở tập test cho hàng toàn số 0
        cats = df[cat_col].fillna(self.cat_fill_value_).astype(str).tolist()
        X_ohe = np.zeros((len(cats), len(self.categories_)), dtype=np.float64)
        cat_to_idx = {c: i for i, c in enumerate(self.categories_)}
        for row_idx, val in enumerate(cats):
            col_idx = cat_to_idx.get(val)
            if col_idx is not None:
                X_ohe[row_idx, col_idx] = 1.0

        return np.hstack([X_scaled, X_ohe])

    def fit_transform(self, df: pd.DataFrame, num_cols: list[str], cat_col: str) -> np.ndarray:
        return self.fit(df, num_cols, cat_col).transform(df, num_cols, cat_col)


# === SNIPPET: library | Đóng gói với ColumnTransformer và Pipeline trong scikit-learn ===
def build_sklearn_preprocessor(num_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
    """Tạo ColumnTransformer tách nhánh xử lý số và phân loại chống rò rỉ dữ liệu."""
    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="mean")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, num_cols),
            ("cat", categorical_pipe, cat_cols),
        ]
    )


# === SNIPPET: scaling_leakage | Thí nghiệm ảnh hưởng của Scaling và Data Leakage ===
def run_scaling_and_leakage_demo() -> dict[str, float]:
    """Đo tác động của Feature Scaling trên Breast Cancer và bẫy Data Leakage."""
    data = load_breast_cancer()
    X_bc = data.data.astype(np.float64)
    y_bc = data.target.astype(np.int64)

    # Chia train/test có phân tầng để giữ nguyên tỷ lệ hai lớp
    X_tr, X_te, y_tr, y_te = train_test_split(
        X_bc, y_bc, test_size=0.3, random_state=SEED, stratify=y_bc
    )

    # 1. KNN không chuẩn hóa: đặc trưng diện tích (~1000) lấn át độ mịn (~0.01)
    knn_raw = KNeighborsClassifier(n_neighbors=5)
    knn_raw.fit(X_tr, y_tr)
    acc_knn_raw = float(accuracy_score(y_te, knn_raw.predict(X_te)))

    # 2. KNN kèm StandardScaler trong Pipeline: khoảng cách Euclidean công bằng hơn
    knn_pipe = Pipeline([("scaler", StandardScaler()), ("clf", KNeighborsClassifier(n_neighbors=5))])
    knn_pipe.fit(X_tr, y_tr)
    acc_knn_scaled = float(accuracy_score(y_te, knn_pipe.predict(X_te)))

    # 3. Thí nghiệm mô phỏng Data Leakage: tạo nhiễu thuần ngẫu nhiên (không liên quan y)
    # Nếu chọn đặc trưng hoặc điền khuyết/scale sai trên toàn bộ dữ liệu trước khi tách,
    # kết quả kiểm tra bị lạc quan giả tạo dù đặc trưng thật sự vô nghĩa.
    rng = np.random.default_rng(SEED)
    n_samples, n_noise_features = 120, 400
    X_noise = rng.normal(loc=0.0, scale=1.0, size=(n_samples, n_noise_features))
    y_noise = rng.integers(0, 2, size=n_samples)

    # Cách SAI: tính tương quan với y trên toàn bộ 120 mẫu rồi mới chia train/test
    X_c = X_noise - X_noise.mean(axis=0)
    y_c = y_noise - y_noise.mean()
    corrs = np.abs((X_c.T @ y_c) / (np.linalg.norm(X_c, axis=0) * np.linalg.norm(y_c) + 1e-12))
    top_k_leaky = np.argsort(corrs)[-10:]
    X_l_tr, X_l_te, y_l_tr, y_l_te = train_test_split(
        X_noise[:, top_k_leaky], y_noise, test_size=0.3, random_state=SEED, stratify=y_noise
    )
    clf_leaky = LogisticRegression(random_state=SEED, max_iter=500).fit(X_l_tr, y_l_tr)
    acc_leaky = float(accuracy_score(y_l_te, clf_leaky.predict(X_l_te)))

    # Cách ĐÚNG: tách train/test trước, chỉ chọn top-10 đặc trưng trên tập train
    X_n_tr, X_n_te, y_n_tr, y_n_te = train_test_split(
        X_noise, y_noise, test_size=0.3, random_state=SEED, stratify=y_noise
    )
    X_tr_c = X_n_tr - X_n_tr.mean(axis=0)
    y_tr_c = y_n_tr - y_n_tr.mean()
    train_corrs = np.abs(
        (X_tr_c.T @ y_tr_c) / (np.linalg.norm(X_tr_c, axis=0) * np.linalg.norm(y_tr_c) + 1e-12)
    )
    top_k_clean = np.argsort(train_corrs)[-10:]
    clf_clean = LogisticRegression(random_state=SEED, max_iter=500).fit(X_n_tr[:, top_k_clean], y_n_tr)
    acc_clean = float(accuracy_score(y_n_te, clf_clean.predict(X_n_te[:, top_k_clean])))

    return {
        "acc_knn_raw": round(acc_knn_raw, 4),
        "acc_knn_scaled": round(acc_knn_scaled, 4),
        "acc_noise_leaky": round(acc_leaky, 4),
        "acc_noise_clean": round(acc_clean, 4),
    }


def main() -> None:
    df_train, df_test, y_train, y_test = build_loan_toy_dataset()
    num_cols = ["income", "age"]
    cat_cols = ["city"]

    print("=== 1. Đối chiếu tự cài đặt (NumPy) và scikit-learn ===")
    scratch = ScratchTabularPreprocessor()
    X_train_scratch = scratch.fit_transform(df_train, num_cols, "city")
    X_test_scratch = scratch.transform(df_test, num_cols, "city")

    sk_ct = build_sklearn_preprocessor(num_cols, cat_cols)
    X_train_sk = sk_ct.fit_transform(df_train)
    X_test_sk = sk_ct.transform(df_test)

    max_diff_train = float(np.max(np.abs(X_train_scratch - X_train_sk)))
    max_diff_test = float(np.max(np.abs(X_test_scratch - X_test_sk)))

    print("Trung bình điền khuyết train (income, age):", scratch.num_means_.round(4).tolist())
    print("Mean & Std chuẩn hóa train (ddof=0):", scratch.scale_mean_.round(4).tolist(), scratch.scale_std_.round(4).tolist())
    print("Danh mục One-Hot:", scratch.categories_)
    print("X_train sau tiền xử lý (5, 5):")
    print(np.round(X_train_scratch, 4))
    print("X_test sau tiền xử lý (2, 5):")
    print(np.round(X_test_scratch, 4))
    print(f"Sai khác lớn nhất Scratch vs sklearn: train={max_diff_train:.2e}, test={max_diff_test:.2e}")

    # Kiểm tra MinMaxScaler trên tập train và test (lưu ý giá trị test có thể vượt [0, 1])
    imp_only = SimpleImputer(strategy="mean")
    X_tr_imp = imp_only.fit_transform(df_train[num_cols])
    X_te_imp = imp_only.transform(df_test[num_cols])
    mm = MinMaxScaler()
    X_tr_mm = mm.fit_transform(X_tr_imp)
    X_te_mm = mm.transform(X_te_imp)
    print("\n=== 2. MinMaxScaler trên tập train và tập test ===")
    print("X_train MinMax:\n", np.round(X_tr_mm, 4))
    print("X_test MinMax:\n", np.round(X_te_mm, 4))

    # Đóng gói toàn bộ vào Pipeline hoàn chỉnh với LogisticRegression
    full_pipe = Pipeline(
        steps=[
            ("preprocess", build_sklearn_preprocessor(num_cols, cat_cols)),
            ("clf", LogisticRegression(random_state=SEED)),
        ]
    )
    full_pipe.fit(df_train, y_train)
    preds = full_pipe.predict(df_test)
    print("\n=== 3. Dự đoán bằng Pipeline hoàn chỉnh ===")
    print("Nhãn thật y_test:", y_test.tolist(), "| Dự đoán:", preds.tolist())

    print("\n=== 4. Thực nghiệm Scaling và Data Leakage ===")
    metrics = run_scaling_and_leakage_demo()
    print(
        f"Breast Cancer KNN (raw vs scaled): {metrics['acc_knn_raw']} -> {metrics['acc_knn_scaled']}"
    )
    print(
        f"Dữ liệu nhiễu thuần túy (Leakage vs Clean): {metrics['acc_noise_leaky']} vs {metrics['acc_noise_clean']}"
    )

    # Lưu ý không gọi plt.show() để chạy an toàn không cần giao diện đồ họa
    fig, ax = plt.subplots(figsize=(6, 3.5))
    labels = ["KNN Raw", "KNN Scaled", "Noise Leaky", "Noise Clean"]
    vals = [
        metrics["acc_knn_raw"],
        metrics["acc_knn_scaled"],
        metrics["acc_noise_leaky"],
        metrics["acc_noise_clean"],
    ]
    ax.bar(labels, vals, color=["#94a3b8", "#2563eb", "#dc2626", "#16a34a"])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Accuracy")
    ax.set_title("Tác động của Feature Scaling và Data Leakage")
    plt.tight_layout()
    plt.close(fig)


if __name__ == "__main__":
    main()
