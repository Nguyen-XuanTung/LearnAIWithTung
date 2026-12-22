"""PY-04: Debugging Python, quản lý môi trường ảo (.venv), requirements và Google Colab."""

from __future__ import annotations

import importlib.metadata
import logging
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
DATA_PATH = Path(__file__).resolve().parents[2] / "datasets" / "housing_prices.csv"
GITHUB_RAW_URL = "https://raw.githubusercontent.com/Nguyen-XuanTung/LearnAIWithTung/main/datasets/housing_prices.csv"

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger("py04")


# === SNIPPET: traceback_debug | Đọc traceback và kiểm chứng shape bằng assertion ===
def predict_linear_checked(X: np.ndarray, weights: np.ndarray, bias: float) -> np.ndarray:
    """Thực hiện nhân ma trận an toàn với các kiểm tra tiền điều kiện rõ ràng."""
    if not isinstance(X, np.ndarray) or not isinstance(weights, np.ndarray):
        raise TypeError("X và weights phải là numpy.ndarray.")
    if X.ndim != 2:
        raise ValueError(f"Kỳ vọng X là mảng 2D (n, d), nhận được shape={X.shape}.")
    if weights.ndim != 1:
        raise ValueError(f"Kỳ vọng weights là vector 1D (d,), nhận được shape={weights.shape}.")
    if X.shape[1] != weights.shape[0]:
        raise ValueError(
            f"Lệch chiều đặc trưng: X có {X.shape[1]} cột nhưng weights có {weights.shape[0]} phần tử."
        )
    if np.isnan(X).any() or np.isnan(weights).any():
        raise ValueError("Đầu vào chứa NaN; cần xử lý giá trị thiếu trước khi dự đoán.")
    return X @ weights + bias


def inspect_traceback_example() -> str:
    """Mô phỏng bắt lỗi lệch chiều để minh họa cách đọc traceback từ dưới lên trên."""
    X_sample = np.ones((10, 3), dtype=np.float64)
    bad_weights = np.ones((4,), dtype=np.float64)
    try:
        predict_linear_checked(X_sample, bad_weights, bias=0.5)
    except ValueError:
        return traceback.format_exc().strip()
    return ""


def raw_matmul_error() -> str:
    """Cùng lỗi lệch chiều nhưng không kiểm tra trước: để NumPy tự báo."""
    try:
        np.ones((10, 3)) @ np.ones((4,))
    except ValueError as exc:
        return str(exc)
    return ""


# === SNIPPET: env_check | Kiểm tra môi trường .venv và phân tích requirements.txt ===
def inspect_runtime_environment(packages: tuple[str, ...] = ("numpy", "pandas", "scikit-learn")) -> dict[str, object]:
    """Kiểm tra phiên bản Python, đường dẫn thực thi (.venv) và các thư viện cốt lõi."""
    in_venv = (sys.prefix != sys.base_prefix) or (".venv" in sys.executable.lower())
    versions: dict[str, str] = {}
    for pkg in packages:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = "MISSING"

    return {
        "python_version": sys.version.split()[0],
        "in_venv": in_venv,
        "executable_tail": Path(sys.executable).name,
        "versions": versions,
    }


def parse_requirements_lines(req_text: str) -> list[tuple[str, str]]:
    """Tách tên gói và ràng buộc phiên bản từ nội dung file requirements.txt."""
    parsed: list[tuple[str, str]] = []
    for raw_line in req_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        for sep in ("==", ">=", "<=", "~="):
            if sep in line:
                name, ver = line.split(sep, 1)
                parsed.append((name.strip(), f"{sep}{ver.strip()}"))
                break
        else:
            parsed.append((line, "unpinned"))
    return parsed


# === SNIPPET: colab_io | Tải dataset an toàn trên máy cá nhân và Google Colab ===
def load_housing_portable(
    local_path: Path = DATA_PATH,
    fallback_url: str = GITHUB_RAW_URL,
) -> tuple[pd.DataFrame, str]:
    """Đọc CSV theo đường dẫn tương đối cục bộ hoặc tự chuyển sang URL GitHub trên Colab."""
    if local_path.exists():
        df = pd.read_csv(local_path)
        source_mode = "local"
    else:
        df = pd.read_csv(fallback_url)
        source_mode = "github_raw"

    required_cols = {"area_m2", "bedrooms", "district", "price_billion"}
    missing_cols = required_cols - set(df.columns)
    assert not missing_cols, f"Thiếu cột bắt buộc: {sorted(missing_cols)}"
    return df, source_mode


# === SNIPPET: main_run | Hàm main: chạy từng bước và in kết quả ===
def main() -> None:
    rng = np.random.default_rng(SEED)

    print("=== 1. Minh họa đọc Traceback khi lệch shape ===")
    tb_text = inspect_traceback_example()
    tb_lines = tb_text.splitlines()
    print(f"Tổng số dòng traceback: {len(tb_lines)}")
    print("Dòng lỗi gốc (cuối cùng):", tb_lines[-1])
    print("NumPy tự báo:", raw_matmul_error())

    # Chạy đúng khi khớp shape (10, 3) @ (3,)
    X_ok = rng.normal(0.0, 1.0, size=(10, 3))
    w_ok = np.array([0.5, -0.2, 1.0])
    y_ok = predict_linear_checked(X_ok, w_ok, bias=1.0)
    logger.info("Kiểm tra hợp lệ thành công: y_ok.shape=%s, mean=%.4f", y_ok.shape, float(np.mean(y_ok)))

    print("\n=== 2. Kiểm tra môi trường .venv và thư viện ===")
    env_info = inspect_runtime_environment()
    print(
        f"Python: {env_info['python_version']} | "
        f"Đang dùng môi trường ảo (.venv): {env_info['in_venv']} | "
        f"Binary: {env_info['executable_tail']}"
    )
    print("Phiên bản gói cốt lõi:", env_info["versions"])

    sample_req = "# Core AI stack\nnumpy==2.4.4\npandas>=3.0.0\nscikit-learn==1.8.0\n"
    print("Phân tích requirements:", parse_requirements_lines(sample_req))

    print("\n=== 3. Tải dữ liệu an toàn cho Jupyter và Google Colab ===")
    df, mode = load_housing_portable()
    print(f"Nguồn dữ liệu: {mode} | Shape: {df.shape} | Số cột: {len(df.columns)}")


if __name__ == "__main__":
    main()
