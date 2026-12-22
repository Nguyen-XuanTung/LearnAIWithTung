"""FND-01: Python thực dụng cho AI (function, class, comprehension, import và quản lý cấu hình)."""

from __future__ import annotations

import copy
import csv
import random
from pathlib import Path
from typing import TypedDict
from urllib.request import urlopen

SEED = 42
DATA_PATH = Path(__file__).resolve().parents[2] / "datasets" / "housing_prices.csv"
GITHUB_RAW_URL = "https://raw.githubusercontent.com/Nguyen-XuanTung/LearnAIWithTung/main/datasets/housing_prices.csv"


class RawStudentRecord(TypedDict):
    name: str
    hours: float | None


class CleanedStudentRecord(TypedDict):
    name: str
    hours: float


# === SNIPPET: preprocess | Tiền xử lý dữ liệu bằng function và comprehension ===
def preprocess_records(raw_records: list[RawStudentRecord]) -> list[CleanedStudentRecord]:
    """Lọc bỏ bản ghi thiếu số giờ học (None) và chuẩn hóa tên sinh viên."""
    cleaned: list[CleanedStudentRecord] = [
        {
            "name": item.get("name", "").strip().lower(),
            "hours": float(hours_val),
        }
        for item in raw_records
        if (hours_val := item.get("hours")) is not None
    ]
    return cleaned


def load_housing_summary_python(csv_path: Path = DATA_PATH) -> dict[str, object]:
    """Đọc housing_prices.csv bằng thư viện chuẩn csv và thống kê bằng comprehension."""
    if csv_path.exists():
        with csv_path.open("r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
    else:
        with urlopen(GITHUB_RAW_URL, timeout=15) as resp:
            lines = resp.read().decode("utf-8").splitlines()
            rows = list(csv.DictReader(lines))

    # Lọc các dòng có distance_km hợp lệ (không rỗng) bằng list comprehension
    valid_distances = [float(r["distance_km"]) for r in rows if r["distance_km"] != ""]
    prices_by_district: dict[str, list[float]] = {}
    for r in rows:
        dist = r["district"]
        prices_by_district.setdefault(dist, []).append(float(r["price_billion"]))

    # Dict comprehension tính giá trung bình từng quận
    mean_by_district = {
        dist: round(sum(vals) / len(vals), 3)
        for dist, vals in sorted(prices_by_district.items())
    }
    return {
        "total_rows": len(rows),
        "valid_distance_rows": len(valid_distances),
        "mean_price_by_district": mean_by_district,
    }


# === SNIPPET: model_class | Đóng gói mô hình với class chuẩn fit/predict ===
class MeanRegressor:
    """Mô hình baseline dự đoán giá trị trung bình, mô phỏng chuẩn scikit-learn."""

    def __init__(self) -> None:
        # Thuộc tính kết thúc bằng '_' biểu thị tham số được học sau khi gọi fit()
        self.mean_: float | None = None

    def fit(self, targets: list[float]) -> "MeanRegressor":
        if not targets:
            raise ValueError("Danh sách mục tiêu không được rỗng.")
        self.mean_ = sum(targets) / len(targets)
        return self

    def predict(self, n_samples: int) -> list[float]:
        if self.mean_ is None:
            raise RuntimeError("Cần gọi fit() trước khi gọi predict().")
        if n_samples < 0:
            raise ValueError("Số mẫu dự đoán n_samples phải không âm.")
        return [self.mean_ for _ in range(n_samples)]


# === SNIPPET: safe_config | Tránh bẫy tham chiếu bộ nhớ và tham số mặc định khả biến ===
def append_experiment_log(
    metric_value: float,
    history: list[float] | None = None,
) -> list[float]:
    """Ghi nhật ký thí nghiệm an toàn bằng history=None thay cho history=[]."""
    if history is None:
        history = []
    history.append(metric_value)
    return history


def clone_experiment_config(base_config: dict[str, object]) -> dict[str, object]:
    """Sao chép sâu cấu hình lồng nhau để không làm hỏng cấu hình gốc."""
    return copy.deepcopy(base_config)


# === SNIPPET: main_run | Hàm main: chạy từng bước và in kết quả ===
def main() -> None:
    random.seed(SEED)

    raw_data: list[RawStudentRecord] = [
        {"name": "  An ", "hours": 4},
        {"name": "Bình", "hours": None},
        {"name": "Châu", "hours": 6},
        {"name": "Dũng", "hours": 8},
        {"name": "Hà", "hours": 10},
    ]

    cleaned = preprocess_records(raw_data)
    hours_by_student = {row["name"]: row["hours"] for row in cleaned}
    hours_list = [row["hours"] for row in cleaned]
    mean_val = sum(hours_list) / len(hours_list)
    centered = [round(h - mean_val, 4) for h in hours_list]

    model = MeanRegressor().fit(hours_list)
    preds = model.predict(n_samples=3)

    # Kiểm chứng sao chép cấu hình lồng nhau không làm biến đổi bản gốc
    base_cfg: dict[str, object] = {"lr": 0.01, "epochs": 10, "features": ["area_m2", "bedrooms"]}
    exp_cfg = clone_experiment_config(base_cfg)
    exp_cfg["epochs"] = 50
    exp_cfg["features"].append("distance_km")  # type: ignore[union-attr]

    log_a = append_experiment_log(0.56)
    log_b = append_experiment_log(0.49)

    print("=== 1. Lọc bản ghi và lớp MeanRegressor ===")
    print("Số mẫu hợp lệ:", len(cleaned), "| Ánh xạ giờ học:", hours_by_student)
    print("Trung bình mẫu:", mean_val, "| Dãy căn giữa:", centered)
    print("Dự đoán MeanRegressor(3):", preds)

    print("\n=== 2. Cô lập cấu hình và log thí nghiệm ===")
    print("Config gốc giữ nguyên:", base_cfg)
    print("Config thí nghiệm mới:", exp_cfg)
    print("Log độc lập:", log_a, "vs", log_b)

    print("\n=== 3. Đọc datasets/housing_prices.csv bằng thư viện chuẩn csv ===")
    housing_stats = load_housing_summary_python()
    print(
        f"Tổng số căn: {housing_stats['total_rows']} | "
        f"Số dòng có distance_km hợp lệ: {housing_stats['valid_distance_rows']}"
    )
    print("Giá trung bình theo quận (tỷ):", housing_stats["mean_price_by_district"])


if __name__ == "__main__":
    main()
