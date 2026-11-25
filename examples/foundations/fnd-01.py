"""FND-01: Python dành cho Machine Learning."""

from __future__ import annotations

from typing import TypedDict


class RawStudentRecord(TypedDict):
    name: str
    hours: float | None


class CleanedStudentRecord(TypedDict):
    name: str
    hours: float


# === SNIPPET: preprocess | Tiền xử lý bằng comprehension ===
def preprocess_records(raw_records: list[RawStudentRecord]) -> list[CleanedStudentRecord]:
    """Lọc bỏ bản ghi thiếu số giờ học và chuẩn hóa tên sinh viên."""
    cleaned: list[CleanedStudentRecord] = [
        {
            "name": item.get("name", "").strip().lower(),
            "hours": float(hours_val),
        }
        for item in raw_records
        if (hours_val := item.get("hours")) is not None
    ]
    return cleaned


# === SNIPPET: model_class | Lớp mô hình chuẩn fit/predict ===
class MeanRegressor:
    """Mô hình cơ sở dự đoán theo giá trị trung bình mẫu."""

    def __init__(self) -> None:
        # Tham số học được từ dữ liệu thường kết thúc bằng dấu gạch dưới theo chuẩn scikit-learn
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
            raise ValueError("Số lượng mẫu dự đoán n_samples không được âm.")
        return [self.mean_ for _ in range(n_samples)]


def main() -> None:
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

    # Minh họa lỗi sao chép tham chiếu cần tránh
    original_config = {"lr": 0.01, "epochs": 10}
    safe_copy = original_config.copy()
    safe_copy["epochs"] = 50

    print("Số mẫu hợp lệ:", len(cleaned))
    print("Ánh xạ tên -> giờ học (dict comprehension):", hours_by_student)
    print("Danh sách giờ đã lọc:", hours_list)
    print("Trung bình mẫu:", mean_val)
    print("Dãy đã căn giữa:", centered)
    print("Dự đoán MeanRegressor:", preds)
    print("Config gốc vẫn giữ nguyên epochs =", original_config["epochs"])


if __name__ == "__main__":
    main()
