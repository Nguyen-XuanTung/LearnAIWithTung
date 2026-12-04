---
id: fnd-01
slug: python-for-ml
course: foundations
order: 1
title: Python dành cho Machine Learning
englishTitle: Python for Machine Learning
difficulty: beginner
estimatedMinutes: 8
prerequisites: []
tags: [python, syntax, oop]
sources: [numpy-docs, islp]
---

<!-- tier:quick -->

## Hiểu nhanh

Python là ngôn ngữ điều phối chuẩn trong AI, giúp bạn làm sạch dữ liệu thô, quản lý cấu hình thí nghiệm và đóng gói mô hình theo giao diện thống nhất trước khi chuyển phần tính toán ma trận nặng cho NumPy hay PyTorch chạy ở tầng C.

Khi dữ liệu thô chứa giá trị thiếu `None` hoặc cấu hình bị sửa nhầm qua biến tham chiếu, các cấu trúc dữ liệu chuẩn và quy ước thiết kế giúp pipeline an toàn hơn: `tuple` bất biến khóa kích thước mảng, `dict` lưu siêu tham số theo tên, `comprehension` lọc và biến đổi dữ liệu trong một dòng, còn `class` tách riêng pha học `fit` và pha dự đoán `predict`.

Ví dụ đơn giản nhất: từ danh sách giờ học `[4, 6, 8, 10]`, lớp `MeanRegressor` tính trung bình `7.0` trong `fit`, lưu vào `self.mean_`, rồi trả về `[7.0, 7.0, 7.0]` khi gọi `predict(3)`.

![Sơ đồ luồng xử lý dữ liệu và giao diện fit/predict trong Python AI](/diagrams/fnd-01.svg)

**Quan sát hình:** Luồng xử lý đi qua ba khối từ trái sang phải: khối 1 lọc giá trị `None` bằng `list comprehension` và sao chép an toàn, khối 2 gọi `fit(targets)` để lưu tham số `self.mean_ = 7.0`, và khối 3 dùng trạng thái đó trong `predict(n_samples)` mà không sửa cấu hình gốc.

<!-- tier:core -->

## Cấu trúc dữ liệu cốt lõi

Chọn đúng kiểu dữ liệu ngay từ đầu giúp mã nguồn AI ngắn gọn và tránh lỗi sửa nhầm cấu trúc mảng:

| Cấu trúc | Tính chất | Vai trò trong AI | Ví dụ |
| --- | --- | --- | --- |
| `list` | Khả biến, có thứ tự | Lưu bản ghi, lịch sử loss | `[4.0, 6.0, 8.0, 10.0]` |
| `tuple` | Bất biến, có thứ tự | Khóa kích thước ma trận, ảnh | `(100, 4)`, `(224, 224, 3)` |
| `dict` | Ánh xạ khóa | Siêu tham số, nhật ký huấn luyện | `{"lr": 0.01, "epochs": 50}` |

Ngoài ra, `list comprehension` và `dict comprehension` giúp lọc dữ liệu chỉ trong một biểu thức, còn `class` theo chuẩn `scikit-learn` dùng dấu gạch dưới cuối tên thuộc tính (như `self.mean_`) để phân biệt tham số học được sau `fit()` với siêu tham số truyền vào `__init__()`.

## Công thức cần nhớ

Bước căn giữa dữ liệu bằng Python thuần sử dụng trung bình mẫu $\bar{x}$ (phân biệt với kỳ vọng lý thuyết $\mu$):

$$
\bar{x} = \frac{1}{n} \sum_{i=1}^{n} x_i
$$

Công thức tính tâm thực nghiệm của `n >= 1` số thực `x_i` (cùng đơn vị với dữ liệu gốc). Nếu danh sách rỗng (`n = 0`), phép chia sẽ ném `ZeroDivisionError`; ngoài ra $\bar{x}$ nhạy với điểm ngoại lai cực đoan. Với `[4, 6, 8, 10]`, tổng là `28` nên $\bar{x} = 7.0$, và dãy căn giữa `x_i - 7.0` là `[-3.0, -1.0, 1.0, 3.0]` có tổng bằng `0`.

## Code minh họa

Đoạn trích từ `examples/foundations/fnd-01.py` minh họa lọc bản ghi thiếu dữ liệu và lớp mô hình chuẩn `fit`/`predict`:

```python
def preprocess_records(raw_records):
    return [
        {"name": item.get("name", "").strip().lower(), "hours": float(hours_val)}
        for item in raw_records
        if (hours_val := item.get("hours")) is not None
    ]

class MeanRegressor:
    def __init__(self) -> None:
        self.mean_: float | None = None

    def fit(self, targets: list[float]) -> "MeanRegressor":
        if not targets:
            raise ValueError("Danh sách mục tiêu không được rỗng.")
        self.mean_ = sum(targets) / len(targets)
        return self

    def predict(self, n_samples: int) -> list[float]:
        if self.mean_ is None:
            raise RuntimeError("Cần gọi fit() trước khi gọi predict().")
        return [self.mean_ for _ in range(n_samples)]
```

- Toán tử `:=` với `item.get("hours")` lọc an toàn cả giá trị `None` lẫn thiếu khóa.
- `fit` trả về `self` để nối chuỗi `MeanRegressor().fit(hours_list)`.
- Kiểm tra `if not targets` và `if self.mean_ is None` chặn lỗi chia `0` hoặc gọi `predict` sớm.

Xem toàn bộ mã nguồn đã kiểm chứng cùng notebook thực hành ở thẻ Code / Notebook bên dưới.

## Khi nào nên dùng và sai lầm thường gặp

Dùng Python thuần để điều phối pipeline, xử lý chuỗi và quản lý cấu hình; khi tính toán trên mảng số lớn, chuyển sang `ndarray` của NumPy (`fnd-02`).

- **Gán tham chiếu**: `b = a` làm sửa `b[0]` hỏng luôn `a`; dùng `a.copy()` hoặc `copy.deepcopy()`.
- **Tham số mặc định khả biến**: Tránh `items=[]` vì bị dùng chung giữa các lần gọi; đặt `items=None`.
- **Quên đặt `seed`**: Cố định hạt giống ngẫu nhiên khi dùng `random` để tái lập kết quả.

## Kiến thức cần nhớ

- Dùng `tuple` khóa kích thước cố định, `dict` cho siêu tham số và `comprehension` để biến đổi dữ liệu gọn gàng.
- Đóng gói tham số học được vào thuộc tính có hậu tố `_` theo chuẩn `fit()` và `predict()`.
- Kiểm tra danh sách rỗng trước khi chia và sao chép tường minh với `.copy()`.

<!-- tier:deep -->

## Đào sâu: Tham chiếu bộ nhớ, tham số mặc định và chi phí kiểu động

Mọi biến trong Python thực chất là nhãn tham chiếu trỏ tới đối tượng trong bộ nhớ heap, không phải vùng nhớ chứa trực tiếp giá trị như trong ngôn ngữ C. Khi viết `b = a` với một `list` hoặc `dict`, cả hai tên biến cùng trỏ tới một địa chỉ `id(a) == id(b)`. Phương thức `.copy()` chỉ tạo bản sao nông ở lớp ngoài: nếu cấu trúc chứa các danh sách lồng nhau, phần tử con bên trong vẫn dùng chung tham chiếu, buộc bạn phải gọi `copy.deepcopy()` khi muốn cô lập hoàn toàn.

Một bẫy tinh vi khác là giá trị mặc định khả biến trong định nghĩa hàm, chẳng hạn `def log_step(val, history=[]):`. Python chỉ đánh giá biểu thức `[]` đúng một lần tại thời điểm biên dịch hàm `def`, chứ không tạo danh sách mới mỗi lần gọi hàm. Mọi lần gọi sau đó đều ghi nối vào cùng một đối tượng `list` đó, gây rò rỉ trạng thái giữa các lượt chạy thử nghiệm. Cách viết an toàn duy nhất là đặt `history=None` rồi tạo `if history is None: history = []` bên trong thân hàm.

Cuối cùng, `list` của Python lưu một mảng các con trỏ tới từng đối tượng số riêng lẻ kèm thông tin kiểu và bộ đếm tham chiếu. Khi cộng hai danh sách `100,000` phần tử bằng vòng lặp `for`, trình thông dịch phải kiểm tra kiểu dữ liệu ở từng bước lặp nên chậm hơn khoảng một bậc độ lớn so với phép toán tầng C trên vùng nhớ liên tiếp của NumPy.

## Tài liệu tham khảo

- Tài liệu chính thức NumPy (nguồn `numpy-docs`): Basics và Array creation.
- Giáo trình *An Introduction to Statistical Learning: with Applications in Python* (nguồn `islp`), Chương 2, Mục 2.3: Lab Introduction to Python.
