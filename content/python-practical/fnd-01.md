---
id: fnd-01
slug: python-for-ml
course: python-practical
order: 1
title: Python thực dụng cho AI
englishTitle: Practical Python for AI
difficulty: beginner
estimatedMinutes: 10
prerequisites: []
tags: [python, oop, comprehension, fit-predict]
sources: [numpy-docs, islp]
libraries: [python]
objectives:
  - Đọc hiểu hàm, class chuẩn fit/predict và comprehension trong mã nguồn AI.
  - Tránh bẫy gán tham chiếu và tham số mặc định khả biến khi cấu hình thí nghiệm.
  - Kiểm tra input đầu vào và sử dụng import/package đúng cách.
playground: null
isSupplementary: false
---

<!-- tier:quick -->

## Bài toán thực tế

Trước khi huấn luyện mô hình dự đoán giá nhà hay phân loại đánh giá khách hàng, mã nguồn AI thực tế luôn bắt đầu bằng Python thuần: đọc danh sách bản ghi từ file JSON hoặc CSV, lọc bỏ các dòng thiếu thông tin (`None`), chuẩn hóa cấu hình siêu tham số (learning rate, số epoch, danh sách cột đặc trưng), rồi đóng gói logic thành các hàm và lớp dùng lại được. Nếu gán trực tiếp `exp_cfg = base_cfg` hoặc viết hàm nhận `history=[]`, một thí nghiệm sau sẽ âm thầm làm hỏng dữ liệu cấu hình của thí nghiệm trước. Bài học này giúp bạn đọc hiểu ngay giao diện mã nguồn AI chuẩn mực và viết Python an toàn từ dòng đầu tiên.

## Lý thuyết đủ dùng

Trong mọi dự án AI bằng Python, bốn khối xây dựng sau xuất hiện lặp đi lặp lại ở hầu hết các thư viện như `scikit-learn` hay `PyTorch`:

- **Cấu trúc dữ liệu phân vai rõ ràng:** Dùng `list` cho chuỗi bản ghi hoặc lịch sử loss thay đổi theo bước; dùng `tuple` (bất biến) cho kích thước ma trận như `(600, 9)` hay kích thước ảnh `(224, 224, 3)`; dùng `dict` cho siêu tham số (`{"lr": 0.01, "epochs": 10}`) và ánh xạ kết quả theo khóa.
- **Function, Type Hint và Comprehension:** Viết hàm tách nhỏ nhiệm vụ kèm type hint (`raw_records: list[RawStudentRecord]`) và dùng `list comprehension` / `dict comprehension` để lọc và biến đổi dữ liệu gọn trong một biểu thức. Toán tử `:=` (walrus) kết hợp `item.get("hours")` giúp kiểm tra vừa lấy được khóa vừa khác `None` trước khi ép kiểu.
- **Class theo giao diện `fit` / `predict`:** Các lớp mô hình trong AI phân tách rõ hai pha. Hàm `__init__()` chỉ lưu siêu tham số cấu hình; hàm `fit()` học tham số từ dữ liệu, lưu vào thuộc tính có dấu gạch dưới cuối (như `self.mean_`) và trả về `self` để nối chuỗi gọi hàm; hàm `predict()` kiểm tra mô hình đã `fit` chưa rồi mới trả về dự đoán trên mẫu mới.
- **Import / Package và quản lý tham chiếu:** Đặt toàn bộ `import` chuẩn (như `copy`, `csv`, `pathlib.Path`) ở đầu file theo đúng nhóm thư viện chuẩn rồi mới đến thư viện ngoài. Khi sao chép cấu hình có `list` lồng bên trong `dict`, bắt buộc dùng `copy.deepcopy()` (vì `.copy()` chỉ sao chép lớp ngoài), và luôn đặt giá trị mặc định của hàm là `history=None` thay vì `history=[]`.

![Sơ đồ luồng xử lý dữ liệu và giao diện fit/predict trong Python AI](/diagrams/fnd-01.svg)

**Quan sát hình:** Luồng xử lý đi từ trái sang phải qua ba khối: khối 1 lọc giá trị `None` trong `list[dict]` bằng `list comprehension` và sao chép an toàn; khối 2 gọi `fit(targets)` trên lớp mô hình để học và lưu `self.mean_ = 7.0`; khối 3 gọi `predict(n_samples)` trả về `[7.0, 7.0, 7.0]` mà không làm thay đổi cấu hình gốc.

**Khi nào nên dùng và không nên dùng:**
- **Nên dùng:** Python thuần cho điều phối pipeline, đọc cấu hình JSON/YAML, lọc metadata, viết lớp wrapper `fit`/`predict` và tiền xử lý chuỗi nhẹ.
- **Không nên dùng:** Dùng vòng lặp `for` của `list` Python để cộng, nhân hoặc chuẩn hóa hàng trăm nghìn số thực; lúc đó cần chuyển ngay sang vector hóa bằng NumPy (`fnd-02`) hoặc `pandas` (`fnd-03`).

## Thư viện sử dụng

| Thư viện | Công dụng trong bài toán | API chính | Input / Output | Tham số & lỗi phổ biến | Thay thế khi cần |
| --- | --- | --- | --- | --- | --- |
| `pathlib` (chuẩn Python) | Tạo đường dẫn tương đối an toàn đa hệ điều hành | `Path(__file__).resolve()`, `.exists()`, `.open()` | Chuỗi đường dẫn -> đối tượng `Path` | Hardcode `C:\Users\...` gây lỗi trên Colab hoặc Linux | `os.path` khi bảo trì code cũ |
| `csv` (chuẩn Python) | Đọc file CSV nhỏ thành `dict` từng dòng không cần cài gói ngoài | `csv.DictReader` | File text CSV -> iterator các `dict` chuỗi | Mọi cột đọc lên đều là `str` (cần ép `float()`, kiểm tra chuỗi rỗng `""`) | `pandas.read_csv` khi xử lý bảng thực tế |
| `copy` (chuẩn Python) | Sao chép sâu cấu hình thí nghiệm chứa `list` / `dict` lồng nhau | `copy.deepcopy`, `dict.copy()` | Object gốc -> bản sao độc lập | Gán `b = a` hoặc dùng `.copy()` nông làm sửa nhầm `list` con bên trong | `dataclasses.replace` kết hợp cấu trúc bất biến |
| `random` (chuẩn Python) | Khởi tạo hạt giống tái lập cho lấy mẫu đơn giản | `random.seed(42)`, `random.sample` | Số nguyên `seed` -> chuỗi giả ngẫu nhiên cố định | Quên đặt `seed` làm kết quả mỗi lần chạy khác nhau | `numpy.random.default_rng` cho tính toán mảng |

## Workflow thực tế

Quy trình chuẩn khi viết một script Python xử lý dữ liệu và đóng gói mô hình cơ sở gồm 5 bước:

1. **Khai báo import và hằng số đường dẫn:** Dùng `Path(__file__).resolve().parents[2] / "datasets" / ...` kèm URL dự phòng để script chạy được cả trên máy cá nhân lẫn Google Colab.
2. **Làm sạch và lọc bản ghi đầu vào:** Viết hàm nhận danh sách bản ghi thô, dùng `comprehension` lọc `None` hoặc chuỗi rỗng và chuẩn hóa kiểu dữ liệu (`float`, `strip().lower()`).
3. **Đóng gói logic học vào `class` chuẩn `fit`/`predict`:** Kiểm tra danh sách rỗng trước khi chia (`ValueError`), kiểm tra trạng thái `self.mean_ is None` trước khi `predict` (`RuntimeError`).
4. **Cô lập cấu hình và nhật ký thí nghiệm:** Dùng `copy.deepcopy()` trước khi chỉnh sửa thông số thử nghiệm mới và đặt `history: list[float] | None = None` cho mọi tham số danh sách mặc định.
5. **Chạy dưới khối `if __name__ == "__main__":`:** Giữ code chạy chính trong hàm `main()` để có thể `import` lại các hàm/class sang script hoặc test khác mà không tự động thực thi ngoài ý muốn.

## Tổng kết nhanh

- Chọn đúng kiểu dữ liệu: `list` cho dữ liệu thay đổi, `tuple` cho shape cố định, `dict` cho siêu tham số và `comprehension` để lọc gọn.
- Thiết kế `class` mô hình tách bạch `__init__()`, `fit()` (lưu tham số vào thuộc tính kết thúc bằng `_` và trả về `self`) và `predict()`.
- Tránh bẫy tham chiếu bằng `copy.deepcopy()` cho cấu hình lồng nhau và luôn dùng `history=None` thay cho tham số mặc định khả biến `history=[]`.
- Dùng `pathlib.Path` cho đường dẫn tương đối và đặt hàm thực thi trong `if __name__ == "__main__":` để dễ tái sử dụng như package.

<!-- tier:practice -->

## Giải thích code mẫu theo khối

Mã nguồn đầy đủ nằm tại `examples/python-practical/fnd-01.py`, chia làm ba khối chức năng có thể tái sử dụng trực tiếp:

1. **Khối `preprocess` (`preprocess_records`, `load_housing_summary_python`):** Minh họa hàm xử lý danh sách bản ghi thiếu giờ học (`None`) bằng walrus operator `:=` trong `list comprehension`, đồng thời đọc file thật `datasets/housing_prices.csv` bằng `csv.DictReader` (tự động fallback sang URL GitHub nếu không có file cục bộ) và dùng `dict comprehension` tính giá trung bình từng quận.
2. **Khối `model_class` (`MeanRegressor`):** Cài đặt lớp baseline học trung bình mẫu theo đúng chuẩn giao diện `scikit-learn`: `fit(targets)` kiểm tra danh sách rỗng, gán `self.mean_` và trả về `self`; `predict(n_samples)` kiểm tra đã huấn luyện chưa và số lượng mẫu không âm.
3. **Khối `safe_config` (`append_experiment_log`, `clone_experiment_config`):** Minh họa hai bẫy kinh điển trong Python: thay `history=[]` bằng `history=None` để không rò rỉ log giữa các lần gọi hàm, và dùng `copy.deepcopy(base_config)` để chỉnh sửa danh sách `features` ở cấu hình thử nghiệm mà không đụng vào `base_cfg`.

## Đọc kết quả thực tế

Khi chạy `examples/python-practical/fnd-01.py` trong môi trường `.venv`, output thực tế thu được như sau:

1. **Tiền xử lý và lớp `MeanRegressor`:** Từ 5 bản ghi đầu vào có 1 bản ghi `Bình` mang `hours = None`, `preprocess_records` lọc còn `4` mẫu hợp lệ `{'an': 4.0, 'châu': 6.0, 'dũng': 8.0, 'hà': 10.0}`. Trung bình mẫu bằng `7.0`, dãy căn giữa là `[-3.0, -1.0, 1.0, 3.0]`, và `MeanRegressor().fit(hours_list).predict(3)` trả về `[7.0, 7.0, 7.0]`.
2. **Cô lập cấu hình và log:** Sau khi sửa `exp_cfg["epochs"] = 50` và nối thêm `"distance_km"` vào `exp_cfg["features"]`, biến `base_cfg` ban đầu vẫn giữ nguyên `{'lr': 0.01, 'epochs': 10, 'features': ['area_m2', 'bedrooms']}`. Hai lần gọi `append_experiment_log(0.56)` và `append_experiment_log(0.49)` tạo hai danh sách độc lập `[0.56]` và `[0.49]`.
3. **Thống kê thật trên `datasets/housing_prices.csv`:** Tổng số căn đọc được là `600`, trong đó `588` dòng có giá trị `distance_km` hợp lệ (tức có `12` ô thiếu). Giá trung bình theo quận (tỷ đồng) phản ánh rõ phân tầng thị trường: `Quan 1: 9.857`, `Quan 3: 8.718`, `Binh Thanh: 7.714`, `Quan 7: 6.48`, `Thu Duc: 5.427`, `Go Vap: 5.271`.

## AI Coding Practice

```text
Tôi có danh sách các bản ghi bất động sản dạng list[dict] (một số bản ghi có area_m2 hoặc price_billion bằng None hoặc chuỗi rỗng) và một dictionary cấu hình thí nghiệm chứa các list con lồng nhau.
Hãy viết script Python thuần (không dùng pandas):
1. Viết hàm clean_listings(records) dùng list comprehension lọc bỏ bản ghi thiếu area_m2 hoặc price_billion, chuẩn hóa tên quận bằng .strip().title().
2. Viết class DistrictPriceBaseline với giao diện fit(records) và predict(district): lưu bảng giá trung bình từng quận vào self.district_means_ và giá trung bình toàn cục vào self.global_mean_ để dự phòng khi gặp quận lạ.
3. Viết hàm update_config(base_cfg, new_features) dùng copy.deepcopy() và tham số mặc định an toàn (None thay cho []) để không làm biến đổi base_cfg gốc.
```

**Checklist kiểm chứng code AI tạo ra trước khi tin tưởng:**
- [ ] AI có dùng `history=None` (rồi gán `[]` trong thân hàm) thay vì viết `history=[]` trong chữ ký hàm không?
- [ ] Khi sao chép dictionary có chứa `list` hoặc `dict` con, AI có dùng `copy.deepcopy()` thay vì gán trực tiếp hay `.copy()` nông không?
- [ ] Class mô hình có kiểm tra đã gọi `fit()` chưa trước khi cho phép chạy `predict()`, và có kiểm tra chia cho 0 khi danh sách rỗng không?
- [ ] Khi đọc file CSV bằng `csv.DictReader`, AI có xử lý trường hợp ô thiếu là chuỗi rỗng `""` trước khi ép `float()` không?

<!-- tier:deep -->

## Kiến thức chuyên sâu (Tùy chọn)

Mọi biến trong Python thực chất là nhãn tham chiếu trỏ tới đối tượng trong bộ nhớ heap, không phải biến chứa giá trị trực tiếp như trong ngôn ngữ C. Khi gán `b = a` với `list` hoặc `dict`, cả hai tên cùng trỏ tới một địa chỉ (`id(a) == id(b)`). Phương thức `dict.copy()` chỉ tạo bản sao nông ở tầng ngoài cùng: nếu `base_cfg["features"]` là một `list`, cả bản gốc lẫn bản sao nông đều giữ chung con trỏ tới cùng danh sách đó, dẫn đến lỗi gọi `exp_cfg["features"].append(...)` làm thay đổi luôn `base_cfg["features"]`.

Cơ chế tham số mặc định của Python cũng vận hành theo quy tắc tương tự: biểu thức mặc định trong dòng `def fn(history=[]):` chỉ được đánh giá đúng **một lần duy nhất** tại thời điểm trình thông dịch thực thi lệnh `def` để tạo đối tượng hàm, sau đó lưu tham chiếu đó trong `fn.__defaults__`. Mọi lần gọi hàm không truyền đối số thứ hai đều ghi đè vào cùng một `list` trong bộ nhớ. Đặt `history: list[float] | None = None` buộc Python khởi tạo `list` mới hoàn toàn trong từng lần gọi.

Cuối cùng, về mặt hiệu năng khi mở rộng quy mô: mỗi phần tử trong `list` của Python là một con trỏ 8 byte trỏ tới một đối tượng PyObject đầy đủ trên heap (mang thêm metadata kiểu dữ liệu và bộ đếm tham chiếu). Khi cần tính toán số học trên hàng trăm nghìn phần tử trở lên, cấu trúc mảng liên tiếp đồng nhất kiểu dữ liệu `ndarray` của NumPy loại bỏ hoàn toàn vòng lặp kiểm tra kiểu ở tầng thông dịch Python và chạy trực tiếp trên vòng lặp C/SIMD.

## Tài liệu chính thức và tham khảo

- Python Software Foundation, *The Python Tutorial & Standard Library Documentation* (`csv`, `copy`, `pathlib`).
- NumPy Developers (`numpy-docs`), *NumPy Basics* và so sánh hiệu năng Python list vs NumPy ndarray.
- Gareth James et al. (`islp`), *An Introduction to Statistical Learning: with Applications in Python*, Chương 2, Mục 2.3: Lab Introduction to Python.
