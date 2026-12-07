---
id: fnd-02
slug: numpy-fundamentals
course: python-practical
order: 2
title: NumPy và tính toán vector hóa
englishTitle: NumPy and Vectorization
difficulty: beginner
estimatedMinutes: 10
prerequisites: [fnd-01]
tags: [numpy, ndarray, broadcasting]
sources: [numpy-docs, d2l]
libraries: [numpy]
objectives:
  - Đọc hiểu shape, dtype, axis và broadcasting của mảng nhiều chiều.
  - Thay thế vòng lặp Python chậm bằng phép toán vector hóa của NumPy.
  - Phát hiện lỗi lệch chiều (shape mismatch) trước khi đưa vào thư viện ML/DL.
playground: null
isSupplementary: false
---

<!-- tier:quick -->

## Bài toán thực tế

Khi chuẩn bị dữ liệu từ bảng `housing_prices.csv` (600 căn nhà) hoặc xử lý hàng trăm nghìn bản ghi cảm biến để đưa vào mô hình học máy, ta liên tục phải tính trung bình từng cột đặc trưng, chuẩn hóa thang đo về cùng đơn vị, lọc các căn nhà có diện tích từ `120 m2` trở lên và nhân ma trận đặc trưng với vector trọng số. Nếu viết vòng lặp `for` lồng nhau trên `list` Python thuần, code vừa dài dòng, dễ nhầm chỉ số vừa chậm hơn gấp nhiều lần. NumPy giải quyết triệt để bài toán này nhờ cấu trúc mảng `ndarray` liên tiếp trên RAM và tính toán vector hóa ở tầng C.

## Lý thuyết đủ dùng

**`ndarray` và bốn thuộc tính cốt lõi:** Mọi mảng NumPy mang `shape` (kích thước từng trục, ví dụ `(600, 3)` cho 600 mẫu và 3 đặc trưng), `ndim` (số chiều), `size` (tổng số phần tử) và `dtype` (kiểu dữ liệu đồng nhất như `float64`, `float32`, `int64`, `uint8`). Ép mảng số từ `float64` (8 byte/số) sang `float32` (4 byte/số) giúp giảm ngay một nửa lượng RAM tiêu thụ khi làm việc với dữ liệu lớn.

**Trục tính toán (`axis`), `keepdims=True` và nhân ma trận:**
- Với ma trận 2D `X` kích thước `(n, d)` (`n` hàng mẫu, `d` cột đặc trưng), tham số `axis=0` thu gọn dọc theo các hàng để trả về thống kê của từng cột có shape `(d,)` (ví dụ `X.mean(axis=0)`).
- Ngược lại, `axis=1` thu gọn dọc theo từng hàng để trả về shape `(n,)`. Khi muốn trừ trực tiếp trung bình hàng cho `X`, bắt buộc truyền `keepdims=True` để giữ shape `(n, 1)` tương thích phép trừ.
- Phân biệt hai toán tử nhân: `A * B` là nhân từng phần tử (element-wise), còn `A @ B` là nhân ma trận chuẩn đại số tuyến tính đòi hỏi chiều trong khớp nhau `(m, k) @ (k, p) -> (m, p)`.

**Broadcasting và `view` vs `.copy()`:** Cơ chế **Broadcasting** tự mở rộng ảo mảng nhỏ hơn cho khớp với mảng lớn mà không nhân bản dữ liệu trên RAM (ví dụ trừ vector `mean` shape `(d,)` cho ma trận `X` shape `(n, d)`). Lưu ý quan trọng: lát cắt liên tục `arr[1:3]` trả về một **`view`** dùng chung vùng nhớ gốc, nên sửa phần tử trên `view` sẽ sửa thẳng mảng gốc; chỉ khi gọi `.copy()` hoặc lọc bằng mặt nạ điều kiện (`X[mask]`) mới tạo ra vùng nhớ độc lập.

![Sơ đồ tính toán theo trục, Broadcasting và nhân ma trận trong NumPy](/diagrams/fnd-02.svg)

**Quan sát hình:** Luồng xử lý gồm ba khối: khối 1 gom ma trận `X` shape `(5, 2)` theo `axis=0` thành hai vector `(2,)` là `mean = [5.0, 10.0]` và `std = [2.0, 4.0]`; khối 2 mở rộng ảo `(2,)` thành `(5, 2)` qua Broadcasting để tính `X_norm` không tốn thêm RAM; khối 3 nhân ma trận `(5, 2) @ (2,)` rồi cộng vô hướng `b = 6.5` để thu được vector dự đoán `y_hat` shape `(5,)` trong một lượt.

**Khi nào nên dùng và không nên dùng:**
- **Nên dùng:** Mọi phép toán ma trận số đồng nhất, chuẩn hóa đặc trưng, lọc ngưỡng bằng boolean masking và kiểm tra `shape` trước khi truyền vào `scikit-learn`.
- **Không nên dùng:** Bảng dữ liệu thô còn lẫn chuỗi tên quận, ngày tháng và nhiều ô trống `NaN` (hãy làm sạch bằng `pandas` ở bài `fnd-03` trước), hoặc khi cần chạy huấn luyện mạng neural trên GPU có tự động tính đạo hàm (hãy dùng PyTorch Tensor).

## Thư viện sử dụng

| Thư viện | Công dụng trong bài toán | API chính | Input / Output | Tham số & lỗi phổ biến | Thay thế khi cần |
| --- | --- | --- | --- | --- | --- |
| `numpy` ([tài liệu](https://numpy.org/doc/stable/)) | Lưu ma trận số `ndarray`, chuẩn hóa theo `axis`, broadcasting và nhân ma trận | `np.asarray`, `.mean(axis=0)`, `.std(axis=0, ddof=0)`, `np.where`, `@`, `.copy()` | Mảng số `(n, d)` -> mảng kết quả theo shape đầu ra | Quên `keepdims=True` khi trừ theo `axis=1` gây `ValueError`; sửa nhầm mảng gốc qua `view`; dùng `ddof=0` khác với `ddof=1` của `pandas` | `PyTorch` khi cần chạy GPU và autograd |

## Workflow thực tế

Quy trình chuẩn khi biến đổi dữ liệu số bằng NumPy gồm 5 bước kiểm soát chặt `shape` và `dtype`:

1. **Nạp mảng với `dtype` rõ ràng:** Chuyển danh sách số sang `np.asarray(..., dtype=np.float64)` (hoặc `float32` nếu cần tiết kiệm RAM) và kiểm tra ngay `X.ndim`, `X.shape`, `X.dtype`.
2. **Kiểm tra điều kiện biên trước khi tính:** Đảm bảo ma trận không rỗng, khớp số chiều đầu vào giữa `X` và `weights` trước khi thực hiện phép nhân `@`.
3. **Tính thống kê cột và chuẩn hóa qua Broadcasting:** Gọi `X.mean(axis=0)` và `X.std(axis=0, ddof=0)`, dùng `np.where(std == 0.0, 1.0, std)` để tránh chia cho 0 tại cột hằng số.
4. **Lọc và cắt lát an toàn:** Dùng boolean mask (`X[:, 0] >= 120.0`) để trích tập con độc lập; gọi `.copy()` bất cứ khi nào cần chỉnh sửa một lát cắt `X[:, :2]`.
5. **Thay thế vòng lặp Python bằng phép toán vector:** Gộp toàn bộ phép tính cộng, bình phương, tính tổng về biểu thức mảng một dòng để chạy ở tầng C.

## Tổng kết nhanh

- Mỗi `ndarray` được xác định bởi `shape`, `ndim`, `size` và `dtype`; chuyển `float64` sang `float32` giảm một nửa bộ nhớ RAM.
- `axis=0` gộp theo cột cho ra `(d,)`; `axis=1` gộp theo hàng và cần `keepdims=True` nếu muốn Broadcast ngược lại vào ma trận `(n, d)`.
- Phân biệt nhân từng phần tử `*` với nhân ma trận `@`, và luôn gọi `.copy()` khi cần sửa lát cắt độc lập với mảng gốc.
- Luôn bảo vệ phép chia độ lệch chuẩn bằng `np.where(std == 0.0, 1.0, std)` để ngăn `NaN` lan truyền.

<!-- tier:practice -->

## Giải thích code mẫu theo khối

Mã nguồn đầy đủ nằm tại `examples/python-practical/fnd-02.py`, được chia thành ba khối chính:

1. **Khối `standardize` (`standardize_features`):** Kiểm tra `X` phải là mảng 2D khác rỗng, tính `mean` và `std` (`ddof=0`) dọc theo `axis=0`, thay cột có độ lệch chuẩn bằng `0` thành `1.0` bằng `np.where`, rồi trừ và chia qua Broadcasting.
2. **Khối `linear_predict` (`linear_predict`):** Kiểm tra `X` là 2D, `weights` là 1D và `X.shape[1] == weights.shape[0]` trước khi trả về `X @ weights + bias` (tránh lỗi im lặng hoặc traceback khó hiểu ở tầng dưới).
3. **Khối `view_vs_copy` và ứng dụng thực tế (`demonstrate_view_vs_copy`, `load_housing_numeric_matrix`, `benchmark_vectorization`):** Chứng minh sửa `view_slice` làm biến đổi mảng `base`, đối chiếu dung lượng RAM giữa `float64` và `float32` trên 600 căn nhà của `datasets/housing_prices.csv`, lọc nhà diện tích lớn bằng boolean mask và đo tốc độ giữa vòng lặp Python với vector hóa NumPy trên `100,000` phần tử.

## Đọc kết quả thực tế

Khi chạy `examples/python-practical/fnd-02.py` trong `.venv` với `SEED = 42`, output thực tế thu được như sau:

1. **Chuẩn hóa Z-score trên ma trận mẫu `(5, 2)`:** `mean = [5.0, 10.0]`, `std = [2.0, 4.0]`. Hàng đầu sau chuẩn hóa thành `[-1.5, -1.25]`, hàng cuối thành `[1.5, 1.5]`. Phép suy luận `X_norm @ [1.2, 0.8] + 6.5` cho ra `[3.7, 5.3, 6.3, 7.7, 9.5]` trong một phép tính.
2. **Bẫy `view` vs `.copy()` và `keepdims`:** Mảng gốc `[10, 20, 30, 40]` bị biến đổi thành `[10, 99, 30, 40]` sau khi gán `view_slice[0] = 99`, trong khi `safe_copy[1] = -1` chỉ đổi bản sao thành `[20, -1]`. Trừ theo hàng với `keepdims=True` giữ đúng shape `(5, 2)`.
3. **Trên ma trận giá nhà `housing_prices.csv` (`600` căn, `3` cột):** Mảng `float64` tốn `14400` bytes trong khi `float32` chỉ tốn `7200` bytes (giảm đúng 50%). Lọc bằng mặt nạ `X_house[:, 0] >= 120.0` tìm ra `29` căn nhà lớn có giá trung bình `13.609 tỷ` đồng.
4. **Benchmark `100,000` phần tử:** Vòng lặp Python tốn `0.00222s`, còn `np.sum(arr * arr)` chỉ tốn `0.00046s` (nhanh hơn `4.8x` ngay trên một mảng nhỏ `100,000` số, và độ chênh lệch sẽ còn lớn hơn nhiều ở phép nhân ma trận 2D).

## AI Coding Practice

```text
Tôi có một ma trận đặc trưng X dạng numpy.ndarray kích thước (n, d) và một vector weights kích thước (d,).
Hãy viết script Python dùng NumPy:
1. Kiểm tra X là mảng 2D khác rỗng, weights là 1D và X.shape[1] == weights.shape[0]; nếu sai thì ném ValueError ghi rõ shape thực tế.
2. Chuẩn hóa từng hàng của X về chuẩn L2 = 1 bằng np.linalg.norm(..., axis=1, keepdims=True), bảo vệ trường hợp hàng có chuẩn bằng 0.
3. Trích ra các hàng có cột đầu tiên lớn hơn ngưỡng threshold bằng boolean mask và .copy(), sau đó tính tổng bình phương vector hóa thay cho vòng lặp for.
```

**Checklist kiểm chứng code AI tạo ra trước khi tin tưởng:**
- [ ] AI có truyền `keepdims=True` khi thực hiện phép toán chuẩn hóa theo từng hàng `axis=1` không?
- [ ] AI có bảo vệ mẫu số bằng `0` (dùng `np.where` hoặc thay `0` bằng `1.0`) trước khi chia không?
- [ ] Khi cần chỉnh sửa tập con hoặc lát cắt, AI có gọi `.copy()` để tránh ghi đè mảng gốc qua `view` không?
- [ ] AI có kiểm tra tràn kiểu (ví dụ cộng trừ trực tiếp trên `uint8` mà không ép sang `float32` / `int32` trước) không?

<!-- tier:deep -->

## Kiến thức chuyên sâu (Tùy chọn)

Cơ chế **Broadcasting** của NumPy hoạt động theo hai bước so khớp kích thước: đầu tiên, nếu hai mảng khác số chiều `ndim`, NumPy chèn thêm các chiều kích thước `1` vào **bên trái** mảng có ít chiều hơn; sau đó, duyệt từng cặp kích thước từ **phải sang trái**, hai chiều tương thích khi bằng nhau hoặc một trong hai bằng `1`. Khi thực hiện `X - mean` với `X` shape `(5, 2)` và `mean` shape `(2,)`, mảng `mean` được xem như `(1, 2)` rồi mở rộng ảo lên `(5, 2)`. Bên dưới tầng C, NumPy chỉ đặt bước nhảy bộ nhớ (`stride`) của trục vừa mở rộng bằng `0` byte, nghĩa là đọc lặp lại đúng vùng nhớ cũ mà không tốn thêm RAM sao chép.

Khác với `list` Python lưu một mảng con trỏ rời rạc tới từng object số, `ndarray` cấp phát một khối bộ nhớ liên tục theo thứ tự hàng (C-contiguous). Khi bạn cắt lát đều đặn như `base[1:3]` hay lấy cột `X[:, ::2]`, NumPy chỉ tạo một header mới trỏ vào cùng con trỏ bộ nhớ gốc kèm `offset` và `strides` đã chỉnh sửa, nên gọi là `view`. Ngược lại, khi dùng mặt nạ logic (`X[X[:, 0] >= 120.0]`) hoặc danh sách chỉ số rời rạc (`X[[0, 3, 5]]`), các phần tử không còn cách đều trong bộ nhớ nên NumPy bắt buộc cấp phát bản sao mới.

## Tài liệu chính thức và tham khảo

- NumPy Developers (`numpy-docs`), *NumPy fundamentals*, *Broadcasting*, *Data types (`dtype`)* và *Copies and views*.
- Aston Zhang, Zachary C. Lipton, Mu Li, Alexander J. Smola (`d2l`), *Dive into Deep Learning*, Chương 2, Mục 2.1: Data Manipulation.
