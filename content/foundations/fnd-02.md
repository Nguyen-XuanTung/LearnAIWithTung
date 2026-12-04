---
id: fnd-02
slug: numpy-fundamentals
course: foundations
order: 2
title: NumPy và tính toán vector hóa
englishTitle: NumPy
difficulty: beginner
estimatedMinutes: 10
prerequisites: [fnd-01]
tags: [numpy, ndarray, broadcasting]
sources: [numpy-docs, d2l]
---

<!-- tier:quick -->

## Hiểu nhanh

**Đây là gì?** NumPy là thư viện tính toán mảng đa chiều nền tảng của Python AI, xoay quanh cấu trúc `ndarray` lưu các phần tử cùng một kiểu dữ liệu (`dtype`) trên vùng nhớ liên tiếp để thực thi trực tiếp ở tầng C.

**Dùng để làm gì?** Trong huấn luyện mô hình, ta phải chuẩn hóa hàng loạt cột đặc trưng, nhân ma trận trọng số và tính hàm mất mát trên hàng trăm nghìn mẫu. Nếu dùng vòng lặp `for` trên `list` Python thuần, chi phí kiểm tra kiểu từng phần tử sẽ làm bài toán chậm đi hàng chục lần.

**Bản chất hoạt động:** NumPy loại bỏ vòng lặp Python bằng **vector hóa**, cho phép áp dụng một phép toán đồng thời lên toàn bộ mảng trên RAM liên tiếp. Khi cần trừ một vector thống kê cột cho cả ma trận lớn, cơ chế **Broadcasting** tự so khớp kích thước từ phải sang trái và mở rộng ảo chiều có kích thước `1` mà không nhân bản bộ nhớ. Đồng thời, tham số `axis=0` gộp dữ liệu theo cột (qua các hàng), còn `axis=1` gộp theo từng hàng.

![Sơ đồ tính toán theo trục, Broadcasting và nhân ma trận trong NumPy](/diagrams/fnd-02.svg)

**Quan sát hình:** Luồng xử lý gồm ba khối: khối 1 gom ma trận `X` shape `(5, 2)` theo `axis=0` ra hai vector `(2,)` là `mean = [5.0, 10.0]` và `std = [2.0, 4.0]`; khối 2 mở rộng ảo `(2,)` thành `(5, 2)` qua Broadcasting để tính `X_norm` không tốn thêm RAM; khối 3 nhân ma trận `(5, 2) @ (2,)` rồi cộng vô hướng `b = 6.5` để thu được vector dự đoán `y_hat` shape `(5,)` trong một lượt.

**Khi nào nên sử dụng?** Dùng NumPy cho mọi phép tính ma trận số đồng nhất và cài đặt thuật toán từ đầu; lưu ý phân biệt nhân từng phần tử `*` với nhân ma trận `@`, và gọi `.copy()` khi cần sửa lát cắt độc lập với mảng gốc. Nếu bảng dữ liệu còn lẫn chuỗi hay `NaN`, hãy xử lý trước bằng Pandas (`fnd-03`); khi cần chạy GPU và tự động tính đạo hàm, hãy chuyển sang PyTorch Tensor.

**Ví dụ đơn giản nhất:** Với ma trận `X` kích thước `(5, 2)` của 5 sinh viên `[[2, 5], [4, 7], [5, 9], [6, 13], [8, 16]]`, gọi `X.mean(axis=0)` và `X.std(axis=0, ddof=0)` cho `mean = [5.0, 10.0]` và `std = [2.0, 4.0]`. Phép chuẩn hóa `(X - mean) / std` đưa hàng đầu thành `[-1.5, -1.25]` và hàng cuối thành `[1.5, 1.5]`; sau đó `X_norm @ [1.2, 0.8] + 6.5` trả về ngay cả 5 dự đoán `[3.7, 5.3, 6.3, 7.7, 9.5]`.

<!-- tier:core -->

## Cơ chế hoạt động

Mỗi `ndarray` mang bốn thuộc tính chính: `shape` (kích thước từng chiều), `ndim` (số chiều), `size` (tổng phần tử) và `dtype` (kiểu đồng nhất như `float64`, `float32`, `uint8`). Trên ma trận dữ liệu `(n, d)`, bạn cần phân biệt rõ trục tính toán, hai toán tử nhân và cách cắt lát bộ nhớ:

| Thao tác | Cú pháp | Kết quả | Lưu ý thực hành |
| --- | --- | --- | --- |
| Gộp theo hàng | `X.mean(axis=0)` | Shape `(d,)` | Thu gọn trục `0` để lấy thống kê từng cột đặc trưng |
| Gộp theo cột | `X.mean(axis=1)` | Shape `(n,)` | Thêm `keepdims=True` ra `(n, 1)` để trừ trực tiếp cho `X` |
| Nhân từng phần tử | `A * B` | Theo Broadcasting | Lỗi nếu `shape` không khớp từng cặp từ phải sang trái |
| Nhân ma trận | `A @ B` | `(m, p)` | Yêu cầu `(m, k) @ (k, p)` khớp chiều giữa `k` |
| Cắt lát mảng | `X[:, :2]` | Trả về `view` | Chung RAM với `X`; gọi `.copy()` khi cần sửa độc lập |

## Công thức cần nhớ

Trong tiền xử lý, chuẩn hóa Z-score đưa từng cột đặc trưng của ma trận $X \in \mathbb{R}^{n \times d}$ về trung bình `0` và độ lệch chuẩn `1`:

$$
\mu_j = \frac{1}{n} \sum_{i=1}^{n} X_{i,j}, \qquad \sigma_j = \sqrt{\frac{1}{n} \sum_{i=1}^{n} (X_{i,j} - \mu_j)^2}
$$

Gom theo `axis=0` thành hai vector `mu`, `sigma` có shape `(d,)`, phép chuẩn hóa qua Broadcasting và suy luận tuyến tính cho cả batch là:

$$
X_{\text{norm}} = \frac{X - \mu}{\sigma}, \qquad \hat{y} = X_{\text{norm}} w + b
$$

Ở đây `w` là vector trọng số shape `(d,)`, `b` là hệ số chặn vô hướng, và $\hat{y} \in \mathbb{R}^n$ là dự đoán cho `n` mẫu. Điều kiện áp dụng là `n >= 1` và $\sigma_j > 0$; nếu cột nào là hằng số ($\sigma_j = 0$), phải thay mẫu số cột đó bằng `1.0` để tránh `NaN`. Mặc định NumPy dùng `ddof=0` (chia cho `n`), khác với `ddof=1` (chia cho `n - 1`) khi ước lượng thống kê mẫu.

Phép nhân ma trận tổng quát `A @ B` giữa $A \in \mathbb{R}^{m \times k}$ và $B \in \mathbb{R}^{k \times p}$ tính từng phần tử theo:

$$
C_{i,j} = \sum_{r=1}^{k} A_{i,r} B_{r,j}
$$

Đầu vào bắt buộc khớp chiều trong `k`, trả về ma trận `C` shape `(m, p)`. Do độ nhạy của $\hat{y}$ tỷ lệ trực tiếp với độ lớn đặc trưng, chuẩn hóa các cột về cùng thang đo giúp thuật toán tối ưu hội tụ ổn định hơn.

## Ví dụ cụ thể

Với bảng `(5, 2)` gồm 5 sinh viên `[[2, 5], [4, 7], [5, 9], [6, 13], [8, 16]]`:

1. Trung bình theo cột (`axis=0`): `mu = [5.0, 10.0]`.
2. Độ lệch chuẩn (`ddof=0`): cột 0 có $\sigma_0 = \sqrt{(9+1+0+1+9)/5} = 2.0$, cột 1 có $\sigma_1 = \sqrt{(25+9+1+9+36)/5} = 4.0$.
3. Chuẩn hóa qua Broadcasting: hàng đầu `[2, 5]` thành `[-1.5, -1.25]`, hàng cuối `[8, 16]` thành `[1.5, 1.5]`.
4. Dự đoán với `w = [1.2, 0.8]` và `b = 6.5`: hàng 0 cho `(-1.5)(1.2) + (-1.25)(0.8) + 6.5 = 3.7`, cả batch cho `y_hat = [3.7, 5.3, 6.3, 7.7, 9.5]`.

## Code minh họa

Đoạn trích từ `examples/foundations/fnd-02.py` cài đặt chuẩn hóa Z-score an toàn và suy luận tuyến tính:

```python
def standardize_features(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0:
        raise ValueError("Ma trận X phải có 2 chiều và ít nhất 1 mẫu, 1 đặc trưng.")
    mean = X.mean(axis=0)
    std = X.std(axis=0, ddof=0)
    safe_std = np.where(std == 0.0, 1.0, std)
    return (X - mean) / safe_std, mean, std

def linear_predict(X: np.ndarray, weights: np.ndarray, bias: float) -> np.ndarray:
    if X.ndim != 2 or weights.ndim != 1 or X.shape[1] != weights.shape[0]:
        raise ValueError("Kích thước X và weights không hợp lệ để nhân ma trận.")
    return X @ weights + bias
```

- `axis=0` gom theo các hàng để thu được `mean` và `std` có shape `(d,)`.
- `np.where(std == 0.0, 1.0, std)` tránh phép chia cho `0` ở cột hằng số.
- `X @ weights + bias` nhân `(n, d) @ (d,)` thành `(n,)` rồi cộng `bias` qua Broadcasting.

Xem toàn bộ mã nguồn đã kiểm chứng (gồm minh họa `view` vs `.copy()` và benchmark `100,000` phần tử) cùng notebook thực hành ở thẻ Code / Notebook bên dưới.

## Khi nào nên dùng và sai lầm thường gặp

Dùng NumPy cho mọi phép tính ma trận số đồng nhất và cài đặt thuật toán từ đầu. Khi dữ liệu bảng còn lẫn chuỗi, ngày tháng hay `NaN`, hãy xử lý trước bằng Pandas (`fnd-03`); khi cần chạy trên GPU kèm tự động tính đạo hàm, hãy chuyển sang PyTorch Tensor.

- **Nhầm chiều `axis`**: `axis=0` tính thống kê từng cột, còn `axis=1` tính cho từng hàng.
- **Quên `keepdims=True`**: Viết `X - X.mean(axis=1)` trên `(5, 2)` sẽ lỗi vì `(5,)` không khớp chiều cuối `2`; cần `X.mean(axis=1, keepdims=True)` ra `(5, 1)`.
- **Ghi đè mảng gốc qua `view`**: Lát cắt `X[:, :2]` dùng chung vùng nhớ với `X`; hãy gọi `.copy()` trước khi sửa.
- **Nhầm `*` với `@`**: Chỉ `@` thực hiện nhân ma trận.

## Kiến thức cần nhớ

- `ndarray` lưu dữ liệu đồng nhất `dtype` trên vùng nhớ liên tiếp, giúp phép toán vector hóa chạy ở tầng C nhanh hơn nhiều lần vòng lặp Python.
- Broadcasting so khớp `shape` từ phải sang trái: hai chiều tương thích khi bằng nhau hoặc một trong hai bằng `1`.
- Giữ `keepdims=True` khi trừ theo hàng, dùng `@` cho nhân ma trận và `.copy()` khi cần bản sao độc lập.

<!-- tier:deep -->

## Đào sâu: Quy tắc Broadcasting, view theo stride và bộ nhớ liên tiếp

Cơ chế Broadcasting của NumPy tuân theo thuật toán hai bước: nếu hai mảng có số chiều `ndim` khác nhau, NumPy tự động chèn thêm các chiều kích thước `1` vào bên trái của mảng ít chiều hơn; sau đó, từng cặp kích thước tương ứng từ phải sang trái phải bằng nhau hoặc một trong hai bằng `1` (chiều bằng `1` sẽ được lặp ảo theo chiều kia). Khi thực hiện `X - mean` giữa `(5, 2)` và `(2,)`, mảng `(2,)` được xem như `(1, 2)` rồi mở rộng ảo lên `(5, 2)`. Bên dưới tầng C, NumPy chỉ đặt bước nhảy bộ nhớ (`stride`) của trục vừa mở rộng bằng `0` byte, nghĩa là đọc lặp lại cùng một vùng nhớ mà không cấp phát thêm bản sao nào trong RAM.

Tương tự, một lát cắt như `base[1:3]` trả về một `view`: một đối tượng `ndarray` mới dùng chung con trỏ vùng nhớ gốc nhưng thay đổi điểm bắt đầu (`offset`) và bước nhảy (`strides`). Trong khi đó, cắt lọc bằng danh sách chỉ số rời rạc (`fancy indexing`, ví dụ `base[[0, 2]]`) hoặc điều kiện logic (`boolean masking`, ví dụ `base[base > 10]`) luôn tạo ra bản sao mới vì các phần tử được chọn không còn nằm cách đều nhau trong bộ nhớ liên tiếp. Hiểu rõ sự khác biệt giữa `view` và `copy` giúp bạn tránh lỗi ghi đè dữ liệu huấn luyện gốc một cách âm thầm khi tiền xử lý các tập con đặc trưng.

## Tài liệu tham khảo

- Tài liệu chính thức NumPy (nguồn `numpy-docs`): *NumPy fundamentals*, *Broadcasting* và *Copies and views* tại https://numpy.org/doc/stable/.
- Giáo trình *Dive into Deep Learning* (nguồn `d2l`), Chương 2, Mục 2.1 và 2.3: *Data Manipulation* và *Linear Algebra* tại https://d2l.ai/.
