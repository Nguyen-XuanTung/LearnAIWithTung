---
id: fnd-02
title: NumPy và tính toán vector hóa
format: lecture
---

Ma trận $X$ có 5 mẫu, 2 đặc trưng. Chuẩn hóa từng cột, trừ trung bình rồi chia độ lệch chuẩn, chỉ cần một dòng, không vòng lặp nào:

```python
X_norm = (X - X.mean(axis=0)) / X.std(axis=0)
```

Đổi `axis=0` thành `axis=1` để trừ trung bình từng hàng thì NumPy báo lỗi `operands could not be broadcast together with shapes (5,2) (5,)`. Với một ma trận vuông, cùng dòng code đó chạy êm và cho kết quả sai.

Bài này giải thích vì sao, qua ba ý: trục (axis), quy tắc lan truyền (broadcasting), và tính trên cả lô cùng lúc.

## axis là trục bị gộp lại

`X.mean(axis=0)` gộp theo trục 0, tức dọc các hàng, ra một số cho mỗi cột: shape `(2,)`. `axis=1` gộp ngang, ra một số cho mỗi hàng: shape `(5,)`.

```matrix
[X]
2 5
4 7
5 9
6 13
8 16
op: −
[trung bình cột]
*5 *10
op: =
[X − trung bình]
-3 -5
-1 -3
0 -1
1 3
3 6
caption: Trung bình cột (5; 10) có shape (2,), được trừ vào cả năm hàng. Chia tiếp cho độ lệch chuẩn (2; 4): hàng đầu thành (−1,5; −1,25).
```

## Quy tắc broadcasting

Khi hai mảng khác shape, NumPy so shape **từ phải sang trái**. Mỗi cặp chiều phải bằng nhau, hoặc một bên bằng 1; chiều bằng 1 được kéo giãn cho khớp, không chép dữ liệu.

- `(5, 2)` với `(2,)`: so 2 với 2, khớp. Vector được dùng cho mọi hàng.
- `(5, 2)` với `(5,)`: so 2 với 5, không khớp: lỗi.
- `(5, 2)` với `(5, 1)`: so 2 với 1, kéo giãn. Mỗi hàng trừ trung bình của chính nó.

`X.mean(axis=1, keepdims=True)` giữ chiều đã gộp thành 1, cho shape `(5, 1)`, nên trừ đúng.

Với ma trận vuông, lỗi im lặng. Lấy `S` có ba hàng (1, 2, 3), (4, 5, 6), (7, 8, 9); trung bình từng hàng là (2; 5; 8). `S.mean(axis=1)` có shape `(3,)`, so với 3 là khớp, nên NumPy trừ theo **cột**:

```matrix
[không keepdims]
!-1 !-3 !-5
!2 !0 !-2
!5 !3 !1
op: ≠
[có keepdims]
*-1 *0 *1
*-1 *0 *1
*-1 *0 *1
caption: Không keepdims, hàng đầu thành 1 − 2, 2 − 5, 3 − 8: sai mà không báo lỗi. Có keepdims, mỗi hàng trừ trung bình của chính nó.
```

## Tính trên cả lô

Dự đoán tuyến tính cho 5 mẫu là một phép nhân ma trận: `X_norm @ w + b`, với $w = (1{,}2;\ 0{,}8)$ và $b = 6{,}5$. Hàng đầu: $-1{,}5 \cdot 1{,}2 + (-1{,}25) \cdot 0{,}8 + 6{,}5 = 3{,}7$. Shape `(5, 2) @ (2,)` ra `(5,)`: một dự đoán cho mỗi mẫu.

Vòng lặp Python xử lý từng số một; NumPy chạy cả mảng trong mã đã biên dịch. Trên máy viết bài, cộng bình phương 100.000 số bằng NumPy nhanh hơn vòng lặp từ 5 đến 14 lần qua sáu lần chạy; con số này đổi theo máy và theo lần chạy.

Hai thứ cần nhớ khi làm việc với mảng lớn:

- **Cắt lát trả về view.** `v = base[1:3]` dùng chung bộ nhớ với `base`: gán `v[0] = 99` thì `base` thành `[10, 99, 30, 40]`. Cần bản riêng thì `.copy()`.
- **Mặt nạ boolean lọc không cần vòng lặp.** `X[:, 0] >= 120` chọn 38 trong 600 căn nhà, giá trung bình 13,025 tỷ.

## Khi nào dùng

- Phép tính lặp lại cho mọi hàng hay mọi cột: viết bằng phép toán trên mảng, không vòng lặp.
- Gộp theo hàng rồi trừ lại vào ma trận: `keepdims=True`.
- Trước phép nhân và phép trừ giữa hai mảng: in `shape` ra kiểm tra.
- Mảng lớn mà không cần độ chính xác kép: `float32` dùng nửa bộ nhớ (600 × 3 số: 7.200 byte thay vì 14.400).

## Tự kiểm tra

**1.** `A` có shape `(4, 3)`, `b` có shape `(3,)`, `c` có shape `(4,)`. Phép nào chạy được: `A + b`, `A + c`, `A + c[:, None]`?

> [!solution] Lời giải
> `A + b`: so 3 với 3, chạy được, `b` cộng vào mỗi hàng. `A + c`: so 3 với 4, lỗi. `A + c[:, None]`: `c[:, None]` có shape `(4, 1)`, chạy được, `c` cộng vào mỗi cột theo hàng.

**2.** `base = np.array([10, 20, 30, 40])`, `v = base[1:3]`, `v[:] = 0`. `base` bây giờ là gì?

> [!solution] Lời giải
> `[10, 0, 0, 40]`. `v` là view của phần tử 1 và 2, nên gán vào `v` là gán vào `base`.

**3.** Một cột của `X` có mọi giá trị bằng 5. Chuẩn hóa `(X - X.mean(axis=0)) / X.std(axis=0)` thì cột đó ra gì, và ví dụ xử lý thế nào?

> [!solution] Lời giải
> Độ lệch chuẩn bằng 0, nên ra $0/0$ = `nan` kèm cảnh báo. Ví dụ thay độ lệch chuẩn 0 bằng 1 qua `np.where(std == 0.0, 1.0, std)`, nên cột đó thành toàn số 0.

## Thực hành với code

Chuẩn hóa theo cột:

```snippet
standardize
```

```output
Mean (axis=0): [5.0, 10.0] | Std (axis=0): [2.0, 4.0]
X_norm hàng 0 và hàng 4: [-1.5, -1.25] [1.5, 1.5]
```

Dự đoán cả lô, kiểm tra shape trước khi nhân:

```snippet
linear_predict
```

```output
Dự đoán y_hat = X_norm @ w + b: [3.7, 5.3, 6.3, 7.7, 9.5]
```

View, copy, mặt nạ và kiểu dữ liệu:

```snippet
view_vs_copy
```

```output
Base sau khi sửa view_slice: [10, 99, 30, 40] | Safe copy: [20, -1]
Shape sau X - X.mean(axis=1, keepdims=True): (5, 2)
X_house shape=(600, 3) | float64 bytes=14400 vs float32 bytes=7200
Số căn diện tích >= 120m2: 38 | Giá trung bình nhóm này: 13.025 tỷ
```

> [!deep] Đào sâu: broadcasting không chép dữ liệu
> Khi kéo giãn một chiều bằng 1, NumPy không tạo mảng lớn trong bộ nhớ mà đọc lại cùng giá trị, bằng bước nhảy (stride) 0 theo chiều đó. Vì thế trừ một vector `(d,)` khỏi ma trận `(n, d)` không tốn thêm bộ nhớ cỡ $n \times d$ cho vector.
>
> Kết quả thì vẫn là một mảng mới cỡ $n \times d$. Muốn ghi đè vào chỗ, dùng `X -= mean`, với điều kiện `X` có kiểu số thực.

> [!deep] Đào sâu: float32 hay float64
> `float32` giữ khoảng 7 chữ số có nghĩa, `float64` khoảng 16. Huấn luyện mạng nơ-ron thường dùng `float32` hoặc thấp hơn để tiết kiệm bộ nhớ và chạy nhanh trên GPU.
>
> Kiểm tra gradient bằng số, hay cộng dồn rất nhiều số nhỏ, cần `float64`. Bài [Chuyên sâu: Đạo hàm, Gradient và Chain Rule](/#/lesson/fnd-05) dùng `float64` cho việc đó.

> [!sources]
> - NumPy, [Broadcasting](https://numpy.org/doc/stable/user/basics.broadcasting.html), [Copies and views](https://numpy.org/doc/stable/user/basics.copies.html) và [Data types](https://numpy.org/doc/stable/user/basics.types.html), bản 2.4.
> - Zhang, Lipton, Li, Smola, [Dive into Deep Learning](https://d2l.ai/), mục Data Manipulation trong chương Preliminaries.
