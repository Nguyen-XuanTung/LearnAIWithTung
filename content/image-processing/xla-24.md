---
id: xla-24
title: Lược đồ xám
format: lecture
---

Bốn ảnh dưới đây khác hẳn nhau: một ảnh chụp đêm, một ảnh tiêu bản sáng, một ảnh mờ đục, một ảnh rõ nét. Bên dưới mỗi ảnh là một biểu đồ nhỏ đếm xem ảnh dùng những mức xám nào, mỗi mức bao nhiêu điểm. Chỉ nhìn biểu đồ, ta đã đoán được ảnh tối, sáng hay thiếu tương phản. Biểu đồ đó là **lược đồ xám** (histogram), mục 3.4.1, tr.74-76.

```figure
cols: 4
/images/xla/fig/c3-hist-dark.png | Tối | hist
/images/xla/fig/c3-hist-bright.png | Sáng | hist
/images/xla/fig/c3-hist-low.png | Tương phản thấp | hist
/images/xla/fig/c3-hist-high.png | Tương phản cao | hist
caption: Bốn ảnh thật, chuyển sang ảnh xám 0..255: tên lửa chụp đêm (SpaceX), tiêu bản nhuộm IHC, đồng hồ bị nhòe, ảnh camera. Lược đồ dưới mỗi ảnh: trục ngang là mức xám, tối bên trái, sáng bên phải; chiều cao là số điểm ảnh. Cùng ý với Hình 3.15 của sách.
```

## Đếm điểm ảnh theo từng mức xám

Ảnh 3 bit có $L = 8$ mức xám, từ 0 (đen) đến 7 (trắng). Xét ảnh 4 × 4:

```matrix
[A | shade=7]
2 3 3 2
3 4 4 3
3 4 5 3
2 4 5 2
```

Gọi $n_k$ là số điểm có mức xám $r_k$, $n = 16$ là tổng số điểm. Sách định nghĩa (tr.74):

- **Lược đồ xám**: $h(r_k) = n_k$.
- **Lược đồ chuẩn hóa**: $p(r_k) = n_k / n$, với $k = 0, 1, \dots, L - 1$. Đây là xác suất một điểm chọn ngẫu nhiên có mức $r_k$, nên tổng các $p(r_k)$ bằng 1.

```snippet
count
```

```output
h(r_k) = [0, 0, 4, 6, 4, 2, 0, 0]
p(r_k) = [0.0, 0.0, 0.25, 0.375, 0.25, 0.125, 0.0, 0.0]
tổng p = 1.0
```

```figure
cols: 1
/images/xla/fig/c3-hist-bars.png | Lược đồ xám của A
caption: Mỗi cột là một mức xám. Ảnh chỉ dùng bốn mức ở giữa, 2 tới 5; không có điểm nào thật tối hay thật sáng.
```

Đọc lược đồ: ảnh $A$ dồn vào khoảng giữa thang, nên trông bạc màu như phủ một lớp xám. Đó là dấu hiệu của **tương phản thấp**.

## Bốn kiểu lược đồ

Sách mô tả ở tr.74-76 và Hình 3.15:

| Kiểu ảnh | Lược đồ trông thế nào |
|---|---|
| Tối | Các cột dồn về bên trái |
| Sáng | Các cột dồn về bên phải |
| Tương phản thấp | Hẹp, nằm gọn ở một khoảng |
| Tương phản cao | Trải rộng gần hết thang, khá đều |

Kiểm tra bằng số trên bốn ảnh ở đầu bài:

```snippet
shapes
```

```output
tối: trung bình 61.0, 98% số điểm trong 18..187
sáng: trung bình 163.2, 98% số điểm trong 69..237
tương phản thấp: trung bình 146.3, 98% số điểm trong 114..225
tương phản cao: trung bình 129.0, 98% số điểm trong 4..228
```

Ảnh đồng hồ dùng chưa tới một nửa thang (114..225), nên trông mờ đục. Ảnh camera trải từ 4 tới 228. Sách rút ra nhận xét ở tr.76: ảnh mà các điểm phủ gần hết các mức xám và phân bố khá đều thì có tương phản cao, nhiều chi tiết. Nhận xét này dẫn thẳng tới ý tưởng của bài [Cân bằng lược đồ xám](/#/lesson/xla-03): chỉ dựa vào lược đồ, ta có thể tự động tìm phép biến đổi làm ảnh trải đều ra.

Thử đổi giữa các phiên bản của cùng một ảnh để thấy hình dạng lược đồ thay đổi theo độ sáng và độ tương phản:

```sim
histogram-eq explore
```

## Lược đồ không biết điểm nào nằm đâu

Lược đồ chỉ đếm. Xáo trộn vị trí mọi điểm ảnh của ảnh camera, ta được một ảnh nhiễu không còn hình gì, nhưng lược đồ y hệt:

```snippet
shuffle
```

```output
hai ảnh giống nhau: False
hai lược đồ giống nhau: True
```

```figure
cols: 2
/images/xla/fig/c3-hist-high.png | Ảnh camera | hist
/images/xla/fig/c3-hist-shuffle.png | Cùng các điểm ấy, xáo trộn vị trí | hist
caption: Hai lược đồ trùng khít. Lược đồ cho biết về độ sáng và độ tương phản, không cho biết gì về hình dạng hay vị trí vật thể.
```

Vì vậy, mọi phép biến đổi chỉ dựa vào lược đồ (như cân bằng lược đồ) đều là biến đổi điểm: đổi từng mức xám, không nhìn hàng xóm.

## Chuẩn hóa để so sánh

$h(r_k)$ phụ thuộc vào cỡ ảnh: ảnh to gấp bốn thì mỗi cột cao gấp bốn. Chia cho $n$ thì hai ảnh khác cỡ có thể so trực tiếp:

```snippet
normalize
```

```output
256 x 256: 19214 điểm tối hơn 64, tức p = 0.293
128 x 128: 4643 điểm tối hơn 64, tức p = 0.283
```

Số điểm chênh nhau gấp bốn, nhưng tỉ lệ gần như bằng nhau (lệch một chút vì thu nhỏ ảnh có nội suy).

## Đọc số từ lược đồ

Hai con số hay dùng tính thẳng được từ $p(r_k)$ mà không cần nhìn lại ảnh:

$$
\mu = \sum_{k} r_k\, p(r_k), \qquad \sigma = \sqrt{\sum_k (r_k - \mu)^2\, p(r_k)}
$$

$\mu$ là độ sáng trung bình; $\sigma$ (độ lệch chuẩn) đo độ trải của lược đồ, một thước đo đơn giản cho độ tương phản. Với ảnh $A$:

```snippet
mean
```

```output
trung bình = Σ r p(r) = 3.2500; tính thẳng trên ảnh: 3.2500
độ lệch chuẩn từ lược đồ = 0.9682; tính thẳng: 0.9682
```

Cộng dồn lược đồ từ trái sang ta được **lược đồ tích lũy**: số điểm có mức xám nhỏ hơn hoặc bằng $r_k$. Đây là nguyên liệu chính của bài cân bằng lược đồ xám:

```snippet
cumulative
```

```output
số điểm có mức ≤ r_k: [0, 0, 4, 10, 14, 16, 16, 16]
tỉ lệ: [0.0, 0.0, 0.25, 0.625, 0.875, 1.0, 1.0, 1.0]
```

## Trong thư viện

```snippet
library
```

```output
bincount = cv2.calcHist: True | = np.histogram 256 ô: True
np.histogram mặc định có 10 ô, ô đầu từ 0.0 tới 25.5
```

`np.bincount(anh.ravel(), minlength=256)` là cách gọn nhất cho ảnh 8 bit. Cẩn thận với `np.histogram`: không truyền `bins=256, range=(0, 256)` thì nó chia thang thành 10 ô, mỗi ô gộp khoảng 25 mức xám.

## Tự kiểm tra

**Câu 1.** Ảnh 3 bit $E$ dưới đây. Lập $h(r_k)$ và $p(r_k)$.

```matrix
[E | shade=7]
0 1 1 6
1 1 2 7
1 2 2 7
0 1 6 7
```

> [!hint] Gợi ý
> Đếm từng mức từ 0 tới 7, kể cả các mức không xuất hiện (ghi 0). Kiểm tra lại: tổng các $n_k$ phải bằng 16.

> [!solution] Lời giải
> ```output
> h = [2, 6, 3, 0, 0, 0, 2, 3]
> p = [0.125, 0.375, 0.1875, 0.0, 0.0, 0.0, 0.125, 0.1875]
> ```
>
> Lược đồ có hai cụm tách rời: cụm tối 0..2 và cụm sáng 6..7, ở giữa trống.

**Câu 2.** Tính độ sáng trung bình của $E$ từ lược đồ. Có điểm ảnh nào mang đúng mức đó không?

> [!hint] Gợi ý
> $\mu = \sum r_k\, p(r_k)$. Chỉ cần các mức có $n_k > 0$.

> [!solution] Lời giải
> $\mu = (0 \cdot 2 + 1 \cdot 6 + 2 \cdot 3 + 6 \cdot 2 + 7 \cdot 3)/16 = 45/16$:
>
> ```output
> trung bình = 2.8125
> ```
>
> Không có điểm nào ở mức 3, 4, 5: trung bình rơi vào khoảng trống giữa hai cụm. Với lược đồ hai cụm, một con số trung bình mô tả ảnh rất kém. Lược đồ kiểu này là đầu vào lý tưởng cho tách ngưỡng ở bài [Tăng tương phản và tách ngưỡng](/#/lesson/xla-02).

**Câu 3.** Bao nhiêu điểm của $E$ có mức xám nhỏ hơn hoặc bằng 2?

> [!solution] Lời giải
> Cộng dồn $2 + 6 + 3$:
>
> ```output
> số điểm có mức ≤ 2: 11
> ```

**Câu 4.** Giảng viên hỏi: "Hai ảnh có cùng lược đồ xám thì có giống nhau không?"

> [!solution] Gợi ý trả lời
> Không nhất thiết. Lược đồ chỉ cho biết mỗi mức xám có bao nhiêu điểm, không cho biết điểm nằm ở đâu. Xáo trộn vị trí các điểm của một ảnh cho ra ảnh khác hẳn mà lược đồ không đổi. Hai ảnh cùng lược đồ chỉ chắc chắn có cùng độ sáng trung bình và cùng độ trải.

**Câu 5.** Lược đồ của một ảnh 8 bit có mọi cột nằm trong khoảng 100..140. Ảnh đó trông thế nào, và nên làm gì?

> [!solution] Gợi ý trả lời
> Ảnh xám đục, tương phản thấp: chỉ dùng 41 trên 256 mức. Có thể kéo giãn tuyến tính khoảng 100..140 ra 0..255 như bài [Tăng tương phản và tách ngưỡng](/#/lesson/xla-02), hoặc cân bằng lược đồ để máy tự chọn phép biến đổi.

> [!sources]
> - Lê Thanh Hà, *Giáo trình Xử lý ảnh*, mục 3.4.1, tr.74-76, Hình 3.15.
> - Ảnh mẫu từ bộ dữ liệu scikit-image, nguồn và giấy phép ghi trong `public/images/xla/samples/LICENSES.md`.
> - OpenCV, tài liệu `calcHist`; NumPy, tài liệu `bincount` và `histogram`.
