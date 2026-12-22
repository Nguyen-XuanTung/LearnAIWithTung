---
id: xla-10
title: YCbCr và chuyển đổi giữa các mô hình
format: lecture
---

Mắt người cảm nhận chi tiết của độ sáng tốt hơn nhiều so với chi tiết của màu (tr.161). RGB không tận dụng được điều đó: cả ba kênh đều mang lẫn độ sáng và màu, nên kênh nào cũng phải giữ đủ độ phân giải. Mô hình YCbCr (mục 5.2.4, tr.161-162) tách riêng một kênh độ sáng $Y$ và hai kênh màu $C_b$, $C_r$. Hai kênh màu có thể lưu thưa hơn mà mắt gần như không nhận ra, nên YCbCr là mô hình của nén ảnh và video.

```figure
cols: 4
/images/xla/fig/c5-ycc-rgb.png | Ảnh màu
/images/xla/fig/c5-ycc-y.png | Kênh Y
/images/xla/fig/c5-ycc-cb.png | Kênh Cb
/images/xla/fig/c5-ycc-cr.png | Kênh Cr
caption: Kênh Y là một ảnh xám đầy đủ chi tiết. Hai kênh màu hiện quanh mức xám giữa: sáng hơn là dương, tối hơn là âm. Bộ đồ cam có Cr dương (thừa đỏ) và Cb âm (thiếu lam); nền gần như không màu nên cả hai kênh gần mức giữa.
```

## Độ sáng và hai hiệu màu

Kênh độ sáng là tổng có trọng số của ba kênh, (5.13):

$$
Y = k_r R + k_g G + k_b B, \qquad k_r + k_g + k_b = 1
$$

Thông tin màu là độ chênh giữa từng kênh với độ sáng, (5.14): $C_b = B - Y$, $C_r = R - Y$ và $C_g = G - Y$.

Với màu xám, $R = G = B = Y$ nên cả ba hiệu bằng 0. Màu càng đậm thì các hiệu càng xa 0.

Ba hiệu màu không độc lập. Nhân mỗi hiệu với trọng số tương ứng rồi cộng lại: tổng $k_r C_r + k_g C_g + k_b C_b$ bằng $k_r R + k_g G + k_b B$ trừ $(k_r + k_g + k_b)Y$. Số bị trừ chính là $Y$, số trừ cũng là $Y$ vì tổng ba trọng số bằng 1, nên

$$
k_r C_r + k_g C_g + k_b C_b = 0
$$

Vậy chỉ cần lưu hai hiệu, hiệu thứ ba suy ra được. YCbCr giữ $C_b$ và $C_r$, bỏ $C_g$ (tr.161-162).

```snippet
diff
```

```output
cam: Y = 0.4968
Cb = -0.2968, Cr = 0.3032, Cg = -0.0968
Cb + Cr + Cg = -0.0904
kr*Cr + kg*Cg + kb*Cb = 0.0000
```

> [!book] Đối chiếu giáo trình
> Tr.161 viết "do tổng của 3 thành phần màu $Cb$, $Cr$ và $Cg$ luôn bằng 1, nên chỉ cần sử dụng 2 kênh". Với màu cam ở trên, tổng ba hiệu là $-0{,}0904$, không phải 1. Đại lượng luôn bằng một hằng số (bằng 0) là **tổng có trọng số** $k_r C_r + k_g C_g + k_b C_b$, như phép biến đổi ở trên. Kết luận của sách vẫn đúng: kênh thứ ba suy ra được từ hai kênh kia.

## Công thức chuẩn BT.601

Hiệu $B - Y$ lớn nhất khi màu là lam thuần: $B = 1$, $Y = k_b$, hiệu bằng $1 - k_b$. Để hai kênh màu cùng nằm trong $[-0{,}5;\ 0{,}5]$, (5.15) nhân thêm hệ số:

$$
C_b = \frac{0{,}5}{1 - k_b}(B - Y)
$$

$$
C_r = \frac{0{,}5}{1 - k_r}(R - Y)
$$

Khuyến nghị ITU-R BT.601 chọn $k_b = 0{,}114$ và $k_r = 0{,}299$, nên $k_g = 0{,}587$ (tr.162). Lục có trọng số lớn nhất vì mắt nhạy với độ sáng của lục nhất. Thay số được (5.17); giải ngược ra RGB được (5.18):

```snippet
ycbcr
```

```output
cam -> Y, Cb, Cr:
   (0.4968, -0.1675, 0.2163)
về lại RGB: (0.8000, 0.4000, 0.2000)
(5.17): Y = 0.299R + 0.587G + 0.114B
  Cb = 0.564(B - Y), Cr = 0.713(R - Y)
(5.18): R = Y + 1.402Cr, B = Y + 1.772Cb
  G = Y - 0.344Cb - 0.714Cr
```

**Tính tay** với màu cam $(0{,}8;\ 0{,}4;\ 0{,}2)$: $Y = 0{,}299 \cdot 0{,}8 + 0{,}587 \cdot 0{,}4 + 0{,}114 \cdot 0{,}2 = 0{,}4968$. $C_b = 0{,}564 \cdot (0{,}2 - 0{,}4968) \approx -0{,}167$: ít lam hơn độ sáng chung. $C_r = 0{,}713 \cdot (0{,}8 - 0{,}4968) \approx 0{,}216$: nhiều đỏ hơn. Chữ số cuối của file ví dụ hơi khác vì nó dùng hệ số chính xác $0{,}5/0{,}886$ thay cho $0{,}564$.

Đổi ngược: $R = Y + 1{,}402\,C_r$ và $B = Y + 1{,}772\,C_b$ chỉ là giải hai dòng (5.15) theo $R$ và $B$. Dòng của $G$ lấy từ (5.13): $G = (Y - k_r R - k_b B)/k_g$, rồi thay $R$, $B$ vừa tìm.

Ba màu thuần cho thấy thang của hai kênh màu:

```output
lam   -> (0.1140, 0.5000, -0.0813)
đỏ    -> (0.2990, -0.1687, 0.5000)
vàng  -> (0.8860, -0.5000, 0.0813)
```

Lam thuần chạm đúng $C_b = 0{,}5$, đỏ thuần chạm $C_r = 0{,}5$. Vàng sáng gần gấp tám lần lam ($Y$ là 0,886 so với 0,114) dù cả hai đều là màu thuần ở góc khối RGB.

> [!book] Đối chiếu giáo trình
> (5.18) ở tr.162 in hệ số $0{,}244$ trước $C_b$ ở dòng của $G$. Thay $k_b = 0{,}114$, $k_r = 0{,}299$ vào chính (5.16) của sách được $2 \cdot 0{,}114 \cdot 0{,}886/0{,}587 \approx 0{,}344$, khớp chuẩn BT.601. Dùng $0{,}244$ thì $G$ lệch đi $0{,}1\,C_b$: với màu cam lệch khoảng 4 mức 8 bit, trên cả ảnh phi hành gia lệch tới 5,6 mức. Ngoài ra, câu dẫn ngay trước (5.17) nói thay hệ số vào công thức 5.14 và 5.15, trong khi công thức được thay thực ra là 5.15 và 5.16.
>
> ```output
> G theo 0,344: 0.4000
> G theo 0,244: 0.3833 (lệch -4.3 mức)
> cả ảnh: G lệch tối đa 5.6 mức
> ```

## Lưu kênh màu thưa hơn

Thử nghiệm sau đo lợi ích của YCbCr. Chia ảnh thành các khối $k \times k$, thay hai kênh màu của mỗi khối bằng trung bình của khối, tức chỉ lưu một giá trị màu cho $k^2$ điểm, rồi đổi về RGB. Để so sánh công bằng, làm y như vậy với hai kênh $R$ và $B$ của ảnh RGB, giữ nguyên $G$: số giá trị phải lưu bằng nhau.

```snippet
subsample
```

```output
khối 2x2: giữ 50.0% số giá trị
  bớt Cb, Cr: RMSE 3.21
  bớt R, B:   RMSE 10.40
khối 4x4: giữ 37.5% số giá trị
  bớt Cb, Cr: RMSE 5.28
  bớt R, B:   RMSE 17.20
```

```figure
cols: 4
/images/xla/fig/c5-ycc-where.png | Vùng phóng to
/images/xla/fig/c5-ycc-crop.png | Gốc
/images/xla/fig/c5-ycc-sub4.png | Cb, Cr theo khối 4 × 4
/images/xla/fig/c5-rgb-sub4.png | R, B theo khối 4 × 4
caption: Cùng lượng dữ liệu, 37,5% số giá trị của ảnh gốc. Bớt kênh màu của YCbCr, mép vòng mũ và sọc cờ vẫn sắc. Bớt hai kênh của RGB, mép vòng mũ có viền tím và lục, vì R và B mang cả độ sáng nên làm thưa chúng là làm mất chi tiết sáng tối.
```

Với khối 2 × 2, ảnh chỉ cần một nửa số giá trị mà sai số chỉ 3,21 mức. Đây là ý tưởng mà chuẩn JPEG dùng trước khi biến đổi cosin, xem bài [Chuẩn nén JPEG](/#/lesson/xla-14).

> [!note] YCbCr 8 bit trong thư viện
> Trong ảnh 8 bit, $C_b$ và $C_r$ được cộng thêm 128 để thành số không âm, ví dụ $C_b = 128 + 0{,}564(B - Y)$ với $B$, $Y$ từ 0 đến 255. Hàm `cv2.cvtColor` của OpenCV với `COLOR_RGB2YCrCb` trả về ba kênh theo thứ tự **Y, Cr, Cb**, ngược với tên mô hình; đọc nhầm thứ tự là đổi chỗ hai kênh màu.

## Chuyển đổi giữa các mô hình

Mọi mô hình trong chương này đều đổi được qua lại với RGB, mỗi điểm ảnh một lần, không cần nhìn điểm lân cận:

| Mô hình | Từ RGB | Về RGB | Loại phép đổi |
|---|---|---|---|
| CMY | (5.1) | (5.1) | tuyến tính, cộng hằng số |
| HSI | (5.2)-(5.4) | (5.5)-(5.8), (5.12) | phi tuyến |
| YCbCr | (5.15) | (5.16) | tuyến tính |

Muốn đổi giữa hai mô hình không phải RGB, ví dụ HSI sang YCbCr, cứ đi qua RGB. Bài [CMY và CMYK](/#/lesson/xla-34) và bài [Mô hình HSI](/#/lesson/xla-35) có chi tiết của hai dòng đầu.

Cột cuối quan trọng hơn vẻ ngoài của nó. Với phép đổi tuyến tính, lấy trung bình rồi đổi hay đổi rồi lấy trung bình cho cùng kết quả. Vì thế làm mờ trên YCbCr hay CMY tương đương làm mờ trên RGB. Với HSI thì không:

```snippet
linear
```

```output
YCbCr của màu trung bình:
   (0.3682, 0.0744, 0.1297)
trung bình hai YCbCr:
   (0.3682, 0.0744, 0.1297)
HSI của hai màu: (6.59, 0.75, 0.40)
  và (232.41, 0.57, 0.47)
HSI của màu trung bình:
   (308.95, 0.42, 0.43)
trung bình hai HSI:
   (119.50, 0.66, 0.43)
```

Trộn một màu đỏ ($H \approx 7°$) với một màu lam ($H \approx 232°$) cho màu tím đỏ, $H \approx 309°$. Lấy trung bình hai con số $H$ lại ra $119{,}5°$, một màu lục không có mặt trong cả hai màu gốc. Đó là vì $H$ là một góc: đi vòng qua 0°, đỏ và lam chỉ cách nhau khoảng 134°.

Thêm một chi tiết khi làm với ảnh 8 bit: mỗi lần đổi đều phải làm tròn, nên đổi đi rồi đổi về không phải lúc nào cũng trả đúng ảnh cũ.

```output
8 bit đi rồi về: 67.2% điểm đổi
  lệch tối đa 1 mức
```

Lệch một mức thì mắt không thấy, nhưng nếu cần ảnh y hệt, như khi kiểm tra một thuật toán nén không mất thông tin, hãy nhớ điều này.

## Thử đổi hệ màu

Kéo các thanh R, G, B hoặc bấm một màu mẫu để xem bốn cách ghi cùng một màu. Chế độ Y, Cb, Cr ở phần dưới tách một bảng màu thành ba kênh.

```sim
color-space
```

Ở chế độ Y, Cb, Cr, kênh $Y$ trông như ảnh xám bình thường của bảng màu: vàng sáng hơn hẳn lam dù cả hai là màu thuần. Kênh $C_b$ sáng nhất ở cột lam, $C_r$ sáng nhất ở cột đỏ; xuống dưới, màu nhạt dần nên cả hai kênh về mức giữa.

## Tự kiểm tra

Đáp án được kiểm bằng file ví dụ của bài (snippet `exercise`).

**Câu 1.** Tính $Y$, $C_b$, $C_r$ của lam thuần $(0, 0, 1)$ theo (5.17).

> [!hint] Gợi ý
> $Y$ chỉ còn số hạng của lam. Sau đó $B - Y$ và $R - Y$.

> [!solution] Lời giải
> $Y = 0{,}114$. $C_b = 0{,}564 \cdot (1 - 0{,}114) = 0{,}5$, đúng giá trị lớn nhất mà hệ số $0{,}5/(1 - k_b)$ được chọn để đạt. $C_r = 0{,}713 \cdot (0 - 0{,}114) \approx -0{,}081$.
>
> ```output
> câu 1: (0.1140, 0.5000, -0.0813)
> ```

**Câu 2.** Màu xám $(0{,}5;\ 0{,}5;\ 0{,}5)$ có $C_b$, $C_r$ bằng bao nhiêu? Vì sao điều này đúng với mọi màu xám?

> [!solution] Lời giải
> $Y = 0{,}5 \cdot (k_r + k_g + k_b) = 0{,}5$, nên $B - Y = R - Y = 0$: cả hai kênh màu bằng 0. Với mọi xám $R = G = B = t$, ta có $Y = t$ vì tổng trọng số bằng 1, nên hai hiệu luôn bằng 0. Ảnh xám đổi sang YCbCr chỉ còn kênh $Y$.
>
> ```output
> câu 2: (0.5000, 0.0000, 0.0000)
> ```

**Câu 3.** Đổi $(Y, C_b, C_r) = (0{,}5;\ 0{,}1;\ -0{,}1)$ về RGB theo (5.18), dùng hệ số đúng 0,344.

> [!hint] Gợi ý
> $R$ chỉ cần $C_r$, $B$ chỉ cần $C_b$, $G$ cần cả hai.

> [!solution] Lời giải
> $R = 0{,}5 + 1{,}402 \cdot (-0{,}1) \approx 0{,}360$. $B = 0{,}5 + 1{,}772 \cdot 0{,}1 \approx 0{,}677$. $G = 0{,}5 - 0{,}344 \cdot 0{,}1 - 0{,}714 \cdot (-0{,}1) \approx 0{,}537$. Một màu lam lục nhạt.
>
> ```output
> câu 3: (0.3598, 0.5370, 0.6772)
> ```

**Câu 4.** Chuẩn BT.709 cho truyền hình độ nét cao dùng $k_r = 0{,}2126$ và $k_b = 0{,}0722$. Tính $Y$, $C_b$, $C_r$ của màu $(0{,}2;\ 0{,}5;\ 0{,}6)$ theo (5.15) với bộ hệ số này.

> [!hint] Gợi ý
> $k_g = 1 - 0{,}2126 - 0{,}0722$. Hệ số của $C_b$ là $0{,}5/(1 - 0{,}0722)$.

> [!solution] Lời giải
> $k_g = 0{,}7152$, $Y = 0{,}2126 \cdot 0{,}2 + 0{,}7152 \cdot 0{,}5 + 0{,}0722 \cdot 0{,}6 \approx 0{,}4434$. $C_b = 0{,}5389 \cdot (0{,}6 - 0{,}4434) \approx 0{,}0844$. $C_r = 0{,}6350 \cdot (0{,}2 - 0{,}4434) \approx -0{,}1546$.
>
> ```output
> câu 4: (0.4434, 0.0844, -0.1546)
> ```

**Câu 5** (hỏi miệng). Một bạn làm mờ ảnh màu bằng cách đổi sang HSI, lấy trung bình cửa sổ $3 \times 3$ trên cả ba kênh, rồi đổi về. Ở biên giữa vùng đỏ và vùng tím, ảnh xuất hiện một viền lục. Vì sao? Nên làm mờ thế nào?

> [!solution] Lời giải
> Kênh $H$ là góc. Trung bình của các góc gần 0° và gần 300° tính như số thường rơi vào khoảng 150°, vùng lục lam và lục, trong khi đi vòng qua 0° thì hai màu rất gần nhau. Nên làm mờ trên RGB hoặc YCbCr, vì phép đổi tuyến tính cho cùng kết quả dù làm mờ trước hay sau khi đổi; hoặc nếu muốn giữ màu thì chỉ làm mờ kênh $I$.

> [!sources]
> - Lê Thanh Hà, Giáo trình Xử lý ảnh: mục 5.2.4, tr.161-162, công thức (5.13)-(5.18).
> - Hệ số BT.601 theo giáo trình; hệ số ở câu 4 theo khuyến nghị ITU-R BT.709 cho truyền hình độ nét cao.
> - OpenCV, `cv2.cvtColor` với `COLOR_RGB2YCrCb`.
> - Ảnh phi hành gia: NASA, phạm vi công cộng (xem `public/images/xla/samples/LICENSES.md`).
