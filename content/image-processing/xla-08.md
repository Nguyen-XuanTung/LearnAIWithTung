---
id: xla-08
title: Tách cạnh trong miền tần số
format: lecture
---

Cạnh là nơi mức xám thay đổi đột ngột, và thay đổi đột ngột ứng với các thành phần tần số cao của biến đổi Fourier (tr.189). Bài [Làm mượt trong miền tần số](/#/lesson/xla-28) bỏ tần số cao để làm mờ ảnh. Bài này làm ngược lại: **bỏ tần số thấp, giữ tần số cao**, và ảnh chỉ còn lại các cạnh. Đó là lọc thông cao (highpass), mục 6.1.5 của giáo trình (tr.188-193).

```figure
cols: 2
/images/xla/fig/c4-fs-chart.png | Ảnh thử của bài Làm mượt trong miền tần số
/images/xla/fig/c6-fe-gauss-abs-30.png | Sau lọc thông cao Gaussian, D0 = 30
caption: Vùng phẳng thành đen, chỉ còn các đường viền. Ảnh phải hiển thị độ lớn của kết quả, giải thích ở mục "Ảnh ra có trung bình bằng 0".
```

## Thông cao bằng 1 trừ thông thấp

Hàm lọc thông cao lấy từ hàm lọc thông thấp tương ứng (6.31):

$$
H_{HP}(u, v) = 1 - H_{LP}(u, v)
$$

Chỗ nào thông thấp giữ, thông cao bỏ, và ngược lại. Với $D(u, v)$ là khoảng cách từ $(u, v)$ tới tâm phổ và $D_0$ là tần số cắt, ba bộ lọc của sách là:

- **Lý tưởng** (6.32): $H = 0$ khi $D \le D_0$, $H = 1$ khi $D > D_0$.
- **Butterworth bậc $n$** (6.33):

$$
H(u, v) = \frac{1}{1 + [D_0/D(u, v)]^{2n}}
$$

- **Gaussian** (6.34):

$$
H(u, v) = 1 - e^{-D^2(u, v)/2D_0^2}
$$

**Tính tay** với $D_0 = 40$, Butterworth bậc 2:

- Tại $D = 20$: Butterworth cho $1/(1 + 2^4) = 1/17 \approx 0{,}059$; Gaussian cho $1 - e^{-400/3200} = 1 - e^{-0{,}125} \approx 0{,}118$.
- Tại $D = 40 = D_0$: Butterworth cho đúng 0,5; Gaussian cho $1 - e^{-0{,}5} \approx 0{,}393$.
- Tại $D = 80$: Butterworth cho $1/(1 + 0{,}5^4) = 16/17 \approx 0{,}941$; Gaussian cho $1 - e^{-2} \approx 0{,}865$.

```snippet
highpass
```

```output
D0 = 40, Butterworth bậc 2
D    lý tưởng  Butterworth  Gaussian
0       0.000     0.000     0.000
20      0.000     0.059     0.118
40      0.000     0.500     0.393
80      1.000     0.941     0.865
đúng bằng 1 trừ thông thấp (6.31): True
```

```figure
/images/xla/fig/c6-fe-transfer.png | H theo khoảng cách tới tâm phổ, D0 = 20
caption: Lý tưởng nhảy thẳng từ 0 lên 1 tại D0. Butterworth và Gaussian lên dần; Butterworth bằng 0,5 tại D0, Gaussian bằng 0,393.
```

Butterworth là giải pháp trung gian giữa lý tưởng và Gaussian (tr.189): bậc $n$ càng cao, đường cong càng dốc và càng gần bộ lọc lý tưởng.

## Ảnh ra có trung bình bằng 0

Cả ba bộ lọc đều có $H(0, 0) = 0$. Mà $F(0, 0)$ là tổng mọi điểm ảnh, nên nhân với 0 thì tổng của ảnh ra bằng 0: **ảnh ra có trung bình bằng 0**, có điểm âm, có điểm dương.

```snippet
zero_mean
```

```output
ảnh vào: trung bình 113.05
ảnh ra:  trung bình 0.00
  nhỏ nhất -56.5, lớn nhất 93.0
hàng 75, cột 37 đến 43:
  vào: 100 100 100 200 200 200 200
  ra:  -3 -13 -35 35 13 3 0
```

Cạnh trái của ô vuông nằm ở cột 40, nơi mức xám nhảy từ 100 lên 200. Kết quả âm ở phía tối, dương ở phía sáng, và về 0 khi đi xa cạnh vài điểm: vùng phẳng nào cũng thành 0, dù nó sáng hay tối. Có hai cách hiển thị một ảnh có giá trị âm:

- **Có dấu**: cộng 128 cho mức 0 thành xám giữa; dương sáng hơn, âm tối hơn.
- **Độ lớn**: lấy $\lvert g \rvert$, vùng phẳng thành đen, cạnh thành trắng.

Trong các hình kết quả ở tr.191-193, vùng phẳng đều đen và cạnh sáng; sách không nói đã đổi kết quả thành ảnh theo cách nào.

```figure
cols: 2
/images/xla/fig/c6-fe-gauss-30.png | Có dấu: xám là 0
/images/xla/fig/c6-fe-gauss-abs-30.png | Độ lớn, nhân 2,5
caption: Cùng một kết quả lọc Gaussian, D0 = 30. Ảnh trái cho thấy mỗi cạnh có một viền tối và một viền sáng; ảnh phải chỉ cho biết chỗ nào có cạnh.
```

## Vân gợn của bộ lọc lý tưởng

Vì $H_{HP} = 1 - H_{LP}$, ảnh ra của lọc thông cao đúng bằng ảnh vào trừ ảnh ra của lọc thông thấp tương ứng. Vậy bộ lọc thông cao lý tưởng có cùng hiện tượng **bóng mờ** (vân gợn, ringing) như bộ lọc thông thấp lý tưởng (tr.190): những đường lặp lại song song với cạnh.

```snippet
ringing
```

```output
lý tưởng: gợn trong ô vuông 16.9
  hàng 75, cột 28-39:
  -1 -4 -5 -4 0 5 9 10 7 -3 -19 -38
Butterworth: gợn trong ô vuông 5.4
  hàng 75, cột 28-39:
  0 0 0 0 1 2 3 3 2 -3 -16 -37
Gaussian: gợn trong ô vuông 0.0
  hàng 75, cột 28-39:
  0 0 0 0 0 0 0 0 0 -3 -13 -35
```

Ba bộ lọc cùng $D_0 = 30$ cho phản ứng gần như nhau ngay tại cạnh: từ $-35$ đến $-38$ ở cột 39. Khác nhau ở chỗ cách xa cạnh: bộ lọc lý tưởng còn dao động, lên tới 10 ở cột 35 rồi xuống $-5$ ở cột 30, và bên trong ô vuông, cách mép từ 5 điểm trở lên, vẫn còn gợn tới 16,9 mức. Butterworth gợn nhỏ hơn ba lần; Gaussian không gợn.

```figure
/images/xla/fig/c6-fe-row.png | Hàng 75 sau ba bộ lọc thông cao, D0 = 30
caption: Cả ba cùng một nhịp âm rồi dương tại cạnh. Chỉ đường lý tưởng (nét đứt) còn dao động hai bên.
```

```figure
cols: 3
/images/xla/fig/c6-fe-zoom-ideal.png | Lý tưởng
/images/xla/fig/c6-fe-zoom-butter.png | Butterworth bậc 2
/images/xla/fig/c6-fe-zoom-gauss.png | Gaussian
caption: Góc trên trái ảnh thử, phóng 2 lần, hiển thị có dấu với độ lợi 2. Bộ lọc lý tưởng phủ cả ô vuông bằng một lưới vân.
```

## Bộ lọc trong miền điểm ảnh

Nhân với $H$ trong miền tần số tương đương với trượt cửa sổ $h$, biến đổi ngược của $H$, trong miền điểm ảnh. Với thông cao, $h_{HP} = \delta - h_{LP}$: một xung ở tâm trừ đi cửa sổ làm mờ của bộ lọc thông thấp. Nói cách khác, lọc thông cao là **lấy ảnh trừ đi bản mờ của chính nó**, nên chỉ còn lại phần thay đổi nhanh.

```snippet
spatial
```

```output
lý tưởng: h tâm 0.9952
  ngoài tâm: dương/âm = 0.152
Butterworth: h tâm 0.9925
  ngoài tâm: dương/âm = 0.015
Gaussian: h tâm 0.9904
  ngoài tâm: dương/âm = 0.000
```

Ngoài điểm ở tâm, $h$ của Gaussian chỉ có giá trị âm. Của bộ lọc lý tưởng thì có cả những vòng dương: giá trị dương lớn nhất bằng 15,2% độ lớn của giá trị âm lớn nhất. Chính các vòng này in ra thành vân gợn. Hình 6.8 (tr.189) vẽ ba cửa sổ này trong miền điểm ảnh.

```figure
/images/xla/fig/c6-fe-spatial.png | Một hàng của h qua tâm, D0 = 10, chia cho giá trị âm lớn nhất
caption: Bỏ điểm ở tâm. Đường lý tưởng (nét đứt) vượt lên trên 0 quanh x = ±20, hai đường kia gần như không.
```

## Chọn tần số cắt

Sách thử với $D_0$ từ 50 đến 125 trên ảnh $512 \times 512$ (Hình 6.9-6.11): $D_0$ càng lớn, bộ lọc bỏ càng nhiều tần số, và chỉ những chi tiết càng nhỏ mới còn lại. Đo trên ảnh thử $256 \times 256$ với bộ lọc Gaussian:

```snippet
cutoff
```

```output
Gaussian, trung bình |g| từng vùng
D0   cạnh  sọc mảnh  sọc rộng  chấm
10    40.4     48.7     44.6     23.0
30    24.1     38.1     18.5     15.4
60    10.9     18.1      7.7      7.6
```

Khi $D_0$ tăng từ 10 lên 60, vùng sọc rộng giảm gần 6 lần (44,6 xuống 7,7), còn vùng sọc mảnh chỉ giảm chưa tới 3 lần (48,7 xuống 18,1). Cạnh ô vuông vẫn còn nhưng mảnh và yếu dần.

```figure
cols: 3
/images/xla/fig/c6-fe-gauss-abs-10.png | D0 = 10
/images/xla/fig/c6-fe-gauss-abs-30.png | D0 = 30
/images/xla/fig/c6-fe-gauss-abs-60.png | D0 = 60
caption: Lọc thông cao Gaussian, hiển thị độ lớn nhân 2,5. D0 = 10 còn giữ cả dải sáng dày quanh các ô vuông; D0 = 60 chỉ còn nét mảnh.
```

> [!note] So sánh D0 với sách
> Tần số cắt đo bằng số chu kỳ trên cả ảnh, nên cùng một $D_0$ có nghĩa khác nhau trên ảnh khác cỡ. $D_0 = 30$ trên ảnh 256 điểm tương ứng $D_0 = 60$ trên ảnh 512 điểm: cả hai đều cắt ở chu kỳ khoảng 8,5 điểm ảnh.

## Trên ảnh chụp

```figure
cols: 3
/images/xla/fig/c6-fe-cam.png | Ảnh camera
/images/xla/fig/c6-fe-cam-ideal.png | Lý tưởng, D0 = 20
/images/xla/fig/c6-fe-cam-gauss.png | Gaussian, D0 = 20
caption: Hiển thị độ lớn nhân 3. Bộ lọc lý tưởng để lại những đường lặp song song quanh người và chân máy, nhất là trên nền trời phẳng; Gaussian cho đường viền sạch hơn.
```

Sách nhận xét bộ lọc Gaussian cho kết quả mịn hơn hai bộ lọc kia và, do tiện cài đặt, được dùng nhiều trong thực tế (tr.193). Các bộ tách cạnh trong miền điểm ảnh, như Laplace trong bài [Toán tử la bàn và Laplace](/#/lesson/xla-41), cũng là những bộ lọc thông cao: chúng cho 0 trên vùng phẳng và phản ứng mạnh nơi mức xám đổi nhanh.

> [!book] Đối chiếu giáo trình
> Tr.193 viết "Hình 6.11 minh họa bộ lọc thông cao Gaussian với bậc 3". Công thức (6.34) của bộ lọc Gaussian không có bậc; "bậc 3" là tham số của Butterworth ở Hình 6.10. Hình 6.11 chỉ phụ thuộc $D_0$ (50, 68 và 102).

## Tự kiểm tra

Đáp án được kiểm bằng file ví dụ của bài (snippet `exercise`).

**Câu 1.** Bộ lọc thông cao Butterworth bậc 1, $D_0 = 20$. Tính $H$ tại $D = 10$, $20$ và $40$.

> [!hint] Gợi ý
> Với $n = 1$, $H = 1/(1 + (D_0/D)^2)$.

> [!solution] Lời giải
> $D = 10$: $1/(1 + 4) = 0{,}2$. $D = 20$: $1/2 = 0{,}5$. $D = 40$: $1/(1 + 0{,}25) = 0{,}8$.
>
> ```output
> câu 1: 0.20 0.50 0.80
> ```

**Câu 2.** Bộ lọc thông cao Gaussian, $D_0 = 30$. Tính $H(30)$. Từ khoảng cách nào trở đi thì $H \ge 0{,}9$?

> [!hint] Gợi ý
> Giải $1 - e^{-D^2/1800} = 0{,}9$, tức $e^{-D^2/1800} = 0{,}1$.

> [!solution] Lời giải
> $H(30) = 1 - e^{-0{,}5} \approx 0{,}393$. Từ $D^2/1800 = \ln 10$ ta có $D = \sqrt{1800 \ln 10} \approx 64{,}4$: cần đi xa hơn hai lần $D_0$ thì bộ lọc mới giữ được 90%.
>
> ```output
> câu 2: H(30) = 0.393
>   H = 0,9 tại D = 64.4
> ```

**Câu 3.** Dãy $f = [1, 3, 5, 3]$. Tính biến đổi Fourier rời rạc $F(u)$, rồi lọc thông cao lý tưởng bỏ riêng $u = 0$, giữ mọi $u$ khác, và biến đổi ngược.

> [!hint] Gợi ý
> $F(u) = \sum_x f(x)\, e^{-2\pi i u x/4}$; với $N = 4$, các lũy thừa chỉ là $1, -i, -1, i$. Bỏ $u = 0$ là bỏ phần trung bình.

> [!solution] Lời giải
> $F(0) = 12$, $F(1) = 1 - 3i - 5 + 3i = -4$, $F(2) = 1 - 3 + 5 - 3 = 0$, $F(3) = -4$. Bỏ $F(0)$ là trừ đi trung bình $12/4 = 3$, được $[-2, 0, 2, 0]$: tổng bằng 0, đúng như mục "Ảnh ra có trung bình bằng 0".
>
> ```output
> câu 3: F = 12 -4 0 -4
>   bỏ u = 0: -2 0 2 0
> ```

**Câu 4** (hỏi miệng). Vì sao bộ lọc thông cao lý tưởng tạo vân gợn còn Gaussian thì không? Nếu cần tách cạnh sạch, bạn chọn bộ lọc nào?

> [!solution] Lời giải
> Bộ lọc lý tưởng cắt phổ đột ngột tại $D_0$, nên cửa sổ $h$ tương ứng trong miền điểm ảnh có những vòng dương âm xen kẽ; trượt cửa sổ đó qua cạnh in ra các vòng thành vân. $H$ của Gaussian thay đổi trơn, $h$ của nó ngoài tâm chỉ có giá trị âm, nên không có vân. Chọn Gaussian, hoặc Butterworth bậc thấp: gợn rất ít và sườn dốc hơn Gaussian một chút.

**Câu 5** (hỏi miệng). Ảnh ra của lọc thông cao có giá trị âm. Có những cách hiển thị nào, và mỗi cách cho biết điều gì?

> [!solution] Lời giải
> Hiển thị có dấu (cộng 128): thấy được phía nào của cạnh tối, phía nào sáng. Hiển thị độ lớn $\lvert g \rvert$: chỉ thấy chỗ nào có cạnh, vùng phẳng đen. Không được cắt bỏ phần âm rồi hiển thị như ảnh thường, vì sẽ mất một nửa thông tin về cạnh.

> [!sources]
> - Lê Thanh Hà, Giáo trình Xử lý ảnh: mục 6.1.5, tr.188-193; công thức (6.31)-(6.34); Hình 6.8-6.11.
> - NumPy, `numpy.fft.fft2`, `numpy.fft.fftshift`.
> - Ảnh camera: Lav Varshney, CC0 (xem `public/images/xla/samples/LICENSES.md`). Ảnh thử do chúng tôi tạo bằng mã.
