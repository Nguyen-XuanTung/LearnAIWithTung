---
id: xla-06
title: Biến đổi ảnh trong miền tần số
format: lecture
---

Đến giờ mọi phép biến đổi đều làm thẳng trên điểm ảnh: đổi từng mức xám, hoặc trượt một cửa sổ. Mục 3.5 (tr.80-85) mở ra cách thứ hai: đổi ảnh sang **miền tần số** bằng biến đổi Fourier, sửa ở đó, rồi đổi ngược lại. Có những việc rất khó nói bằng cửa sổ nhưng rất dễ nói bằng tần số, chẳng hạn "giữ dáng chung, bỏ chi tiết nhỏ hơn 10 điểm" hay "xóa một vân sọc lặp lại".

```figure
cols: 4
/images/xla/camera.png | Ảnh gốc
/images/xla/fig/c3-freq-spec.png | Phổ của nó
/images/xla/fig/c3-freq-lp.png | Giữ tần số thấp
/images/xla/fig/c3-freq-hp.png | Giữ tần số cao
caption: Ảnh camera và phổ biên độ của nó (log, gốc tần số ở giữa). Giữ phần giữa phổ được ảnh mờ, giữ phần rìa được các cạnh và chi tiết (vẽ quanh mức xám 128). Cùng ý với Hình 3.20 của sách.
```

## Tần số trong ảnh là gì

Đi dọc một hàng điểm ảnh, độ sáng lên xuống: bầu trời gần như phẳng, thảm cỏ lăn tăn, mép áo nhảy vọt. Biến đổi Fourier viết dãy lên xuống đó thành tổng của các sóng: **sóng chậm** mô tả mảng lớn, **sóng nhanh** mô tả chi tiết, cạnh và nhiễu (tr.83). Với ảnh hai chiều, mỗi sóng là một tấm sọc sáng tối; kết quả biến đổi $F(u, v)$ cho biết mỗi tấm sọc góp bao nhiêu.

Cách đọc hình **phổ** (biên độ $\lvert F(u, v)\rvert$, gốc tần số dời về giữa):

- Điểm giữa là tần số 0: độ sáng trung bình.
- Càng xa tâm, sọc càng sít, tức chi tiết càng nhỏ.
- Hướng từ tâm ra một điểm sáng vuông góc với hướng của sọc tương ứng: cạnh đứng trong ảnh cho năng lượng nằm ngang trong phổ.

Chọn từng ảnh trong mô phỏng và đoán trước phổ trông thế nào:

```sim
spectrum-2d
```

Ảnh tự nhiên phần lớn là vùng phẳng, nên năng lượng dồn sát tâm:

```snippet
energy
```

```output
riêng F(0,0) chiếm 75.66% năng lượng
trong bán kính 5 quanh tâm: 95.51%
trong bán kính 20 quanh tâm: 98.25%
trong bán kính 50 quanh tâm: 99.33%
```

Chưa tới 1% năng lượng nằm ngoài bán kính 50, nhưng đó lại là phần chứa cạnh và chi tiết nhỏ. Nhận xét này là nền móng của cả lọc thông thấp lẫn nén ảnh. Công thức biến đổi và cách tính tay có trong bài [Đọc thêm: biến đổi Fourier](/#/lesson/xla-50).

## Sáu bước

Sách tóm quy trình ở mục 3.5.1, tr.81-82, Hình 3.18:

```pipeline
Nhân ảnh với (-1)^(x+y) | dời gốc phổ về giữa, (A.29)
Biến đổi Fourier | được F(u, v), công thức (A.15)
*Nhân với H(u, v) | G = H F, công thức (3.30)
Biến đổi ngược | công thức (A.16)
Lấy phần thực | phần ảo chỉ còn sai số làm tròn
Nhân lại với (-1)^(x+y) | được ảnh kết quả g(x, y)
caption: Bước 1 và 6 chỉ để H được viết với gốc tần số nằm giữa, tại (M/2, N/2). Mọi thiết kế nằm ở bước 3: chọn H.
```

Kiểm tra với $H = 1$ (không sửa gì): phải được lại đúng ảnh gốc.

```snippet
steps
```

```output
H = 1 trả lại đúng ảnh gốc: True
phần ảo sau bước 4 chỉ là sai số làm tròn (nhỏ hơn 1e-9): True
bước 1 và 2 cho cùng kết quả với fftshift: True
```

Trong NumPy, bước 1 thường được thay bằng `np.fft.fftshift` sau khi biến đổi; hai cách cho cùng kết quả.

## Ví dụ: đưa giá trị trung bình về 0

Ví dụ đầu tiên của sách (mục 3.5.2, tr.82). $F(0, 0)/MN$ là độ sáng trung bình của ảnh, nên muốn ảnh có trung bình bằng 0 chỉ cần xóa đúng một hệ số, công thức (3.31):

$$
H(u, v) = \begin{cases} 0 & \text{nếu } (u, v) = (M/2,\, N/2) \\ 1 & \text{ngược lại} \end{cases}
$$

```snippet
zero_mean
```

```output
F(0,0)/MN = 129.0467, trung bình ảnh = 129.0467
sau lọc: trung bình bằng 0 (True), nhỏ nhất -129.05, lớn nhất 125.95
bằng ảnh gốc trừ trung bình: True
35.2% số điểm âm, hiện lên màu đen nếu cắt về 0..255
```

```figure
cols: 3
/images/xla/camera.png | Ảnh gốc
/images/xla/fig/c3-freq-zero-clip.png | Kết quả, cắt về 0..255
/images/xla/fig/c3-freq-zero-shift.png | Kết quả cộng thêm 128
caption: Kết quả có giá trị âm. Cắt các giá trị âm về 0 thì ảnh tối hẳn, như Hình 3.19 của sách. Cộng 128 để xem thì thấy ảnh chỉ bị trừ đi một hằng số, mọi chi tiết còn nguyên.
```

Kết quả đúng bằng ảnh gốc trừ đi trung bình: xóa hệ số $F(0, 0)$ không động tới sóng nào khác.

## Thông thấp và thông cao

Giữ tần số thấp, bỏ tần số cao là **lọc thông thấp**: ảnh mờ đi vì mất chi tiết. Ngược lại là **lọc thông cao**: mất các vùng mịn, còn lại cạnh (tr.83-84). Một lựa chọn mượt là hàm Gaussian theo khoảng cách $D(u, v)$ tới tâm phổ:

$$
H_{\text{thấp}}(u, v) = e^{-D^2(u, v)/(2D_0^2)}, \qquad H_{\text{cao}} = 1 - H_{\text{thấp}}
$$

```figure
cols: 4
/images/xla/fig/c3-freq-H-lp.png | H thông thấp, D0 = 20
/images/xla/fig/c3-freq-lp.png | Kết quả
/images/xla/fig/c3-freq-H-hp.png | H thông cao
/images/xla/fig/c3-freq-hp.png | Kết quả, cộng 128
caption: Ô trắng là H = 1 (giữ), ô đen là H = 0 (bỏ). Hai hàm H cộng lại bằng 1 ở mọi tần số, nên hai ảnh kết quả cộng lại đúng bằng ảnh gốc.
```

```snippet
lowhigh
```

```output
D0 = 20: thông thấp giữ 97.57% năng lượng
trung bình: ảnh gốc 129.05, thông thấp 129.05, thông cao bằng 0 (True)
thông thấp + thông cao = ảnh gốc: True
```

Thông thấp giữ $F(0, 0)$ nên giữ độ sáng trung bình; thông cao bỏ $F(0, 0)$ nên trung bình bằng 0, phải cộng thêm một hằng số mới xem được. Kéo $D_0$ và đổi kiểu bộ lọc trong mô phỏng; chú ý bộ lọc "lý tưởng" (cắt đột ngột) sinh gợn sóng quanh cạnh, Gaussian thì không:

```sim
freq-filter
```

Chương 4 dùng lại công cụ này để làm mượt và xóa nhiễu tuần hoàn, chương 6 dùng nó để tách cạnh.

## Liên hệ với cửa sổ trượt

Mục 3.5.3 (tr.84-85) nối hai cách làm bằng **định lý tích chập**. Tích chập rời rạc (3.32):

$$
f(x, y) * h(x, y) = \sum_{m=0}^{M-1}\sum_{n=0}^{N-1} f(m, n)\, h(x - m,\, y - n)
$$

và (3.33)-(3.34):

$$
f(x, y) * h(x, y) \iff F(u, v)\, H(u, v)
$$

Lọc bằng một cửa sổ trong không gian cho cùng kết quả với nhân phổ ảnh với phổ $H$ của cửa sổ. Kiểm tra với cửa sổ trung bình 3 × 3:

```snippet
conv_theorem
```

```output
bằng tích chập vòng (mode='wrap'): True
bằng tích chập thường ở phần trong ảnh: True
ở hàng đầu, lệch tới 80.0 mức xám
```

Bên trong ảnh, hai cách trùng khít. Ở mép thì khác: với DFT, chỉ số $x - m$ trong (3.32) được hiểu **vòng**, tức hàng xóm phía trên hàng đầu là hàng cuối của ảnh. Đó là tích chập vòng (circular convolution), hệ quả của việc DFT coi ảnh là tuần hoàn.

Với cửa sổ to, hiệu ứng này thấy rõ bằng mắt. Lọc trung bình 21 × 21 qua FFT theo ba cách:

```snippet
wrap
```

```output
đệm 0 rồi FFT bằng tích chập chèn 0: True
đệm lặp mép rồi FFT bằng tích chập lặp mép: True
năm hàng trên cùng (bầu trời), trung bình: ảnh gốc 194.4
  không đệm 166.8, đệm 0 118.6, đệm lặp mép 195.0
năm hàng dưới cùng của ảnh gốc (thảm cỏ): 121.5
```

```figure
cols: 3
/images/xla/fig/c3-freq-wrap-nopad.png | Không đệm: trời trộn với cỏ
/images/xla/fig/c3-freq-wrap-zero.png | Đệm 0: mép tối đi
/images/xla/fig/c3-freq-wrap-edge.png | Đệm lặp mép
caption: Cùng một cửa sổ trung bình 21 × 21, tính qua FFT. Không đệm thì mép trên lấy hàng xóm từ thảm cỏ ở mép dưới. Đệm 0 thì lấy hàng xóm màu đen. Đệm bằng cách lặp lại mép, như quy ước biên ở tr.62, thì mép giữ đúng màu trời.
```

Bài học: **chọn cách đệm chính là chọn cách xử lý biên**. Đệm ảnh ra ít nhất nửa cửa sổ mỗi phía trước khi biến đổi, rồi cắt lại.

> [!book] Đối chiếu giáo trình
> Sách phát biểu (3.33) mà không nói rằng với DFT, tích chập ở vế trái phải hiểu là tích chập vòng; muốn được tích chập thường phải đệm ảnh như ở trên. Với (3.35)-(3.36) (nhân trong không gian ứng với tích chập trong tần số), bản rời rạc theo quy ước (A.15)-(A.16) còn cần thêm hệ số $1/MN$. Ở tr.84, câu "Kết quả khi sử dụng hàm lọc này được thể hiện trong Hình 3.24" có lẽ muốn nói Hình 3.20: chương 3 chỉ có tới Hình 3.20, và hình đó vẽ đúng các hàm lọc và kết quả được mô tả.

### Khi nào lọc qua FFT rẻ hơn

Trượt cửa sổ $w \times w$ trên ảnh $M \times N$ cần $MNw^2$ phép nhân, tăng nhanh theo cỡ cửa sổ. Đi qua FFT cần ba lần biến đổi (ảnh, cửa sổ, biến đổi ngược) và một lần nhân từng điểm, không phụ thuộc cỡ cửa sổ:

```snippet
cost
```

```output
ảnh 512 x 512, cửa sổ 3 x 3: trượt cửa sổ 2,359,296 phép nhân, qua FFT khoảng 7,340,032
ảnh 512 x 512, cửa sổ 15 x 15: trượt cửa sổ 58,982,400 phép nhân, qua FFT khoảng 7,340,032
ảnh 512 x 512, cửa sổ 31 x 31: trượt cửa sổ 251,920,384 phép nhân, qua FFT khoảng 7,340,032
```

Ước lượng thô, chưa tính phần đệm: cửa sổ 3 × 3 thì trượt trực tiếp rẻ hơn; cửa sổ từ khoảng 15 × 15 trở lên thì FFT rẻ hơn hẳn. Thư viện như `scipy.signal.fftconvolve` dựa trên điều này.

## Tự kiểm tra

Các câu dưới đây cùng kiểu bài tập 3.6, 3.7, 3.9 và 3.10 (tr.86-87), với số liệu khác. Ảnh thử là ma trận $4 \times 4$ các số 1 tới 16 xếp theo hàng.

**Câu 1.** Nếu $H(u, v) = 0{,}5$ ở mọi tần số thì ảnh kết quả là gì? Giải thích bằng tính chất nào?

> [!hint] Gợi ý
> Biến đổi Fourier ngược cũng phân phối với phép nhân hằng số, như (A.33).

> [!solution] Lời giải
> Mỗi điểm ảnh bị nhân 0,5. Biến đổi ngược của $0{,}5\,F$ là $0{,}5$ nhân biến đổi ngược của $F$, tức $0{,}5\,f$.
>
> ```output
> H = 0.5, hàng đầu của ảnh kết quả: [0.5, 1.0, 1.5, 2.0]
> ```

**Câu 2.** Thay mỗi $F(u, v)$ bằng liên hợp phức của nó rồi biến đổi ngược. Ảnh thay đổi thế nào?

> [!hint] Gợi ý
> Với ảnh thực, $F^*(u, v) = F(-u, -v)$ theo (A.22). Đổi biến trong (A.16).

> [!solution] Lời giải
> Được $f(-x, -y)$, chỉ số tính vòng: ảnh bị lật cả hai chiều quanh điểm $(0, 0)$, giống ảnh xoay 180° nhưng hàng đầu và cột đầu đứng yên.
>
> ```output
> liên hợp phức của F cho f(-x, -y): True
> [[1, 4, 3, 2], [13, 16, 15, 14], [9, 12, 11, 10], [5, 8, 7, 6]]
> ```

**Câu 3.** Nhân mỗi $F(u, v)$ với $e^{-i 2\pi (ua + vb)/4}$, với $(a, b) = (1, 2)$. Ảnh kết quả là gì?

> [!solution] Lời giải
> Theo tính chất dịch chuyển (A.27), ảnh bị dời $a = 1$ hàng xuống và $b = 2$ cột sang phải, phần trượt ra khỏi mép quay vòng sang mép đối diện.
>
> ```output
> nhân e^{-i2π(ua + vb)/4} với (a, b) = (1, 2) dời ảnh vòng: True
> ```
>
> Bài tập 3.9 viết thừa số là $e^{-i(au + bv)}$, không có $2\pi/M$; khi đó độ dời là $aM/(2\pi)$ hàng, không còn là số nguyên nói chung.

**Câu 4.** Phép lọc lấy trung bình của hai điểm bên trái và bên phải (không lấy điểm giữa). Tìm $H(u, v)$ tương ứng trên ảnh $8 \times 8$.

> [!hint] Gợi ý
> $g(x, y) = \tfrac{1}{2}[f(x, y - 1) + f(x, y + 1)]$. Dời một cột nhân phổ với $e^{\mp i 2\pi v/N}$; cộng hai số phức liên hợp.

> [!solution] Lời giải
> $H(u, v) = \tfrac{1}{2}\big(e^{-i 2\pi v/8} + e^{i 2\pi v/8}\big) = \cos(2\pi v/8)$: không phụ thuộc $u$, bằng 1 ở $v = 0$ (giữ trung bình) và bằng $-1$ ở $v = 4$ (đảo dấu sọc sít nhất).
>
> ```output
> H(u, v) của trung bình trái phải bằng cos(2πv/8): True
> ```
>
> Bài tập 3.10 làm đúng cách này với bốn điểm lân cận.

**Câu 5.** Giảng viên hỏi: "Lọc thông thấp trong miền tần số và lọc trung bình bằng cửa sổ giống và khác nhau thế nào?"

> [!solution] Gợi ý trả lời
> Giống: cả hai làm mờ, vì đều làm yếu tần số cao. Theo định lý tích chập, lọc bằng cửa sổ chính là nhân phổ với $H$ là phổ của cửa sổ đó. Khác: trong miền tần số ta thiết kế thẳng $H$ (giữ bán kính bao nhiêu, cắt đột ngột hay mượt); cửa sổ nhỏ thì trượt trực tiếp rẻ hơn, cửa sổ lớn thì qua FFT rẻ hơn. Qua FFT phải nhớ đệm ảnh để kiểm soát biên.

> [!sources]
> - Lê Thanh Hà, *Giáo trình Xử lý ảnh*, mục 3.5, tr.80-85: công thức (3.30)-(3.36), Hình 3.18-3.20; bài tập 3.6-3.10, tr.86-87.
> - Ảnh camera từ bộ dữ liệu scikit-image, nguồn và giấy phép ghi trong `public/images/xla/samples/LICENSES.md`.
> - NumPy, tài liệu `numpy.fft`; SciPy, tài liệu `scipy.ndimage.convolve` và `scipy.signal.fftconvolve`.
