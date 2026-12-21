---
id: xla-28
title: Làm mượt trong miền tần số
format: lecture
---

Bài [Biến đổi ảnh trong miền tần số](/#/lesson/xla-06) đã cho thấy: giữ phần giữa phổ, bỏ phần rìa thì ảnh mờ đi. Mục 4.1.1.4-4.1.1.6 (tr.98-106) đi tiếp câu hỏi thực tế: **cắt phổ theo hình dạng nào**. Cắt gọn một nhát (bộ lọc lý tưởng) nghe hợp lý nhất, nhưng lại sinh ra những gợn sóng quanh mọi cạnh. Bài này giải thích vì sao, rồi so với hai bộ lọc mượt hơn: Butterworth và Gaussian.

```figure
cols: 3
/images/xla/fig/c4-fs-zoom-ideal.png | Lý tưởng, D0 = 30
/images/xla/fig/c4-fs-zoom-butter.png | Butterworth bậc 2, D0 = 30
/images/xla/fig/c4-fs-zoom-gauss.png | Gaussian, D0 = 30
caption: Cùng một ô vuông sáng, cùng tần số cắt. Bên trái có các vệt sóng lăn tăn chạy dọc mép và ô bàn cờ mờ bên trong ô vuông; bên phải chỉ mờ đều. Phóng to 2 lần từ ảnh thử bên dưới.
```

## Ảnh thử

Để thấy rõ cái gì mất đi, ta dùng một ảnh thử tự vẽ thay cho ảnh chụp, cùng ý với ảnh thử $512 \times 512$ của sách (tr.100): một ô vuông lớn để xem cạnh, bốn nhóm sọc từ mảnh tới dày, một lưới chấm nhỏ cách nhau 8 điểm, và một ô sáng trong khung tối.

```figure
cols: 2
/images/xla/fig/c4-fs-chart.png | Ảnh thử 256 × 256
/images/xla/fig/c4-fs-spec.png | Phổ, với ba vòng tròn bán kính 10, 30, 60
caption: Phổ vẽ theo log(1 + biên độ), gốc tần số ở giữa. Ba vòng tròn là ba tần số cắt dùng trong bài. Các vạch sáng ngang và dọc đến từ các cạnh thẳng của ô vuông và sọc.
```

## Bộ lọc lý tưởng

Bộ lọc đơn giản nhất giữ nguyên mọi tần số trong một hình tròn bán kính $D_0$ quanh tâm phổ và xóa hết phần ngoài, công thức (4.5)-(4.6), tr.98-99:

$$
H(u, v) = \begin{cases} 1 & D(u, v) \le D_0 \\ 0 & D(u, v) > D_0 \end{cases}, \qquad D(u, v) = \sqrt{(u - M/2)^2 + (v - N/2)^2}
$$

$D_0$ gọi là **tần số cắt**.

```snippet
ideal
```

```output
ảnh 256 x 256, D0 = 30: giữ 2821 trong 65536 hệ số (4.30%)
H tại tâm: 1.0 | tại D = 30: 1.0 | tại D = 31: 0.0
```

Bộ lọc chỉ giữ 4,3% số hệ số. Vậy ảnh mất bao nhiêu?

### Chọn D0 theo năng lượng

Sách đưa ra một cách chọn $D_0$ (tr.99): chọn hình tròn chứa $\alpha$ phần trăm tổng năng lượng của phổ, công thức (4.7)-(4.8):

$$
P_T = \sum_{u}\sum_{v} P(u, v), \qquad \alpha = 100 \cdot \frac{\sum_{D(u, v) \le r} P(u, v)}{P_T}
$$

với $P(u, v) = \lvert F(u, v)\rvert^2$ là phổ năng lượng (A.19).

```snippet
energy
```

```output
riêng thành phần một chiều F(0,0): 89.32%
bán kính 10: alpha = 96.43%
bán kính 30: alpha = 97.78%
bán kính 60: alpha = 99.11%
```

```figure
cols: 2
/images/xla/fig/c4-fs-ideal-10.png | Lý tưởng, D0 = 10 (96,43%)
/images/xla/fig/c4-fs-gauss-10.png | Gaussian, D0 = 10
/images/xla/fig/c4-fs-ideal-30.png | Lý tưởng, D0 = 30 (97,78%)
/images/xla/fig/c4-fs-gauss-30.png | Gaussian, D0 = 30
/images/xla/fig/c4-fs-ideal-60.png | Lý tưởng, D0 = 60 (99,11%)
/images/xla/fig/c4-fs-gauss-60.png | Gaussian, D0 = 60
caption: Trái: lọc lý tưởng. Phải: lọc Gaussian cùng D0, để so sánh. Trong ngoặc là phần trăm năng lượng nằm trong vòng tròn.
```

Hai điều đáng chú ý:

- **Phần trăm năng lượng đánh lừa.** Riêng thành phần một chiều (độ sáng trung bình) đã chiếm 89% năng lượng. Giữ 96% năng lượng mà ảnh đã nhòe hẳn; giữ 99% vẫn còn gợn. Chi tiết nằm trong mấy phần trăm cuối.
- **Gợn quanh cạnh** (ringing, sách gọi là "bóng mờ", tr.101). Quanh ô vuông và ô sáng có các đường sáng tối song song với cạnh, càng rõ khi $D_0$ nhỏ.

Đo trên ô vuông 200 nằm trên nền 100:

```snippet
ringing
```

```output
lý tưởng, D0 = 30: lớn nhất 220.8 (gốc 200), nhỏ nhất 89.0 (gốc 100)
Butterworth n = 2, D0 = 30: lớn nhất 206.4 (gốc 200), nhỏ nhất 96.5 (gốc 100)
Gaussian, D0 = 30: lớn nhất 200.0 (gốc 200), nhỏ nhất 100.0 (gốc 100)
```

Bộ lọc lý tưởng làm ảnh **vượt** quá giá trị gốc tới 20,8 mức xám ở phía sáng và tụt 11 mức ở phía tối. Một phép làm mờ đúng nghĩa thì chỉ lấy trung bình, không bao giờ tạo ra giá trị sáng hơn chỗ sáng nhất; Gaussian đúng là như vậy.

### Vì sao có gợn

Lọc bằng $H$ trong miền tần số tương đương tích chập với $h = \mathcal{F}^{-1}\{H\}$ trong miền điểm ảnh, công thức (4.9), tr.101. Vậy hình dạng của $h$ quyết định ảnh bị làm mờ ra sao. Sách tính $h$ cho bộ lọc lý tưởng ở Hình 4.11 (tr.102); ta làm lại với $D_0 = 10$:

```figure
cols: 2
/images/xla/fig/c4-fs-spatial-ideal.png | h(x, y) của bộ lọc lý tưởng
/images/xla/fig/c4-fs-spatial-profile.png | Mặt cắt qua tâm, ba bộ lọc
caption: D0 = 10 trên lưới 256 × 256, chia cho giá trị ở tâm. Ảnh trái vẽ theo căn bậc hai có dấu để thấy rõ các vòng: xám là 0, sáng hơn là dương, tối hơn là âm. Bên phải chỉ có h của bộ lọc lý tưởng (xanh) xuống dưới 0 rõ rệt.
```

$h$ của bộ lọc lý tưởng có một đỉnh ở giữa (gây mờ) và các **vòng đồng tâm có giá trị âm** xung quanh (gây gợn). Khi cửa sổ có hệ số âm đi qua một cạnh, phía sáng bị cộng thêm và phía tối bị trừ bớt: đó là chỗ vượt quá 200 và tụt dưới 100 ở trên.

```snippet
spatial
```

```output
D0 =  5: h âm lần đầu ở x = 30, nhỏ nhất -0.163 lần đỉnh
D0 = 10: h âm lần đầu ở x = 16, nhỏ nhất -0.151 lần đỉnh
D0 = 20: h âm lần đầu ở x =  8, nhỏ nhất -0.136 lần đỉnh
D0 = 40: h âm lần đầu ở x =  4, nhỏ nhất -0.133 lần đỉnh
```

Nhân đôi $D_0$ thì vòng tròn trung tâm hẹp đi một nửa: bán kính vòng và tần số cắt **tỉ lệ nghịch**, đúng như sách nói ở tr.102. Đây là bài học "gọn trong tần số thì trải rộng trong không gian" của bài [Đọc thêm: biến đổi Fourier](/#/lesson/xla-50): cạnh cắt đột ngột của $H$ cần một $h$ trải rộng với nhiều vòng.

> [!deep] Đào sâu: các chấm biến mất cùng một lúc
> Lưới chấm cách nhau 8 điểm trên ảnh rộng 256, nên tần số cơ bản của nó là $256/8 = 32$. Với $D_0 = 30$, bộ lọc lý tưởng xóa sạch tần số 32; Gaussian thì vẫn giữ hơn một nửa.
>
> ```snippet
> dots
> ```
>
> ```output
> tần số của lưới chấm: 32
> lý tưởng, D0 = 30: H(32) = 0.000, độ lệch chuẩn vùng chấm 4.6
> Gaussian, D0 = 30: H(32) = 0.566, độ lệch chuẩn vùng chấm 14.4
> ảnh gốc: độ lệch chuẩn vùng chấm 34.8
> ```
>
> Vì thế trong hình so sánh ở trên, với $D_0 = 30$ các chấm gần như biến mất ở cột trái nhưng vẫn thấy ở cột phải. Bộ lọc lý tưởng không làm mờ dần: một chi tiết hoặc còn nguyên, hoặc mất hẳn, tùy tần số của nó nằm trong hay ngoài vòng tròn.

## Bộ lọc Butterworth

Butterworth bậc $n$ hạ $H$ từ 1 xuống 0 một cách mượt, công thức (4.10), tr.103:

$$
H(u, v) = \frac{1}{1 + [D(u, v)/D_0]^{2n}}
$$

Tại $D = D_0$, $H = 1/2$. Bậc $n$ càng cao, đoạn chuyển càng dốc; khi $n \to \infty$ thì thành bộ lọc lý tưởng.

```figure
cols: 1
/images/xla/fig/c4-fs-transfer.png | Mặt cắt H theo D, cùng D0 = 20
caption: Lý tưởng (nét đứt) cắt thẳng đứng tại D0. Butterworth bậc 2 (xanh) qua 0,5 tại D0. Gaussian (cam) qua 0,607 tại D0 và nằm trên Butterworth tới khoảng 3 D0; xa hơn thì Gaussian giảm nhanh hơn.
```

Đổi bậc thì $h$ đổi theo, như Hình 4.13 (tr.103):

```figure
cols: 4
/images/xla/fig/c4-fs-bw-1.png | Bậc 1
/images/xla/fig/c4-fs-bw-2.png | Bậc 2
/images/xla/fig/c4-fs-bw-5.png | Bậc 5
/images/xla/fig/c4-fs-bw-20.png | Bậc 20
caption: Mặt cắt qua tâm của h, D0 = 10, cùng một thang. Bậc càng cao, phần âm hai bên đỉnh càng sâu.
```

```snippet
butterworth
```

```output
H tại D = D0: 0.5
n =  1: h nhỏ nhất bằng 0.0 lần đỉnh
n =  2: h nhỏ nhất bằng -0.0143 lần đỉnh
n =  5: h nhỏ nhất bằng -0.0866 lần đỉnh
n = 20: h nhỏ nhất bằng -0.129 lần đỉnh
n = 20 so với lý tưởng, cùng D0 = 30: lệch trung bình 1.40 mức xám
```

Khớp với nhận xét của sách (tr.105): bậc 1 không có giá trị âm nên không gợn; bậc 2 âm rất ít (1,4% đỉnh), gợn khó thấy bằng mắt; bậc 20 đã gần như bộ lọc lý tưởng (âm 12,9%, so với 15,1% của lý tưởng). Sách coi bậc 2 là điểm cân bằng tốt giữa cắt gọn và ít gợn.

Mô phỏng dưới đây cho đổi dạng bộ lọc, $D_0$ và bậc $n$; xem mặt cắt $H$ và ảnh kết quả thay đổi cùng lúc:

```sim
freq-filter
```

## Bộ lọc Gaussian

Công thức (4.11)-(4.12), tr.105, với $\sigma = D_0$:

$$
H(u, v) = e^{-D^2(u, v)/(2D_0^2)}
$$

Tại $D = D_0$, $H = e^{-1/2} \approx 0{,}607$. Biến đổi Fourier ngược của một hàm Gaussian cũng là một hàm Gaussian, luôn dương, nên **không bao giờ có gợn** (tr.106).

```snippet
gauss
```

```output
H tại D = D0: 0.607, 1/sqrt(e) = 0.607
D0 = 10: giống lọc Gaussian sigma = 4.07 trong miền điểm ảnh: True
D0 = 20: giống lọc Gaussian sigma = 2.04 trong miền điểm ảnh: True
```

Hai dòng cuối nối bài này với bài [Làm mượt: lọc trung bình và lọc Gaussian](/#/lesson/xla-26): lọc Gaussian trong miền tần số với tần số cắt $D_0$ trên ảnh rộng $N$ điểm chính là lọc Gaussian trong miền điểm ảnh với

$$
\sigma_{\text{điểm ảnh}} = \frac{N}{2\pi D_0}
$$

$D_0$ càng nhỏ thì $\sigma$ càng lớn, ảnh càng mờ: một lần nữa, hai miền tỉ lệ nghịch.

> [!book] Đối chiếu giáo trình
> Mặt cắt bên phải của Hình 4.15, tr.106, đánh dấu mức 0.667 trên trục tung tại $D = D_0$, trong khi lời ở tr.105 viết đúng $1/\sqrt{e} \approx 0{,}607$. Tin vào công thức: $e^{-1/2} = 0{,}6065$.
>
> Tr.98 và tr.101 dẫn công thức $G = HF$ là "3.40"; trong sách công thức này mang số 3.30, ở tr.81.

## So sánh ba bộ lọc

| | Lý tưởng | Butterworth | Gaussian |
|---|---|---|---|
| Công thức | (4.5), tr.98 | (4.10), tr.103 | (4.12), tr.105 |
| $H$ tại $D_0$ | 1 rồi rơi về 0 | 0,5 | 0,607 |
| Gợn quanh cạnh | rõ | ít với bậc 1-2, rõ dần khi bậc tăng | không có |
| Cắt gọn tần số | gọn nhất | điều chỉnh bằng bậc $n$ | mượt nhất |
| Dùng khi | minh họa, hiếm khi dùng thật | cần cắt gọn hơn Gaussian | mặc định |

## Trong thư viện

SciPy làm sẵn phép nhân phổ với Gaussian, nhận $\sigma$ theo đơn vị điểm ảnh:

```snippet
library
```

```output
ndimage.fourier_gaussian khớp với (4.12): True
```

## Tự kiểm tra

**Câu 1.** Với $D_0 = 40$, tính $H$ tại $D = 80$ cho ba bộ lọc: lý tưởng, Butterworth bậc 2, Gaussian.

> [!hint] Gợi ý
> $D/D_0 = 2$. Butterworth: $1/(1 + 2^{2n})$. Gaussian: $e^{-(D/D_0)^2/2}$.

> [!solution] Lời giải
> Lý tưởng: 0 vì $80 > 40$. Butterworth: $1/(1 + 2^4) = 1/17 \approx 0{,}0588$. Gaussian: $e^{-2} \approx 0{,}1353$.
>
> ```output
> D0 = 40, D = 80, lý tưởng: H = 0.0000
> D0 = 40, D = 80, Butterworth n = 2: H = 0.0588
> D0 = 40, D = 80, Gaussian: H = 0.1353
> D = 3 D0: Butterworth n = 2 cho 0.0122, Gaussian cho 0.0111
> D = 4 D0: Butterworth n = 2 cho 0.0039, Gaussian cho 0.0003
> ```
>
> Ở $D = 2D_0$ Gaussian còn giữ nhiều hơn Butterworth bậc 2. Từ khoảng $3D_0$ thì ngược lại: Butterworth giảm theo lũy thừa $D^{-4}$, Gaussian giảm theo hàm mũ, nhanh hơn mọi lũy thừa.

**Câu 2.** Ảnh $512 \times 512$ được lọc Gaussian trong miền tần số với $D_0 = 32$. Lọc Gaussian trong miền điểm ảnh với $\sigma$ bằng bao nhiêu thì cho cùng kết quả?

> [!solution] Lời giải
> $\sigma = 512/(2\pi \cdot 32) \approx 2{,}55$.
>
> ```output
> ảnh 512 x 512, Gaussian D0 = 32: sigma trong miền điểm ảnh = 2.55
> ```

**Câu 3.** Một ảnh có các sọc dọc chu kỳ 4 điểm, rộng 256 điểm. Lọc lý tưởng với $D_0 = 60$ thì sọc còn hay mất? Còn Gaussian $D_0 = 60$?

> [!hint] Gợi ý
> Tần số của sọc là số chu kỳ trên cả chiều rộng ảnh.

> [!solution] Lời giải
> Tần số $256/4 = 64 > 60$: bộ lọc lý tưởng xóa tần số cơ bản của sọc, sọc gần như mất. Gaussian giữ $e^{-64^2/(2 \cdot 60^2)} \approx 0{,}57$ biên độ: sọc mờ đi nhưng vẫn thấy. Đo trên nhóm sọc mảnh nhất của ảnh thử (rộng 2, chu kỳ 4):
>
> ```output
> sọc chu kỳ 4, độ lệch chuẩn: gốc 49.8, lý tưởng D0 = 60: 10.3, Gaussian D0 = 60: 28.2
> ```
>
> Sau bộ lọc lý tưởng, cả nhóm sọc thành một khối sáng đều (trung bình của 200 và 100) với viền gợn quanh mép khối; độ lệch chuẩn còn lại đến từ viền gợn đó, không phải từ các sọc chu kỳ 4.

**Câu 4.** Giảng viên hỏi: "Vì sao bộ lọc lý tưởng không dùng được trong thực tế, dù nó cắt tần số gọn nhất?"

> [!solution] Gợi ý trả lời
> Vì cạnh cắt đột ngột của $H$ ứng với một $h$ có các vòng âm trong miền điểm ảnh, công thức (4.9). Tích chập với $h$ đó tạo các gợn song song với mọi cạnh trong ảnh và làm giá trị vượt quá phạm vi gốc. Butterworth bậc thấp hoặc Gaussian hạ $H$ dần dần nên $h$ không âm hoặc âm rất ít.

**Câu 5.** Vì sao chọn $D_0$ theo "giữ 99% năng lượng" có thể vẫn làm mất nhiều chi tiết?

> [!solution] Gợi ý trả lời
> Phần lớn năng lượng nằm ở thành phần một chiều và vài tần số rất thấp (ở ảnh thử: 89% riêng $F(0, 0)$). Chi tiết nhỏ như cạnh, sọc mảnh, chấm chỉ chiếm phần trăm cuối cùng, nên một hình tròn chứa 99% năng lượng vẫn có thể cắt mất chúng.

> [!sources]
> - Lê Thanh Hà, *Giáo trình Xử lý ảnh*, mục 4.1.1.4-4.1.1.6, tr.98-106: công thức (4.5)-(4.12), Hình 4.8-4.16.
> - Ảnh camera từ bộ dữ liệu scikit-image, nguồn và giấy phép ghi trong `public/images/xla/samples/LICENSES.md`; ảnh thử do chúng tôi vẽ bằng `scripts/gen_xla_figures.py`.
> - NumPy, tài liệu `numpy.fft`; SciPy, tài liệu `scipy.ndimage.gaussian_filter` và `scipy.ndimage.fourier_gaussian`.
