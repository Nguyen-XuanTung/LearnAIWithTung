---
id: xla-50
title: "Đọc thêm: biến đổi Fourier"
format: lecture
---

Bài [Biến đổi ảnh trong miền tần số](/#/lesson/xla-06) dùng biến đổi Fourier như một hộp đen: đưa ảnh vào, ra một bảng tần số, sửa bảng đó rồi đổi ngược lại. Bài đọc thêm này mở hộp đen ra, theo phụ lục A.1 của sách (tr.233-245): công thức, cách tính tay với vài mẫu, các tính chất hay dùng và vì sao thuật toán nhanh FFT nhanh. Không cần đọc bài này để làm theo các bài khác, nhưng nên đọc trước khi làm bài tập 3.6-3.10.

## Mọi dãy lên xuống là tổng các sóng

Ý tưởng của Fourier (tr.233-234, Hình A.1): một hàm tuần hoàn viết được thành tổng có trọng số của các sóng sin và cos với tần số khác nhau.

```figure
cols: 2
/images/xla/fig/pa-ft-parts.png | Ba sóng: 1, 5 và 17 chu kỳ
/images/xla/fig/pa-ft-sum.png | Tổng của ba sóng
caption: Tự vẽ theo ý Hình A.1. Sóng chậm (xanh) cho dáng chung, sóng nhanh (xám) cho phần lăn tăn. Biến đổi Fourier làm việc ngược lại: nhìn đường bên phải, tìm ra ba sóng bên trái và biên độ của từng sóng.
```

Với ảnh, một hàng điểm ảnh cũng là một dãy lên xuống: bầu trời gần như phẳng (chỉ cần sóng chậm), thảm cỏ lăn tăn (cần sóng nhanh), mép áo nhảy vọt (cần rất nhiều sóng cộng lại).

## Bản liên tục

Với hàm $f(x)$ trên cả trục số, sách định nghĩa (A.1)-(A.2), tr.234-235:

$$
F(u) = \int_{-\infty}^{\infty} f(x)\, e^{-i 2\pi u x}\, dx, \qquad f(x) = \int_{-\infty}^{\infty} F(u)\, e^{i 2\pi u x}\, du
$$

Ví dụ A.1 lấy hàm box: $f(x) = 1$ khi $\lvert x \rvert \le 1/2$, bằng 0 ở ngoài. Tích phân chỉ còn trên $[-1/2, 1/2]$ và cho (A.4): $F(u) = \sin(\pi u)/(\pi u)$.

```figure
cols: 2
/images/xla/fig/pa-ft-box.png | Hàm box
/images/xla/fig/pa-ft-sinc.png | Biến đổi Fourier của nó
caption: Hàm box gọn trong một đoạn, nhưng biến đổi của nó trải ra mãi với các gợn nhỏ dần, cắt trục ở u = ±1, ±2, ... Cùng ý với Hình A.2 và A.3.
```

Kiểm tra (A.4) bằng tích phân số:

```snippet
box
```

```output
u = 0: tích phân số +1.0000, sin(πu)/(πu) = +1.0000
u = 0.5: tích phân số +0.6366, sin(πu)/(πu) = +0.6366
u = 1: tích phân số +0.0000, sin(πu)/(πu) = +0.0000
u = 1.5: tích phân số -0.2122, sin(πu)/(πu) = -0.2122
u = 2: tích phân số -0.0000, sin(πu)/(πu) = -0.0000
u = 2.5: tích phân số +0.1273, sin(πu)/(πu) = +0.1273
```

Ví dụ A.2 (tr.236) đi theo chiều ngược lại: hàm xung Dirac, nhọn vô hạn tại một điểm, có biến đổi bằng 1 ở mọi tần số. Hai ví dụ cho cùng một bài học: **cái gì càng gọn trong không gian thì càng trải rộng trong tần số**. Một mép sắc trong ảnh cần rất nhiều tần số; bỏ tần số cao đi thì mép bị nhòe.

## Bản rời rạc một chiều

Ảnh là các mẫu rời rạc, nên ta dùng tổng thay cho tích phân. Với dãy $f(x)$, $x = 0, 1, \dots, M - 1$, (A.10)-(A.11), tr.237:

$$
F(u) = \sum_{x=0}^{M-1} f(x)\, e^{-i 2\pi u x / M}, \qquad
f(x) = \frac{1}{M}\sum_{u=0}^{M-1} F(u)\, e^{i 2\pi u x / M}
$$

Theo công thức Euler (A.12), $e^{-i\theta} = \cos\theta - i\sin\theta$. Sách ví biến đổi Fourier như một lăng kính (tr.238): lăng kính tách ánh sáng trắng thành các màu, biến đổi Fourier tách tín hiệu thành các tần số. Đọc theo nghĩa: $F(u)$ đo độ giống giữa tín hiệu và một sóng có đúng $u$ chu kỳ trên $M$ mẫu. Cùng nhịp thì các tích cộng dồn thành số lớn; lệch nhịp thì triệt tiêu nhau. Phần thực đo độ giống với sóng cos, phần ảo với sóng sin.

### Tính tay với bốn mẫu

Lấy $f = [1, 3, 5, 3]$, $M = 4$. Khi $M = 4$, thừa số $e^{-i 2\pi u x/4}$ chỉ nhận bốn giá trị $1, -i, -1, i$. Cột giữa ghi thừa số lần lượt cho $x = 0, 1, 2, 3$:

| $u$ | thừa số | $F(u)$ |
|---|---|---|
| 0 | $1, 1, 1, 1$ | $1 + 3 + 5 + 3 = 12$ |
| 1 | $1, -i, -1, i$ | $1 - 3i - 5 + 3i = -4$ |
| 2 | $1, -1, 1, -1$ | $1 - 3 + 5 - 3 = 0$ |
| 3 | $1, i, -1, -i$ | $1 + 3i - 5 - 3i = -4$ |

```snippet
hand
```

```output
F(u) = 12, -4, 0, -4
numpy.fft khớp: True
biến đổi ngược (A.11): [1.0, 3.0, 5.0, 3.0]
3 - 2 cos(2πx/4): [1.0, 3.0, 5.0, 3.0]
```

Ý nghĩa từng con số:

- $F(0) = 12$ là tổng các mẫu; chia cho $M$ được trung bình 3, gọi là **thành phần một chiều** (DC).
- $F(3) = F(1)$: với tín hiệu thực, $F(M - u)$ là liên hợp của $F(u)$, nên $u = 3$ thực chất là cùng tần số với $u = 1$. Chỉ cần xem $u$ từ 0 tới $M/2$.
- $F(2) = 0$: không có thành phần đổi dấu sau từng mẫu.

Vậy $f$ gồm trung bình 3 cộng một sóng một chu kỳ biên độ $2\lvert F(1)\rvert/M = 2$, dấu âm nên là $-\cos$: $f(x) = 3 - 2\cos(2\pi x/4)$. Dòng cuối ở trên xác nhận điều đó.

> [!book] Đối chiếu giáo trình
> (A.10) không có hệ số $\tfrac{1}{M}$, hệ số này nằm ở biến đổi ngược (A.11), giống NumPy. Nhưng (A.13) ở tr.238, viết lại (A.10) bằng công thức Euler, lại có $\tfrac{1}{M}$ đứng trước. Phần FFT ở tr.243-244, từ (A.43), cũng đặt $\tfrac{1}{2K} = \tfrac{1}{M}$ vào biến đổi xuôi. Sách nói vị trí hệ số này "không quan trọng" (tr.237, 239): đúng về mặt ý nghĩa, nhưng các con số $F(u)$ sẽ khác nhau $M$ lần. Khi tính tay, chọn một quy ước và giữ nguyên trong cả bài; bài này theo (A.10)-(A.11).

## Biên độ, pha và dịch chuyển

$F(u) = R(u) + i\,I(u)$ là số phức. Sách tách nó thành (A.17)-(A.19), tr.239-240:

$$
\lvert F \rvert = \sqrt{R^2 + I^2}, \qquad \phi = \tan^{-1}\frac{I}{R}, \qquad P = \lvert F \rvert^2
$$

**Biên độ** cho biết sóng mạnh cỡ nào, **pha** cho biết sóng lệch sang đâu, **phổ năng lượng** $P$ là bình phương biên độ. Với $f = [2, 3, 4, 4]$, rồi dời tín hiệu sang phải một mẫu thành $[4, 2, 3, 4]$:

```snippet
polar
```

```output
F(u) = 13, -2+1i, -1, -2-1i
|F(u)| = [13.0, 2.2361, 1.0, 2.2361]
pha (độ) = [0.0, 153.43, -180.0, -153.43]
dời một mẫu, |F| không đổi: True
pha mới (độ) = [0.0, 63.43, 0.0, -63.43]
đúng (A.27): nhân e^{-i2πu/4}: True
```

Đây là tính chất dịch chuyển (A.26)-(A.27), tr.241: dời ảnh không đổi ảnh gồm những tần số nào, chỉ đổi pha. Vì vậy khi xem phổ, người ta thường chỉ vẽ biên độ. Mô phỏng dưới đây cho chọn tín hiệu và số tần số được giữ lại:

```sim
dft-1d
```

## Hai chiều

Ảnh $M \times N$ có cặp biến đổi (A.15)-(A.16), tr.239:

$$
F(u, v) = \sum_{x=0}^{M-1}\sum_{y=0}^{N-1} f(x, y)\, e^{-i 2\pi (ux/M + vy/N)}
$$

$$
f(x, y) = \frac{1}{MN}\sum_{u=0}^{M-1}\sum_{v=0}^{N-1} F(u, v)\, e^{i 2\pi (ux/M + vy/N)}
$$

Mỗi cặp $(u, v)$ ứng với một **sóng phẳng**: các sọc sáng tối song song. Điểm càng xa gốc thì sọc càng sít; hướng từ gốc tới $(u, v)$ vuông góc với sọc.

```figure
cols: 4
/images/xla/fig/pa-ft-stripe-v16.png | Sọc đứng, chu kỳ 16 | pixelated
/images/xla/fig/pa-ft-spec-v16.png | Phổ: hai điểm ở cột ±4 | pixelated
/images/xla/fig/pa-ft-stripe-v8.png | Sọc đứng, chu kỳ 8 | pixelated
/images/xla/fig/pa-ft-spec-v8.png | Phổ: cột ±8 | pixelated
/images/xla/fig/pa-ft-stripe-h8.png | Sọc ngang, chu kỳ 8 | pixelated
/images/xla/fig/pa-ft-spec-h8.png | Phổ: hàng ±8 | pixelated
/images/xla/fig/pa-ft-stripe-d8.png | Sọc chéo, chu kỳ 8 | pixelated
/images/xla/fig/pa-ft-spec-d8.png | Phổ: đường chéo | pixelated
caption: Ảnh 64 × 64, mỗi ảnh sọc đứng trước biên độ phổ của nó. Phổ đã dời gốc về giữa (ô giữa là tần số 0), chỉ vẽ vùng ±12 quanh tâm. Sọc sít gấp đôi thì hai điểm xa tâm gấp đôi; xoay sọc 90° thì hai điểm cũng xoay 90°.
```

```snippet
stripes
```

```output
sọc đứng chu kỳ 16: hai đỉnh phổ ở [(0, -4), (0, 4)]
sọc đứng chu kỳ 8: hai đỉnh phổ ở [(0, -8), (0, 8)]
sọc chu kỳ 8 xoay 90°: hai đỉnh phổ ở [(-8, 0), (8, 0)]
```

64 điểm chia cho chu kỳ 16 được 4 chu kỳ trên cả ảnh, nên đỉnh ở cột ±4. Đây là hai tính chất (A.34) và (A.36): co ảnh lại thì phổ giãn ra; xoay ảnh thì phổ xoay theo cùng góc.

Trên ảnh camera, các tính chất một chiều vẫn đúng, và biến đổi hai chiều tính được bằng biến đổi một chiều theo từng hàng rồi theo từng cột:

```snippet
two_d
```

```output
F(0,0) = 8457206, tổng điểm ảnh = 8457206, trung bình = 129.05
F(u, v) bằng liên hợp của F(-u, -v): True
tách được: biến đổi từng hàng rồi từng cột: True
```

$F(0, 0)$ là tổng mọi điểm ảnh (A.21); phổ đối xứng liên hợp qua gốc (A.22)-(A.23).

### Dời gốc phổ về giữa

Theo (A.15), $F(0, 0)$ nằm ở góc trên trái, tần số thấp bị chia ra bốn góc. Nhân ảnh với $(-1)^{x+y}$ trước khi biến đổi thì gốc dời về $(M/2, N/2)$, công thức (A.20) và (A.28)-(A.29). Lý do: $(-1)^{x+y} = e^{i\pi(x+y)}$, đúng là trường hợp $u_0 = M/2$, $v_0 = N/2$ của tính chất dịch chuyển (A.26).

```snippet
center
```

```output
khớp với fftshift: True
F(0,0) giờ nằm ở (128, 128)
```

Trong NumPy, `np.fft.fftshift` làm đúng việc này mà không cần nhân dấu.

## Cộng thì được, nhân thì không

Biến đổi Fourier phân phối với phép cộng (A.31) và nhân hằng số (A.33), gộp lại thành (A.35), nhưng **không** với phép nhân hai ảnh (A.32), tr.241-242:

```snippet
linear
```

```output
F{2a + 3b} = 2F{a} + 3F{b}: True
F{a b} = F{a} F{b}: False
```

Tích hai ảnh trong không gian ứng với tích chập trong miền tần số, và ngược lại. Đó là định lý tích chập, dùng trong bài [Biến đổi ảnh trong miền tần số](/#/lesson/xla-06) và bài [Đọc thêm: tích chập](/#/lesson/xla-49).

## Ảnh bị coi là tuần hoàn

(A.37)-(A.38), tr.242: cả $F$ lẫn $f$ đều lặp lại sau $M$ (và $N$) bước.

```snippet
periodic
```

```output
F(1) = -2-5.1962i | F(1 + 6) = -2-5.1962i | F(1 - 6) = -2-5.1962i
mép trên và mép dưới ảnh camera lệch nhau trung bình 73.4 mức xám
năng lượng nằm trên hai trục của phổ: 55.3%; nhân cửa sổ Hann trước: 37.3%
```

Hệ quả thực tế: DFT coi ảnh như một viên gạch lát lặp lại vô tận. Mép trên của ảnh camera (bầu trời sáng) ghép sát mép dưới (thảm cỏ tối) tạo một bậc nhảy giả, và mép trái ghép mép phải cũng vậy. Các bậc nhảy đó cần rất nhiều tần số dọc theo hai trục, nên phổ ảnh thật thường có một **chữ thập sáng** qua tâm. Nhân ảnh với một cửa sổ giảm dần về 0 ở mép (cửa sổ Hann) trước khi biến đổi làm chữ thập mờ đi rõ rệt.

```figure
cols: 3
/images/xla/fig/pa-ft-tile.png | Ảnh camera lát 2 × 2
/images/xla/fig/pa-ft-cam-spec.png | Phổ, log biên độ
/images/xla/fig/pa-ft-cam-spec-hann.png | Phổ sau cửa sổ Hann
caption: Bên trái: các chỗ ghép lộ ra bậc nhảy giữa trời và cỏ. Giữa: chữ thập sáng qua tâm. Phải: nhân cửa sổ Hann trước, chữ thập mờ hẳn. Phổ vẽ theo log(1 + biên độ), đã trừ trung bình ảnh.
```

## Biến đổi Fourier nhanh

Tính thẳng (A.10) cần $M^2$ phép nhân cho $M$ mẫu. Thuật toán nhanh (FFT, mục A.1.6, tr.243-245) dựa trên một nhận xét: với $M = 2K$, tách các mẫu chẵn và mẫu lẻ thành hai dãy dài $K$, tính DFT của từng dãy, rồi ghép lại (A.47)-(A.48):

$$
F(u) = F_{\text{chẵn}}(u) + W^{u} F_{\text{lẻ}}(u), \qquad F(u + K) = F_{\text{chẵn}}(u) - W^{u} F_{\text{lẻ}}(u)
$$

với $W = e^{-i 2\pi / M}$ (ở đây viết theo quy ước (A.10), không có hệ số $\tfrac{1}{2}$). Một DFT dài $M$ thành hai DFT dài $M/2$ cộng $M/2$ phép nhân. Lặp lại tới khi còn dãy dài 1:

```snippet
fft_split
```

```output
ghép hai nửa bằng DFT dài 8: True
```

Đếm số phép tính theo công thức đệ quy ở tr.244-245:

```snippet
fft_count
```

```output
M = 1024: nhân 5120 = M log2(M)/2 là True, cộng 10240; lợi thế M/log2 M = 102 lần
M = 8192: nhân 53248 = M log2(M)/2 là True, cộng 106496; lợi thế M/log2 M = 630 lần
M = 32768: nhân 245760 = M log2(M)/2 là True, cộng 491520; lợi thế M/log2 M = 2185 lần
```

Khớp với các con số sách nêu: khoảng 100 lần với $M = 1024$ và khoảng 600 lần với $M = 8192$ (tr.243), khoảng 2200 lần với $M = 32768$ (A.49, tr.245).

> [!book] Đối chiếu giáo trình
> Hai tiểu mục ở tr.242 đánh số "4.1.5.4" và "4.1.5.5"; theo mạch phụ lục thì là A.1.5.4 và A.1.5.5. Ở tr.244, câu "từ (4.33) ta có $W_K^{ux} = W_{2K}^{2ux}$" dẫn tới một công thức của chương 4 không liên quan; đẳng thức này suy ra từ định nghĩa (A.42). Chỗ lệch này chỉ ở số hiệu, không ảnh hưởng nội dung.

## Tự kiểm tra

**Câu 1.** Tính DFT của $q = [4, 2, 0, 2]$ theo (A.10). Viết $q$ thành trung bình cộng một sóng cos.

> [!hint] Gợi ý
> Dùng bảng thừa số $1, -i, -1, i$ ở trên. $F(0)$ là tổng các mẫu.

> [!solution] Lời giải
> $F(0) = 8$; $F(1) = 4 - 2i - 0 + 2i = 4$; $F(2) = 4 - 2 + 0 - 2 = 0$; $F(3) = 4$.
>
> ```output
> F(u) = 8, 4, 0, 4
> 2 + 2 cos(2πx/4): [4.0, 2.0, 0.0, 2.0]
> ```
>
> Trung bình $8/4 = 2$, biên độ $2 \cdot 4/4 = 2$, dấu dương nên là $+\cos$: $q(x) = 2 + 2\cos(2\pi x/4)$.

**Câu 2.** Dời $q$ sang phải một mẫu thành $[2, 4, 2, 0]$. Không tính lại từ đầu, hãy suy ra DFT mới.

> [!hint] Gợi ý
> Dùng (A.27) với $x_0 = 1$: nhân $F(u)$ với $e^{-i 2\pi u/4}$, tức với $1, -i, -1, i$.

> [!solution] Lời giải
> $8 \cdot 1 = 8$, $4 \cdot (-i) = -4i$, $0$, $4 \cdot i = 4i$:
>
> ```output
> dời một mẫu: 8, 0-4i, 0, 0+4i
> ```
>
> Biên độ không đổi (8, 4, 0, 4), chỉ pha đổi.

**Câu 3.** Một hàng ảnh có 4096 điểm. Tính DFT thẳng theo định nghĩa và bằng FFT cần bao nhiêu phép nhân?

> [!solution] Lời giải
> Thẳng: $M^2$. FFT: $\tfrac{1}{2} M \log_2 M$ với $\log_2 4096 = 12$.
>
> ```output
> M = 4096: tính thẳng 16777216 phép nhân, FFT 24576
> ```
>
> Số phép nhân giảm khoảng 683 lần. Sách so $M^2$ với $M \log_2 M$ ở (A.49) nên ra $M/\log_2 M \approx 341$; hai cách đếm chỉ khác nhau hệ số 2 vì FFT cần số phép nhân bằng một nửa số phép cộng.

**Câu 4.** Giảng viên hỏi: "Phổ của ảnh có điểm sáng nhất ở đâu, và giá trị ở đó cho biết gì?"

> [!solution] Gợi ý trả lời
> Ở gốc tần số $(0, 0)$, nằm giữa hình nếu đã dời gốc. $F(0, 0)$ bằng tổng mọi điểm ảnh (A.21), chia cho $MN$ là độ sáng trung bình. Ảnh tự nhiên phần lớn là vùng phẳng nên phần lớn năng lượng dồn quanh gốc.

**Câu 5.** Vì sao phổ của nhiều ảnh thật có chữ thập sáng qua tâm, kể cả khi ảnh không có cạnh ngang hay dọc nào nổi bật?

> [!solution] Gợi ý trả lời
> DFT coi ảnh là tuần hoàn (A.37)-(A.38). Mép trên ghép với mép dưới, mép trái ghép với mép phải; nếu hai mép khác nhau thì có bậc nhảy giả, và bậc nhảy ngang hay dọc tạo năng lượng dọc hai trục. Nhân ảnh với cửa sổ giảm dần ở mép trước khi biến đổi sẽ làm chữ thập mờ đi.

> [!sources]
> - Lê Thanh Hà, *Giáo trình Xử lý ảnh*, phụ lục A.1, tr.233-245: công thức (A.1)-(A.49), Hình A.1-A.3.
> - Ảnh camera từ bộ dữ liệu scikit-image, nguồn và giấy phép ghi trong `public/images/xla/samples/LICENSES.md`.
> - NumPy, tài liệu `numpy.fft`.
