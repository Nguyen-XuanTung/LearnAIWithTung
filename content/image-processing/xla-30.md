---
id: xla-30
title: Mô hình suy giảm và các loại nhiễu
format: lecture
---

Mục 4.1 làm ảnh **dễ nhìn hơn**: làm mượt, tăng tương phản, lấp lỗ. Ta chọn phép xử lý theo cảm nhận, không cần biết ảnh hỏng vì đâu. Mục 4.2 (tr.113) đổi cách nghĩ: **khôi phục ảnh** (image restoration) mô hình hóa quá trình ảnh bị hỏng, rồi làm ngược lại quá trình đó để lấy lại ảnh gốc. Muốn làm ngược thì trước hết phải viết được nó ra. Bài này viết mô hình, rồi đi qua các loại nhiễu mà sách dùng (mục 4.2.1-4.2.2, tr.113-123).

```figure
cols: 3
/images/xla/fig/c4-nm-test.png | Ảnh thử, chỉ có hai mức xám | hist
/images/xla/fig/c4-nm-gauss.png | Thêm nhiễu Gaussian | hist
/images/xla/fig/c4-nm-rayleigh.png | Thêm nhiễu Rayleigh | hist
caption: Ảnh nhìn gần như nhau, nhưng lược đồ xám thì khác hẳn: hai vạch của ảnh gốc thành hai bướu, và hình dạng bướu chính là hình dạng của hàm mật độ nhiễu. Đây là ý của Hình 4.29 (tr.121), làm lại trên ảnh tự vẽ.
```

## Mô hình suy giảm

Sách mô tả quá trình bằng Hình 4.21 (tr.113): ảnh gốc đi qua một hàm suy giảm, bị cộng thêm nhiễu, cho ra ảnh ta thu được. Việc của khôi phục là đi từ ảnh thu được về gần ảnh gốc nhất có thể.

```pipeline
f(x, y) | ảnh gốc, chưa biết
Hàm suy giảm H | ví dụ ống kính mờ, rung tay
Cộng nhiễu η(x, y) | cảm biến, truyền tin
g(x, y) | ảnh ta có trong tay
*Lọc khôi phục | dùng hiểu biết về H và η
ước lượng f̂(x, y) | càng gần f càng tốt
caption: Hai nửa của Hình 4.21: suy giảm (ba ô đầu) và khôi phục (hai ô cuối). Biết càng rõ H và η, ảnh khôi phục càng giống ảnh gốc.
```

Khi suy giảm là **tuyến tính** và **bất biến vị trí** (cùng một kiểu làm mờ ở mọi chỗ trong ảnh), nó chính là một phép nhân chập, công thức (4.19), tr.114:

$$
g(x, y) = h(x, y) * f(x, y) + \eta(x, y)
$$

$h$ là hàm suy giảm trong miền điểm ảnh. Nhân chập trong miền điểm ảnh là phép nhân từng phần tử trong miền tần số (bài [Biến đổi ảnh trong miền tần số](/#/lesson/xla-06)), nên trong miền tần số (4.20) thành:

$$
G(u, v) = H(u, v)\,F(u, v) + N(u, v)
$$

với $G, H, F, N$ là biến đổi Fourier của $g, h, f, \eta$.

> [!book] Đối chiếu giáo trình
> (4.20) ở tr.114 viết các biến đổi Fourier theo $(x, y)$. Trong miền tần số biến phải là $(u, v)$, đúng như sách viết lại ở (4.38), tr.123. Bài này viết theo $(u, v)$.

### Làm tay trên 6 điểm

Lấy tín hiệu một chiều $f = (0, 0, 9, 9, 9, 0)$, hàm suy giảm là trung bình 3 điểm liền nhau (mỗi hệ số 1/3), quấn vòng ở hai đầu như DFT, và nhiễu $\eta = (1, 0, -1, 0, 2, -2)$.

- Điểm thứ ba (chỉ số 2): $(0 + 9 + 9)/3 = 6$, cộng nhiễu $-1$ được 5.
- Điểm cuối (chỉ số 5) quấn vòng về điểm đầu: $(9 + 0 + 0)/3 = 3$, cộng nhiễu $-2$ được 1.

Làm hết sáu điểm, rồi kiểm tra (4.20) bằng FFT:

```snippet
model
```

```output
h * f = [0.0, 3.0, 6.0, 9.0, 6.0, 3.0]
g     = [1.0, 3.0, 5.0, 9.0, 8.0, 1.0]
G = HF + N: True
H(u)  = [1.0, 0.6667, 0.0, -0.3333, 0.0, 0.6667]
```

Dòng cuối đáng để ý. Với bộ trung bình 3 điểm trên 6 điểm, $H(u) = (1 + 2\cos(2\pi u/6))/3$, và $H(2) = H(4) = 0$. Ở hai tần số đó, $G = N$: thông tin của ảnh gốc đã mất hẳn, chia cho $H$ để lấy lại $F$ là chia cho 0. Đây là lý do khôi phục ảnh khó hơn vẻ ngoài của công thức, và bài [Hàm suy giảm, lọc ngược và lọc Wiener](/#/lesson/xla-09) sẽ quay lại chuyện này. Trước đó, bài [Khôi phục ảnh khi chỉ có nhiễu](/#/lesson/xla-07) xét trường hợp đơn giản hơn: không có $H$, chỉ có nhiễu.

## Sáu hàm mật độ nhiễu

Nhiễu là thay đổi ngẫu nhiên của độ sáng hay màu (tr.114). Mỗi điểm ảnh nhận thêm một giá trị ngẫu nhiên $z$, nên nhiễu được mô tả bằng hàm mật độ xác suất $p(z)$ của $z$. Sách nêu sáu mô hình (mục 4.2.2.1, tr.114-119):

- **Gaussian** (4.21): nhiễu mạch điện tử, nhiễu cảm biến khi thiếu sáng hoặc nhiệt độ cao.
- **Rayleigh** (4.22): nhiễu của ảnh độ sâu (depth map), nơi mỗi điểm là khoảng cách tới vật chứ không phải màu.
- **Xung**, hay muối tiêu (4.25): biến động mạnh khi chụp, ví dụ chớp điện.
- **Gamma**, còn gọi Erlang (4.26), và **lũy thừa** (exponential, 4.29): ảnh laser.
- **Uniform** (4.32): dùng để mô phỏng nhiễu trên máy tính.

Nhìn hình dạng trước khi đọc công thức. Hình dưới vẽ sáu hàm mật độ với tham số cụ thể, rồi lấy 200000 mẫu bằng NumPy để so: cột xanh là lược đồ của mẫu, đường cam là hàm mật độ.

```figure
cols: 3
/images/xla/fig/c4-nm-pdf-gauss.png | Gaussian, trung bình 0, σ = 12
/images/xla/fig/c4-nm-pdf-rayleigh.png | Rayleigh, a = 0, b = 800
/images/xla/fig/c4-nm-pdf-gamma.png | Gamma, a = 0,2, b = 4
/images/xla/fig/c4-nm-pdf-exp.png | Lũy thừa, a = 0,05
/images/xla/fig/c4-nm-pdf-uniform.png | Uniform trên [−20, 20]
/images/xla/fig/c4-nm-pdf-impulse.png | Xung, a = 0, b = 255
caption: Cùng ý với Hình 4.22-4.27 (tr.115-119), vẽ bằng số liệu thật. Gaussian và uniform đối xứng quanh trung bình; Rayleigh, Gamma, lũy thừa chỉ có giá trị dương và kéo đuôi về bên phải.
```

Công thức của từng hàm mật độ, ngoài các khoảng đã ghi thì $p(z) = 0$:

$$
\text{Gaussian: } p(z) = \frac{1}{\sqrt{2\pi}\,\sigma} e^{-(z - \bar z)^2/2\sigma^2}
$$

$$
\text{Rayleigh: } p(z) = \frac{2}{b}(z - a)\,e^{-(z - a)^2/b}, \; z \ge a
$$

$$
\text{Xung: } p(a) = P_a, \quad p(b) = P_b
$$

$$
\text{Gamma: } p(z) = \frac{a^b z^{b - 1}}{(b - 1)!} e^{-az}, \; z \ge 0
$$

$$
\text{Lũy thừa: } p(z) = a e^{-az}, \; z \ge 0
$$

$$
\text{Uniform: } p(z) = \frac{1}{b - a}, \; a \le z \le b
$$

Trung bình và phương sai theo công thức của sách:

| Mô hình | Trung bình | Phương sai |
|---|---|---|
| Gaussian | $\bar z$ | $\sigma^2$ |
| Rayleigh (4.23)-(4.24) | $a + \sqrt{\pi b/4}$ | $b(4 - \pi)/4$ |
| Gamma (4.27)-(4.28) | $b/a$ | $b/a^2$ |
| Lũy thừa (4.30)-(4.31) | $1/a$ | $1/a^2$ |
| Uniform (4.33)-(4.34) | $(a + b)/2$ | $(b - a)^2/12$ |

Với Gamma, $a > 0$ và $b$ là số nguyên dương; lũy thừa là Gamma với $b = 1$ (tr.118).

Trong kết quả dưới đây, TB là trung bình, PS là phương sai; số bên trái dấu ≈ tính theo công thức, số bên phải đo trên mẫu.

```snippet
pdf
```

```output
công thức ≈ mẫu
Gaussian: TB 0.00 ≈ -0.01, PS 144.00 ≈ 144.24
Rayleigh: TB 25.07 ≈ 25.09, PS 171.68 ≈ 172.05
Gamma: TB 20.00 ≈ 20.01, PS 100.00 ≈ 100.49
lũy thừa: TB 20.00 ≈ 20.01, PS 400.00 ≈ 402.23
uniform: TB 0.00 ≈ -0.04, PS 133.33 ≈ 133.33
```

Ví dụ với Rayleigh: trung bình $0 + \sqrt{\pi \cdot 800/4} = \sqrt{628{,}3} \approx 25{,}07$, phương sai $800 \cdot (4 - \pi)/4 \approx 171{,}68$. Mẫu cho 25,09 và 172,05.

> [!warn] Cần lưu ý
> NumPy đặt tham số khác sách. `rng.rayleigh(s)` có mật độ $(z/s^2)e^{-z^2/2s^2}$, nên $b$ của sách ứng với $s = \sqrt{b/2}$. `rng.gamma(k, θ)` dùng hình dạng $k$ và tỉ lệ $θ$, ứng với $b = k$ và $a = 1/θ$. `rng.exponential(θ)` cũng nhận $θ = 1/a$. Truyền nhầm tham số là cách nhanh nhất để có một nhiễu "Rayleigh" có phương sai sai hẳn.

Ba điều nên nhớ về từng mô hình:

- **Gaussian.** Sách ghi khoảng 70% giá trị nằm trong $[\bar z - \sigma, \bar z + \sigma]$ và 95% trong $[\bar z - 2\sigma, \bar z + 2\sigma]$ (tr.115); số chính xác là 68,27% và 95,45%. Gaussian được dùng nhiều nhất vì tính toán với nó dễ trong cả hai miền.
- **Rayleigh.** Hàm có đỉnh tại $a + \sqrt{b/2}$, không có giá trị nào dưới $a$, đuôi dài về bên phải. Sách nói nó còn hay dùng để xấp xỉ các lược đồ xám bị lệch (tr.116).
- **Xung.** Nếu $b > a$, mức $b$ hiện thành chấm sáng, mức $a$ thành chấm tối. Khi một trong hai xác suất bằng 0 ta có nhiễu xung đơn cực (chỉ muối hoặc chỉ tiêu); khi cả hai khác 0 và gần bằng nhau, ảnh lấm tấm như rắc muối tiêu (tr.117).

> [!book] Đối chiếu giáo trình
> Tr.116 tả phân bố Rayleigh là "có hướng lệch sang trái". Hình 4.23 cho thấy đỉnh nằm gần $a$ và đuôi kéo dài về bên phải; trong thống kê, hình dạng này thường gọi là **lệch phải** (độ bất đối xứng dương). Hai cách gọi tả cùng một hình, nên khi làm bài hãy mô tả bằng hình dạng (đỉnh ở đâu, đuôi về phía nào) để khỏi nhầm.

## Nhiễu trên một ảnh hai mức

Để thấy hình dạng nhiễu trong ảnh thật, sách cộng nhiễu vào một ảnh chỉ có hai mức xám (Hình 4.29, tr.121): lược đồ của ảnh gốc là hai vạch, nên sau khi cộng nhiễu, mỗi vạch nở ra đúng theo hình $p(z)$. Ảnh thử ở đây có nền 150 và vật 70. Nhiễu được cộng vào rồi kẹp về $[0, 255]$; nhiễu xung thì thay hẳn giá trị điểm ảnh.

```figure
cols: 3
/images/xla/fig/c4-nm-gauss.png | Gaussian, σ = 12 | hist
/images/xla/fig/c4-nm-rayleigh.png | Rayleigh, b = 800 | hist
/images/xla/fig/c4-nm-gamma.png | Gamma, a = 0,2, b = 4 | hist
/images/xla/fig/c4-nm-exp.png | Lũy thừa, a = 0,05 | hist
/images/xla/fig/c4-nm-uniform.png | Uniform [−20, 20] | hist
/images/xla/fig/c4-nm-sp.png | Muối tiêu, Pa = Pb = 0,05 | hist
caption: Lược đồ dưới mỗi ảnh được tính ngay trong trình duyệt từ chính ảnh đó. Với Gaussian và uniform, hai bướu vẫn ở 70 và 150; với Rayleigh, Gamma, lũy thừa, cả hai bướu dời sang phải vì nhiễu toàn dương. Muối tiêu giữ nguyên hai vạch và thêm hai vạch ở 0 và 255.
```

```snippet
image
```

```output
ảnh thử: nền 150 (51791 điểm), vật 70 (13745 điểm)
Gaussian: nền TB 150.07, σ 11.99; vật TB 69.91
Rayleigh: nền TB 175.04, σ 13.11; vật TB 94.88
Gamma: nền TB 169.96, σ 9.97; vật TB 90.04
lũy thừa: nền TB 169.83, σ 19.40; vật TB 90.30
uniform: nền TB 150.03, σ 11.54; vật TB 69.79
muối tiêu: nền TB 147.63, σ 40.78; vật TB 76.22
```

Ở đây σ là độ lệch chuẩn. Mỗi số đều đọc được từ bảng công thức. Nền Rayleigh lên $150 + 25{,}07 \approx 175$; độ lệch chuẩn uniform là $\sqrt{133{,}33} \approx 11{,}55$. Nền muối tiêu là trung bình có trọng số: $0{,}9 \cdot 150 + 0{,}05 \cdot 0 + 0{,}05 \cdot 255 = 147{,}75$, mẫu cho 147,63. Độ lệch chuẩn của nó lớn gấp hơn ba lần Gaussian dù chỉ 10% số điểm bị đổi, vì mỗi điểm bị đổi lệch tới 150 mức.

```snippet
impulse
```

```output
tỉ lệ điểm 0  : 0.0507
tỉ lệ điểm 255: 0.05
điểm còn nguyên: 0.8993
```

## Nhiễu tuần hoàn

Loại nhiễu cuối không có hàm mật độ theo nghĩa trên: nó là một mẫu lặp đều trên ảnh, thường do nhiễu điện hay điện cơ khi chụp (tr.120). Hình 4.28 của sách là một ảnh tư liệu cũ có các vệt chéo đều đặn, và phổ của nó có 8 điểm sáng bao quanh tâm.

Vì sao lại là các điểm: biến đổi Fourier của một sóng sin thuần là **một cặp xung** đặt đối xứng qua gốc tần số (tr.121). Cộng hai sóng sin vào ảnh camera thì phổ có hai cặp, tức bốn điểm:

$$
\eta_1(x, y) = 25 \sin\big(2\pi(20x/M + 20y/N)\big)
$$

$$
\eta_2(x, y) = 20 \sin\big(2\pi(8x/M - 24y/N)\big)
$$

với $x$ là chỉ số hàng, $y$ là chỉ số cột, $M = N = 256$, và ảnh nhiễu là $f + \eta_1 + \eta_2$.

```figure
cols: 3
/images/xla/fig/c4-nm-periodic.png | Ảnh camera cộng hai sóng sin
/images/xla/fig/c4-nm-periodic-spec.png | Phổ: bốn điểm sáng, khoanh cam
/images/xla/fig/c4-nm-camera-spec.png | Phổ của ảnh gốc, để so
caption: Phổ vẽ theo log(1 + biên độ), gốc ở giữa. Vòng cam do bài vẽ thêm để chỉ chỗ. Mỗi cặp điểm đối xứng qua tâm ứng với một sóng sin.
```

```snippet
periodic
```

```output
4 điểm lớn nhất ngoài bán kính 8: [(-20, -20), (-8, 24), (8, -24), (20, 20)]
biên độ tại (20, 20): 811182  = 25 x 256 x 256 / 2 = 819200
```

Bốn điểm nằm đúng ở $(20, 20)$ và $(-20, -20)$, $(8, -24)$ và $(-8, 24)$: mỗi sóng cho một cặp đối xứng. Độ lớn của mỗi xung gần bằng biên độ nhân $MN/2$; chênh một chút vì chính ảnh camera cũng có thành phần nhỏ ở tần số đó. Vì nhiễu dồn vào vài điểm phổ, chỉ cần xóa các điểm đó là gỡ được phần lớn nhiễu, việc của các bộ lọc chặn dải ở mục 4.2.3.4.

## Ước lượng tham số nhiễu

Trong thực tế ta không biết nhiễu thuộc loại nào. Nếu có chính thiết bị chụp, có thể chụp một tấm phẳng rồi đo. Nếu chỉ có ảnh, sách đề nghị (mục 4.2.2.2, tr.122-123): chọn một vùng nhỏ $S$ có độ sáng gần như đồng nhất, xem lược đồ của vùng đó, rồi tính trung bình và phương sai:

$$
\bar z = \sum_{z_i \in S} z_i\, p(z_i), \qquad \sigma^2 = \sum_{z_i \in S} (z_i - \bar z)^2\, p(z_i)
$$

với $p(z_i)$ là lược đồ chuẩn hóa của vùng $S$ (công thức (4.35)-(4.36)). Trong vùng phẳng, mọi dao động đều do nhiễu, nên hình dạng lược đồ cho biết loại nhiễu, còn $\bar z$ và $\sigma^2$ cho biết tham số.

```figure
cols: 3
/images/xla/fig/c4-nm-patch.png | Vùng S: 48 × 48 điểm nền
/images/xla/fig/c4-nm-patch-hist-gauss.png | Ảnh nhiễu Gaussian: khớp
/images/xla/fig/c4-nm-patch-hist-rayleigh.png | Ảnh nhiễu Rayleigh: không khớp
caption: Cùng ý với Hình 4.30 (tr.122). Đường cam là đường Gaussian có cùng trung bình và phương sai với vùng S. Với ảnh nhiễu Rayleigh, lược đồ bị cắt gọn ở bên trái (không có giá trị dưới 150) và kéo đuôi bên phải, nên đường Gaussian lệch rõ.
```

```snippet
estimate
```

```output
Gaussian: z̄ = 150.41, σ² = 146.18, độ bất đối xứng 0.11
Rayleigh: z̄ = 175.21, σ² = 178.03, độ bất đối xứng 0.75
Rayleigh ước lượng: a = 149.7 (đúng: 150), b = 830 (đúng: 800)
```

Khi đã nhận ra Rayleigh, giải ngược (4.23)-(4.24): từ $\sigma^2 = b(4 - \pi)/4$ được $b = 4\sigma^2/(4 - \pi)$, rồi $a = \bar z - \sqrt{\pi b/4}$. Chỉ với 2304 điểm, ta lấy lại được $a \approx 149{,}7$ và $b \approx 830$, khá gần giá trị thật 150 và 800.

Độ bất đối xứng (skewness) in kèm là một con số thay cho việc nhìn hình: gần 0 khi lược đồ đối xứng như Gaussian, dương khi đuôi kéo về bên phải. Rayleigh lý thuyết có độ bất đối xứng khoảng 0,63; vùng 2304 điểm cho 0,75 vì số đo trên mẫu nhỏ dao động khá nhiều.

> [!book] Đối chiếu giáo trình
> Ở tr.122, chữ dẫn gọi ảnh nhiễu Gaussian là Hình 4.29 "(phải giữa)" và ảnh nhiễu Rayleigh là "(phải dưới)". Trong hình, các ảnh nằm ở cột trái, cột phải là lược đồ xám; chú thích dưới hình nói theo hàng và khớp với hình. Đọc theo chú thích của hình.

Nhiễu xung thì khác: không cần trung bình hay phương sai, chỉ cần **đếm** tỉ lệ điểm trắng tuyệt và đen tuyệt trong vùng phẳng để ước lượng $P_a$ và $P_b$ (tr.123), như các dòng tỉ lệ ở mục trên.

## Tự kiểm tra

**Câu 1.** Một vùng phẳng $S$ có 10 điểm với các mức xám 52, 48, 50, 55, 45, 50, 47, 53, 50, 50. Tính $\bar z$ và $\sigma^2$ theo (4.35)-(4.36).

> [!hint] Gợi ý
> $p(z_i)$ là tần suất: mức 50 xuất hiện 4 lần nên $p(50) = 0{,}4$. Tổng có trọng số theo $p$ cũng là trung bình cộng của 10 số.

> [!solution] Lời giải
> $\bar z = 500/10 = 50$. Các độ lệch bình phương: 4, 4, 0, 25, 25, 0, 9, 9, 0, 0, tổng 76, nên $\sigma^2 = 76/10 = 7{,}6$ (chia cho 10, không phải 9, vì (4.36) dùng $p(z_i)$).
>
> ```output
> câu 1: z̄ = 50.0  σ² = 7.6
> ```

**Câu 2.** Một vùng tối của ảnh độ sâu được biết là nhiễu Rayleigh. Đo được $\bar z = 30$ và $\sigma^2 = 100$. Tìm $a$ và $b$.

> [!solution] Lời giải
> $b = 4 \cdot 100/(4 - \pi)$, tức $b = 400/0{,}8584 \approx 465{,}98$. Rồi $a = 30 - \sqrt{\pi \cdot 465{,}98/4} = 30 - \sqrt{365{,}98} \approx 30 - 19{,}13 = 10{,}87$.
>
> ```output
> câu 2: b = 465.98, a = 10.87
> ```

**Câu 3.** Bộ trung bình 3 điểm quấn vòng trên tín hiệu dài $N$ có $H(u) = (1 + 2\cos(2\pi u/N))/3$. Với $N = 8$ và $N = 9$, tần số $u$ nào bị xóa mất hẳn ($H(u) = 0$)?

> [!hint] Gợi ý
> $H(u) = 0$ khi $\cos(2\pi u/N) = -1/2$, tức $u/N$ bằng $1/3$ hoặc $2/3$.

> [!solution] Lời giải
> Cần $u = N/3$ hoặc $u = 2N/3$ là số nguyên. Với $N = 8$ không có $u$ nào, nên mọi tần số còn lấy lại được (về lý thuyết, khi không có nhiễu). Với $N = 9$ là $u = 3$ và $u = 6$.
>
> ```snippet
> exercise
> ```
>
> ```output
> câu 3: N = 8, u có H(u) = 0: []
> câu 3: N = 9, u có H(u) = 0: [3, 6]
> ```

**Câu 4.** Nhiễu uniform trên $[-c, c]$ được cộng vào ảnh. Trên một vùng phẳng đo được phương sai 75. Tìm $c$.

> [!solution] Lời giải
> Theo (4.34), $\sigma^2 = (2c)^2/12 = c^2/3$. Từ $c^2/3 = 75$ được $c^2 = 225$, $c = 15$.

**Câu 5 (hỏi đáp miệng).** Bạn có ba ảnh cùng một cảnh, mỗi ảnh một loại nhiễu. Lược đồ của một vùng phẳng trong ba ảnh lần lượt là: (a) một bướu đối xứng; (b) một bướu có cạnh trái dựng đứng, đuôi phải dài; (c) bướu gốc gần như nguyên vẹn, thêm hai vạch ở 0 và 255. Đoán loại nhiễu và nói cách ước lượng tham số cho từng trường hợp.

> [!solution] Lời giải
> (a) Gaussian (hoặc uniform nếu đỉnh bằng phẳng): đo $\bar z$, $\sigma^2$ là xong. (b) Rayleigh, Gamma hay lũy thừa; với Rayleigh giải $b$ và $a$ từ (4.23)-(4.24) như câu 2. (c) Nhiễu xung: đếm tỉ lệ điểm bằng 0 và bằng 255 để có $P_a$, $P_b$.

> [!sources]
> - Lê Thanh Hà, Giáo trình Xử lý ảnh: mục 4.2.1-4.2.2, tr.113-123; Hình 4.21-4.30; công thức (4.19)-(4.36).
> - NumPy, `numpy.random.Generator` (normal, rayleigh, gamma, exponential, uniform), `numpy.fft`.
> - Ảnh camera: Lav Varshney, CC0 (xem `public/images/xla/samples/LICENSES.md`). Ảnh thử hai mức xám do bài tự vẽ.
