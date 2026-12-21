---
id: xla-09
title: Hàm suy giảm, lọc ngược và lọc Wiener
format: lecture
---

Ảnh bên phải dưới đây là ảnh bên trái nhìn qua một lớp không khí nhiễu động, cộng thêm một chút nhiễu cảm biến. Không có điểm nào bị "hỏng" theo kiểu muối tiêu; cả ảnh chỉ mềm đi. Các bộ lọc trong bài [Khôi phục ảnh khi chỉ có nhiễu](/#/lesson/xla-07) không giúp được gì ở đây, vì làm mượt chỉ làm ảnh nhòe thêm.

```figure
cols: 2
/images/xla/fig/c4-wr-orig.png | Ảnh gốc f
/images/xla/fig/c4-wr-g.png | Nhòe do nhiễu động (k = 0,0025) và nhiễu σ = 2
caption: Bài này cố đi từ ảnh phải về ảnh trái. Muốn vậy phải biết ảnh bị nhòe theo kiểu gì, tức biết hàm suy giảm H.
```

Bài [Mô hình suy giảm và các loại nhiễu](/#/lesson/xla-30) đã viết mô hình $g = h \ast f + \eta$ và đi qua phần nhiễu $\eta$. Mục 4.2.4 (tr.140-147) lo phần còn lại: khi nào được viết suy giảm thành tích chập, làm sao ước lượng $H$, rồi ba cách đi ngược: lọc ngược, lọc Wiener và lọc bình phương tối thiểu có ràng buộc.

## Khi nào suy giảm là một phép nhân chập

Sách viết quan hệ vào ra ở dạng tổng quát nhất (4.56, tr.141):

$$
g(x, y) = H\big[f(x, y)\big] + \eta(x, y)
$$

$H$ ở đây là một **toán tử** bất kỳ biến ảnh thành ảnh. Tạm bỏ nhiễu. Sách đòi hai tính chất.

**Tuyến tính** (4.57): với mọi số $a$, $b$ và mọi ảnh $f_1$, $f_2$,

$$
H[a f_1 + b f_2] = a H[f_1] + b H[f_2]
$$

Lấy $a = b = 1$ được tính **cộng tính** (4.58); lấy $f_2 = 0$ được tính **đồng nhất** (4.59): nhân ảnh vào với một hằng số thì ảnh ra cũng nhân với hằng số đó.

**Bất biến vị trí** (4.60): nếu $g = H[f]$ thì dời ảnh vào đi $(\alpha, \beta)$, ảnh ra cũng chỉ dời đi đúng chừng đó:

$$
H\big[f(x - \alpha, y - \beta)\big] = g(x - \alpha, y - \beta)
$$

Khi có cả hai, suy giảm chính là tích chập với một hàm $h$ cố định (4.61), và trong miền tần số là phép nhân (4.62, tr.142):

$$
g(x, y) = h(x, y) \ast f(x, y) + \eta(x, y)
$$

$$
G(u, v) = H(u, v) F(u, v) + N(u, v)
$$

### Thử trên một dãy 8 điểm

Lấy phép làm nhòe đơn giản nhất: mỗi điểm thành $0{,}25$ điểm trái cộng $0{,}5$ chính nó cộng $0{,}25$ điểm phải (quấn vòng ở hai đầu). Đưa vào một **xung** $f_1$ cao 8 và một bậc $f_2$:

```snippet
linear
```

```output
H[f1] = [0.0, 2.0, 4.0, 2.0, 0.0, 0.0, 0.0, 0.0]
H[f2] = [1.0, 3.0, 4.0, 3.0, 1.0, 0.0, 0.0, 0.0]
H[2 f1 + 3 f2] = 2 H[f1] + 3 H[f2]: True
dời f1 đi 3 rồi làm nhòe = làm nhòe rồi dời 3: True
bão hòa: H[2 f1] = [0.0, 4.0, 5.0, 4.0, 0.0, 0.0, 0.0, 0.0] | 2 H[f1] = [0.0, 4.0, 8.0, 4.0, 0.0, 0.0, 0.0, 0.0]
```

Ba điều cần thấy:

- Ảnh của xung là $2, 4, 2$, đúng bằng $8 \cdot (0{,}25;\ 0{,}5;\ 0{,}25)$. **Ảnh của một xung chính là $h$**, nhân với độ cao xung. Ý này là chìa khóa của cách ước lượng bằng thực nghiệm ở dưới.
- Hai phép thử tuyến tính và bất biến vị trí đều đúng.
- Một cảm biến **bão hòa** (không ghi được quá 5) phá tính đồng nhất: gấp đôi ảnh vào không làm ảnh ra gấp đôi. Mô hình tích chập chỉ dùng được ở những vùng ảnh chưa bị cháy sáng.

> [!book] Đối chiếu giáo trình
> Tiêu đề mục 4.2.4.1 (tr.141) là "Giảm chất lượng tuyến tính **hoặc** bất biến vị trí", nhưng nội dung và công thức (4.61) cần **cả hai** tính chất cùng lúc. Bài này hiểu là "tuyến tính và bất biến vị trí".

## Ba cách ước lượng hàm suy giảm

Mọi phép khôi phục ở dưới đều cần $H$. Sách nêu ba cách (tr.142): quan sát, thí nghiệm, và mô hình toán học. Vì trong thực tế $H$ hiếm khi biết chính xác, khôi phục bằng một $H$ ước lượng còn gọi là **giải chập mù** (blind deconvolution).

### Quan sát chính ảnh đó

Tìm trong ảnh một mảnh nhỏ có cấu trúc đơn giản và tín hiệu mạnh, ví dụ một cạnh giữa vật và nền. Gọi mảnh đó là $g_s$, và đoán xem lúc chưa nhòe nó trông thế nào, gọi là $\hat f_s$ (vẽ lại một cạnh sắc chẳng hạn). Vì tín hiệu mạnh, coi nhiễu $N_s \approx 0$ (4.63)-(4.64):

$$
H_s(u, v) = \frac{G_s(u, v)}{\hat F_s(u, v)}
$$

Từ $H_s$ của mảnh nhỏ, suy ra $H$ cho cả ảnh (tr.142). Cách này dựa nhiều vào việc đoán $\hat f_s$ có tốt không.

### Thí nghiệm: chụp một xung sáng

Nếu có thiết bị cùng loại, chỉnh nó cho ảnh suy giảm giống ảnh cần khôi phục, rồi chụp một **xung sáng** (một đốm sáng rất nhỏ) có cường độ $A$. Phổ của xung là hằng số $A$, nên (4.65, tr.143):

$$
H(u, v) = \frac{G(u, v)}{A}
$$

với $G$ là phổ của ảnh chụp được. Đây đúng là điều dãy 8 điểm ở trên cho thấy: ảnh của xung là $h$ nhân $A$.

```figure
cols: 2
/images/xla/fig/c4-wr-dot.png | Xung sáng, một điểm ảnh (phóng 6 lần) | pixelated
/images/xla/fig/c4-wr-psf.png | Ảnh chụp xung qua nhiễu động k = 0,0025 | pixelated
caption: Cùng ý với Hình 4.41 (tr.143). Đốm nhòe bên phải chính là h(x, y), nhân với A.
```

Có một giới hạn sách không nói ra: $A$ không thể lớn tùy ý, vì đỉnh của đốm nhòe không được vượt mức 255 của cảm biến. Với nhiễu $\sigma = 2$:

```snippet
impulse
```

```output
đỉnh của h = 0.07001, nên xung sáng nhất có A = 3642
σ = 0, 1 lần chụp: sai số trung bình 0.0000, 0.0% số tần số có sai số lớn hơn chính H
σ = 2, 1 lần chụp: sai số trung bình 0.0797, 76.6% số tần số có sai số lớn hơn chính H
σ = 2, 100 lần chụp: sai số trung bình 0.0080, 53.4% số tần số có sai số lớn hơn chính H
```

```figure
/images/xla/fig/c4-wr-H-est.png | H ước lượng theo (4.65) dọc trục u, so với H thật
caption: Ở tần số thấp, H lớn và ước lượng bám sát. Ở tần số cao, H gần 0 còn sai số thì như nhau ở mọi tần số, nên ước lượng chỉ còn là nhiễu. Chụp nhiều lần rồi lấy trung bình giảm sai số đi 10 lần.
```

Sai số của $G/A$ là $N/A$, có độ lớn như nhau ở mọi tần số. Ở đâu $H$ nhỏ hơn mức sai số đó thì ước lượng vô nghĩa, và với ảnh nhòe thì đó là phần lớn phổ. Ghi nhớ điều này: lọc ngược ở dưới hỏng cũng đúng vì những tần số có $H$ nhỏ.

> [!book] Đối chiếu giáo trình
> Hình 4.41 (tr.143) có chú thích "Xung sáng và phổ của nó", và văn bản nói hình minh họa "một xung sáng và phổ Fourier của nó". Ảnh bên phải trông giống **ảnh chụp** xung sáng đã bị nhòe (tức $h$) hơn là một phổ, vì (4.65) cần chụp xung trước rồi mới lấy phổ $G$. Dù hiểu theo cách nào, công thức (4.65) không đổi. Bạn có thể hỏi lại giảng viên về hình này.

### Mô hình hóa từ vật lý

Cách thứ ba dựa vào hiểu biết về nguyên nhân gây nhòe. Hufnagel và Stanley (1964) đề xuất mô hình nhiễu động khí quyển (4.66, tr.143):

$$
H(u, v) = e^{-k (u^2 + v^2)^{5/6}}
$$

với $k$ phụ thuộc vào mức nhiễu động. Bài này đo $(u, v)$ từ tâm phổ của ảnh 256 × 256, nên $(u^2 + v^2)^{5/6} = D^{5/3}$ với $D$ là khoảng cách tới tâm.

```snippet
model
```

```output
k = 0.001: H tại D = 20, 50, 100 là 0.8630, 0.5073, 0.1160; RMSE ảnh nhòe 10.02
k = 0.0025: H tại D = 20, 50, 100 là 0.6918, 0.1833, 0.0046; RMSE ảnh nhòe 14.75
k = 0.0025: 60.28% số tần số có H < 0,01
Gaussian e^(-c D²) cùng giá trị tại D = 50 (c = 0.000679): H tại D = 20, 100 là 0.7623, 0.0011
```

```figure
/images/xla/fig/c4-wr-H-profile.png | H theo khoảng cách D tới tâm phổ
caption: Đường đứt là bộ lọc thông thấp Gaussian chỉnh cho bằng đường k = 0,0025 tại D = 50. Hai đường gần nhau, đúng như sách nói "ngoại trừ số mũ 5/6" (tr.143-144); với số mũ 5/3 thay vì 2, đuôi của mô hình nhiễu động giảm chậm hơn.
```

```figure
cols: 3
/images/xla/fig/c4-wr-orig.png | Ảnh gốc
/images/xla/fig/c4-wr-k001.png | k = 0,001
/images/xla/fig/c4-wr-k0025.png | k = 0,0025
caption: Cùng ý với Hình 4.42 (tr.144), nơi sách làm nhòe một ảnh chụp từ trên không TP. Hồ Chí Minh với k = 0,001. Ở đây chưa cộng nhiễu.
```

Cùng một $k$ cho mức nhòe khác nhau tùy cách đo $(u, v)$ và cỡ ảnh, nên $k = 0{,}001$ ở đây không nhất thiết nhòe bằng ảnh trong sách. Từ giờ cả bài dùng $k = 0{,}0025$ và nhiễu Gaussian $\sigma = 2$, giống mô phỏng cuối bài.

## Lọc ngược

Biết $H$, cách đơn giản nhất là chia (4.67, tr.144). Thay $G = HF + N$ vào thì thấy ngay vấn đề (4.68):

$$
\hat F(u, v) = \frac{G(u, v)}{H(u, v)} = F(u, v) + \frac{N(u, v)}{H(u, v)}
$$

Không có nhiễu thì được đúng ảnh gốc. Có nhiễu thì ở tần số nào $H$ gần 0, nhiễu bị chia cho một số rất nhỏ và phình to (tr.144-145). Làm tay tại một tần số, ảnh gốc $F = 100$, nhiễu chỉ $N = 2$:

```snippet
one_freq
```

```output
H = 1.0 : G = 102.00, lọc ngược cho  102.00 (sai   2.00)
H = 0.5 : G =  52.00, lọc ngược cho  104.00 (sai   4.00)
H = 0.1 : G =  12.00, lọc ngược cho  120.00 (sai  20.00)
H = 0.01: G =   3.00, lọc ngược cho  300.00 (sai 200.00)
```

Với $H = 0{,}01$, sai số 2 của nhiễu thành 200, gấp đôi chính tín hiệu. Mà ở trên ta đã thấy 60,28% số tần số của ảnh có $H < 0{,}01$. Trên ảnh:

```snippet
inverse
```

```output
không nhiễu: ảnh nhòe RMSE 14.75, lọc ngược RMSE 0.00
nhiễu σ = 2: ảnh nhòe RMSE 14.89, lọc ngược RMSE 169240.17
  chỉ chia trong bán kính 40: RMSE 14.36
  chỉ chia trong bán kính 60: RMSE 11.02
  chỉ chia trong bán kính 70: RMSE 11.91
  chỉ chia trong bán kính 80: RMSE 19.21
  chỉ chia trong bán kính 100: RMSE 100.56
```

```figure
cols: 3
/images/xla/fig/c4-wr-g.png | Ảnh thu được, σ = 2
/images/xla/fig/c4-wr-inv.png | Lọc ngược
/images/xla/fig/c4-wr-inv60.png | Lọc ngược trong bán kính 60
caption: Nhiễu σ = 2 mắt gần như không thấy, nhưng đủ để lọc ngược cho ra một ảnh vô nghĩa (sai số trung bình hơn một trăm nghìn mức xám). Chỉ chia ở các tần số gần tâm, nơi H còn lớn, cứu được phần nào.
```

Năm dòng cuối là một cách chữa tạm không có trong giáo trình: chỉ chia ở các tần số trong bán kính $r$, bỏ hẳn phần ngoài. Bán kính nhỏ thì còn nhòe, lớn thì nhiễu tràn vào; tốt nhất quanh 60, sai số 11,02. Cách này cắt cứng tại một bán kính. Lọc Wiener làm cùng việc nhưng mềm và tự động.

## Lọc Wiener

Wiener coi ảnh và nhiễu là các quá trình ngẫu nhiên, và tìm ước lượng $\hat f$ làm **sai số bình phương trung bình** nhỏ nhất (4.69, tr.145):

$$
e^2 = E\big\{(f - \hat f)^2\big\}
$$

Với giả thiết nhiễu và ảnh không tương quan, một trong hai có trung bình 0, và ước lượng là hàm tuyến tính của ảnh thu được, lời giải là (4.70). Bỏ $(u, v)$ cho gọn, dạng thứ ba trong sách là:

$$
\hat F = \Big[\frac{1}{H} \cdot \frac{\lvert H \rvert^2}{\lvert H \rvert^2 + S_\eta/S_f}\Big] G
$$

với $S_\eta = \lvert N \rvert^2$ là phổ năng lượng của nhiễu và $S_f = \lvert F \rvert^2$ là phổ năng lượng của ảnh gốc (tr.145-146). Đọc từng thừa số:

- $1/H$ là lọc ngược.
- Thừa số thứ hai nằm giữa 0 và 1, như một cái van. Ở tần số mà tín hiệu mạnh hơn hẳn nhiễu, $S_\eta/S_f$ nhỏ, van mở gần hết. Ở tần số mà $H$ nhỏ hoặc nhiễu lấn tín hiệu, van đóng lại, và tần số đó bị bỏ thay vì bị khuếch đại.
- Không có nhiễu thì $S_\eta = 0$, van mở hoàn toàn, Wiener thành lọc ngược (tr.146).

Ta hầu như không bao giờ biết $S_f$, vì đó là phổ của chính ảnh cần tìm. Sách thay tỉ số $S_\eta/S_f$ bằng một hằng số $K$ (4.71, tr.146). Với $H$ thực như ở đây, cả thừa số trong ngoặc rút gọn thành $H/(H^2 + K)$:

```snippet
gain
```

```output
H = 1.0 : 1/H =    1.0, Wiener H/(H² + K) =  0.99
H = 0.5 : 1/H =    2.0, Wiener H/(H² + K) =  1.92
H = 0.1 : 1/H =   10.0, Wiener H/(H² + K) =  5.00
H = 0.01: 1/H =  100.0, Wiener H/(H² + K) =  0.99
```

```figure
/images/xla/fig/c4-wr-gain.png | Hệ số nhân theo H, cả hai trục chia theo lũy thừa của 10
caption: Khi H lớn, Wiener trùng lọc ngược. Đường Wiener đạt đỉnh tại H = √K rồi đi xuống: thay vì khuếch đại tần số hỏng, nó làm yếu đi. K nhỏ hơn thì đỉnh cao hơn và lùi về phía H nhỏ hơn.
```

Hệ số nhân lớn nhất của Wiener là $1/(2\sqrt{K})$, đạt tại $H = \sqrt{K}$ (xem bài 2 ở cuối), nên với $K = 0{,}01$ không tần số nào bị nhân quá 5 lần.

### Chọn K

$K$ là nút vặn giữa hai cái hại: nhỏ thì khôi phục nhiều chi tiết nhưng để lọt nhiễu, lớn thì an toàn với nhiễu nhưng ảnh còn nhòe.

```snippet
wiener
```

```output
không nhiễu: K = 0.0001: 5.20, K = 0.001: 6.89, K = 0.01: 9.44, K = 0.1: 18.78
nhiễu σ = 2: K = 0.0001: 45.77, K = 0.001: 15.52, K = 0.01: 10.33, K = 0.1: 18.82
```

```figure
cols: 2
/images/xla/fig/c4-wr-w1e-4.png | K = 0,0001: nhiễu tràn vào
/images/xla/fig/c4-wr-w1e-2.png | K = 0,01: tốt nhất trong bốn giá trị
/images/xla/fig/c4-wr-w1e-1.png | K = 0,1: còn nhòe hơn ảnh thu được
/images/xla/fig/c4-wr-wfull.png | (4.70) với S_η/S_f thật
caption: Không nhiễu thì K càng nhỏ càng tốt. Có nhiễu thì K = 0,01 giảm sai số từ 14,89 xuống 10,33; K quá lớn còn tệ hơn không làm gì.
```

Ảnh cuối dùng (4.70) đúng nghĩa, với $S_\eta/S_f$ thật ở từng tần số. Chỉ làm được trong mô phỏng, vì ta giữ cả ảnh gốc và nhiễu:

```snippet
full_wiener
```

```output
K hằng tốt nhất (thử 10^-5 đến 1, bước 10^0,25): K = 0.01, RMSE 10.33
(4.70) với S_η/S_f thật ở từng tần số: RMSE 8.97
```

Chênh lệch 10,33 so với 8,97 là cái giá của việc không biết phổ ảnh gốc. Không có công thức cho $K$ tốt nhất; thực tế người ta thử vài giá trị và nhìn kết quả.

Thử trong mô phỏng. Mặc định là $k = 0{,}0025$, $\sigma = 2$, Wiener với $K = 0{,}01$: RMSE đúng 14,89 và 10,33 như trên. Tăng nhiễu thì $K$ tốt nhất cũng phải tăng. Chuyển sang lọc ngược để thấy kết quả sụp đổ ngay khi có một chút nhiễu, rồi kéo $\sigma$ về 0.

```sim
wiener
```

## Lọc bình phương tối thiểu có ràng buộc

Wiener cần phổ năng lượng của ảnh gốc và của nhiễu. Lọc **bình phương tối thiểu có ràng buộc** (constrained least squares) chỉ cần trung bình và độ lệch chuẩn của nhiễu (tr.146).

Sách viết lại (4.61) ở dạng ma trận (4.72):

$$
\mathbf{g} = \mathbf{H}\mathbf{f} + \boldsymbol{\eta}
$$

với $\mathbf{g}$ là ảnh $M \times N$ đọc lần lượt từng hàng thành một vectơ $MN$ phần tử, và $\mathbf{H}$ là ma trận $MN \times MN$ thực hiện phép tích chập. Giải trực tiếp thì không nổi:

```output
ảnh 512 x 512: vectơ 262144 phần tử, ma trận H có 6.87e+10 phần tử, 550 GB nếu mỗi số 8 byte
```

Ngoài cỡ, $\mathbf{H}$ còn rất nhạy với nhiễu (tr.147). Nên thay vì giải thẳng, ta chọn ảnh **mượt nhất** trong số các ảnh khớp với dữ liệu. Độ mượt đo bằng đạo hàm bậc hai (4.73):

$$
C = \sum_{x}\sum_{y} \big[\nabla^2 f(x, y)\big]^2
$$

và "khớp với dữ liệu" nghĩa là phần dư đúng bằng năng lượng nhiễu (4.74):

$$
\lVert \mathbf{g} - \mathbf{H}\hat{\mathbf{f}} \rVert^2 = \lVert \boldsymbol{\eta} \rVert^2
$$

Lời giải trong miền tần số (4.75):

$$
\hat F(u, v) = \Big[\frac{H^*(u, v)}{\lvert H(u, v) \rvert^2 + \gamma \lvert P(u, v) \rvert^2}\Big] G(u, v)
$$

với $P$ là biến đổi Fourier của mặt nạ Laplace (4.76), bù thêm các số 0 cho đủ $M \times N$. Đây là cửa sổ đạo hàm bậc hai mà chương 6 dùng để tìm cạnh (bài [Toán tử la bàn và Laplace](/#/lesson/xla-41)); ở đây nó làm thước đo độ gồ ghề:

```matrix
[p(x, y)]
0 -1 0
-1 4 -1
0 -1 0
caption: Tổng hệ số bằng 0: vùng phẳng cho 0, chỗ gồ ghề cho số lớn.
```

$\gamma$ được chỉnh cho đến khi (4.74) thỏa. Năng lượng nhiễu thì tính được chỉ từ trung bình $m$ và độ lệch chuẩn $\sigma$ của nhiễu: $\lVert \boldsymbol\eta \rVert^2 \approx MN(\sigma^2 + m^2)$.

```snippet
cls
```

```output
||η||² = 262144 (thực tế 263504); γ thỏa (4.74): 0.0118, RMSE 11.05
  γ = 0: RMSE 169240.17
  γ = 0.0001: RMSE 15.78
  γ = 0.001: RMSE 10.20
  γ = 0.01: RMSE 10.92
```

```figure
cols: 2
/images/xla/fig/c4-wr-P.png | Độ lớn của P(u, v), tâm ở giữa
/images/xla/fig/c4-wr-cls.png | Kết quả với γ thỏa (4.74)
caption: |P| nhỏ ở tâm và lớn ra ngoài, nên γ|P|² chỉ "phanh" các tần số cao, nơi nhiễu bị khuếch đại.
```

Với $\gamma = 0$, (4.75) thành đúng lọc ngược, như sách lưu ý (tr.147), và RMSE trùng con số 169240,17. $\gamma$ chọn theo ràng buộc cho 11,05, không phải tốt nhất (thử tay $\gamma = 0{,}001$ được 10,20), nhưng nó có một ưu điểm lớn: tìm được mà **không cần ảnh gốc**, chỉ cần biết nhiễu. Trong khi đó, $K$ tốt nhất của Wiener ở trên được chọn bằng cách so với ảnh gốc, việc không làm được ngoài đời.

> [!book] Đối chiếu giáo trình
> Ba chỗ ở tr.147 nên đọc lại cho đúng:
>
> - Vế trái của (4.75) in là $F(x, y)$. Đây là ước lượng trong miền tần số, phải là $\hat F(u, v)$.
> - Câu sau (4.76) nói bù 0 cho $p(x, y)$ "để thu được $P(x, y)$"; biến đổi Fourier phải là $P(u, v)$.
> - Trong (4.73), cả hai tổng đều chạy tới $M - 1$. Với ảnh $M \times N$, tổng theo $y$ chạy tới $N - 1$; hai cách viết chỉ trùng nhau khi ảnh vuông.

## Tự kiểm tra

**Bài 1.** Tại một tần số có $H = 0{,}2$, $F = 50$, $N = 3$. Tính giá trị khôi phục bằng lọc ngược và bằng Wiener với $K = 0{,}04$.

> [!hint] Gợi ý
> Tính $G = HF + N$ trước. Hệ số Wiener là $H/(H^2 + K)$.

> [!solution] Lời giải
> $G = 0{,}2 \cdot 50 + 3 = 13$. Lọc ngược: $13/0{,}2 = 65$, sai 15. Wiener: hệ số $0{,}2/(0{,}04 + 0{,}04) = 2{,}5$, nên $\hat F = 32{,}5$, sai 17,5.
>
> Ở tần số này Wiener sai nhiều hơn: tại $H = \sqrt{K}$ nó chỉ giữ một nửa so với lọc ngược. Wiener tối ưu theo trung bình trên mọi tần số, không phải ở từng tần số riêng lẻ; ở các tần số có $H$ nhỏ hơn, nó tránh được những sai số lớn hơn nhiều.
>
> ```snippet
> exercise
> ```
>
> ```output
> bài 1: G = 13, lọc ngược 65, Wiener K = 0,04: 32.5
> bài 2: H/(H² + 0,04) lớn nhất bằng 2.5000 tại H = 0.200
> bài 3: H = 120/500 = 0.24
> bài 4: H[fa] = [0.0, 1.5, 4.5, 6.0, 4.5, 1.5, 0.0, 0.0]
> ```

**Bài 2.** Chứng minh hệ số nhân của Wiener $W(H) = H/(H^2 + K)$ với $H > 0$ lớn nhất tại $H = \sqrt{K}$, và giá trị lớn nhất là $1/(2\sqrt{K})$.

> [!solution] Lời giải
> $W'(H) = (K - H^2)/(H^2 + K)^2$, bằng 0 khi $H = \sqrt{K}$, dương trước và âm sau đó. Thay vào: $W = \sqrt{K}/(2K) = 1/(2\sqrt{K})$. Với $K = 0{,}04$ được 2,5 tại $H = 0{,}2$, khớp dòng "bài 2" ở trên.

**Bài 3.** Chụp một xung sáng cường độ $A = 500$ bằng máy ảnh bị lệch nét. Tại một tần số, phổ ảnh thu được là $G = 120$. Ước lượng $H$ tại tần số đó.

> [!solution] Lời giải
> Theo (4.65), $H = G/A = 120/500 = 0{,}24$.

**Bài 4.** Với phép làm nhòe $0{,}25;\ 0{,}5;\ 0{,}25$ của dãy 8 điểm, tính ảnh của $f_a = (0, 0, 6, 6, 6, 0, 0, 0)$ bằng cách viết $f_a$ thành tổng ba xung, không tính trực tiếp.

> [!hint] Gợi ý
> Ảnh của một xung cao 6 tại vị trí $i$ là $1{,}5;\ 3;\ 1{,}5$ đặt quanh $i$ (bất biến vị trí). Cộng ba ảnh lại (cộng tính).

> [!solution] Lời giải
> Ba xung tại vị trí 2, 3, 4 cho ba ảnh $(0; 1{,}5; 3; 1{,}5; 0; \ldots)$ dời nhau mỗi lần một bước. Cộng lại: $0;\ 1{,}5;\ 4{,}5;\ 6;\ 4{,}5;\ 1{,}5;\ 0;\ 0$, khớp dòng "bài 4". Đây chính là lý do biết ảnh của một xung là biết toàn bộ phép suy giảm.

**Bài 5 (hỏi đáp miệng).** Vì sao lọc ngược khôi phục hoàn hảo ảnh không nhiễu, nhưng hỏng hoàn toàn khi chỉ thêm nhiễu $\sigma = 2$?

> [!solution] Lời giải
> Theo (4.68), sai số là $N/H$. Không nhiễu thì $N = 0$. Có nhiễu thì ở các tần số $H$ rất nhỏ (60,28% số tần số có $H < 0{,}01$), $N$ bị nhân lên hàng trăm, hàng nghìn lần. Năng lượng nhiễu đó áp đảo cả ảnh.

**Bài 6 (hỏi đáp miệng).** Lọc Wiener (4.71) và lọc bình phương tối thiểu có ràng buộc (4.75) giống và khác nhau ở đâu?

> [!solution] Lời giải
> Giống: cả hai đều là "lọc ngược có phanh", thêm một số hạng vào mẫu để không chia cho số gần 0, và cả hai thành lọc ngược khi số hạng đó bằng 0 ($K = 0$ hay $\gamma = 0$). Khác: Wiener phanh đều mọi tần số bằng hằng $K$, chọn bằng thử; lọc có ràng buộc phanh theo $\gamma \lvert P \rvert^2$, mạnh dần ở tần số cao, và $\gamma$ tìm được từ ràng buộc (4.74) chỉ với trung bình và phương sai của nhiễu.

> [!sources]
> - Lê Thanh Hà, Giáo trình Xử lý ảnh: mục 4.2.4, tr.140-147; công thức (4.56)-(4.76); Hình 4.41-4.42.
> - R. E. Hufnagel, N. R. Stanley (1964), mô hình nhiễu động khí quyển, theo trích dẫn của giáo trình tr.143.
> - NumPy, `numpy.fft`.
> - Ảnh camera: Lav Varshney, CC0 (xem `public/images/xla/samples/LICENSES.md`).
