---
id: xla-08
title: Lọc trong miền tần số
format: lecture
---

Bài Biến đổi Fourier rời rạc cho thấy năng lượng của một ảnh tự nhiên dồn gần hết vào các tần số thấp quanh tâm phổ, còn cạnh, chi tiết nhỏ và nhiễu hạt nằm ở tần số cao. Từ đó suy ra một cách lọc ảnh rất trực tiếp: **chọn tần số nào giữ, tần số nào bỏ**.

- Giữ tần số thấp, bỏ tần số cao: ảnh mờ đi, nhiễu hạt giảm. Đó là lọc **thông thấp** (*lowpass*).
- Giữ tần số cao, bỏ tần số thấp: vùng phẳng biến mất, chỉ còn cạnh. Đó là lọc **thông cao** (*highpass*).
- Bỏ một dải tần số hẹp: xóa được nhiễu lặp lại đều đặn mà gần như không động tới ảnh. Đó là lọc **chặn dải** (*bandreject*).

Cách làm luôn gồm ba bước như giáo trình nêu ở tr.81: biến đổi Fourier ảnh, nhân $F(u, v)$ với một **hàm chuyển** (*transfer function*) $H(u, v)$, rồi biến đổi ngược và lấy phần thực:

$$
g(x, y) = \mathcal{F}^{-1}\{ H(u, v)\, F(u, v) \}
$$

$H$ là một bảng số cùng kích thước với ảnh, mỗi số nói tần số đó được giữ lại bao nhiêu phần: 1 là giữ nguyên, 0 là bỏ hẳn, 0,5 là giữ một nửa. Theo định lý tích chập, nhân với $H$ trong miền tần số tương đương với trượt một cửa sổ $h(x, y)$ trên ảnh, trong đó $h$ là biến đổi ngược của $H$. Hai cách cho cùng kết quả; lọc trong miền tần số chỉ giúp ta **thiết kế** bộ lọc dễ hơn, vì ta nói thẳng được mình muốn giữ tần số nào.

## Khoảng cách tới tâm phổ

Các bộ lọc trong bài này đối xứng tròn: $H$ chỉ phụ thuộc vào khoảng cách từ điểm $(u, v)$ tới tâm phổ đã dời tâm (4.6, tr.99):

$$
D(u, v) = \sqrt{(u - M/2)^2 + (v - N/2)^2}
$$

$D$ càng lớn, tần số càng cao, không kể hướng. Mỗi bộ lọc có một **tần số cắt** $D_0$, là ranh giới giữa vùng giữ và vùng bỏ.

## Ba bộ lọc thông thấp

**Lý tưởng** (4.5, tr.98): giữ nguyên mọi tần số trong hình tròn bán kính $D_0$, bỏ hẳn mọi tần số bên ngoài.

$$
H(u, v) = \begin{cases} 1 & D(u, v) \le D_0\\ 0 & D(u, v) > D_0 \end{cases}
$$

**Butterworth bậc $n$** (4.10, tr.103): chuyển từ 1 xuống 0 một cách mềm mại, bậc càng cao thì càng dốc.

$$
H(u, v) = \frac{1}{1 + [D(u, v)/D_0]^{2n}}
$$

**Gaussian** (4.12, tr.105): hình chuông, đặt $\sigma = D_0$.

$$
H(u, v) = e^{-D^2(u, v) / 2D_0^2}
$$

Tính tay vài giá trị với $D_0 = 30$ để thấy ba hình dạng khác nhau thế nào. Tại $D = D_0 = 30$, Butterworth cho $1/(1 + 1) = 0{,}5$ với mọi bậc, Gaussian cho $e^{-1/2} \approx 0{,}607$. Tại $D = 60$, Butterworth bậc 2 cho $1/(1 + 2^4) = 1/17 \approx 0{,}059$, Gaussian cho $e^{-2} \approx 0{,}135$:

```output
  D           :      0     15     30     60     90
  Lý tưởng    :  1.000  1.000  1.000  0.000  0.000
  Butterworth 1:  1.000  0.800  0.500  0.200  0.100
  Butterworth 2:  1.000  0.941  0.500  0.059  0.012
  Butterworth 5:  1.000  0.999  0.500  0.001  0.000
  Gaussian    :  1.000  0.882  0.607  0.135  0.011
```

Butterworth bậc 5 đã gần như một bậc thang, tức gần với bộ lọc lý tưởng. Giáo trình nhận xét khi $n$ tiến ra vô cùng thì Butterworth trở thành lọc lý tưởng (tr.105).

### Tính tay trên tín hiệu bốn mẫu

Lấy lại $f = [1, 3, 5, 3]$ với $F = [12, -4, 0, -4]$ từ bài trước. Dùng Butterworth bậc 1, $D_0 = 1$, với khoảng cách $D(u) = \min(u, 4 - u)$:

- $u = 0$: $D = 0$, $H = 1$.
- $u = 1$ và $u = 3$: $D = 1$, $H = 1/(1 + 1) = 0{,}5$.
- $u = 2$: $D = 2$, $H = 1/(1 + 4) = 0{,}2$.

Nhân từng cặp: $G = [12, -2, 0, -2]$. Biến đổi ngược như bài trước: giá trị trung bình vẫn là 3, sóng $\cos$ có biên độ giảm từ 2 xuống 1, nên $g(x) = 3 - \cos(2\pi x/4)$:

```output
  g = [2.0, 3.0, 4.0, 3.0]
```

Tín hiệu bớt nhấp nhô đúng một nửa. Đó là làm mờ, nhìn từ phía tần số.

### Chọn tần số cắt bằng tỷ lệ năng lượng

Giáo trình gợi ý chọn $D_0$ sao cho hình tròn bán kính đó chứa $\alpha$ phần trăm tổng năng lượng (4.7)-(4.8), tr.99, với năng lượng là $P = \lvert F \rvert^2$:

$$
\alpha = 100 \cdot \frac{\sum_{D(u,v) \le D_0} P(u, v)}{\sum_{u,v} P(u, v)}
$$

Trên ảnh người quay phim:

```output
  D0 =  10: alpha = 97.13%
  D0 =  30: alpha = 98.75%
  D0 =  60: alpha = 99.52%
  D0 = 100: alpha = 99.90%
```

Chỉ trong bán kính 10 đã có hơn 97% năng lượng, nhưng ảnh lọc với $D_0 = 10$ mờ tới mức khó nhận ra người. Phần năng lượng nhỏ bé ở ngoài lại là phần mắt cần để thấy chi tiết.

## Bóng mờ của bộ lọc lý tưởng

Thử bộ lọc lý tưởng trong mô phỏng với $D_0$ khoảng 20 đến 30. Ảnh không chỉ mờ mà còn có các **vân gợn** chạy song song với mỗi cạnh, như bóng ma của cạnh. Giáo trình gọi đó là bóng mờ (*ringing*, tr.101).

Nguyên nhân nằm ở định lý tích chập. Bộ lọc lý tưởng cắt phổ đột ngột tại $D_0$, nên cửa sổ $h(x, y)$ tương ứng trong miền điểm ảnh có một đỉnh ở giữa và các vòng tròn đồng tâm xen kẽ dương âm xung quanh (Hình 4.11, tr.102). Trượt cửa sổ đó qua một cạnh, các vòng tròn in thành vân gợn. Butterworth và Gaussian chuyển mềm hơn nên vòng tròn yếu đi hoặc biến mất.

Đo trên một ảnh bậc thang chỉ có hai mức 0 và 200, lọc với $D_0 = 20$:

```output
  Lý tưởng        : lớn nhất 218.16, nhỏ nhất -18.16
  Butterworth n=2 : lớn nhất 206.71, nhỏ nhất  -6.71
  Butterworth n=5 : lớn nhất 215.09, nhỏ nhất -15.09
  Gaussian        : lớn nhất 200.00, nhỏ nhất  -0.00
```

Giá trị vọt lên trên 200 và xuống dưới 0 chính là vân gợn. Lọc lý tưởng vọt khoảng 18 mức mỗi phía, Butterworth bậc 2 còn khoảng 7, bậc 5 lại tăng lên 15 vì đã gần lý tưởng. Gaussian không vọt chút nào: biến đổi ngược của một hàm Gaussian vẫn là một Gaussian không âm (tr.107), nên ảnh ra luôn là trung bình có trọng số dương của ảnh vào. Giáo trình kết luận Butterworth bậc 2 là thỏa hiệp tốt giữa độ dốc và bóng mờ (tr.105), còn Gaussian được ưa dùng ở những nơi không chấp nhận được vân giả, ví dụ ảnh y tế.

So với ảnh gốc, cùng $D_0 = 30$:

```output
  Lý tưởng        : RMSE so với ảnh gốc 16.57
  Butterworth n=2 : RMSE so với ảnh gốc 14.72
  Gaussian        : RMSE so với ảnh gốc 13.40
```

## Lọc thông cao

Bộ lọc thông cao là phần bù của thông thấp (6.31, tr.189):

$$
H_{HP}(u, v) = 1 - H_{LP}(u, v)
$$

Từ đó có ba dạng tương ứng: thông cao lý tưởng (6.32) cho 0 trong hình tròn và 1 bên ngoài, Butterworth (6.33) là $1/(1 + [D_0/D]^{2n})$, và Gaussian $1 - e^{-D^2/2D_0^2}$ (6.34). Vì $H_{HP}(0, 0) = 0$, thành phần một chiều bị xóa, nên ảnh ra có trung bình bằng 0, có cả giá trị âm lẫn dương:

```output
  Trung bình ảnh ra 0.0000, khoảng [-94.7, 126.9]
```

Vùng phẳng thành 0, chỉ còn lại cạnh và vân cỏ. Đây là cách tách cạnh trong miền tần số mà giáo trình trình bày ở mục 6.1.5; cách tách cạnh bằng cửa sổ đạo hàm nằm trong bài Tách cạnh. Thông cao lý tưởng cũng có bóng mờ như thông thấp lý tưởng (tr.190).

## Xóa nhiễu tuần hoàn bằng lọc chặn dải

Có loại nhiễu lặp lại đều như các sọc mảnh, thường do nhiễu điện khi thu ảnh. Trong miền điểm ảnh nó trải khắp ảnh nên rất khó lọc, nhưng trong miền tần số nó chỉ là **hai chấm sáng** đối xứng qua tâm. Bộ lọc chặn dải lý tưởng (4.48, tr.137) bỏ một vành khuyên bán kính $D_0$, độ rộng $W$:

$$
H(u, v) = \begin{cases} 0 & D_0 - W/2 \le D(u, v) \le D_0 + W/2\\ 1 & \text{ngược lại} \end{cases}
$$

Giáo trình cũng cho dạng Butterworth (4.49) và Gaussian (4.50). Cộng vào ảnh nhiễu $40\cos(2\pi(36x + 48y)/256)$: hai chấm nằm ở khoảng cách $\sqrt{36^2 + 48^2} = 60$ từ tâm. Đặt vành khuyên đúng chỗ đó:

```output
  RMSE ảnh nhiễu: 28.28
  Chặn dải D0 = 60, W = 6: RMSE 4.83
  Thông thấp Gaussian D0 = 30: RMSE 13.95
```

Sai số giảm từ 28,28 xuống 4,83. Lọc thông thấp cũng xóa được sọc nhiễu nhưng làm mờ cả ảnh, nên sai số còn gần gấp ba. Phần sai số còn lại của lọc chặn dải đến từ các tần số thật của ảnh nằm trên vành khuyên, bị xóa theo. Muốn đặt bộ lọc đúng chỗ, hãy nhìn vào phổ: chấm nhiễu nổi bật rất rõ.

```sim
freq-filter band=lowpass
```

Vài điều nên thử:

1. Thông thấp lý tưởng, kéo $D_0$ từ 10 lên 60, để ý vân gợn quanh vai người và chân máy. Rồi đổi sang Gaussian cùng $D_0$.
2. Butterworth, giữ $D_0 = 30$ và tăng bậc $n$ từ 1 lên 10: vân gợn xuất hiện dần.
3. Chặn dải, kéo $D_0$ lệch khỏi 60 vài đơn vị: sọc nhiễu quay lại ngay.

## Tự làm trên giấy

Các đáp án được kiểm tra bằng numpy.fft trong file ví dụ của bài.

**Bài 1.** Tính giá trị của bộ lọc thông thấp Butterworth bậc 2 và Gaussian, cùng $D_0 = 30$, tại $D = 15$.

> [!solution] Lời giải
> Butterworth: $D/D_0 = 0{,}5$, lũy thừa $2n = 4$ được $0{,}0625$, nên $H = 1/1{,}0625 \approx 0{,}941$.
>
> Gaussian: $D^2/2D_0^2 = 225/1800 = 0{,}125$, nên $H = e^{-0{,}125} \approx 0{,}882$.

**Bài 2.** Bộ lọc thông cao Gaussian với $D_0 = 30$ cho giá trị bao nhiêu tại $D = 30$ và $D = 60$?

> [!solution] Lời giải
> $H_{HP} = 1 - H_{LP}$. Tại $D = 30$: $1 - 0{,}607 = 0{,}393$. Tại $D = 60$: $1 - 0{,}135 = 0{,}865$. Tần số càng cao càng được giữ nhiều.

**Bài 3.** Tín hiệu $f = [1, 3, 5, 3]$, $F = [12, -4, 0, -4]$. Lọc với thông thấp lý tưởng $D_0 = 0$ (chỉ giữ $u = 0$). Kết quả là gì? Lọc với thông cao lý tưởng $D_0 = 0$ thì sao?

> [!solution] Lời giải
> Thông thấp chỉ giữ $F(0) = 12$, biến đổi ngược được $12/4 = 3$ ở mọi mẫu: $[3, 3, 3, 3]$, tức giá trị trung bình.
>
> Thông cao bỏ $F(0)$, giữ phần còn lại, nên kết quả là $f$ trừ trung bình: $[-2, 0, 2, 0]$. Cộng hai kết quả lại được đúng $f$, vì $H_{LP} + H_{HP} = 1$.

**Bài 4.** Ảnh 512 × 512 bị nhiễu sọc mà trên phổ (đã dời tâm) có hai chấm ở $(256 \pm 30, 256 \pm 40)$. Chọn $D_0$ cho bộ lọc chặn dải.

> [!solution] Lời giải
> Khoảng cách từ chấm tới tâm là $\sqrt{30^2 + 40^2} = 50$, nên đặt $D_0 = 50$ với $W$ nhỏ, vài đơn vị. $W$ càng lớn càng chắc xóa hết nhiễu nhưng càng mất nhiều tần số thật của ảnh.
