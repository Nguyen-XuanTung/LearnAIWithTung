---
id: xla-02
title: Biến đổi điểm ảnh
format: lecture
---

Ảnh chụp trong phòng tối thường bị chìm: mọi chi tiết dồn vào vài chục mức xám đầu tiên. Ảnh chụp qua kính mờ thì ngược lại, các mức xám co cụm ở giữa, trông bạc thếch. Cả hai trường hợp đều chữa được bằng một việc rất đơn giản: đổi mỗi mức xám thành một mức xám khác theo một quy tắc cố định.

Quy tắc đó là một hàm $s = T(f)$: mức vào $f$, mức ra $s$. Điểm ảnh nào có giá trị 40 cũng thành cùng một giá trị mới, bất kể nó nằm ở đâu và hàng xóm của nó là gì. Vì chỉ nhìn đúng một điểm nên các phép này gọi là **biến đổi điểm ảnh** (*point operations*). Chúng nhanh nhất trong mọi phép xử lý ảnh: với ảnh 8 bit chỉ cần tính trước một bảng 256 giá trị rồi tra bảng.

Giáo trình đặt các phép này trong mục biến đổi phi tuyến dùng cửa sổ (3.11, tr.65): kết quả tại một điểm là hàm của chín điểm trong cửa sổ 3 × 3. Ảnh âm tính và luật số mũ là trường hợp đặc biệt, hàm chỉ dùng điểm ở tâm. Phóng đại tương phản và tách ngưỡng nằm ở chương 4 (tr.107-110), nhưng cùng bản chất nên được gộp vào bài này.

Để mọi con số dưới đây dễ kiểm tra, ta dùng ảnh 8 bit, $L = 256$ mức, giá trị từ 0 đến 255, và ma trận nhỏ

$$
A = \begin{bmatrix} 10 & 60 & 120\\ 30 & 200 & 250\\ 90 & 140 & 180 \end{bmatrix}
$$

## Ảnh âm tính

Đảo sáng thành tối và tối thành sáng:

$$
s = (L - 1) - f
$$

Với $L - 1 = 255$, điểm 10 thành 245, điểm 200 thành 55:

```output
[[245 195 135]
 [225  55   5]
 [165 115  75]]
```

Đường cong là một đoạn thẳng đi xuống. Ảnh âm tính không thêm thông tin nào, nhưng giúp mắt nhìn ra chi tiết sáng nhỏ nằm lọt trong một vùng tối rộng (tr.66); phim X-quang là ví dụ quen thuộc. Giáo trình cũng nhắc tới phim âm bản của máy ảnh cũ, chính là một ảnh âm tính được tạo ra bằng hóa chất.

> [!book] Đối chiếu giáo trình
> Công thức (3.12) ở tr.65 viết $s = L - f$, với $L$ được giải thích là "giá trị mức xám tối đa trong bức ảnh". Nếu hiểu $L$ là giá trị tối đa (255) thì công thức trùng với $s = 255 - f$ ở trên. Nếu hiểu $L$ là số mức (256) như các chương khác thì điểm đen 0 sẽ thành 256, vượt khoảng lưu trữ. Khi làm bài, hãy ghi rõ bạn dùng giá trị tối đa là bao nhiêu.

## Luật số mũ

Công thức (3.13) ở tr.66:

$$
s = c \cdot f^{\gamma}
$$

với $c$ và $\gamma$ (gamma) là các hằng số dương. Hằng số $c$ chỉ để kéo kết quả về đúng khoảng. Muốn 0 vẫn là 0 và 255 vẫn là 255 thì chọn $c = 255^{1-\gamma}$, khi đó công thức tương đương với $s = 255 \cdot (f/255)^{\gamma}$: chuẩn hóa về $[0, 1]$, lũy thừa, rồi nhân trở lại.

Mấu chốt nằm ở $\gamma$. Một số trong $[0, 1]$ lũy thừa với số mũ nhỏ hơn 1 thì lớn lên, ví dụ $0{,}25^{0{,}4} \approx 0{,}57$. Lũy thừa với số mũ lớn hơn 1 thì nhỏ đi. Vì vậy:

- $\gamma < 1$: đường cong vồng lên trên đường chéo, vùng tối được kéo sáng mạnh. Dùng cho ảnh thiếu sáng.
- $\gamma > 1$: đường cong võng xuống, vùng sáng được trải rộng, ảnh tối đi. Dùng cho ảnh cháy sáng.
- $\gamma = 1$: không đổi gì.

Tính tay cho $f = 64$ với $\gamma = 0{,}4$: $64/255 \approx 0{,}251$, lũy thừa 0,4 được khoảng $0{,}575$, nhân 255 ra $146{,}69$. Bảng đầy đủ:

```output
  gamma = 0.4:    0.00  111.17  146.69  193.56  227.64  255.00
  gamma = 1.0:    0.00   32.00   64.00  128.00  192.00  255.00
  gamma = 2.5:    0.00    1.42    8.05   45.52  125.44  255.00
```

Hàng đầu là các mức vào 0, 32, 64, 128, 192, 255. Với $\gamma = 0{,}4$, khoảng tối $[0, 64]$ được trải ra thành $[0, 147]$, chiếm hơn nửa thang xám. Cái giá phải trả là khoảng sáng $[192, 255]$ bị nén lại còn $[228, 255]$.

Luật số mũ không chỉ là một công cụ chỉnh ảnh, nó có sẵn trong thiết bị. Màn hình CRT cũ phát sáng theo điện áp với số mũ khoảng 2,5 (tr.67), nên ảnh hiện lên tối hơn ảnh gốc. Cách chữa là biến đổi trước với $\gamma = 1/2{,}5 = 0{,}4$. Hai lũy thừa triệt tiêu nhau vì $(f^{0{,}4})^{2{,}5} = f$:

```output
  CRT gamma 2.5 sau khi bù 0.4: 64 -> 64.00
```

Đó là nguồn gốc của khái niệm *gamma correction* mà bạn gặp trong cài đặt màn hình và máy ảnh.

## Phóng đại tương phản

Ảnh tương phản thấp dùng rất ít mức xám, ví dụ chỉ từ 96 đến 160. Phóng đại tương phản (*contrast stretching*) kéo dãn khoảng đó ra. Giáo trình dùng một hàm gấp khúc qua hai điểm điều khiển $(r_1, s_1)$ và $(r_2, s_2)$ (4.13, tr.107):

$$
s = \begin{cases}
s_1 f / r_1 & f \le r_1\\[2pt]
\dfrac{f - r_1}{r_2 - r_1}(s_2 - s_1) + s_1 & r_1 < f \le r_2\\[8pt]
\dfrac{f - r_2}{L - r_2}(L - s_2) + s_2 & r_2 < f
\end{cases}
$$

Đọc từng dòng: đoạn thứ nhất nối $(0, 0)$ với $(r_1, s_1)$, đoạn giữa nối $(r_1, s_1)$ với $(r_2, s_2)$, đoạn cuối nối $(r_2, s_2)$ với $(L, L)$. Đoạn nào dốc hơn đường chéo thì khoảng mức xám đó được trải rộng, tức tương phản tăng. Đoạn nào thoải hơn thì bị nén lại.

Hai trường hợp đặc biệt (tr.107-108):

- $r_1 = s_1$ và $r_2 = s_2$: ba đoạn nằm trên đường chéo, ảnh không đổi.
- $(r_1, s_1) = (r_{min}, 0)$ và $(r_2, s_2) = (r_{max}, L-1)$, trong đó $r_{min}, r_{max}$ là mức nhỏ nhất và lớn nhất trong ảnh: toàn bộ khoảng mức xám đang dùng được trải ra hết $[0, 255]$.

**Tính tay.** Ảnh có mức xám trong $[80, 160]$. Chọn $(r_1, s_1) = (80, 0)$, $(r_2, s_2) = (160, 255)$. Điểm $f = 120$ nằm ở đoạn giữa:

$$
s = \frac{120 - 80}{160 - 80} \cdot (255 - 0) + 0 = \frac{40}{80} \cdot 255 = 127{,}5 \approx 128
$$

Năm mức 80, 100, 120, 140, 160 trở thành:

```output
  (80, 0), (160, 255): [0, 64, 128, 191, 255]
```

Khoảng cách giữa hai mức kề nhau tăng từ 20 lên khoảng 64. Chi tiết trước kia chỉ chênh nhau 20 mức xám giờ chênh nhau hơn ba lần, dễ thấy hơn nhiều.

**Ví dụ thứ hai** với $(r_1, s_1) = (100, 30)$ và $(r_2, s_2) = (150, 220)$, tính cho bốn mức 50, 120, 200, 255:

```output
  (100, 30), (150, 220): 15.00 106.00 236.98 255.66 -> [15, 106, 237, 255]
```

Ví dụ $f = 200$ thuộc đoạn cuối: $\frac{200 - 150}{256 - 150}(256 - 220) + 220 = \frac{50}{106} \cdot 36 + 220 \approx 236{,}98$.

> [!book] Đối chiếu giáo trình
> Đoạn cuối của (4.13) dùng $L$ chứ không dùng $L - 1$. Với $L = 256$, mức vào lớn nhất 255 cho ra $255{,}66$ trong ví dụ trên, làm tròn thành 256, vượt khoảng 8 bit; bài này kẹp lại về 255. Một số tài liệu dùng $L - 1$ ở đó và không gặp vấn đề này. Nếu bài kiểm tra có điểm ở đoạn cuối, hãy hỏi giảng viên dùng $L$ hay $L - 1$.

## Tách ngưỡng

Đẩy hai điểm điều khiển về sát nhau, $r_1 = r_2 = T$, $s_1 = 0$, $s_2 = L - 1$, đoạn giữa trở thành dựng đứng (tr.107). Hàm chỉ còn hai giá trị:

$$
s = \begin{cases} L - 1 & f > T\\ 0 & f \le T \end{cases}
$$

Kết quả là **ảnh nhị phân** (*binary image*): điểm nào sáng hơn ngưỡng thành trắng, còn lại thành đen. Với ma trận $A$ và $T = 128$:

```output
[[  0   0   0]
 [  0 255 255]
 [  0 255 255]]
```

Tách ngưỡng là cách đơn giản nhất để tách vật khỏi nền, ví dụ chữ đen trên giấy trắng. Chọn ngưỡng bao nhiêu là chủ đề của bài Phân vùng ảnh.

Một biến thể là **cắt lát mức xám** (*intensity slicing*, tr.109-110): chỉ làm nổi một khoảng $(A, B)$ quan tâm. Có hai cách. Cách thứ nhất (4.14) cho điểm trong khoảng thành sáng, mọi điểm khác thành tối, ra ảnh nhị phân. Cách thứ hai (4.15) làm sáng điểm trong khoảng nhưng giữ nguyên các điểm khác, nên vẫn nhìn được bối cảnh xung quanh. Với $A = 100$, $B = 210$ và giữ nền:

```output
[[ 10  60 255]
 [ 30 255 250]
 [ 90 255 255]]
```

Điểm 250 không đổi vì nằm ngoài khoảng, dù rất sáng.

> [!book] Đối chiếu giáo trình
> (4.14) và (4.15) ở tr.110 ghi giá trị trong khoảng là 1. Với (4.14) ra ảnh nhị phân thì 1 nghĩa là điểm trắng. Với (4.15), các điểm ngoài khoảng giữ mức xám gốc từ 0 đến 255, nên số 1 ở đây phải hiểu là "một mức sáng cố định" như mô tả trong Hình 4.18, không phải mức xám 1 gần như đen. Bài này dùng 255.

## Thử trên ảnh thật

Chọn phép biến đổi và kéo các thanh trượt. Vài điều nên thử:

1. "Ảnh tối" với luật số mũ: so sánh $\gamma = 0{,}4$ và $\gamma = 0{,}6$. Ảnh tối có mức xám trung bình 38,8; sau biến đổi lần lượt là 112,5 và 77,5.
2. "Tương phản thấp" với phóng đại tương phản: bấm nút trải hết khoảng để kéo $[96, 160]$ ra $[0, 255]$.
3. Ảnh gốc với tách ngưỡng: ở $T = 128$, người quay phim hiện thành một hình đen gần như liền khối trên nền trắng, chỉ lác đác vài đốm đen trên bãi cỏ. Kéo $T$ lên xuống để xem hình đó vỡ ra hay dính vào nền.

```sim
point-transform op=gamma
```

Một điều cần nhớ: biến đổi điểm ảnh không tạo ra chi tiết mới. Nếu hai điểm ảnh có cùng mức xám thì sau biến đổi chúng vẫn bằng nhau. Nó chỉ trải các mức sẵn có ra cho mắt dễ phân biệt, hoặc gộp chúng lại. Đó cũng là ý tưởng của cân bằng lược đồ xám, nơi đường cong được tính tự động từ chính ảnh (xem bài Lược đồ xám và cân bằng lược đồ xám).

## Tự làm trên giấy

Các đáp án được kiểm tra bằng file ví dụ của bài.

**Bài 1.** Tính ảnh âm tính và ảnh sau luật số mũ $\gamma = 0{,}4$ (với $c = 255^{0{,}6}$, làm tròn) cho hàng thứ hai của $A$: 30, 200, 250.

> [!solution] Lời giải
> Âm tính: $255 - 30 = 225$, $255 - 200 = 55$, $255 - 250 = 5$.
>
> Luật số mũ: $255 \cdot (30/255)^{0{,}4} \approx 108$, $255 \cdot (200/255)^{0{,}4} \approx 231$, $255 \cdot (250/255)^{0{,}4} \approx 253$. Điểm tối 30 tăng 78 mức, điểm sáng 250 chỉ tăng 3 mức.

**Bài 2.** Ảnh có mức xám trong $[50, 150]$. Viết hàm phóng đại tương phản trải khoảng này ra $[0, 255]$ và tính kết quả cho $f = 75$ và $f = 150$.

> [!solution] Lời giải
> Chọn $(r_1, s_1) = (50, 0)$ và $(r_2, s_2) = (150, 255)$. Cả hai điểm thuộc đoạn giữa: $s = (f - 50)/100 \cdot 255$. Với $f = 75$: $25/100 \cdot 255 = 63{,}75 \approx 64$. Với $f = 150$: $255$.

**Bài 3.** Một ảnh chụp ngược sáng có bầu trời gần như trắng (230 đến 255) che mất mây. Nên dùng $\gamma$ lớn hơn hay nhỏ hơn 1? Vì sao?

> [!solution] Lời giải
> $\gamma > 1$. Khi đó đường cong võng xuống và dốc nhất ở gần 255, nên khoảng sáng $[230, 255]$ được trải rộng ra. Ví dụ với $\gamma = 2{,}5$, mức 192 xuống còn khoảng 125 trong khi 255 giữ nguyên, khoảng cách giữa hai mức đó tăng từ 63 lên 130.

**Bài 4.** Tách ngưỡng ma trận $A$ với $T = 100$.

> [!solution] Lời giải
> Các điểm lớn hơn 100 là 120, 200, 250, 140, 180 thành 255, các điểm còn lại thành 0:
> $\begin{bmatrix} 0 & 0 & 255\\ 0 & 255 & 255\\ 0 & 255 & 255 \end{bmatrix}$.
