---
id: xla-34
title: CMY và CMYK
format: lecture
---

Màn hình phát ra ánh sáng nên nó cộng ba màu đỏ, lục, lam. Tờ giấy in thì không phát sáng: nó chỉ phản xạ lại ánh sáng chiếu vào, và mực in hút bớt một phần ánh sáng đó. Bài [Màu sắc và mô hình RGB](/#/lesson/xla-33) đã cho thấy trộn mực là phép trừ, với ba màu cơ bản lục lam (*Cyan*), đỏ tươi (*Magenta*) và vàng (*Yellow*). Mục 5.2.2 (tr.155) biến điều đó thành mô hình màu CMY, rồi thêm mực đen để được CMYK.

```figure
cols: 4
/images/xla/fig/c5-cmy-rgb.png | Ảnh gốc
/images/xla/fig/c5-cmyk-c.png | Bản C
/images/xla/fig/c5-cmyk-m.png | Bản M
/images/xla/fig/c5-cmyk-y.png | Bản Y
caption: Một ảnh được tách thành các bản in, mỗi bản tô bằng màu mực của nó trên nền giấy trắng: chỗ đậm là chỗ phủ nhiều mực. Bản C gần như trắng trơn; lý do nằm ở mục mực đen bên dưới.
```

## Từ RGB sang CMY

Một bề mặt phủ mực lục lam, dưới ánh sáng trắng, không phản xạ đỏ: lớp mực đã hút hết đỏ, chỉ trả lại lục và lam (tr.155). Vậy lượng mực lục lam cần dùng chính là lượng đỏ ta muốn **bớt đi**. Với các giá trị chuẩn hóa về $[0, 1]$, công thức (5.1):

$$
\begin{bmatrix} C\\ M\\ Y \end{bmatrix} = \begin{bmatrix} 1\\ 1\\ 1 \end{bmatrix} - \begin{bmatrix} R\\ G\\ B \end{bmatrix}
$$

Đọc từng dòng: $C = 1 - R$ là lượng đỏ bị hút, $M = 1 - G$ là lượng lục bị hút, $Y = 1 - B$ là lượng lam bị hút. Đổi ngược lại cũng chỉ là lấy 1 trừ đi.

**Tính tay** với màu cam $(R, G, B) = (0{,}8;\ 0{,}4;\ 0{,}2)$: $C = 0{,}2$, $M = 0{,}6$, $Y = 0{,}8$. Màu cam có nhiều đỏ nên cần rất ít mực lục lam; có ít lam nên cần nhiều mực vàng.

```snippet
cmy
```

```output
cam RGB (0.80, 0.40, 0.20) -> CMY (0.20, 0.60, 0.80)
ngược lại: (0.80, 0.40, 0.20)
```

Theo (5.1), trắng $(1, 1, 1)$ cho $C = M = Y = 0$: không cần mực, để giấy trắng. Đen $(0, 0, 0)$ cho $C = M = Y = 1$: phủ kín cả ba mực.

```figure
cols: 4
/images/xla/fig/c5-cmy-rgb.png | Ảnh gốc
/images/xla/fig/c5-cmy-c.png | C = 1 − R
/images/xla/fig/c5-cmy-m.png | M = 1 − G
/images/xla/fig/c5-cmy-y.png | Y = 1 − B
caption: Ba bản in theo đúng (5.1). Vùng tối của ảnh (góc trên trái, bóng dưới đĩa) đậm ở cả ba bản, vì ở đó cả ba kênh R, G, B đều nhỏ.
```

## Vì sao cần thêm mực đen

Về lý thuyết, ba mực phủ kín chồng lên nhau hút hết ánh sáng và cho màu đen (Hình 5.1, tr.153). Giáo trình lưu ý rằng trong thực tế, trộn ba mực như vậy ra một màu không phải đen tuyệt đối, nên người ta thêm màu thứ tư là đen (*Black*, viết tắt K) và được mô hình CMYK (tr.155).

Lý do là mực thật không tinh khiết: mực lục lam không hút hết đỏ, và còn hút nhầm một ít lục; các mực khác cũng vậy. Để thấy hậu quả, file ví dụ dùng một bảng hệ số hấp thụ **giả định**, chỉ để minh họa, không phải số đo của một loại mực thật: mực lục lam phủ kín hút 85% đỏ và 10% lục, mực đỏ tươi hút 85% lục cùng 5% đỏ và 15% lam, mực vàng hút 90% lam và 5% lục, mực đen hút 95% mỗi màu. Ánh sáng đi qua các lớp mực bị nhân với $(1 - \text{phần bị hút})$ ở từng kênh.

```snippet
impure
```

```output
3 mực lý tưởng  (0.00, 0.00, 0.00)
3 mực giả định  (0.14, 0.13, 0.08)
chỉ K giả định  (0.05, 0.05, 0.05)
```

```figure
cols: 3
/images/xla/fig/c5-swatch-ideal.png | Ba mực lý tưởng
/images/xla/fig/c5-swatch-cmy.png | Ba mực giả định
/images/xla/fig/c5-swatch-k.png | Chỉ mực đen giả định
caption: Phủ kín ba mực C, M, Y không tinh khiết chỉ ra một màu nâu sẫm, vì mỗi kênh còn lọt lại 8% đến 14% ánh sáng. Một lớp mực đen cho màu tối và trung tính hơn hẳn.
```

Ngoài màu đen sâu hơn, dùng mực đen cho phần tối còn có lợi về lượng mực: một vùng xám tối in bằng ba lớp mực màu tốn gấp ba lần in bằng một lớp mực đen.

### Tách kênh đen

Giáo trình không cho công thức tách K. Một cách đơn giản hay gặp: phần mà cả ba mực cùng có thì thay bằng mực đen, phần còn lại chia lại cho thang $[0, 1]$:

$$
K = \min(C, M, Y)
$$

$$
C' = \frac{C - K}{1 - K}
$$

và tương tự cho $M'$, $Y'$. Nếu $K = 1$ (màu đen) thì đặt $C' = M' = Y' = 0$. Đổi ngược: $C = C'(1 - K) + K$, tương tự cho $M$ và $Y$.

**Tính tay** với màu cam: $(C, M, Y) = (0{,}2;\ 0{,}6;\ 0{,}8)$, nên $K = 0{,}2$ và $1 - K = 0{,}8$. Được $C' = 0$, $M' = 0{,}4/0{,}8 = 0{,}5$, $Y' = 0{,}6/0{,}8 = 0{,}75$. Tổng lượng mực giảm từ 1,6 xuống $0 + 0{,}5 + 0{,}75 + 0{,}2 = 1{,}45$.

```snippet
cmyk
```

```output
cam: CMY (0.20, 0.60, 0.80)
  CMYK (0.00, 0.50, 0.75, 0.20)
  về lại CMY (0.20, 0.60, 0.80)
  tổng mực 1.60 -> 1.45
xám tối: CMY (0.70, 0.70, 0.70)
  CMYK (0.00, 0.00, 0.00, 0.70)
  tổng mực 2.10 -> 0.70
```

Màu xám không cần mực màu nào: $C' = M' = Y' = 0$, chỉ in đen. Đó đúng là điều ta mong muốn.

> [!note] Máy in thật
> Cách tách K ở trên chỉ là điểm khởi đầu. Máy in thật đổi màu qua các hồ sơ màu (*color profile*) đo riêng cho từng loại mực và giấy, nên một ảnh RGB in ra trên hai máy khác nhau có thể khác màu. Trong môn học này, CMY theo (5.1) là đủ.

## Bốn bản in của một ảnh

Áp dụng cho cả ảnh tách cà phê ở đầu bài:

```snippet
plates
```

```output
lượng mực trung bình mỗi bản:
  CMY:  C 0.378, M 0.664, Y 0.798
  CMYK: C 0.000, M 0.518, Y 0.723, K 0.378
tổng mực mỗi điểm: CMY 1.840, CMYK 1.619
in CMY : lệch TB 0.059, vùng tối 0.107
in CMYK: lệch TB 0.032, vùng tối 0.029
```

```figure
cols: 4
/images/xla/fig/c5-cmyk-c.png | C′
/images/xla/fig/c5-cmyk-m.png | M′
/images/xla/fig/c5-cmyk-y.png | Y′
/images/xla/fig/c5-cmyk-k.png | K
caption: Bốn bản in CMYK. Bản K nhận toàn bộ phần tối; bản C′ trắng trơn.
```

Bản C′ trắng trơn vì ảnh này mang tông nóng: gần như ở mọi điểm, $R$ là kênh lớn nhất, nên $C = 1 - R$ là thành phần nhỏ nhất và bị trừ hết khi tách K. Toàn bộ lượng mực lục lam của bản CMY (trung bình 0,378) chuyển sang bản K (cũng 0,378).

Hai dòng cuối mô phỏng việc in ảnh bằng bộ mực giả định ở trên rồi so với ảnh gốc. In chỉ bằng CMY, vùng tối (14,5% ảnh, nơi mọi kênh dưới 0,25) lệch trung bình 0,107; có thêm K, độ lệch còn 0,029.

```figure
cols: 3
/images/xla/fig/c5-cmy-rgb.png | Ảnh gốc
/images/xla/fig/c5-cmy-print.png | In CMY, mực giả định
/images/xla/fig/c5-cmyk-print.png | In CMYK, mực giả định
caption: Để ý góc trên trái và bóng dưới đĩa: in bằng CMY, chúng thành nâu xám; in bằng CMYK, chúng đen gần như ảnh gốc.
```

## Tự kiểm tra

Đáp án được kiểm bằng file ví dụ của bài (snippet `exercise`).

**Câu 1.** Màu nào có $(C, M, Y) = (0, 1, 1)$? Còn $(0{,}5;\ 0{,}5;\ 0)$?

> [!hint] Gợi ý
> Dùng (5.1) theo chiều ngược: $R = 1 - C$, và tương tự.

> [!solution] Lời giải
> $(0, 1, 1)$ cho $(R, G, B) = (1, 0, 0)$: đỏ. Mực đỏ tươi hút lục, mực vàng hút lam, chỉ còn đỏ phản xạ lại. $(0{,}5;\ 0{,}5;\ 0)$ cho $(0{,}5;\ 0{,}5;\ 1)$: lam nhạt ngả tím.
>
> ```output
> câu 1: (1.00, 0.00, 0.00)
> câu 1: (0.50, 0.50, 1.00)
> ```

**Câu 2.** Đổi màu $(R, G, B) = (0{,}2;\ 0{,}5;\ 0{,}6)$ sang CMYK bằng cách tách K ở trên.

> [!hint] Gợi ý
> Tính CMY trước, lấy $K$ là số nhỏ nhất, rồi chia phần còn lại cho $1 - K$.

> [!solution] Lời giải
> CMY là $(0{,}8;\ 0{,}5;\ 0{,}4)$, nên $K = 0{,}4$, $1 - K = 0{,}6$. Được $C' = 0{,}4/0{,}6 \approx 0{,}67$, $M' = 0{,}1/0{,}6 \approx 0{,}17$, $Y' = 0$.
>
> ```output
> câu 2: (0.67, 0.17, 0.00, 0.40)
> ```

**Câu 3.** In chồng mực lục lam và mực đỏ tươi phủ kín, không có mực vàng. Với mực lý tưởng ta được màu gì? Với bộ mực giả định của bài thì sao?

> [!hint] Gợi ý
> Lục lam hút đỏ, đỏ tươi hút lục. Với mực giả định, nhân từng kênh với $(1 - \text{phần bị hút})$ của cả hai lớp.

> [!solution] Lời giải
> Mực lý tưởng: chỉ còn lam, $(0, 0, 1)$. Mực giả định: kênh đỏ còn $(1 - 0{,}85)(1 - 0{,}05) \approx 0{,}14$, kênh lục còn $(1 - 0{,}10)(1 - 0{,}85) = 0{,}135$, kênh lam còn $1 - 0{,}15 = 0{,}85$: vẫn là lam nhưng kém tươi hơn.
>
> ```output
> câu 3: (0.00, 0.00, 1.00)
> câu 3: (0.14, 0.14, 0.85)
> ```

**Câu 4** (hỏi miệng). Vì sao không chỉ dùng mực đen và một mực màu, mà cần đủ C, M, Y?

> [!solution] Lời giải
> Mực đen chỉ làm tối đều cả ba kênh, không đổi được tỉ lệ giữa chúng. Muốn tạo ra một màu bất kỳ phải điều khiển riêng từng kênh đỏ, lục, lam bị hút đi bao nhiêu, nên cần ba mực, mỗi mực hút một kênh. Mực đen chỉ thay thế phần chung của ba mực đó.

> [!sources]
> - Lê Thanh Hà, Giáo trình Xử lý ảnh: mục 5.2.2, tr.155, công thức (5.1); Hình 5.1 (tr.153).
> - Cách tách K và bộ hệ số hấp thụ trong file ví dụ không có trong giáo trình; hệ số hấp thụ là giả định để minh họa.
> - NumPy, `numpy.ndarray.min`, phép toán theo phần tử.
> - Ảnh tách cà phê: Rachel Michetti, CC0 (xem `public/images/xla/samples/LICENSES.md`).
