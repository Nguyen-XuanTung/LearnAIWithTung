---
id: xla-36
title: 'Xử lý ảnh màu: bù màu, tách ngưỡng, làm mịn'
format: lecture
---

Các chương trước làm việc với ảnh xám: mỗi điểm một con số. Ở ảnh màu, mỗi điểm là ba con số, và mục 5.3 (tr.163-170) hỏi: áp các phép xử lý cũ lên ảnh màu thế nào? Bài này đi qua bốn việc của mục đó: đổi cường độ, bù màu, tách ngưỡng màu và làm mịn. Ở mỗi việc, câu hỏi chính là nên làm trên mô hình màu nào.

```figure
cols: 4
/images/xla/fig/c5-pr-orig.png | Ảnh gốc
/images/xla/fig/c5-pr-dark.png | Giảm cường độ, k = 0,6
/images/xla/fig/c5-pr-sphere25.png | Tách ngưỡng màu cam
/images/xla/fig/c5-pr-sm-rgb.png | Làm mịn 5 × 5
caption: Bốn phép xử lý ảnh màu trong bài, đều tính bằng file ví dụ.
```

## Hai cách xử lý ảnh màu

Giáo trình chia làm hai cách (tr.163):

- **Xử lý từng ảnh thành phần.** Tách ảnh màu thành ba ảnh xám, xử lý mỗi ảnh như một ảnh xám, rồi ghép lại.
- **Xử lý trực tiếp trên vectơ màu.** Mỗi điểm ảnh là một vectơ ba thành phần $c(x, y) = (R(x, y), G(x, y), B(x, y))$, công thức (5.19)-(5.20), và phép xử lý biến vectơ này thành vectơ khác.

Viết chung, phép xử lý là $g(x, y) = T[f(x, y)]$, (5.21), với $f$, $g$ là ảnh màu vào, ra. Giáo trình giới hạn ở dạng từng thành phần ra là một hàm của mọi thành phần vào (5.22):

$$
s_i = T_i(r_1, r_2, \dots, r_n), \qquad i = 1, \dots, n
$$

với $n = 3$ cho RGB, HSI hay CMY, $n = 4$ cho CMYK. Cách thứ nhất là trường hợp riêng $s_i = T_i(r_i)$. Sách lưu ý: xử lý độc lập từng thành phần không phải lúc nào cũng hiệu quả bằng xử lý trực tiếp trên vectơ màu, vì các ảnh thành phần thường tương quan với nhau (tr.163).

> [!book] Đối chiếu giáo trình
> Trong mục 5.3, các số (5.23), (5.24), (5.25), (5.26) mỗi số được dùng cho hai công thức khác nhau: một lần cho phép đổi cường độ (tr.165-166), một lần cho tách ngưỡng màu và làm mịn (tr.168-169). Bài này luôn ghi kèm trang khi trích để khỏi nhầm.

## Đổi cường độ: cùng một phép, ba cách viết

Muốn ảnh tối đi, đặt $g(x, y) = k\,f(x, y)$ với $0 < k < 1$, (5.23) tr.165. Viết theo từng mô hình:

- **HSI**, (5.24) tr.165: chỉ thành phần cường độ đổi, $s_1 = r_1$, $s_2 = r_2$, $s_3 = k\,r_3$.
- **RGB**, (5.25) tr.165: cả ba thành phần đổi, $s_i = k\,r_i$.
- **CMY**: vì $C = 1 - R$, nhân $R$ với $k$ tương đương $s_i = k\,r_i + (1 - k)$ cho cả ba thành phần.

Ba cách viết phải cho cùng một ảnh, và file ví dụ kiểm đúng như vậy. HSI tốn ít phép tính nhất cho chính phép đổi, nhưng đổi RGB sang HSI và ngược lại lại tốn nhiều phép tính hơn (tr.166).

```snippet
intensity
```

```output
k = 0.6: RGB và HSI trùng nhau: True
  RGB và CMY trùng nhau: True
cam, CMYK (0.00, 0.50, 0.75, 0.20)
  chỉ đổi K:    (0.480, 0.240, 0.120)
  đổi cả bốn:   (0.288, 0.144, 0.072)
  đúng là k*RGB (0.480, 0.240, 0.120)
  đổi cả bốn = 0.36 x RGB, tức k^2
```

> [!book] Đối chiếu giáo trình
> Công thức (5.26) ở tr.166 áp $s_i = k\,r_i + (1 - k)$ cho cả bốn thành phần CMYK, $i = 1, 2, 3, 4$. Dạng này đúng cho CMY ba thành phần, như ở trên. Với CMYK tách theo cách ở bài [CMY và CMYK](/#/lesson/xla-34), chỉ thành phần $K$ cần đổi; đổi cả bốn làm ảnh tối đi $k^2$ lần thay vì $k$ lần, như dòng cuối của kết quả. Sách không nói CMYK được tách thế nào, nên hãy hỏi giảng viên muốn dùng dạng nào khi làm bài.

```figure
cols: 3
/images/xla/fig/c5-pr-orig.png | Ảnh gốc
/images/xla/fig/c5-pr-dark.png | k f, k = 0,6
/images/xla/fig/c5-pr-dark-k2.png | Đổi cả bốn thành phần CMYK
caption: Ảnh k f là kết quả đúng, giống nhau khi tính trên RGB, CMY hay HSI. Ảnh áp (5.26) cho cả bốn thành phần CMYK tối hơn hẳn vì bị nhân với 0,36.
```

## Bù màu

Trên vòng tròn màu, phần bù của một màu là màu nằm đối diện qua tâm (Hình 5.7, tr.166): đỏ bù lục lam, lục bù đỏ tươi, lam bù vàng. Bù màu là bản màu của ảnh âm tính: màu đen thành trắng, màu đỏ thành lục lam (tr.167). Trong RGB, phép bù làm riêng từng thành phần:

$$
s_i = 1 - r_i
$$

**Tính tay** với màu cam $(0{,}8;\ 0{,}4;\ 0{,}2)$: phần bù là $(0{,}2;\ 0{,}6;\ 0{,}8)$, một màu lam nhạt.

```snippet
complement
```

```output
cam (0.8, 0.4, 0.2) -> bù (0.2, 0.6, 0.8)
HSI của cam: (19.107, 0.571, 0.467)
HSI của bù:  (199.107, 0.625, 0.533)
(0.9, 0.5, 0.3): S 0.471, bù có S 0.769
(0.3, 0.1, 0.0): S 1.000, bù có S 0.192
```

Trong HSI, $H$ quay đúng 180° và $I$ thành $1 - I$, nhưng $S$ thay đổi theo cách không suy được từ riêng $S$: màu $(0{,}3;\ 0{,}1;\ 0)$ có $S = 1$ mà phần bù chỉ còn $S = 0{,}192$. Đó là lý do sách nói phép bù màu của RGB không áp trực tiếp lên HSI được (tr.167): thành phần $S$ mới phụ thuộc vào cả ba thành phần cũ, không thể viết thành $s_2 = T_2(r_2)$.

```figure
cols: 3
/images/xla/fig/c5-pr-wheel.png | Vòng màu và một cặp bù
/images/xla/fig/c5-pr-cat.png | Ảnh gốc
/images/xla/fig/c5-pr-cat-comp.png | Ảnh bù màu
caption: Vòng màu vẽ theo H của mô hình HSI, đỏ ở bên phải, H tăng ngược chiều kim đồng hồ. Đoạn thẳng nối màu cam (H ≈ 19°) với phần bù của nó (H ≈ 199°). Ở ảnh bù, bộ lông nâu cam thành lam, mắt vàng lục thành tím.
```

## Tách ngưỡng màu

Muốn tách một vật có màu khá đồng đều, như bộ đồ cam, chọn một **màu đặc trưng** $a = (a_1, \dots, a_n)$ của vật, rồi đẩy mọi màu ở xa $a$ về một màu trung tính, ví dụ xám $(0{,}5;\ 0{,}5;\ 0{,}5)$ (tr.167-168). "Ở xa" được định nghĩa bằng một vùng quanh $a$:

**Hình hộp** cạnh $W$ có tâm $a$, (5.23) tr.168: một màu nằm ngoài hộp nếu có **ít nhất một** thành phần lệch khỏi $a$ quá $W/2$, tức độ lệch lớn nhất trong các thành phần vượt $W/2$.

$$
s_i = \begin{cases} 0{,}5 & \text{nếu } \max_j \lvert r_j - a_j \rvert > W/2\\ r_i & \text{ngược lại} \end{cases}
$$

**Hình cầu** bán kính $R_0$ có tâm $a$, (5.24) tr.168:

$$
s_i = \begin{cases} 0{,}5 & \text{nếu } \textstyle\sum_{j} (r_j - a_j)^2 > R_0^2\\ r_i & \text{ngược lại} \end{cases}
$$

Sách minh họa bằng lá cờ đỏ, màu đặc trưng $(0{,}5774;\ 0{,}1349;\ 0{,}1075)$, với $R_0 = 0{,}15$ và $0{,}25$ (Hình 5.9). Ở đây ta lấy màu đặc trưng là trung bình của một mảng $20 \times 20$ trên bộ đồ.

```figure
/images/xla/fig/c5-pr-patch.png | Mảng mẫu trong khung xanh, màu đặc trưng a ở bên phải
caption: Màu đặc trưng là trung bình 400 điểm trong khung, phần bộ đồ được chiếu sáng đều.
```

```snippet
slicing
```

```output
màu đặc trưng a = (0.787, 0.304, 0.160)
cầu R0 = 0,15: giữ 8.0% ảnh
cầu R0 = 0,25: giữ 15.1% ảnh
hộp W = 0,30: giữ 13.4% ảnh
hộp W = 0,50: giữ 21.0% ảnh
hộp W = 0,50 đọc 'với mọi j': loại 0 điểm
```

```figure
cols: 4
/images/xla/fig/c5-pr-sphere15.png | Cầu, R0 = 0,15
/images/xla/fig/c5-pr-sphere25.png | Cầu, R0 = 0,25
/images/xla/fig/c5-pr-box30.png | Hộp, W = 0,30
/images/xla/fig/c5-pr-box50.png | Hộp, W = 0,50
caption: Vùng nhỏ chỉ giữ phần bộ đồ được chiếu sáng giống mảng mẫu; vùng lớn lấy thêm phần bóng râm, nhưng hộp W = 0,5 bắt đầu lấy cả tóc và vài vệt đỏ sẫm của lá cờ.
```

Hình cầu bán kính $R_0$ nằm trọn trong hình hộp cạnh $2R_0$, nên với cùng "cỡ", hộp luôn giữ nhiều điểm hơn: các góc hộp chứa những màu lệch khỏi $a$ ở cả ba thành phần. Cả hai đều chỉ đo khoảng cách trong RGB, nên phần bộ đồ nằm trong bóng tối, tuy cùng sắc cam, vẫn bị loại khi vùng nhỏ. Chọn theo $H$ như trong bài [Mô hình HSI](/#/lesson/xla-35) ít bị bóng râm ảnh hưởng hơn.

> [!book] Đối chiếu giáo trình
> Điều kiện của (5.23) ở tr.168 viết $\lvert r_j - a_j \rvert > W/2$ "với mọi $j$ thỏa mãn $1 \le j \le n$". Đọc đúng chữ thì một màu chỉ bị loại khi **cả ba** thành phần cùng lệch quá $W/2$; với $W = 0{,}5$ trên ảnh này, không điểm nào bị loại (dòng cuối của kết quả). Để vùng giữ lại đúng là một hình hộp, điều kiện phải là "với một $j$ nào đó". Ngoài ra, nhánh "ngược lại" của (5.23) và (5.24) ghi $r_j$; vì vế trái là $s_i$, cần đọc là $r_i$.

## Làm mịn ảnh màu

Lọc trung bình trên ảnh màu thay mỗi vectơ màu bằng trung bình các vectơ trong cửa sổ $S_{xy}$ gồm $K$ điểm, (5.25) tr.169. Trung bình của vectơ là vectơ của các trung bình, (5.26) tr.169:

$$
\bar c(x, y) = \frac{1}{K}\sum_{(s, t) \in S_{xy}} c(s, t)
$$

$$
\bar c(x, y) = \begin{pmatrix} \frac{1}{K}\sum R(s, t)\\ \frac{1}{K}\sum G(s, t)\\ \frac{1}{K}\sum B(s, t) \end{pmatrix}
$$

Nghĩa là làm mịn trên vectơ màu đúng bằng làm mịn riêng từng kênh R, G, B (tr.170): đây là trường hợp mà hai cách xử lý ở đầu bài trùng nhau.

```snippet
smoothing
```

```output
tại (102, 202):
  trung bình vectơ  (0.843, 0.803, 0.784)
  làm mịn từng kênh (0.843, 0.803, 0.784)
RGB so với chỉ làm mịn I:
  lệch trung bình 3.55 mức
  lệch lớn nhất 164 mức
  14.7% điểm lệch quá 10 mức
  0.30% điểm vượt 1, phải kẹp lại
```

Giáo trình còn thử cách thứ hai: đổi sang HSI, chỉ làm mịn kênh $I$, giữ nguyên $H$ và $S$, rồi đổi về RGB (tr.170). Trên ảnh của sách, hai kết quả khác nhau không đáng kể (Hình 5.12). Trên ảnh phi hành gia, độ lệch trung bình chỉ 3,55 mức, nhưng tập trung ở biên giữa hai màu khác nhau, nơi 14,7% số điểm lệch quá 10 mức:

```figure
cols: 3
/images/xla/fig/c5-pr-sm-rgb.png | Làm mịn R, G, B
/images/xla/fig/c5-pr-sm-i.png | Chỉ làm mịn I
/images/xla/fig/c5-pr-sm-diff.png | Độ lệch, phóng đại 4 lần
caption: Ở ảnh độ lệch, điểm càng tối thì hai cách càng khác nhau. Độ lệch nằm dọc các đường biên: mép bộ đồ, sọc cờ, viền mũ, đường nét trên mặt.
```

```figure
cols: 2
/images/xla/fig/c5-pr-sm-rgb-crop.png | Làm mịn R, G, B
/images/xla/fig/c5-pr-sm-i-crop.png | Chỉ làm mịn I
caption: Phóng to góc lá cờ. Làm mịn R, G, B làm nhòe cả màu: biên đỏ trắng thành dải hồng. Chỉ làm mịn I thì màu vẫn đổi đột ngột ở biên trong khi độ sáng đã nhòe, nên quanh vòng mũ hiện các viền màu lạ.
```

Ở vùng màu đồng đều, $H$ và $S$ gần như không đổi trong cửa sổ nên hai cách gần như trùng nhau. Ảnh hiệu ở Hình 5.12 (phải) của sách cũng chỉ hiện những nét mờ dọc đường biên. Vì vậy hãy hiểu "không đáng kể" là nói về độ lệch trung bình: ở biên giữa hai màu khác hẳn nhau, hai cách có thể khác nhau rõ rệt, như ảnh trên.

> [!book] Đối chiếu giáo trình
> Trong (5.25) và (5.26) ở tr.169, biến chạy trong tổng được viết là $(x, y)$, trùng với điểm đang xét; bài này viết $(s, t)$ cho rõ. Tr.170 nói "Ảnh ở Hình 5.19 (trái trên) được làm mịn", nhưng chương 5 không có Hình 5.19; theo mạch văn đó là Hình 5.10 (trái trên).

## Tự kiểm tra

Đáp án được kiểm bằng file ví dụ của bài (snippet `exercise`).

**Câu 1.** Giảm cường độ màu $(0{,}6;\ 0{,}3;\ 0{,}9)$ với $k = 0{,}5$. Viết kết quả trong RGB, CMY và HSI.

> [!hint] Gợi ý
> RGB nhân với $k$. CMY dùng $k\,r_i + (1 - k)$. HSI chỉ đổi $I$.

> [!solution] Lời giải
> RGB: $(0{,}3;\ 0{,}15;\ 0{,}45)$. CMY ban đầu là $(0{,}4;\ 0{,}7;\ 0{,}1)$, sau đổi là $0{,}5 \cdot 0{,}4 + 0{,}5 = 0{,}7$, tương tự được $(0{,}7;\ 0{,}85;\ 0{,}55)$, đúng bằng 1 trừ kết quả RGB. HSI: $H = 270°$ và $S = 0{,}5$ giữ nguyên, $I$ từ 0,6 thành 0,3.
>
> ```output
> câu 1: RGB (0.300, 0.150, 0.450)
>   CMY (0.700, 0.850, 0.550)
>   HSI trước (270.000, 0.500, 0.600)
>   HSI sau   (270.000, 0.500, 0.300)
> ```

**Câu 2.** Tìm phần bù của màu $(0{,}9;\ 0{,}6;\ 0{,}2)$. Độ màu thay đổi thế nào?

> [!solution] Lời giải
> Phần bù là $(0{,}1;\ 0{,}4;\ 0{,}8)$. Độ màu từ khoảng 34,7° (cam vàng) thành 214,7° (lam), đúng 180°: hai màu đối diện trên vòng màu.
>
> ```output
> câu 2: bù (0.100, 0.400, 0.800)
>   H 34.7 -> 214.7
> ```

**Câu 3.** Màu đặc trưng $a = (0{,}8;\ 0{,}2;\ 0{,}1)$. Với mỗi màu $(0{,}7;\ 0{,}3;\ 0{,}2)$ và $(0{,}95;\ 0{,}35;\ 0{,}1)$, nói xem nó được giữ hay bị thay bằng xám, nếu dùng hình cầu $R_0 = 0{,}2$; còn nếu dùng hình hộp $W = 0{,}4$?

> [!hint] Gợi ý
> Hình cầu: so độ dài vectơ hiệu với 0,2. Hình hộp: so độ lệch lớn nhất trong ba thành phần với $W/2 = 0{,}2$.

> [!solution] Lời giải
> Màu thứ nhất: khoảng cách $\sqrt{0{,}01 \cdot 3} \approx 0{,}173 < 0{,}2$, giữ; độ lệch lớn nhất 0,1, cũng giữ trong hộp. Màu thứ hai: khoảng cách $\sqrt{0{,}0225 + 0{,}0225} \approx 0{,}212 > 0{,}2$, bị thay bằng xám khi dùng hình cầu; nhưng độ lệch lớn nhất chỉ 0,15 nên vẫn được giữ trong hộp. Màu này nằm ở góc hộp, ngoài hình cầu.
>
> ```output
> câu 3: (0.70, 0.30, 0.20)
>   khoảng cách 0.173
>   lệch lớn nhất 0.10
> câu 3: (0.95, 0.35, 0.10)
>   khoảng cách 0.212
>   lệch lớn nhất 0.15
> ```

**Câu 4.** Một cửa sổ $3 \times 3$ có bốn điểm đỏ $(1, 0, 0)$, bốn điểm lam $(0, 0, 1)$ và một điểm trắng ở giữa. Tính trung bình vectơ màu của cửa sổ.

> [!solution] Lời giải
> Cộng từng thành phần: $R = 4 + 1 = 5$, $G = 1$, $B = 4 + 1 = 5$, chia cho 9 được $(0{,}556;\ 0{,}111;\ 0{,}556)$, một màu tím hồng. Đỏ và lam trộn ra đỏ tươi nhạt, đúng như trộn ánh sáng.
>
> ```output
> câu 4: (0.556, 0.111, 0.556)
> ```

**Câu 5** (hỏi miệng). Vì sao không thể làm mịn ảnh màu bằng cách lấy trung bình trên cả ba kênh H, S, I?

> [!solution] Lời giải
> $H$ là một góc. Trung bình số học của các góc gần 0° và gần 360° rơi về khoảng 180°, tức màu đối diện, như đã thấy ở bài [YCbCr và chuyển đổi giữa các mô hình](/#/lesson/xla-10). Muốn làm mịn trong HSI phải làm mịn riêng $I$, hoặc lấy trung bình độ màu theo vectơ trên vòng tròn.

> [!sources]
> - Lê Thanh Hà, Giáo trình Xử lý ảnh: mục 5.3.1-5.3.4, tr.163-170; công thức (5.19)-(5.26) hai lần đánh số; Hình 5.6-5.12.
> - SciPy, `scipy.ndimage.uniform_filter` với `mode="nearest"` (chép biên như tr.62).
> - Ảnh phi hành gia: NASA, phạm vi công cộng; ảnh mèo Chelsea: Stefan van der Walt, CC0 (xem `public/images/xla/samples/LICENSES.md`).
