---
id: xla-37
title: 'Ảnh màu giả'
format: lecture
---

Vệ tinh, máy ảnh nhiệt hay máy siêu âm đo được những thứ mắt người không thấy: ánh sáng hồng ngoại, nhiệt độ, sóng âm. Muốn con người xem được, ta phải trình bày các số đo đó bằng màu trên màn hình. Ảnh tạo ra như vậy gọi là **ảnh màu giả** (pseudocolor image): màu trong ảnh không phải màu thật của vật, mà được chọn để mô tả một loại thông tin khác (tr.171).

```figure
cols: 2
/images/xla/fig/c5-fc-park-true.png | Ghép ba ảnh phổ nhìn thấy
/images/xla/fig/c5-fc-park-false.png | Thay ảnh phổ Red bằng hồng ngoại gần
caption: Cùng một công viên trên cảnh mô phỏng. Ảnh trái không cho thấy sân bóng cỏ nhân tạo ở giữa; ảnh màu giả bên phải cho thấy ngay.
```

## Bốn ảnh phổ của một cảnh

Giáo trình lấy ví dụ bốn ảnh đa phổ của vệ tinh VnRedSat-1 chụp khu vực Hà Nội (Hình 5.13, tr.172, nguồn VAST): ba ảnh phổ Red, Green, Blue và một ảnh phổ **hồng ngoại gần** (Near Infrared, viết tắt NIR). Mỗi ảnh phổ là một ảnh xám: độ sáng của một điểm cho biết bề mặt ở đó phản xạ mạnh hay yếu trong dải sóng ấy.

Bài này không chép ảnh vệ tinh của sách. Thay vào đó, ta dựng một **cảnh mô phỏng** để tính được mọi con số: một khu phố có lưới đường, một con sông, một hồ, một công viên, cây rải rác và hai sân bóng cỏ nhân tạo.

> [!warn] Cần lưu ý
> Độ sáng của từng loại bề mặt dưới đây là số giả định, chọn cho gần với hiện tượng giáo trình mô tả. Đây không phải số đo của vệ tinh nào; trên ảnh thật, mỗi loại bề mặt có độ sáng thay đổi nhiều hơn.

```snippet
scene
```

```output
bề mặt       R     G     B    NIR
nước        0.10 0.16 0.22 0.04
cây xanh    0.14 0.34 0.12 0.80
cỏ nhân tạo 0.16 0.38 0.14 0.18
bê tông     0.62 0.62 0.66 0.55
đường nhựa  0.22 0.22 0.24 0.24
```

Đọc bảng theo cột: trên ba ảnh phổ nhìn thấy, cây xanh và cỏ nhân tạo gần như bằng nhau. Chỉ cột NIR tách được chúng: lá cây sống phản xạ mạnh hồng ngoại gần, còn tấm nhựa xanh thì không. Sách nói ngắn gọn rằng vùng phổ này "phản ứng mạnh với vật chất sinh học" (tr.171). Nước thì ngược lại, hấp thụ gần hết, nên tối nhất trên ảnh NIR.

```figure
/images/xla/fig/c5-fc-map.png | Bản đồ bề mặt của cảnh mô phỏng
caption: Lưới đường nhựa chia khu phố bê tông; một con sông, một hồ, một công viên có sân bóng cỏ nhân tạo ở giữa, một sân nữa trong phố, cây rải rác.
```

```figure
cols: 4
/images/xla/fig/c5-fc-r.png | Ảnh phổ Red
/images/xla/fig/c5-fc-g.png | Ảnh phổ Green
/images/xla/fig/c5-fc-b.png | Ảnh phổ Blue
/images/xla/fig/c5-fc-nir.png | Ảnh phổ hồng ngoại gần
caption: Bốn ảnh phổ của cảnh mô phỏng, mỗi ảnh là một ảnh xám. Trên ảnh NIR, công viên và cây rải rác sáng rực, hai sân cỏ nhân tạo tối như mặt đường.
```

## Ghép ảnh màu giả

Màn hình chỉ có ba kênh R, G, B, nên mỗi lần ta chỉ hiển thị được ba ảnh phổ. Ghép ba ảnh phổ nhìn thấy vào đúng kênh của chúng cho ảnh RGB quen thuộc. Giáo trình làm thêm một cách ghép khác: **thay ảnh phổ Red bằng ảnh phổ hồng ngoại gần** (tr.171).

$$
\text{ảnh RGB} = (R,\ G,\ B)
$$

$$
\text{ảnh màu giả} = (\mathrm{NIR},\ G,\ B)
$$

**Tính tay** với một điểm cây xanh $(R, G, B, \mathrm{NIR}) = (0{,}14;\ 0{,}34;\ 0{,}12;\ 0{,}80)$:

- Ảnh RGB hiển thị $(0{,}14;\ 0{,}34;\ 0{,}12)$: màu xanh lá sẫm.
- Ảnh màu giả hiển thị $(0{,}80;\ 0{,}34;\ 0{,}12)$: kênh đỏ mạnh nhất, nên điểm có màu cam đỏ.

Một điểm cỏ nhân tạo $(0{,}16;\ 0{,}38;\ 0{,}14;\ 0{,}18)$ cho $(0{,}18;\ 0{,}38;\ 0{,}14)$ trên ảnh màu giả: vẫn xanh lá. Khoảng cách giữa hai màu trong không gian RGB cho biết chúng khác nhau bao nhiêu khi hiển thị:

```snippet
composite
```

```output
RGB: cây (0.14, 0.34, 0.12)
  cỏ nhân tạo (0.16, 0.38, 0.14)
  khoảng cách 0.050
màu giả: cây (0.80, 0.34, 0.12)
  cỏ nhân tạo (0.18, 0.38, 0.14)
  khoảng cách 0.623
```

Hai bề mặt cách nhau 0,050 trên ảnh RGB, gần như trùng màu; trên ảnh màu giả, khoảng cách tăng hơn 12 lần.

```figure
cols: 2
/images/xla/fig/c5-fc-true.png | Ảnh RGB
/images/xla/fig/c5-fc-false.png | Ảnh màu giả (NIR, G, B)
caption: Trên ảnh màu giả, mọi thứ còn sống thành cam đỏ: công viên và từng cây nhỏ trong phố. Sân cỏ nhân tạo vẫn xanh lá, nước tối hơn, khu bê tông có màu hơi xanh.
```

Đây đúng là điều giáo trình nhận xét trên ảnh thật của VnRedSat-1: ảnh RGB khó cho thấy các vùng địa hình, còn ảnh màu giả cho thấy rõ sự khác biệt giữa vùng có nhiều sinh vật (màu đỏ) và vùng nhân tạo bằng bê tông, nhựa đường (màu hơi xanh) (tr.171).

> [!book] Đối chiếu giáo trình
> Đoạn văn ở tr.171 mô tả các ảnh của Hình 5.13 nhưng ghi là "Hình 5.12 (trái dưới)", "5.12 (phải giữa)", "Hình 5.12 (phải dưới)". Hình 5.12 ở tr.170 là kết quả làm mịn ảnh màu; theo nội dung, các chỗ đó cần đọc là Hình 5.13 ở tr.172.

Ảnh màu giả không chỉ dùng cho ảnh vệ tinh Trái Đất. Hình 5.14 của sách (tr.171-172) là ảnh màu giả của sao Diêm Vương và vệ tinh Charon do phi thuyền New Horizons chụp. Màu ở đó được chọn để các vùng có lớp phủ bề mặt khác nhau trông khác nhau, không phải màu mà mắt người sẽ thấy nếu đứng ở đó.

## Tô màu cho một ảnh phổ

Khi chỉ có **một** ảnh xám, ví dụ ảnh NIR hay ảnh nhiệt, không có gì để ghép ba kênh. Cách thường làm là dùng một **bảng màu** (colormap): gán cho mỗi mức xám $r$ một màu $c(r)$. Mục 5.3.5 chỉ nêu ý trình bày dữ liệu bằng màu; bảng màu dưới đây là ví dụ riêng của bài.

Bảng màu của bài có năm màu mốc tại $r = 0$; $0{,}25$; $0{,}5$; $0{,}75$; $1$: lam thẫm, lam nhạt, lục, vàng, đỏ. Giữa hai mốc $r_k < r < r_{k+1}$, màu được nội suy tuyến tính:

$$
c(r) = c_k + t\,(c_{k+1} - c_k), \qquad t = \frac{r - r_k}{r_{k+1} - r_k}
$$

**Tính tay** với $r = 0{,}6$: hai mốc bao quanh là $0{,}5$ màu lục $(0{,}20;\ 0{,}75;\ 0{,}25)$ và $0{,}75$ màu vàng $(0{,}95;\ 0{,}85;\ 0{,}10)$. Ta có $t = 0{,}1/0{,}25 = 0{,}4$, và tính từng kênh:

- R: $0{,}20 + 0{,}4 \cdot (0{,}95 - 0{,}20) = 0{,}50$
- G: $0{,}75 + 0{,}4 \cdot (0{,}85 - 0{,}75) = 0{,}79$
- B: $0{,}25 + 0{,}4 \cdot (0{,}10 - 0{,}25) = 0{,}19$

Vậy $c(0{,}6) = (0{,}50;\ 0{,}79;\ 0{,}19)$, một màu xanh vàng.

```snippet
lut
```

```output
r = 0.60 -> (0.500, 0.790, 0.190)
nước: NIR 0.04 -> (0.04, 0.15, 0.52)
cây xanh: NIR 0.80 -> (0.93, 0.70, 0.10)
bê tông: NIR 0.55 -> (0.35, 0.77, 0.22)
```

```figure
cols: 2
/images/xla/fig/c5-fc-nir.png | Ảnh NIR, hiển thị xám
/images/xla/fig/c5-fc-nir-lut.png | Ảnh NIR qua bảng màu
caption: Cùng một ảnh phổ hồng ngoại gần. Bảng màu biến mỗi mức xám thành một màu theo thanh màu bên dưới.
```

```figure
/images/xla/fig/c5-fc-lut-bar.png | Thanh màu: mức xám 0 đến 1 và màu tương ứng
caption: Thiếu thanh màu, người xem không biết màu nào ứng với giá trị lớn.
```

Hai điều cần nhớ khi dùng bảng màu:

- Bảng màu không thêm thông tin. Ảnh tô màu vẫn chỉ chứa một ảnh phổ; nó khác ảnh ghép (NIR, G, B) ở trên, vốn chứa ba ảnh phổ. Ví dụ trên ảnh NIR tô màu, sân cỏ nhân tạo và mặt đường có màu giống nhau vì NIR của chúng gần bằng nhau.
- Màu chỉ có nghĩa khi đi kèm thanh màu: cây xanh ở đây hiện màu vàng cam, nước màu lam, nhưng đó là quy ước của bảng màu, không phải màu của vật.

## Tự kiểm tra

Đáp án được kiểm bằng file ví dụ của bài (snippet `exercise`).

**Câu 1.** Một cách ghép khác đặt NIR vào kênh đỏ, Red vào kênh lục, Green vào kênh lam. Dùng bảng độ sáng ở đầu bài, tính màu hiển thị của cây xanh, nước và cỏ nhân tạo.

> [!hint] Gợi ý
> Màu hiển thị là $(\mathrm{NIR},\ R,\ G)$ của từng bề mặt, lấy từ một hàng của bảng.

> [!solution] Lời giải
> Cây xanh $(0{,}80;\ 0{,}14;\ 0{,}34)$: đỏ tím. Nước $(0{,}04;\ 0{,}10;\ 0{,}16)$: gần đen. Cỏ nhân tạo $(0{,}18;\ 0{,}16;\ 0{,}38)$: lam tím sẫm. Cây vẫn nổi bật nhờ kênh đỏ, và sân cỏ nhân tạo vẫn khác hẳn cây.
>
> ```output
> câu 1: cây (0.80, 0.14, 0.34)
>   nước (0.04, 0.10, 0.16)
>   cỏ nhân tạo (0.18, 0.16, 0.38)
> ```
>
> ```figure
> /images/xla/fig/c5-fc-cir.png | Ghép (NIR, R, G)
> caption: Cây và công viên thành đỏ tím, sân cỏ nhân tạo thành lam tím.
> ```

**Câu 2** (hỏi miệng). Vì sao trên ảnh RGB khó phân biệt sân cỏ nhân tạo với bãi cỏ thật, còn ảnh màu giả thì dễ?

> [!solution] Lời giải
> Trên ba dải sóng nhìn thấy, hai bề mặt phản xạ gần như nhau, nên ba kênh R, G, B của chúng gần bằng nhau. Khác biệt lớn nằm ở dải hồng ngoại gần, nơi lá cây sống phản xạ mạnh còn nhựa thì không. Ảnh màu giả đưa dải đó vào một kênh hiển thị, nên khác biệt hiện thành khác biệt màu.

**Câu 3.** Tính màu của mức xám $r = 0{,}3$ qua bảng màu của bài.

> [!hint] Gợi ý
> Hai mốc bao quanh là 0,25 (lam nhạt $(0;\ 0{,}65;\ 0{,}90)$) và 0,5 (lục $(0{,}20;\ 0{,}75;\ 0{,}25)$).

> [!solution] Lời giải
> $t = 0{,}05/0{,}25 = 0{,}2$. Màu là $(0 + 0{,}2 \cdot 0{,}2;\ 0{,}65 + 0{,}2 \cdot 0{,}1;\ 0{,}90 - 0{,}2 \cdot 0{,}65)$, tức $(0{,}04;\ 0{,}67;\ 0{,}77)$.
>
> ```output
> câu 3: (0.040, 0.670, 0.770)
> ```

**Câu 4.** Muốn đánh dấu cây xanh trên cảnh, một bạn chọn các điểm có NIR > 0,5, một bạn khác chọn các điểm có NIR lớn hơn hai lần R. Luật nào tốt hơn, và vì sao?

> [!hint] Gợi ý
> Nhìn hàng bê tông trong bảng độ sáng.

> [!solution] Lời giải
> Bê tông cũng sáng trên ảnh NIR (0,55), nên luật NIR > 0,5 chọn gần hết khu phố: 64,1% ảnh, trong đó chỉ 10,2% là cây. Luật so sánh NIR với R dựa vào đặc điểm riêng của cây: NIR cao **trong khi** R thấp; bê tông sáng đều trên cả hai nên bị loại. Trên cảnh mô phỏng này, luật thứ hai đúng 100% vì các bề mặt được giả định khá đồng đều; trên ảnh thật sẽ có điểm lẫn.
>
> ```output
> câu 4: cây xanh chiếm 6.5% ảnh
>   NIR > 0,5: chọn 64.1% ảnh
>     đúng là cây 10.2%
>   NIR/R > 2: chọn 6.5% ảnh
>     đúng là cây 100.0%
> ```

**Câu 5** (hỏi miệng). Một camera nhiệt chỉ cho một ảnh xám, điểm càng sáng càng nóng. Bạn sẽ trình bày ảnh này cho người xem thế nào?

> [!solution] Lời giải
> Chỉ có một kênh nên không ghép ba ảnh phổ được. Dùng một bảng màu, đặt thanh màu bên cạnh ảnh và ghi giá trị ở các mốc, để người xem đọc được nhiệt độ từ màu. Nói rõ đây là ảnh màu giả: màu đỏ hay vàng chỉ là quy ước của bảng màu.

> [!sources]
> - Lê Thanh Hà, Giáo trình Xử lý ảnh: mục 5.3.5, tr.171-172; Hình 5.13 (VnRedSat-1, nguồn VAST) và Hình 5.14 (New Horizons) chỉ được mô tả bằng lời, không chép.
> - Cảnh vệ tinh, độ sáng các bề mặt và bảng màu trong bài là mô phỏng của bài, tạo bằng NumPy và SciPy.
