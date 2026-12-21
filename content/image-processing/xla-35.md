---
id: xla-35
title: Mô hình HSI
format: lecture
---

Thử tả màu bộ đồ của phi hành gia: "cam đậm, hơi ngả đỏ, khá sáng". Không ai nói "đỏ 86%, lục 37%, lam 24%". Giáo trình nêu đúng điều này ở đầu mục 5.2.3 (tr.156): RGB và CMY sinh ra từ cách mắt thu nhận màu, nhưng không hợp với cách con người mô tả màu. Mô hình HSI dùng ba đại lượng gần với lời tả hơn:

- **Độ màu** (*hue*, $H$): sắc màu thuần, như đỏ, cam, vàng, lục.
- **Độ bão hòa** (*saturation*, $S$): màu thuần bị ánh sáng trắng pha loãng nhiều hay ít. Đỏ tươi có $S$ cao, hồng nhạt có $S$ thấp, xám có $S = 0$.
- **Cường độ** (*intensity*, $I$): sáng hay tối. Độ sáng mà mắt cảm nhận là khái niệm chủ quan, khó đo, nên mô hình dùng cường độ, một đại lượng tính được (tr.156).

```figure
cols: 4
/images/xla/fig/c5-hsi-rgb.png | Ảnh màu
/images/xla/fig/c5-hsi-h.png | Kênh H
/images/xla/fig/c5-hsi-s.png | Kênh S
/images/xla/fig/c5-hsi-i.png | Kênh I
caption: Ba kênh HSI của cùng ảnh, mỗi kênh hiện như ảnh xám (H từ 0° đến 360° ứng với đen tới trắng). Kênh I trông như ảnh xám bình thường. Kênh S sáng ở bộ đồ, tóc và sọc đỏ của lá cờ, tối ở nền, mũ và tàu con thoi. Kênh H lốm đốm ở nền, vì ở đó gần như không có màu để đo.
```

Điểm mạnh của HSI là tách cường độ ra khỏi hai thành phần mang thông tin màu (tr.156). Nhờ vậy, mọi kỹ thuật dành cho ảnh xám ở các chương trước có thể áp lên riêng kênh $I$ mà không đụng tới màu.

## Dựng HSI từ khối lập phương RGB

Nhắc lại từ bài [Màu sắc và mô hình RGB](/#/lesson/xla-33): đường chéo của khối RGB nối đen với trắng gồm toàn các màu xám. Giáo trình dựng khối RGB đứng trên đỉnh đen, đỉnh trắng ở trên cùng, để đường chéo này thành một trục thẳng đứng: **trục cường độ** (Hình 5.3, tr.157).

**Cường độ.** Qua điểm màu, đặt một mặt phẳng vuông góc với trục cường độ. Mặt phẳng cắt trục tại một điểm có độ cao từ 0 (đen) đến 1 (trắng); độ cao đó là $I$ (tr.156). Chân đường vuông góc từ $(R, G, B)$ xuống trục là $(m, m, m)$ với $m$ là trung bình ba kênh, nên

$$
I = \frac{R + G + B}{3}
$$

**Độ màu.** Xét tam giác có ba đỉnh trắng, đen và lục lam (phần tô đậm trong Hình 5.3, phải). Mọi màu trong tam giác đều trộn được từ ba đỉnh này, mà trắng và đen không góp chút sắc màu nào, nên mọi điểm trong tam giác có cùng độ màu với lục lam (tr.157). Xoay mặt phẳng quanh trục cường độ, ta lần lượt quét qua mọi độ màu. Vì vậy độ màu là một **góc**.

**Mặt cắt ngang.** Cắt khối bằng mặt phẳng vuông góc với trục cường độ, nhìn từ trên xuống (Hình 5.4, tr.158). Ba màu cơ bản cách nhau 120°, các màu thứ cấp nằm giữa, cách màu cơ bản 60°. Tùy độ cao của mặt cắt, hình cắt là tam giác hoặc lục giác.

```figure
cols: 3
/images/xla/fig/c5-hsi-sec25.png | I = 0,25
/images/xla/fig/c5-hsi-sec50.png | I = 0,5
/images/xla/fig/c5-hsi-sec75.png | I = 0,75
caption: Ba mặt cắt ngang của khối RGB, mỗi điểm tô đúng màu (R, G, B) của nó. Chấm ở giữa là giao điểm với trục cường độ, một màu xám. Mặt cắt thấp là tam giác có đỉnh nằm trên ba trục đỏ, lục, lam; mặt cắt giữa là lục giác; mặt cắt cao là tam giác có đỉnh hướng về vàng, lục lam, đỏ tươi.
```

Trên mặt cắt, độ màu $H$ là góc giữa đường nối tâm với điểm màu và đường đi về phía đỏ, tăng ngược chiều kim đồng hồ: đỏ là 0°, lục 120°, lam 240°. Độ bão hòa đo khoảng cách từ tâm tới điểm màu: ở tâm $S = 0$, càng ra xa tâm càng đậm (tr.158).

```figure
/images/xla/fig/c5-hsi-orange.png | Mặt cắt qua màu cam (0,8; 0,4; 0,2)
caption: Mặt cắt ở I ≈ 0,467. Góc giữa hướng Red và đoạn từ tâm tới điểm cam là H ≈ 19°. Đoạn đó càng dài, so với đường đi tiếp tới mép, thì S càng lớn.
```

## Từ RGB sang HSI

Ba công thức (5.2)-(5.4), tr.158-159. Độ màu:

$$
\theta = \cos^{-1}\frac{\tfrac{1}{2}\big[(R - G) + (R - B)\big]}{\sqrt{(R - G)^2 + (R - B)(G - B)}}
$$

$$
H = \begin{cases} \theta & \text{nếu } B \le G\\ 360° - \theta & \text{nếu } B > G \end{cases}
$$

Độ bão hòa và cường độ:

$$
S = 1 - \frac{3}{R + G + B}\min(R, G, B)
$$

$$
I = \frac{R + G + B}{3}
$$

Ý nghĩa của từng công thức:

- $\theta$ là góc giữa vectơ màu, sau khi trừ phần xám, và hướng đỏ. Hàm $\cos^{-1}$ chỉ trả về góc từ 0° đến 180°, tức chỉ phân biệt được nửa vòng. Điều kiện $B > G$ cho biết màu nằm ở nửa vòng phía lam, khi đó lấy $360° - \theta$.
- Tách một màu thành **phần xám** (mức chung của ba kênh, bằng kênh nhỏ nhất) cộng **phần thuần** (phần còn lại, có ít nhất một kênh bằng 0). $S$ chính là tỉ lệ của phần thuần trong tổng ánh sáng. Xám không có phần thuần nên $S = 0$; màu có một kênh bằng 0 là thuần hoàn toàn, $S = 1$.
- $I$ là trung bình ba kênh, như đã thấy ở trên.

Giáo trình còn chia $H$ cho 360° để cả ba thành phần cùng nằm trong $[0, 1]$ (tr.159).

**Tính tay** với màu cam $(R, G, B) = (0{,}8;\ 0{,}4;\ 0{,}2)$, gần với màu bộ đồ phi hành gia:

- $I = 1{,}4/3 \approx 0{,}4667$.
- Phần xám là $(0{,}2;\ 0{,}2;\ 0{,}2)$, phần thuần là $(0{,}6;\ 0{,}2;\ 0)$. $S = 0{,}8/1{,}4 \approx 0{,}5714$. Theo (5.3): $1 - 3 \cdot 0{,}2/1{,}4$, cùng kết quả.
- Tử số của $\theta$: $\tfrac{1}{2}(0{,}4 + 0{,}6) = 0{,}5$. Mẫu số: $\sqrt{0{,}16 + 0{,}6 \cdot 0{,}2} = \sqrt{0{,}28} \approx 0{,}5292$.
- $\theta = \cos^{-1}(0{,}9449) \approx 19{,}11°$. Vì $B \le G$, $H = 19{,}11°$: giữa đỏ (0°) và vàng (60°), gần đỏ hơn.

```snippet
hsi
```

```output
cam (0.8, 0.4, 0.2)
  H, S, I = (19.1066, 0.5714, 0.4667)
H chuẩn hóa về [0, 1]: 0.0531
```

File ví dụ kiểm lại cả ba ý nghĩa hình học: chân đường vuông góc trên trục xám, tỉ lệ phần thuần, và góc tính trực tiếp bằng tích vô hướng với hướng đỏ $(2, -1, -1)/\sqrt{6}$.

```snippet
geometry
```

```output
tâm (0.4667, 0.4667, 0.4667)
phần xám   (0.2, 0.2, 0.2)
phần thuần (0.6, 0.2, 0.0)
S = thuần / tổng = 0.5714
góc với hướng đỏ: 19.11 độ
```

> [!deep] Đào sâu: vì sao công thức của θ có dạng đó
> Gọi $c = (I, I, I)$ là tâm mặt cắt và $p = (R, G, B)$. Hướng đỏ trên mặt cắt là $d = (2, -1, -1)/\sqrt{6}$, hình chiếu của trục đỏ lên mặt phẳng vuông góc với trục xám. Theo định nghĩa góc giữa hai vectơ, $\cos\theta = (p - c) \cdot d / \lVert p - c \rVert$.
>
> Tử số: $(p - c) \cdot (2, -1, -1) = 2R - G - B = (R - G) + (R - B)$, vì phần $c$ triệt tiêu.
>
> Mẫu số: đặt $a = R - G$, $b = R - B$, khi đó $G - B = b - a$ và
>
> $$
> 3\lVert p - c \rVert^2 = a^2 + b^2 + (b - a)^2
> $$
>
> Khai triển vế phải được $2a^2 + 2b^2 - 2ab$, tức $2\big[a^2 + b(b - a)\big]$.
>
> Ghép lại và rút gọn hằng số, được đúng $\cos\theta = \tfrac{1}{2}(a + b) / \sqrt{a^2 + b(b - a)}$, tức biểu thức trong (5.2), vì $b(b - a) = (R - B)(G - B)$.
>
> Còn $S$: đi từ tâm $c$ qua $p$ tới khi kênh nhỏ nhất chạm 0, ta tới cạnh của tam giác $R + G + B = 3I$ (tam giác giữa trong Hình 5.4, dưới). Tỉ số giữa đoạn $c \to p$ và đoạn $c \to$ cạnh đúng bằng $1 - \min(R, G, B)/I$, tức (5.3). Sách gọi $S$ là "độ dài của vectơ tính từ tâm tới điểm màu" (tr.158); chính xác hơn, đó là độ dài này chia cho độ dài lớn nhất có thể theo cùng hướng, nên $S$ luôn nằm trong $[0, 1]$.

## Từ HSI về RGB

Vòng màu chia thành ba cung 120°. Trong cung đầu, $0° \le H < 120°$, kênh lam là nhỏ nhất, và (5.5)-(5.7) tr.159 cho:

$$
B = I(1 - S)
$$

$$
R = I\left[1 + \frac{S\cos H}{\cos(60° - H)}\right]
$$

$$
G = 3I - (R + B)
$$

Dòng đầu là phép ngược của "phần xám": kênh nhỏ nhất bằng $I(1 - S)$. Dòng cuối dùng tổng ba kênh bằng $3I$.

**Tính tay** cho màu cam, $H = 19{,}11°$, $S = 0{,}5714$, $I = 0{,}4667$: $B = 0{,}4667 \cdot 0{,}4286 = 0{,}2$. $\cos 19{,}11° \approx 0{,}9449$, $\cos 40{,}89° \approx 0{,}7559$, tỉ số 1,25, nên $R = 0{,}4667 \cdot (1 + 0{,}5714 \cdot 1{,}25) = 0{,}8$. Cuối cùng $G = 1{,}4 - 1{,}0 = 0{,}4$. Về đúng màu ban đầu.

Với cung hai ($120° \le H < 240°$) và cung ba ($240° \le H < 360°$), trừ $H$ đi 120° hoặc 240° rồi dùng **cùng dạng công thức nhưng xoay vai trò các kênh**, vì mỗi cung có một kênh nhỏ nhất khác nhau. Trong bảng, cột "Nhỏ nhất" là kênh bằng $I(1 - S)$, cột "Có cos" là kênh tính theo dạng (5.6), cột "Còn lại" là kênh bằng $3I$ trừ hai kênh kia:

| Cung | Nhỏ nhất | Có cos | Còn lại |
|---|---|---|---|
| đầu, trừ 0° | $B$ | $R$ | $G$ |
| hai, trừ 120° | $R$ | $G$ | $B$ |
| ba, trừ 240° | $G$ | $B$ | $R$ |

```snippet
inverse
```

```output
cam quay về: (0.8000, 0.4000, 0.2000)
(0.2, 0.7, 0.4): H = 143.41
  về lại (0.2000, 0.7000, 0.4000)
(0.3, 0.2, 0.9): H = 247.59
  về lại (0.3000, 0.2000, 0.9000)
theo chữ của sách: (0.70, 0.40, 0.20)
```

> [!book] Đối chiếu giáo trình
> Ở tr.159, sau khi trừ $H$ đi 120° theo (5.8), sách viết "các thành phần $R$, $G$ và $B$ được tính theo các công thức (5.5), (5.6) và (5.7)", tức vẫn $B = I(1 - S)$ như cung đầu. Làm đúng từng chữ như vậy với màu $(0{,}2;\ 0{,}7;\ 0{,}4)$ cho $(0{,}7;\ 0{,}4;\ 0{,}2)$, dòng cuối ở trên: ba kênh bị hoán vị, ra màu cam thay vì màu lục. Phải xoay vai trò các kênh như bảng trên mới về được màu ban đầu. Ngoài ra, số công thức nhảy từ (5.8) sang (5.12), và cung thứ ba được ghi là "$H \le 360°$" thay vì $240° \le H \le 360°$. Nếu đề kiểm tra dùng đúng cách viết của sách, hãy hỏi giảng viên muốn trình bày thế nào.

## Thử đổi hệ màu

Kéo các thanh R, G, B hoặc bấm một màu mẫu để xem cùng một màu viết theo các mô hình khác nhau. Chọn chế độ H, S, I ở phần dưới để tách một bảng màu thành ba kênh.

```sim
color-space
```

Ở chế độ H, S, I: kênh $H$ đổi theo chiều ngang của bảng màu, kênh $S$ đổi theo chiều dọc, kênh $I$ có các sọc ở phía trên vì vàng, lục lam, đỏ tươi có hai kênh RGB cùng lớn nên trung bình cao hơn đỏ, lục, lam.

## HSI dùng vào việc gì

Mục đích ban đầu của HSI là công cụ chọn màu: ba thanh trượt cho $H$, $S$, $I$ dễ dùng hơn ba thanh R, G, B (tr.160). Phần mềm chỉnh ảnh, chỉnh phim cũng chỉnh màu theo các đại lượng kiểu này. Trong thị giác máy, HSI giúp tìm các vật có cùng tính chất màu (tr.160-161). Ví dụ dưới đây chọn bộ đồ cam theo độ màu, rồi so với cách chọn bằng ngưỡng trên kênh đỏ.

```snippet
segment
```

```output
theo H, S: 20.6% ảnh
theo R >= 0,7: 47.6% ảnh
R >= 0,7 nhưng S < 0,2: 30.2% ảnh
vùng theo H: sáng 7869, tối 13268
```

```figure
cols: 3
/images/xla/fig/c5-hsi-rgb.png | Ảnh gốc
/images/xla/fig/c5-hsi-mask-h.png | 5° ≤ H ≤ 30° và S ≥ 0,4
/images/xla/fig/c5-hsi-mask-r.png | R ≥ 0,7
caption: Phần được chọn giữ nguyên màu, phần còn lại bị làm mờ. Chọn theo H và S lấy gần trọn bộ đồ, kể cả nếp gấp tối. Ngưỡng trên kênh R lấy thêm nền, lá cờ và mặt, vì mọi màu sáng, kể cả trắng và xám, đều có R lớn.
```

Hai điều rút ra:

- Ngưỡng trên kênh R không phân biệt được "đỏ nhiều" với "sáng": 30,2% ảnh có R ≥ 0,7 nhưng gần như không màu, với $S$ dưới 0,2.
- Bóng râm làm giảm $I$ nhưng gần như không đổi $H$. Vùng chọn theo $H$ có 7869 điểm sáng ($I \ge 0{,}5$) và 13268 điểm tối hơn.

Điều kiện $S \ge 0{,}4$ không thừa. Ở nơi gần như không có màu, $H$ không đáng tin:

```snippet
image
```

```output
bộ đồ cam: H  11.6, S 0.519, I 0.489
sọc đỏ: H 350.9, S 0.761, I 0.213
nền xám: H  34.7, S 0.022, I 0.661
nền: S trung bình 0.047
nền: H từ 0 đến 255 độ
```

Trên mảng nền xám, $S$ chỉ khoảng 0,05 nhưng $H$ nhảy từ 0° tới 255°: một chút nhiễu trong ba kênh đủ để xoay hướng của phần màu rất nhỏ đi bất kỳ góc nào. Với màu xám đúng nghĩa, $R = G = B$, mẫu số của $\theta$ bằng 0 và $H$ không xác định; với màu đen, cả $S$ cũng không xác định. Khi lập trình phải tự quy ước, ví dụ đặt bằng 0 như file ví dụ.

```figure
cols: 2
/images/xla/fig/c5-hsi-h.png | Kênh H như ảnh xám
/images/xla/fig/c5-hsi-hue.png | Mỗi điểm tô bằng màu thuần cùng H
caption: Sọc đỏ của lá cờ có H ≈ 351°, bộ đồ có H ≈ 12°: hai màu gần nhau nhưng ở hai đầu thang xám, một gần trắng, một gần đen. Ở hình phải, nền có S rất nhỏ nên H lúc cam lúc tím lam; mũ đen hiện màu đỏ chỉ vì quy ước H = 0 khi H không xác định.
```

Hình trên còn cho thấy một cái bẫy: $H$ là một góc, nên 351° và 12° thực ra chỉ cách nhau 21°. Lấy trung bình hay làm mờ kênh $H$ như một số thường sẽ cho kết quả sai; bài tập 5.5 ở cuối chương xoay quanh điều này.

> [!note] HSI, HSV và HSL trong thư viện
> Các thư viện thường không có HSI mà có hai mô hình họ hàng. OpenCV có HSV, với cường độ là $V = \max(R, G, B)$, và với ảnh 8 bit thì $H$ bị chia đôi để vừa 0 đến 179. Nhiều hộp chọn màu dùng HSL, với độ sáng là $(\max + \min)/2$. Cùng một màu, $S$ và thành phần độ sáng của ba mô hình này khác nhau, nên đừng trộn số của mô hình này vào công thức của mô hình kia.

> [!book] Đối chiếu giáo trình
> Hình 5.5 (tr.160) được chú thích là công cụ chọn màu dựa trên HSI, nhưng thẻ đang mở trong ảnh chụp ghi HSL, với thanh trượt *Lightness*. Ý của đoạn văn vẫn đúng: chọn màu bằng ba thanh độ màu, độ bão hòa, độ sáng.

## Tự kiểm tra

Đáp án được kiểm bằng file ví dụ của bài (snippet `exercise`).

**Câu 1.** Đổi màu xanh da trời $(R, G, B) = (0{,}3;\ 0{,}6;\ 0{,}9)$ sang HSI.

> [!hint] Gợi ý
> Tính $I$ và $S$ trước, rất nhanh. Với $\theta$, tử số âm nên góc lớn hơn 90°; nhớ xét $B$ với $G$.

> [!solution] Lời giải
> $I = 1{,}8/3 = 0{,}6$. $S = 1 - 3 \cdot 0{,}3/1{,}8 = 0{,}5$. Tử số $\tfrac{1}{2}[(-0{,}3) + (-0{,}6)] = -0{,}45$, mẫu số $\sqrt{0{,}09 + (-0{,}6)(-0{,}3)} = \sqrt{0{,}27} \approx 0{,}5196$, nên $\cos\theta \approx -0{,}866$ và $\theta = 150°$. Vì $B > G$, $H = 360° - 150° = 210°$: giữa lục lam (180°) và lam (240°).
>
> ```output
> câu 1: (210.0000, 0.5000, 0.6000)
> ```

**Câu 2.** Đổi $(H, S, I) = (200°;\ 0{,}5;\ 0{,}4)$ về RGB.

> [!hint] Gợi ý
> 200° nằm ở cung thứ hai. Trừ đi 120° được 80°; ở cung này kênh nhỏ nhất là $R$.

> [!solution] Lời giải
> $R = 0{,}4 \cdot 0{,}5 = 0{,}2$. $G = 0{,}4\,[1 + 0{,}5\cos 80°/\cos(-20°)] = 0{,}4 \cdot (1 + 0{,}5 \cdot 0{,}1736/0{,}9397) \approx 0{,}437$. $B = 1{,}2 - 0{,}2 - 0{,}437 = 0{,}563$.
>
> ```output
> câu 2: (0.2000, 0.4370, 0.5630)
> ```

**Câu 3.** Vì sao không tính được $H$ của màu $(0{,}5;\ 0{,}5;\ 0{,}5)$? Còn màu đen $(0, 0, 0)$ thì thành phần nào không xác định?

> [!hint] Gợi ý
> Thay vào mẫu số của $\theta$ và mẫu số của (5.3).

> [!solution] Lời giải
> Với xám, $R - G = R - B = G - B = 0$ nên cả tử và mẫu của $\theta$ bằng 0: không có phần màu thuần nào để đo góc. $S = 0$, $I = 0{,}5$ vẫn tính được. Với đen, $R + G + B = 0$ nên (5.3) chia cho 0: cả $H$ lẫn $S$ không xác định, chỉ có $I = 0$. File ví dụ quy ước các giá trị không xác định bằng 0.
>
> ```output
> câu 3: (0.0000, 0.0000, 0.5000)
> câu 3: (0.0000, 0.0000, 0.0000)
> ```

**Câu 4.** Màu $(0{,}6;\ 0{,}3;\ 0{,}3)$ sáng hơn màu $(0{,}3;\ 0;\ 0)$, nhưng màu nào có độ bão hòa cao hơn?

> [!hint] Gợi ý
> Tách mỗi màu thành phần xám và phần thuần.

> [!solution] Lời giải
> $(0{,}6;\ 0{,}3;\ 0{,}3)$ có phần xám 0,3 ở mỗi kênh, phần thuần chỉ $(0{,}3;\ 0;\ 0)$: $S = 0{,}3/1{,}2 = 0{,}25$, một màu hồng nhạt. $(0{,}3;\ 0;\ 0)$ không có phần xám: $S = 1$, một màu đỏ sẫm nhưng thuần. Độ bão hòa đo độ thuần của màu, không đo độ sáng.
>
> ```output
> câu 4: (0.0000, 0.2500, 0.4000)
> câu 4: (0.0000, 1.0000, 0.1000)
> ```

**Câu 5** (hỏi miệng). Muốn làm sáng một ảnh màu mà không đổi màu, nên tăng kênh nào trong HSI? Nếu cân bằng lược đồ xám riêng từng kênh R, G, B thì điều gì có thể xảy ra?

> [!solution] Lời giải
> Chỉ thay đổi kênh $I$, giữ nguyên $H$ và $S$, rồi đổi về RGB. Cân bằng riêng từng kênh R, G, B làm mỗi kênh dịch đi một lượng khác nhau, tỉ lệ giữa ba kênh thay đổi, nên màu bị lệch: một vùng trắng hơi ngả vàng chẳng hạn có thể thành trắng tinh hoặc ngả lam.

> [!sources]
> - Lê Thanh Hà, Giáo trình Xử lý ảnh: mục 5.2.3, tr.156-161; công thức (5.2)-(5.8), (5.12); Hình 5.3, 5.4, 5.5.
> - NumPy, `numpy.arccos`, `numpy.where`.
> - OpenCV, chuyển đổi màu `cv2.cvtColor` với `COLOR_RGB2HSV` (thang H của ảnh 8 bit).
> - Ảnh phi hành gia: NASA, phạm vi công cộng (xem `public/images/xla/samples/LICENSES.md`).
