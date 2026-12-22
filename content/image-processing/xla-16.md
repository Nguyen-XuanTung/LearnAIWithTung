---
id: xla-16
title: Ánh sáng và mắt người
format: lecture
---

Ô vuông nào sáng hơn: ô bên trái trên nền tối, hay ô bên phải trên nền sáng?

```figure
/images/xla/fig/c2-squares.png | Hai ô vuông giữa hai nền khác nhau
caption: Theo tr.34, ô trên nền tối có vẻ sáng hơn ô trên nền sáng.
```

Máy tính trả lời không cần nghĩ: cả hai ô đều có đúng một mức xám là 128.

```snippet
squares
```

```output
ô giữa trái : [128]
ô giữa phải: [128]
nền trái 40 | nền phải 215
```

Nối hai ô bằng một dải cũng mức 128 rồi nhìn lại:

```figure
/images/xla/fig/c2-squares-bridge.png | Hai ô được nối bằng dải cùng mức 128
caption: Cùng một ảnh, thêm một dải mức 128 ở giữa. Dải nối, ô trái và ô phải có cùng một con số.
```

Mắt người không đo độ sáng như một cái máy. Ảnh số làm ra để người xem, nên muốn biết ảnh cần bao nhiêu mức xám, bao nhiêu điểm ảnh, nén bỏ được gì, trước hết phải biết mắt nhìn ra sao. Đó là nội dung mục 2.1 của sách (tr.25-38).

## Ánh sáng và màu

Năm 1666, Newton cho ánh sáng mặt trời đi qua lăng kính và thấy nó tách thành một dải màu liên tục từ tím tới đỏ: ánh sáng trắng là tổng của nhiều ánh sáng màu (tr.25-26). Dải mắt người nhìn thấy, gọi là **phổ khả kiến** (visible spectrum), chỉ là một phần rất nhỏ của phổ điện từ, với bước sóng từ khoảng 0,43 μm tới 0,79 μm. Sách chia dải này thành sáu vùng: tím, xanh nước biển, xanh lá cây, vàng, cam và đỏ (tr.26).

Màu của một vật là ánh sáng nó phản xạ. Vật phản xạ đều mọi bước sóng thì trông xám hoặc trắng. Lá cây phản xạ chủ yếu bước sóng 0,50 μm tới 0,57 μm và hấp thụ phần còn lại, nên ta thấy lá màu xanh (tr.26-27).

Ánh sáng chỉ có một bước sóng trội hẳn gọi là **ánh sáng đơn sắc**. Thuộc tính duy nhất của nó là **cường độ** (intensity), và cường độ đơn sắc chính là **mức xám** (gray level) trong ảnh xám (tr.27).

Với ánh sáng màu, sách dùng ba đại lượng (tr.27):

| Đại lượng | Nghĩa |
| --- | --- |
| Độ trưng (radiance) | tổng năng lượng nguồn sáng phát ra, đơn vị watt |
| Độ chói (luminance) | cường độ sáng phát ra từ bề mặt nguồn |
| Độ sáng (brightness) | mức mắt người cảm nhận được |

Một đèn hồng ngoại có thể có độ trưng lớn nhưng độ sáng gần bằng 0, vì mắt không thấy hồng ngoại.

## Mắt người được cấu tạo ra sao

Mục 2.1.2 (tr.27-30) mô tả mắt như một khối gần cầu. Với xử lý ảnh, các con số sau là đáng nhớ:

| Bộ phận | Con số trong sách |
| --- | --- |
| Nhãn cầu | đường kính khoảng 20 mm |
| Con ngươi | đường kính đổi từ 2 tới 8 mm để điều tiết lượng sáng |
| Thủy tinh thể | hấp thụ khoảng 8% ánh sáng khả kiến; chặn mạnh hồng ngoại và tử ngoại |
| Hố võng mạc | vùng lõm giữa võng mạc, đường kính khoảng 1,5 mm |

Ảnh rơi lên **võng mạc**, nơi có hai loại tế bào cảm quang: **tế bào nón** (cones) và **tế bào que** (rods), tr.28-29.

| | Nón | Que |
| --- | --- | --- |
| Số lượng | 6 tới 7 triệu mỗi mắt | 75 tới 150 triệu mỗi mắt |
| Phân bố | dày nhất ở hố võng mạc | rộng khắp, dày nhất ở góc khoảng 20° |
| Dây thần kinh | mỗi tế bào một đầu dây | nhiều tế bào chung một đầu dây |
| Nhạy với | màu sắc, chi tiết | ánh sáng yếu, không phân biệt màu |
| Thị giác | chói (photopic) | tối (scotopic) |

Vì thế một bông hoa sặc sỡ ban ngày lại trông xám khi trời tối: ánh sáng yếu chỉ kích hoạt được tế bào que (tr.29). **Điểm mù** là chỗ dây thần kinh đi ra khỏi mắt, không có tế bào cảm quang nào.

Tế bào nón có ba loại, mỗi loại đáp ứng tốt nhất với một khoảng bước sóng: khoảng 400 tới 500 nm, 500 tới 600 nm và 600 tới 700 nm (tr.30). Mắt kết hợp đáp ứng của ba loại trên một vùng nhỏ để ra màu, nên ảnh màu chỉ cần ba kênh. Bài [Màu sắc và mô hình RGB](/#/lesson/xla-33) đi tiếp từ đây.

> [!book] Đối chiếu giáo trình
> - Tr.27 viết giác mạc là "lớp mô cứng trong suốt", rồi câu sau lại nói giác mạc và màng cứng "chắn không cho ánh sáng truyền qua". Hai câu mâu thuẫn: ánh sáng phải đi qua giác mạc mới vào được mắt.
> - Ở tr.27-30, chữ "mi mắt" trong "sợi gắn với mi mắt" và "sợi cơ mi mắt" nhiều khả năng là thể mi (ciliary body), phần cơ giữ và kéo thủy tinh thể, không phải mí mắt.
> - Tr.30 gọi ba loại tế bào nón là S, I và L. Tài liệu tiếng Anh thường gọi là S, M, L, theo bước sóng ngắn, vừa và dài. Cũng ở tr.30, "từ cực tím cho đến màu xanh lục" của nón S nên đọc là tới màu lam.
>
> Phần giải phẫu này không ảnh hưởng tới các phép tính trong khóa học. Nếu cần trả lời trong bài thi, hãy hỏi giảng viên cách dùng từ mà lớp thống nhất.

## Ảnh hình thành trong mắt

Thủy tinh thể khác thấu kính máy ảnh ở chỗ nó mềm. Nhìn xa, cơ kéo nó dẹt ra; nhìn gần, nó dày lên. Khoảng cách từ tâm thủy tinh thể tới võng mạc đổi trong khoảng từ 17 mm xuống 14 mm. Với vật xa hơn khoảng 3 m, thủy tinh thể ít phải điều tiết nhất (tr.30-31).

Kích thước ảnh trên võng mạc tính bằng hai tam giác đồng dạng. Vật cao $H$ ở cách mắt $D$ cho ảnh cao $h$ với

$$
\frac{h}{17\ \text{mm}} = \frac{H}{D}
$$

**Tính tay.** Một người cao 1,6 m đứng cách 8 m: $h = 17 \cdot 1{,}6/8 = 3{,}4$ mm.

```snippet
retina
```

```output
vật 1.6 m ở 8.0 m: ảnh 3.40 mm
vật 1.6 m ở 3.0 m: ảnh 9.07 mm
vật 0.2 m ở 8.0 m: ảnh 0.43 mm
hố võng mạc 1.5 mm phủ vật cao 0.71 m ở 8 m
```

Ảnh người cao 3,4 mm, hơn gấp đôi đường kính 1,5 mm của hố võng mạc, nơi tế bào nón dày nhất. Ở 8 m, vùng đó chỉ phủ một vật cao khoảng 0,71 m.

Công thức này dùng 17 mm, đúng cho vật ở xa; vật ở gần 3 m thì thủy tinh thể đã điều tiết và khoảng cách ngắn hơn, nên dòng thứ hai chỉ là ước lượng.

### Thích nghi độ sáng

Phạm vi cường độ mắt cảm nhận được rất rộng, từ ngưỡng nhìn trong tối tới mức chói. Thực nghiệm cho thấy **độ sáng chủ quan** (subjective brightness) gần với một hàm log của cường độ sáng tới mắt. Với thị giác chói, phạm vi thích nghi khoảng $10^6$ lần (tr.31).

Nhưng mắt không nhìn hết phạm vi đó cùng lúc. Ở mỗi thời điểm, mắt đặt ở một **mức thích nghi** $B_a$ và chỉ phân biệt được một khoảng hẹp quanh mức này; cường độ dưới khoảng đó trông đen hết (tr.31-32). Tắt đèn trong phòng thì thoạt đầu không thấy gì, một lúc sau mới thấy dần: đó là lúc $B_a$ hạ xuống theo môi trường mới.

Hàm log này là lý do bài [Ảnh âm tính và luật số mũ](/#/lesson/xla-22) dùng các biến đổi log và lũy thừa để kéo giãn vùng tối hoặc vùng sáng của ảnh.

### Phân biệt hai độ sáng gần nhau

Thí nghiệm ở tr.32-33 cho người nhìn một tấm sáng đều cường độ $I$, chính giữa có một hình tròn sáng hơn một lượng $\Delta I$. Với $\Delta I$ nhỏ, người xem không thấy hình tròn; tăng dần $\Delta I$ thì tới lúc thấy. Gọi $\Delta I_c$ là mức tăng mà người xem nhận ra trong khoảng 50% số lần thử. Đại lượng

$$
\frac{\Delta I_c}{I}
$$

gọi là **tỉ lệ Weber**. Tỉ lệ nhỏ nghĩa là chỉ cần thay đổi vài phần trăm đã thấy: phân biệt tốt. Theo Hình 2.7 của sách, tỉ lệ này lớn khi nền tối và nhỏ dần khi nền sáng lên, và tế bào nón phân biệt tốt hơn tế bào que.

**Tính tay.** Điều quan trọng là bước thấy được tỉ lệ với nền, không cố định. Giả sử tỉ lệ Weber là 0,02. Đây là con số giả định để minh họa, không phải số của sách. Trên nền 50 cần tăng thêm $0{,}02 \cdot 50 = 1$; trên nền 200 cần tăng 4.

Nếu mỗi bước nhân cường độ với $1 + w$, thì số bước đi từ 1 tới 256 là $n$ thỏa $(1 + w)^n = 256$, tức $n = \ln 256 / \ln(1 + w)$.

```snippet
weber
```

```output
nền I =  10: cần thêm ΔI = 0.2
nền I =  50: cần thêm ΔI = 1.0
nền I = 200: cần thêm ΔI = 4.0
w = 0.02: từ 1 tới 256 có 280 bậc phân biệt
w = 0.05: từ 1 tới 256 có 114 bậc phân biệt
```

Với các giả định này, số bậc mắt phân biệt được nằm cỡ vài trăm, cùng cỡ với 256 mức của ảnh 8 bit. Bài [Lượng tử hóa và mức xám](/#/lesson/xla-19) cho thấy chuyện gì xảy ra khi số mức quá ít so với mắt.

### Độ sáng cảm nhận phụ thuộc xung quanh

Độ sáng mắt thấy không chỉ phụ thuộc cường độ của vật mà còn phụ thuộc vùng xung quanh và biên của vật (tr.33-34). Hai ô vuông ở đầu bài là một ví dụ, giống Hình 2.9 của sách. Ví dụ thứ hai là các dải đều nhau, giống Hình 2.8:

```figure
/images/xla/fig/c2-mach.png | Tám dải, mỗi dải một mức xám đều
caption: Mỗi dải có đúng một mức xám, từ 40 tới 250, bước 30. Theo tr.33, mắt lại cảm nhận mỗi dải sáng hơn hoặc tối hơn ở phần rìa so với phần bên trong.
```

Hiện tượng này thường gọi là **dải Mach** (Mach bands). Số liệu thật thì phẳng. Điều thú vị là một phép xử lý ảnh quen thuộc, làm sắc nét bằng Laplace như trong bài [Toán tử la bàn và Laplace](/#/lesson/xla-41), tạo ra đúng kiểu vượt lố này trên số liệu thật:

```snippet
mach
```

```output
số liệu quanh mép 70|100: [ 70  70  70  70 100 100 100 100]
sau khi trừ nửa Laplace : [ 70  70  70  55 115 100 100 100]
```

```figure
cols: 2
/images/xla/fig/c2-mach-sharp.png | Sau khi trừ nửa Laplace
/images/xla/fig/c2-mach-profile.png | Một hàng của hai ảnh
caption: Đường liền là số liệu gốc, bậc thang phẳng. Đường đứt sau khi làm sắc nét: tối hơn ngay trước mỗi mép và sáng hơn ngay sau mép, giống điều mắt thấy ở ảnh gốc.
```

Đây chỉ là một sự giống nhau để dễ nhớ, không phải mô hình của mắt. Nhưng nó giải thích vì sao ảnh làm sắc nét vừa phải trông rõ hơn: phép lọc nhấn thêm đúng chỗ mắt vốn đã nhạy.

### Ảo giác

Mắt còn tự "thấy" những thứ không có trong ảnh, hoặc thấy sai hình dạng (tr.35-36). Hình dưới chỉ có bốn hình tròn đen, mỗi hình khuyết một góc tư, như mô tả Hình 2.10 (trái trên) của sách:

```figure
/images/xla/fig/c2-kanizsa.png | Bốn hình tròn khuyết góc
caption: Không có cạnh nào được vẽ, nhưng theo tr.35 ta có thể cảm thấy một hình vuông có bốn đỉnh ở tâm bốn hình tròn.
```

Sách kể thêm ba ảo giác: vài đoạn thẳng khiến mắt thấy một hình tròn ở giữa, hai đoạn dài bằng nhau trông như khác nhau, và các đường chéo song song trông như không song song.

### Hàm cảm nhận tương phản

Thị lực là khả năng phân biệt chi tiết. Trong các yếu tố ảnh hưởng tới nó, sách coi **độ tương phản** là quan trọng nhất cho thiết kế màn hình, và hiểu nó còn giúp nén và truyền ảnh hiệu quả (tr.36).

Để đo, người ta dùng **mẫu sổ dọc** (grating pattern): các sọc sáng tối mà độ sáng theo chiều ngang là một hàm sin. Độ tương phản của mẫu là

$$
C = \frac{L_{max} - L_{min}}{L_{max} + L_{min}}
$$

với $C$ từ 0 tới 1. Dùng hàm sin thì đổi được độ tương phản mà vẫn giữ nguyên độ sáng trung bình.

**Tính tay.** Mẫu có trung bình 100, sáng nhất 150, tối nhất 50: $C = (150 - 50)/(150 + 50) = 0{,}5$.

```snippet
contrast
```

```output
C = 1.0: Lmax 200, Lmin 0, trung bình 100
  (Lmax - Lmin)/(Lmax + Lmin) = 1.00
  (Lmin - Lmax)/(Lmin + Lmax) = -1.00
C = 0.5: Lmax 150, Lmin 50, trung bình 100
  (Lmax - Lmin)/(Lmax + Lmin) = 0.50
  (Lmin - Lmax)/(Lmin + Lmax) = -0.50
```

```figure
cols: 2
/images/xla/fig/c2-grating-10.png | C = 1
/images/xla/fig/c2-grating-05.png | C = 0,5
caption: Hai mẫu sổ dọc cùng chu kỳ, cùng độ sáng trung bình. Để hiển thị, L được nhân với 1,275 để đưa 0..200 về 0..255; nhân cả tử và mẫu với cùng một số thì C không đổi.
```

```figure
/images/xla/fig/c2-grating-profile.png | Độ sáng theo chiều ngang
caption: Hai đường sin quanh cùng mức trung bình 100, đường ngang mảnh.
```

> [!book] Đối chiếu giáo trình
> Tr.36 in công thức là $C = (L_{min} - L_{max})/(L_{min} + L_{max})$, ngay sau đó lại nói $C$ nằm trong khoảng 0 tới 1. Theo đúng thứ tự in, tử số luôn âm hoặc bằng 0, nên $C$ không bao giờ dương, như dòng thứ ba của kết quả trên. Thứ tự $L_{max} - L_{min}$ ở tử số mới cho $C$ từ 0 tới 1. Bài này dùng thứ tự đó; hãy hỏi giảng viên dạng mà lớp dùng.

**Tần số không gian** là số chu kỳ sáng tối trong một độ góc nhìn, đơn vị chu kỳ/độ (cycles per degree). Cùng một mẫu sọc, càng đứng xa thì càng nhiều chu kỳ lọt vào một độ. Ở khoảng cách $d$, một độ góc nhìn ứng với đoạn dài $2d\tan(0{,}5°)$ trên màn hình.

**Tính tay.** Ở 50 cm, một độ ứng với $2 \cdot 500 \cdot 0{,}008727 \approx 8{,}73$ mm. Mẫu sọc có chu kỳ 1 mm vì thế có khoảng 8,7 chu kỳ/độ.

```snippet
cpd
```

```output
ở 30 cm: 1 độ = 5.24 mm
  sọc chu kỳ 1 mm: 5.2 chu kỳ/độ
  80 chu kỳ/độ: điểm ảnh 0.0327 mm,
  tức 776 điểm mỗi inch
ở 50 cm: 1 độ = 8.73 mm
  sọc chu kỳ 1 mm: 8.7 chu kỳ/độ
  80 chu kỳ/độ: điểm ảnh 0.0545 mm,
  tức 466 điểm mỗi inch
```

Với mỗi tần số, giảm dần độ tương phản cho tới khi người xem không còn thấy sọc. Độ tương phản lúc đó là **độ cảm nhận tương phản** (contrast sensitivity) ở tần số ấy; theo cách định nghĩa của sách, giá trị càng thấp thì mắt phân biệt càng tốt (tr.37). Theo Hình 2.13 của sách (tr.38):

- mắt phân biệt tốt nhất quanh 8 chu kỳ/độ;
- trên khoảng 80 chu kỳ/độ thì mắt hầu như không còn phân biệt được;
- vì vậy mắt hoạt động như một **bộ lọc thông thấp**.

Lấy con số 80 chu kỳ/độ của sách và tính như trên: mỗi chu kỳ cần hai điểm ảnh, một sáng một tối, nên ở 50 cm, điểm ảnh nhỏ hơn khoảng 0,055 mm thì mắt không còn tách được hai điểm cạnh nhau. Đây là cách nghĩ cho câu hỏi về độ phân giải và khoảng cách xem trong bài [Ảnh số, lấy mẫu và lượng tử hóa](/#/lesson/xla-01).

Bạn có thể tự thử với biểu đồ dưới: tần số tăng dần từ trái sang phải, độ tương phản giảm dần từ dưới lên trên.

```snippet
chart
```

```output
tần số: 0.005 tới 0.250 chu kỳ/điểm
tương phản: đỉnh 0.003, đáy 1.000
12 hàng trên cùng thành phẳng
  khi làm tròn về số nguyên 0..255
```

```figure
/images/xla/fig/c2-csf-chart.png | Tần số tăng sang phải, độ tương phản giảm lên trên
caption: Trên mỗi hàng, độ tương phản như nhau; trên mỗi cột, tần số như nhau. Ranh giới chỗ sọc biến mất vẽ ra độ nhạy của chính mắt bạn. Tần số theo chu kỳ/độ còn tùy khoảng cách xem và kích thước màn hình.
```

Theo Hình 2.13 của sách, ranh giới này sẽ lên cao nhất quanh tần số mắt nhạy nhất và hạ thấp ở phía tần số rất cao, bên phải. Với 12 hàng trên cùng, biên độ dưới nửa mức xám nên ảnh 8 bit làm tròn thành phẳng hẳn; ở đó không thấy sọc là do ảnh, không phải do mắt.

> [!book] Đối chiếu giáo trình
> Sách định nghĩa độ cảm nhận tương phản là chính ngưỡng tương phản, nên giá trị nhỏ là tốt và Hình 2.13 có điểm thấp nhất ở 8 chu kỳ/độ (tr.37-38). Nhiều tài liệu tiếng Anh lại định nghĩa contrast sensitivity là nghịch đảo của ngưỡng, nên đồ thị của họ có đỉnh chứ không có đáy. Hai cách nói cùng một điều; khi đọc đồ thị hãy xem trục dọc là ngưỡng hay nghịch đảo của ngưỡng.

## Điều này dùng vào đâu trong xử lý ảnh

- **Độ sáng cảm nhận theo log**: các biến đổi log và lũy thừa trong bài [Ảnh âm tính và luật số mũ](/#/lesson/xla-22).
- **Tỉ lệ Weber**: chọn số mức xám đủ cho mắt, trong bài [Lượng tử hóa và mức xám](/#/lesson/xla-19).
- **Dải Mach**: làm sắc nét ảnh bằng Laplace, trong bài [Toán tử la bàn và Laplace](/#/lesson/xla-41).
- **Mắt là bộ lọc thông thấp**: JPEG lượng tử các hệ số tần số cao thô hơn, trong bài [Chuẩn nén JPEG](/#/lesson/xla-14).

## Tự kiểm tra

**Câu 1.** Một tòa nhà cao 30 m, nhìn từ 300 m. Ảnh của nó trên võng mạc cao bao nhiêu, và có lọt vào hố võng mạc không?

> [!hint] Gợi ý
> Dùng $h = 17 \cdot H/D$ với $H$ và $D$ cùng đơn vị mét, $h$ ra milimét.

> [!solution] Lời giải
> $h = 17 \cdot 30/300 = 1{,}7$ mm. Lớn hơn đường kính 1,5 mm của hố võng mạc một chút, nên không lọt hẳn vào vùng nhìn rõ nhất.

**Câu 2.** Một mẫu sổ dọc có $L_{max} = 120$ và $L_{min} = 80$. Tính độ tương phản theo hai thứ tự của tử số.

> [!solution] Lời giải
> $(120 - 80)/(120 + 80) = 40/200 = 0{,}2$. Theo thứ tự in ở tr.36 thì ra $-0{,}2$, ngoài khoảng 0 tới 1 mà sách nói.

**Câu 3.** Ngồi cách màn hình 40 cm, nhìn một mẫu sọc chu kỳ 0,5 mm. Tần số không gian là bao nhiêu chu kỳ/độ? Mắt có phân biệt được các sọc không, theo hai con số của sách?

> [!hint] Gợi ý
> $\tan(0{,}5°) \approx 0{,}008727$.

> [!solution] Lời giải
> Một độ ứng với $2 \cdot 400 \cdot 0{,}008727 \approx 6{,}98$ mm, nên có $6{,}98/0{,}5 \approx 14$ chu kỳ/độ. Con số này thấp hơn nhiều so với 80 chu kỳ/độ, nên các sọc thấy được nếu độ tương phản đủ.

**Câu 4.** Giảng viên hỏi: "Vì sao trong phòng tối bạn vẫn thấy hình dạng đồ vật nhưng khó nói chúng màu gì?"

> [!solution] Gợi ý trả lời
> Ánh sáng yếu chỉ kích hoạt tế bào que, loại nhạy với ánh sáng yếu nhưng không phân biệt màu; tế bào nón cần nhiều ánh sáng hơn nên không hoạt động. Đó là thị giác tối (scotopic), tr.29.

**Câu 5.** Giả sử tỉ lệ Weber là 0,05. Trên nền cường độ 80, cần tăng ít nhất bao nhiêu để thấy khác biệt? Trên nền 160 thì sao?

> [!solution] Lời giải
> $0{,}05 \cdot 80 = 4$ và $0{,}05 \cdot 160 = 8$. Nền sáng gấp đôi thì bước thấy được cũng gấp đôi.

> [!sources]
> - Lê Thanh Hà, Giáo trình Xử lý ảnh: chương 2, mục 2.1, tr.25-38.
> - Mọi ảnh trong bài do tệp ví dụ xla-16.py và scripts/gen_xla_figures.py tạo ra; không dùng hình của sách.
