---
id: xla-33
title: Màu sắc và mô hình RGB
format: lecture
---

Máy ảnh không lưu "màu cam" hay "màu đỏ". Nó lưu ba ảnh xám: một ảnh cho biết mỗi điểm có bao nhiêu đỏ, một ảnh cho lục, một ảnh cho lam. Vì sao ba là đủ? Câu trả lời nằm ở mắt người. Chương 5 của giáo trình mở đầu bằng đúng câu hỏi đó (mục 5.1, tr.151-153), rồi dựng mô hình màu đầu tiên, RGB (mục 5.2.1, tr.153-155).

```figure
cols: 4
/images/xla/fig/c5-ch-rgb.png | Ảnh màu
/images/xla/fig/c5-ch-r.png | Kênh R
/images/xla/fig/c5-ch-g.png | Kênh G
/images/xla/fig/c5-ch-b.png | Kênh B
caption: Một ảnh màu và ba ảnh thành phần của nó, mỗi kênh hiện như một ảnh xám: chỗ sáng là chỗ có nhiều màu đó. Bộ đồ cam sáng ở kênh R nhưng tối ở kênh B; nền xám sáng gần như nhau ở cả ba kênh.
```

## Ba loại tế bào nón

Võng mạc có từ 6 đến 7 triệu **tế bào nón** (*cone*), loại tế bào lo phần cảm nhận màu (tr.151). Có ba loại: khoảng 65% nhạy nhất với ánh sáng đỏ, 33% nhạy nhất với lục và chỉ khoảng 2% nhạy nhất với lam. Mỗi loại không chỉ phản ứng ở một bước sóng mà trên cả một dải rộng, và dải của nón đỏ chồng lên dải của nón lục khá nhiều.

Từ đó có một hệ quả quan trọng (tr.151-152). Ánh sáng vàng đơn sắc bước sóng 580 nm kích thích nón đỏ và nón lục gần như ngang nhau. Một hỗn hợp ánh sáng đỏ và ánh sáng lục, không có chút 580 nm nào, cũng có thể kích thích hai loại nón y như vậy. Mắt nhận cùng ba tín hiệu nên thấy cùng một màu vàng. Nói cách khác, mắt thu cả một phổ ánh sáng về **ba con số**, và hai phổ khác nhau cho cùng ba con số thì trông giống hệt nhau.

Đó là lý do ba màu cơ bản đủ cho màn hình: chỉ cần tạo ra đúng ba tín hiệu mà mắt sẽ nhận, không cần tái tạo cả phổ. Năm 1931, Ủy ban Quốc tế về Chiếu sáng (CIE) chuẩn hóa ba màu cơ bản là ánh sáng đơn sắc lam 435,8 nm, lục 546,1 nm và đỏ 700 nm (tr.152). Giáo trình dùng tên tiếng Anh cho các màu (*Red*, *Green*, *Blue*, ...) để khớp với tài liệu tham khảo; bài này viết đỏ, lục, lam và ghi tên tiếng Anh ở những chỗ cần đối chiếu.

> [!book] Đối chiếu giáo trình
> Ở tr.151, loại nón chiếm 2% được nói là nhạy với "ánh sáng xanh lục". Theo ba màu cơ bản liệt kê ngay sau đó (tr.152), đây là nón lam. Câu kế tiếp lại dùng "xanh lục" cho dải 540 đến 550 nm, tức màu lục, và nói dải này chỉ làm nón "xanh lục" phản ứng. Nhưng chính đoạn ở tr.152 cho biết phổ hấp thụ của nón đỏ và nón lục chồng lấn nhiều, nên ở 540 đến 550 nm nón đỏ cũng phản ứng đáng kể; cảm giác màu lục đến từ tỉ lệ giữa phản ứng của các loại nón, không phải vì chỉ một loại phản ứng. Gặp chữ "xanh lục" trong chương này, hãy xem ngữ cảnh để biết sách nói lục hay lam, và hỏi giảng viên nếu một câu hỏi dựa vào câu này.

## Trộn màu ánh sáng, trộn màu thuốc nhuộm

Có hai cách trộn màu, và chúng cho kết quả ngược nhau (tr.152-153).

**Trộn màu ánh sáng là phép cộng.** Chiếu ba đèn đỏ, lục, lam lên một bức tường đen. Chỗ hai đèn chồng lên nhau, ánh sáng của chúng cộng lại: đỏ cộng lục ra vàng (*Yellow*), lục cộng lam ra lục lam (*Cyan*), đỏ cộng lam ra đỏ tươi (*Magenta*). Cả ba với cường độ thích hợp ra trắng. Vàng, lục lam và đỏ tươi gọi là **màu thứ cấp** của ánh sáng.

**Trộn màu thuốc nhuộm là phép trừ.** Giấy trắng phản xạ cả ba màu ánh sáng. Mỗi màu cơ bản của thuốc nhuộm hút đúng một màu cơ bản của ánh sáng và phản xạ hai màu còn lại (tr.152): mực lục lam hút đỏ, mực đỏ tươi hút lục, mực vàng hút lam. Vì vậy màu cơ bản của thuốc nhuộm là lục lam, đỏ tươi và vàng, còn màu thứ cấp của nó là đỏ, lục và lam. Ba mực chồng lên nhau hút hết, còn lại đen.

```figure
cols: 2
/images/xla/fig/c5-mix-light.png | Ba đèn chiếu lên nền đen: trộn cộng
/images/xla/fig/c5-mix-ink.png | Ba mực in trên giấy trắng: trộn trừ
caption: Mỗi điểm của hai hình được tính trong file ví dụ: cộng các đèn với nhau, hoặc nhân tỉ lệ phản xạ của giấy với từng lớp mực. Bố cục theo Hình 5.1 (tr.153).
```

Tính tay một vùng: chỗ mực vàng chồng lên mực đỏ tươi. Giấy trắng phản xạ cả ba kênh, $(1, 1, 1)$, rồi mực vàng giữ đỏ và lục, xóa lam: còn $(1, 1, 0)$. Mực đỏ tươi xóa tiếp lục: còn $(1, 0, 0)$, tức đỏ. Mỗi lớp mực là một phép nhân từng kênh với 0 hoặc 1, nên thứ tự chồng mực không quan trọng.

```snippet
mix
```

```output
trên       đèn (0,1,0)  mực (1,1,0)
trên+trái  đèn (1,1,0)  mực (1,0,0)
trên+phải  đèn (0,1,1)  mực (0,1,0)
trái+phải  đèn (1,0,1)  mực (0,0,1)
cả ba      đèn (1,1,1)  mực (0,0,0)
```

> [!book] Đối chiếu giáo trình
> Tr.152 viết "Magenta (Red kết hợp với Green)", rồi ngay sau đó "Yellow (Red kết hợp với Green)". Hai màu khác nhau không thể cùng là đỏ cộng lục. Đỏ tươi là đỏ cộng **lam**, đúng như vùng chồng của vòng đỏ và vòng lam trong Hình 5.1 (trái) của sách và trong hình trên.

Màn hình làm phép cộng (tr.153). Mỗi điểm ảnh của tivi màu kiểu cũ là một bộ ba điểm phốt pho phát đỏ, lục, lam; cường độ của từng điểm do một súng điện tử điều khiển. Màn hình LCD hay OLED thay phốt pho bằng các điểm con, nhưng ý tưởng vẫn là cộng ba màu cơ bản. Máy in thì làm phép trừ, nên phải đổi màu sang hệ CMY hoặc CMYK (mục 5.2.2).

## Khối lập phương RGB

Một **mô hình màu** (*color model*) là cách biểu diễn màu bằng toán: chọn một hệ tọa độ, mỗi màu là một điểm trong đó (tr.153). Thiết bị thu và hiển thị ảnh dùng RGB, máy in dùng CMY hay CMYK, còn HSI gần với cách người mô tả màu nên hợp với phần mềm chỉnh ảnh (tr.153-154).

Trong mô hình RGB, ba trục là đỏ, lục, lam, mỗi trục chuẩn hóa từ 0 đến 1. Mọi màu nằm trong một khối cạnh 1 (Hình 5.2, tr.154; sách gọi là hình hộp, nhưng các cạnh dài bằng nhau nên đây là khối lập phương):

- gốc $(0, 0, 0)$ là đen, góc xa gốc nhất $(1, 1, 1)$ là trắng;
- ba góc nằm trên ba trục là đỏ, lục, lam;
- ba góc còn lại, mỗi góc có hai thành phần bằng 1, là vàng, lục lam và đỏ tươi;
- **đường chéo** nối đen với trắng gồm các điểm $(t, t, t)$: ba kênh bằng nhau, đó là các mức xám.

```figure
cols: 2
/images/xla/fig/c5-cube-white.png | Nhìn từ góc White
/images/xla/fig/c5-cube-black.png | Nhìn từ góc Black
caption: Mỗi điểm trên mặt khối được tô đúng màu (R, G, B) của nó. Nhìn dọc đường chéo xám từ góc trắng, ta thấy ba mặt chạm góc trắng; nhìn từ góc đen, thấy ba mặt chạm góc đen. Đường chéo co lại thành một điểm ở giữa hình.
```

Muốn thấy cả đường chéo, cắt khối bằng mặt phẳng $R = G$. Mặt cắt này đi qua bốn đỉnh đen, lam, trắng, vàng:

```figure
/images/xla/fig/c5-cube-slice.png | Lát cắt R = G của khối RGB
caption: Nét đứt là đường chéo xám từ đen tới trắng. Phía trên đường chéo, B lớn hơn R và G nên màu ngả lam; phía dưới ngả vàng.
```

```snippet
cube
```

```output
Black    (0, 0, 0)  cách gốc 0.000
Yellow   (1, 1, 0)  cách gốc 1.414
White    (1, 1, 1)  cách gốc 1.732
(0.5, 0.5, 0.5) -> mức xám 128
```

Mỗi màu là một vectơ tính từ gốc tọa độ (tr.154). Hai hệ quả hay dùng:

- Nhân một màu với $k$ trong khoảng $(0, 1)$ là đi dọc vectơ đó về phía đen. Ví dụ $(0{,}8;\ 0{,}4;\ 0{,}2)$ nhân 0,5 thành $(0{,}4;\ 0{,}2;\ 0{,}1)$, vẫn tỉ lệ 4 : 2 : 1 giữa ba kênh: cùng sắc cam nhưng tối hơn. Mục 5.3.1 dùng đúng tính chất này để giảm độ sáng ảnh màu.
- Màu càng gần đường chéo thì càng nhạt, gần với xám; càng xa đường chéo càng đậm. Mô hình HSI (mục 5.2.3) biến khoảng cách này thành độ bão hòa.

## Ba kênh là ba ảnh xám

Ảnh RGB gồm ba **ảnh thành phần**, mỗi ảnh ứng với một màu cơ bản (tr.155). Trong NumPy, ảnh $M \times N$ là mảng cỡ $M \times N \times 3$, và `anh[:, :, 0]` là kênh R. Với máy tính, mỗi kênh chỉ là một ảnh xám bình thường. Bài [Pixel và ma trận ảnh](/#/lesson/xla-20) đã đọc một điểm trên bộ đồ cam; ở đây ta nhìn một khối nhỏ ở mép lá cờ.

```figure
cols: 1
/images/xla/fig/c5-ch-zoom.png | Một góc lá cờ, phóng to 8 lần
caption: Hàng 124 đến 159, cột 22 đến 57 của ảnh: sọc đỏ chạy chéo, sọc trắng ở bên trái và một phần bộ đồ cam ở dưới. Ô viền xanh là khối 4 × 4 điểm ảnh bắt đầu ở hàng 140, cột 38.
```

```matrix
[Kênh R | shade=255]
157 131 114 116
165 145 125 116
167 157 145 126
170 164 161 142
[Kênh G | shade=255]
114 57 13 12
131 92 39 11
142 117 83 31
148 133 115 72
[Kênh B | shade=255]
110 47 17 30
127 84 26 20
137 110 74 23
144 130 113 58
caption: Cùng khối 4 × 4 trong ba kênh. Góc trên phải (sọc đỏ): R khoảng 116, G và B chỉ 12 đến 30. Góc dưới trái (sọc trắng): cả ba kênh từ 144 đến 170, gần bằng nhau.
```

Đọc ba ma trận cùng lúc:

- Ở góc trên phải, R lớn hơn hẳn G và B: màu đỏ sẫm của sọc đỏ.
- Ở góc dưới trái, ba kênh gần bằng nhau và khá lớn: màu gần với xám sáng, tức sọc trắng của lá cờ trong ảnh chụp, không phải trắng tuyệt đối 255.
- Đi từ góc dưới trái lên góc trên phải, R chỉ giảm từ 170 xuống 116, còn G giảm từ 148 xuống 12. Biên giữa hai sọc vì thế hiện rất rõ ở kênh G và B nhưng mờ ở kênh R. Một thuật toán tách cạnh chỉ nhìn kênh R sẽ gần như bỏ sót biên này.

```snippet
channels
```

```output
bộ đồ cam (260, 60): R 220, G 94, B 60
nền xám (60, 280): R 172, G 169, B 165
trung bình: R 141.6, G 105.8, B 96.5
```

## Độ sâu điểm ảnh

Số bit dùng để biểu diễn một điểm ảnh gọi là **độ sâu điểm ảnh** (*pixel depth*, tr.155). Mỗi kênh 8 bit thì mỗi điểm 24 bit; ảnh RGB 24 bit được gọi là **ảnh màu toàn sắc** (*full-color*). Số màu biểu diễn được:

$$
(2^8)^3 = 16\,777\,216
$$

Để thấy độ sâu ảnh hưởng thế nào, ta lượng tử hóa từng kênh bằng bộ lượng tử đều (2.5)-(2.6) của bài [Lượng tử hóa và mức xám](/#/lesson/xla-19), với 32, 4 và 2 mức.

```snippet
depth
```

```output
24 bit (8/kênh): tối đa 16.777.216 màu
   ảnh dùng 55.197 màu, lệch tối đa 0
15 bit (5/kênh): tối đa 32.768 màu
   ảnh dùng 3.171 màu, lệch tối đa 4
6 bit (2/kênh): tối đa 64 màu
   ảnh dùng 31 màu, lệch tối đa 32
3 bit (1/kênh): tối đa 8 màu
   ảnh dùng 7 màu, lệch tối đa 64
```

```figure
cols: 4
/images/xla/fig/c5-depth-24.png | 24 bit
/images/xla/fig/c5-depth-15.png | 15 bit
/images/xla/fig/c5-depth-6.png | 6 bit
/images/xla/fig/c5-depth-3.png | 3 bit
caption: Ở 15 bit, mỗi kênh lệch nhiều nhất 4 mức và mắt không phân biệt được với ảnh gốc. Ở 6 bit xuất hiện viền giả trên mặt, tóc và nền. Ở 3 bit mỗi kênh chỉ còn hai mức 64 và 191, nên mọi màu đều là đỉnh của một khối lập phương nhỏ nằm trong khối RGB.
```

Hai điều đáng chú ý:

- Ảnh 320 × 320 có 102.400 điểm, nên dù 24 bit cho phép 16,7 triệu màu, ảnh không thể dùng quá 102.400 màu. Thực tế nó dùng 55.197 màu, khoảng 0,33% số màu có thể. Độ sâu điểm ảnh nói ảnh **có thể** chứa bao nhiêu màu, không phải nó chứa bao nhiêu.
- Bớt từ 8 xuống 5 bit mỗi kênh, tức 15 thay vì 24 bit mỗi điểm, tiết kiệm 37,5% dung lượng mà hầu như không thấy khác. Giảm tiếp thì viền giả xuất hiện trước tiên ở những vùng màu chuyển dần, như da mặt và nền, giống hệt hiện tượng ở ảnh xám.

## Tự kiểm tra

Đáp án được kiểm bằng file ví dụ của bài (snippet `exercise`).

**Câu 1.** Đỉnh nào của khối RGB có đúng hai thành phần bằng 1? Mỗi đỉnh đó là trộn cộng của hai màu cơ bản nào?

> [!hint] Gợi ý
> Đếm số 1 trong bộ ba $(R, G, B)$. Thành phần nào bằng 1 thì đèn màu đó đang bật hết cỡ.

> [!solution] Lời giải
> Vàng $(1, 1, 0)$ là đỏ cộng lục, lục lam $(0, 1, 1)$ là lục cộng lam, đỏ tươi $(1, 0, 1)$ là đỏ cộng lam. Đó chính là ba màu cơ bản của thuốc nhuộm.
>
> ```output
> câu 1: ['Yellow', 'Cyan', 'Magenta']
> ```

**Câu 2.** Một định dạng 16 bit hay gặp trên các màn hình nhỏ chia 5 bit cho đỏ, 6 bit cho lục, 5 bit cho lam. Định dạng này biểu diễn được bao nhiêu màu? Thử đoán vì sao bit thừa ra được dành cho kênh lục.

> [!hint] Gợi ý
> Số màu là tích số mức của ba kênh. Về câu sau: trong ba màu cơ bản, mắt nhạy với độ sáng của màu nào nhất?

> [!solution] Lời giải
> $2^5 \cdot 2^6 \cdot 2^5 = 2^{16} = 65\,536$ màu. Mắt nhạy với độ sáng của lục nhất, nên sai số ở kênh lục dễ thấy nhất. Chính vì vậy, trong công thức độ sáng $Y$ của YCbCr, hệ số của lục là 0,587, lớn nhất trong ba hệ số (xem bài [YCbCr và chuyển đổi giữa các mô hình](/#/lesson/xla-10)).
>
> ```output
> câu 2: 2^5 * 2^6 * 2^5 = 65.536 màu
> ```

**Câu 3.** Màu $(0{,}6;\ 0{,}6;\ 0{,}6)$ nằm ở đâu trong khối RGB? Nó gần đen hay gần trắng hơn? Trong ảnh 8 bit, đó là mức xám bao nhiêu?

> [!hint] Gợi ý
> Ba thành phần bằng nhau. Tính khoảng cách tới $(0, 0, 0)$ và tới $(1, 1, 1)$ bằng công thức độ dài vectơ.

> [!solution] Lời giải
> Ba kênh bằng nhau nên điểm nằm trên đường chéo xám. Khoảng cách tới đen là $\sqrt{3 \cdot 0{,}36} \approx 1{,}0392$, tới trắng là $\sqrt{3 \cdot 0{,}16} \approx 0{,}6928$: gần trắng hơn, tức xám sáng. Trong ảnh 8 bit là mức $0{,}6 \cdot 255 = 153$.
>
> ```output
> câu 3: tới đen 1.0392, tới trắng 0.6928
> ```

**Câu 4.** Một tờ giấy trắng in kín mực lục lam được chiếu bằng đèn đỏ thuần. Mắt thấy tờ giấy màu gì? Nếu đổi sang đèn lục thì sao?

> [!hint] Gợi ý
> Ánh sáng phản xạ là tích từng kênh của ánh sáng chiếu tới với tỉ lệ phản xạ của bề mặt. Mực lục lam phản xạ $(0, 1, 1)$.

> [!solution] Lời giải
> Đèn đỏ: $(1, 0, 0)$ nhân từng kênh với $(0, 1, 1)$ được $(0, 0, 0)$, tờ giấy trông đen. Đèn lục: được $(0, 1, 0)$, tờ giấy trông lục. Cùng một bề mặt có thể trông khác hẳn dưới các nguồn sáng khác nhau, vì màu ta thấy là ánh sáng phản xạ, không phải bản thân lớp mực.
>
> ```output
> câu 4: đèn đỏ -> (0, 0, 0)
> câu 4: đèn lục -> (0, 1, 0)
> ```

**Câu 5** (hỏi miệng). Đèn A phát ánh sáng vàng đơn sắc 580 nm, đèn B phát hỗn hợp đỏ và lục, cường độ đã chỉnh để mắt thấy hai đèn cùng một màu. Một máy quang phổ có phân biệt được hai đèn không? Một máy ảnh RGB thì sao?

> [!hint] Gợi ý
> Máy quang phổ đo cường độ ở từng bước sóng. Máy ảnh RGB, giống mắt, chỉ ghi ba con số cho mỗi điểm.

> [!solution] Lời giải
> Máy quang phổ phân biệt ngay: đèn A cho một vạch ở 580 nm, đèn B cho hai dải ở vùng đỏ và vùng lục. Máy ảnh RGB chỉ ghi ba con số nên cũng có thể nhầm hai đèn như mắt. Tuy vậy, ba bộ lọc màu của cảm biến không giống hệt ba loại nón, nên cặp ánh sáng mà máy ảnh nhầm không nhất thiết trùng với cặp mà mắt nhầm.

> [!sources]
> - Lê Thanh Hà, Giáo trình Xử lý ảnh: mục 5.1-5.2.1, tr.151-155; Hình 5.1 (tr.153), Hình 5.2 (tr.154).
> - NumPy, `numpy.unique`, `numpy.linalg.norm`; Pillow, `Image.open`.
> - Ảnh phi hành gia: NASA, phạm vi công cộng (xem `public/images/xla/samples/LICENSES.md`).
