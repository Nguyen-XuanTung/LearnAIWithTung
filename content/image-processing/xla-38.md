---
id: xla-38
title: Bài tập chương 5
format: lecture
---

Chương 5 kết thúc bằng chín bài tập (tr.173-175): hai bài về cảm biến và màu, hai bài đổi giữa các mô hình màu, ba bài xử lý trên ảnh màu và hai bài ứng dụng. Bài này đi qua từng bài theo cùng một khuôn:

- **Đề sách hỏi gì**: tóm tắt yêu cầu, kèm số trang để mở sách ra đọc.
- **Bài tương tự**: cùng kiểu, số liệu riêng.
- **Gợi ý** rồi **lời giải**, đều gập sẵn. Tự làm trước, mở gợi ý khi bí, mở lời giải sau cùng.

Làm xong bài tương tự thì quay lại làm đề gốc theo đúng các bước đó. Sách không in đáp án. Lời giải ở đây do chúng tôi tính và kiểm chứng bằng mã chạy được; nếu cách hiểu đề của giảng viên khác, hãy theo giảng viên. Mọi giá trị màu chuẩn hóa về $[0, 1]$, $H$ tính bằng độ.

## Cảm biến và mô hình màu

### Bài 5.1: phân loại màu bằng camera đen trắng

**Đề sách hỏi gì.** Một dây chuyền phân loại ba loại sản phẩm theo màu, nhưng chỉ có một camera đen trắng. Hãy tìm cách phân biệt ba màu (tr.173).

**Bài tương tự.** Ba sản phẩm có màu cam $(0{,}85;\ 0{,}45;\ 0{,}15)$, lục $(0{,}30;\ 0{,}70;\ 0{,}25)$ và tím $(0{,}70;\ 0{,}35;\ 0{,}95)$. Giả định camera đo độ sáng $Y = 0{,}299R + 0{,}587G + 0{,}114B$, trọng số của $Y$ trong bài [YCbCr và chuyển đổi giữa các mô hình](/#/lesson/xla-10), và có sẵn ba kính lọc lý tưởng: mỗi kính chỉ cho một kênh R, G hoặc B đi qua. Không kính lọc thì có phân biệt được không? Nếu chỉ được đặt một kính lọc, chọn kính nào? Nếu được chụp hai lần thì sao?

> [!hint] Gợi ý
> Tính mức xám camera đo được cho từng sản phẩm, lần lượt không kính lọc và qua từng kính lọc. Hai sản phẩm càng cho mức xám cách xa nhau thì càng khó nhầm. Xét cặp gần nhau nhất.

> [!solution] Lời giải
> ```snippet
> bt51
> ```
>
> ```output
> không lọc: 0.54 0.53 0.52
>   cách nhau ít nhất 0.006
> lọc đỏ: 0.85 0.30 0.70
>   cách nhau ít nhất 0.150
> lọc lục: 0.45 0.70 0.35
>   cách nhau ít nhất 0.100
> lọc lam: 0.15 0.25 0.95
>   cách nhau ít nhất 0.100
> đỏ + lam: cách nhau ít nhất 0.559
> ```
>
> Không kính lọc, ba sản phẩm gần như cùng một mức xám: cặp gần nhất chỉ cách 0,006, chưa tới 2 mức trên 255, nhiễu của camera cũng đủ làm lẫn. Qua kính lọc đỏ, cặp gần nhất cách 0,150, khoảng 38 mức: đặt ngưỡng ở giữa các mức là tách được. Chụp hai lần qua kính đỏ rồi kính lam, mỗi sản phẩm cho một cặp số, và hai cặp gần nhất cách nhau 0,559. Thay kính lọc bằng đèn chiếu màu cũng cho cùng tác dụng.
>
> Với đề gốc: chọn kính lọc hoặc đèn sao cho ba màu của sách cho ba mức xám cách xa nhau nhất, rồi đặt hai ngưỡng.

```figure
/images/xla/fig/c5-bt-filters.png | Hàng trên: ba sản phẩm. Hàng giữa: camera không kính lọc. Hàng dưới: qua kính lọc đỏ.
caption: Không kính lọc, ba ô xám gần như giống hệt nhau; qua kính lọc đỏ, ba ô khác hẳn nhau.
```

### Bài 5.2: màu của cột chính giữa

**Đề sách hỏi gì.** Một ảnh màu chỉ thay đổi theo cột; ba đồ thị cho độ sáng của R, G, B theo vị trí cột. Cột chính giữa có màu gì (tr.173)?

**Bài tương tự.** Ảnh có 101 cột, đánh số 0 đến 100. Theo vị trí cột, R tăng đều từ 0 lên 1, G giảm đều từ 1 về 0, B tăng đều từ 0 lên 1 ở cột 50 rồi giảm đều về 0. Cột chính giữa có màu gì? Tìm $H$, $S$, $I$ của nó.

```figure
cols: 2
/images/xla/fig/c5-bt-strip.png | Ảnh của bài tương tự, cột 50 đóng khung
/images/xla/fig/c5-bt-strip-plot.png | Ba đồ thị R, G, B theo cột
caption: Hai đầu ảnh là lục thuần và đỏ thuần; ở giữa, B lên tới 1.
```

> [!hint] Gợi ý
> Đọc giá trị của ba đồ thị tại cột 50. Rồi dùng công thức HSI trong bài [Mô hình HSI](/#/lesson/xla-35); khi $R = G$, góc $\theta$ dễ tính.

> [!solution] Lời giải
> ```snippet
> bt52
> ```
>
> ```output
> cột 0: RGB (0.00, 1.00, 0.00)
> cột 50: RGB (0.50, 0.50, 1.00)
> cột 100: RGB (1.00, 0.00, 0.00)
> cột 50: H 240.0, S 0.250, I 0.667
> ```
>
> Cột 50 có màu $(0{,}5;\ 0{,}5;\ 1)$, một màu lam nhạt. $I = 2/3$, $S = 1 - 3 \cdot 0{,}5/2 = 0{,}25$. Với $R = G$: tử số của $\cos\theta$ là $\tfrac12(0 - 0{,}5) = -0{,}25$, mẫu số là $\sqrt{0 + 0{,}25} = 0{,}5$, nên $\theta = 120°$; vì $B > G$ nên $H = 360° - 120° = 240°$, đúng sắc lam.
>
> Với đề gốc, làm y như vậy với giá trị đọc trên đồ thị của sách.

> [!book] Đối chiếu giáo trình
> Trục ngang của đồ thị ở tr.173 chạy từ 0 đến $N - 1$, nhưng mốc 0,5 được đặt tại cột $N/2$. Với đường thẳng từ 1 về 0, giá trị tại $N/2$ là $1 - \tfrac{N/2}{N-1}$, chỉ xấp xỉ 0,5 khi $N$ lớn; cột chính giữa đúng ra là $(N - 1)/2$. Bài tương tự chọn 101 cột để cột giữa là cột 50 và các giá trị tròn. Khi làm đề gốc, cứ đọc theo mốc sách vẽ.

### Bài 5.3: YCbCr dạng ma trận

**Đề sách hỏi gì.** Viết công thức đổi RGB sang YCbCr và ngược lại dưới dạng ma trận (tr.174).

**Bài tương tự.** Làm như vậy cho chuẩn BT.709, $k_R = 0{,}2126$ và $k_B = 0{,}0722$, rồi kiểm tra hai ma trận là nghịch đảo của nhau.

> [!hint] Gợi ý
> Mỗi thành phần $Y$, $C_b$, $C_r$ là tổ hợp tuyến tính của $R$, $G$, $B$, nên viết được thành một hàng của ma trận. Với $C_b = (B - Y)/(2(1 - k_B))$: lấy hàng $(0, 0, 1)$ trừ hàng của $Y$, rồi chia cho $2(1 - k_B)$.

> [!solution] Lời giải
> Đặt $k_G = 1 - k_R - k_B$. Ba hàng của ma trận $A$ trong
>
> $$
> (Y,\ C_b,\ C_r)^T = A\,(R,\ G,\ B)^T
> $$
>
> là: hàng $Y$ bằng $(k_R,\ k_G,\ k_B)$; hàng $C_b$ bằng $(-k_R,\ -k_G,\ 1 - k_B)$ chia cho $2(1 - k_B)$, nên phần tử cuối bằng 0,5; hàng $C_r$ bằng $(1 - k_R,\ -k_G,\ -k_B)$ chia cho $2(1 - k_R)$. Ma trận ngược có cột đầu toàn số 1, vì $Y$ chính là phần "xám" chung của ba kênh.
>
> ```snippet
> bt53
> ```
>
> ```output
> Y    0.2126   0.7152   0.0722
> Cb  -0.1146  -0.3854   0.5000
> Cr   0.5000  -0.4542  -0.0458
> R   1.0000   0.0000   1.5748
> G   1.0000  -0.1873  -0.4681
> B   1.0000   1.8556   0.0000
> A nhân A_inv ra I: True
> ```
>
> Ví dụ hàng $R$: $R = Y + 2(1 - k_R)\,C_r = Y + 1{,}5748\,C_r$. Với đề gốc, thay $k_R$, $k_B$ bằng hệ số của công thức trong sách.

### Bài 5.4: tám màu sang CMY và HSI

**Đề sách hỏi gì.** Đổi tám màu ở tám đỉnh của khối lập phương RGB sang CMY và HSI (tr.174).

**Bài tương tự.** Đổi tám màu sau sang CMY và HSI: xám $(0{,}5;\ 0{,}5;\ 0{,}5)$, cam $(1;\ 0{,}5;\ 0)$, hồng $(1;\ 0{,}5;\ 0{,}5)$, tím $(0{,}5;\ 0;\ 1)$, ô liu $(0{,}5;\ 0{,}5;\ 0)$, lam lục $(0;\ 0{,}5;\ 0{,}5)$, lam thẫm $(0;\ 0;\ 0{,}5)$, nâu $(0{,}6;\ 0{,}3;\ 0{,}1)$.

> [!hint] Gợi ý
> CMY là 1 trừ RGB. Với HSI: $I$ là trung bình, $S = 1 - 3\min/(R + G + B)$, $H$ theo công thức góc $\theta$. Màu xám có $S = 0$; khi đó $H$ không xác định.

> [!solution] Lời giải
> ```snippet
> bt54
> ```
>
> ```output
> xám: CMY (0.5, 0.5, 0.5)
>   H không xác định, S 0.000, I 0.500
> cam: CMY (0.0, 0.5, 1.0)
>   H 30.0, S 1.000, I 0.500
> hồng: CMY (0.0, 0.5, 0.5)
>   H 0.0, S 0.250, I 0.667
> tím: CMY (0.5, 1.0, 0.0)
>   H 270.0, S 1.000, I 0.500
> ô liu: CMY (0.5, 0.5, 1.0)
>   H 60.0, S 1.000, I 0.333
> lam lục: CMY (1.0, 0.5, 0.5)
>   H 180.0, S 1.000, I 0.333
> lam thẫm: CMY (1.0, 1.0, 0.5)
>   H 240.0, S 1.000, I 0.167
> nâu: CMY (0.4, 0.7, 0.9)
>   H 23.4, S 0.700, I 0.333
> ```
>
> Nhận xét giúp kiểm tra nhanh: ô liu là vàng tối đi một nửa nên cùng $H = 60°$ với vàng; lam thẫm cùng $H = 240°$ với lam; hồng là đỏ pha trắng nên giữ $H = 0°$ nhưng $S$ còn 0,25. Với đề gốc: đen và trắng có $H$ không xác định; riêng màu đen, $R + G + B = 0$ nên công thức của $S$ cũng không xác định.

> [!book] Đối chiếu giáo trình
> Bảng màu của bài 5.4 ở tr.174 ghi "While"; theo giá trị $(1, 1, 1)$, đó là màu trắng (White).

## Xử lý trên ảnh màu

### Bài 5.5: làm mờ H, rồi làm mờ S

**Đề sách hỏi gì.** Ảnh gồm bốn ô vuông màu thuần Green, Red (hàng trên), Blue, Green (hàng dưới). Đổi sang HSI, làm mờ riêng thành phần $H$ bằng cửa sổ trung bình $20 \times 20$, đổi về RGB. Ảnh kết quả trông thế nào? Làm lại với thành phần $S$ (tr.174).

**Bài tương tự.** Ảnh $80 \times 80$ gồm bốn ô $40 \times 40$: đỏ, đỏ tươi (hàng trên), vàng, đỏ (hàng dưới). Làm mờ riêng $H$, rồi riêng $S$, bằng cửa sổ trung bình $15 \times 15$, chép biên.

> [!hint] Gợi ý
> Tính $S$ của bốn màu trước: một màu thuần có ít nhất một kênh bằng 0. Với $H$: ở biên giữa hai ô, cửa sổ chứa một phần ô này, một phần ô kia, nên $H$ mới là trung bình có trọng số của hai góc. Đỏ là 0°, đỏ tươi là 300°, vàng là 60°. Cửa sổ $15 \times 15$ có điểm chính giữa; cửa sổ chẵn như $20 \times 20$ của sách thì không, phải chọn lệch về một phía.

> [!solution] Lời giải
> ```snippet
> bt55
> ```
>
> ```output
> S của bốn ô: [1.0]
> làm mờ S: lệch lớn nhất 0.000
> đỏ|đỏ tươi (20, 40): H 160.0
>   RGB (0.00, 1.00, 0.79)
> đỏ|vàng (40, 20): H 32.0
>   RGB (1.00, 0.69, 0.00)
> tâm (40, 40): H 89.6
>   RGB (0.34, 0.66, 0.00)
> vòng tròn tại (20, 40): H 327.8
> ```
>
> - **Làm mờ $S$**: cả bốn màu đều thuần nên $S = 1$ ở mọi điểm. Trung bình của một hằng số là chính nó: ảnh không đổi.
> - **Làm mờ $H$, biên đỏ và vàng**: cửa sổ tại $(40, 20)$ chứa 7 hàng đỏ và 8 hàng vàng, $H = 8 \cdot 60/15 = 32°$, ra màu cam: chuyển tiếp hợp lý, vì 0° và 60° nằm gần nhau trên vòng màu.
> - **Làm mờ $H$, biên đỏ và đỏ tươi**: tại $(20, 40)$, $H = 8 \cdot 300/15 = 160°$, một màu xanh lục lam. Trên vòng màu, đỏ và đỏ tươi chỉ cách nhau 60°, nhưng trung bình như số bình thường lại đi vòng qua vàng, lục, lục lam: dọc biên hiện cả một dải cầu vồng. $G$ tính ra 1,21, vượt 1 và phải kẹp lại.
> - **Tâm ảnh**: cửa sổ chứa cả bốn ô, $H = (56 \cdot 300 + 56 \cdot 60)/225 = 89{,}6°$, màu xanh vàng không có ở ô nào.
>
> Lấy trung bình theo vòng tròn, tức trung bình các vectơ $(\cos H, \sin H)$ rồi lấy góc, thì tại $(20, 40)$ được $H = 327{,}8°$, nằm giữa đỏ và đỏ tươi như mong đợi. Với đề gốc: Green là 120°, Red 0°, Blue 240°; xét từng biên và tâm ảnh theo đúng các bước trên.

```figure
cols: 3
/images/xla/fig/c5-bt-squares.png | Ảnh gốc | pixelated
/images/xla/fig/c5-bt-blur-h.png | Làm mờ H như số bình thường | pixelated
/images/xla/fig/c5-bt-blur-circ.png | Làm mờ H theo vòng tròn | pixelated
caption: Ảnh giữa: biên đỏ và vàng chuyển cam hợp lý, nhưng biên đỏ và đỏ tươi thành dải cầu vồng. Ảnh phải: lấy trung bình theo vòng tròn thì biên chỉ chuyển qua đỏ hồng.
```

### Bài 5.6: chuyển sang ảnh xám mất ít thông tin nhất

**Đề sách hỏi gì.** Tìm cách chuyển ảnh màu sang ảnh xám sao cho lượng thông tin mất đi là nhỏ nhất. Gợi ý của sách: cực đại hóa độ đo thông tin của ảnh xám (tr.174).

**Bài tương tự.** Một biểu đồ cột có sáu màu, chọn sao cho cả sáu có cùng độ sáng $Y = 0{,}5$ theo trọng số BT.601. Tìm trọng số $(a, b, c)$ với $a + b + c = 1$ để ảnh xám $aR + bG + cB$ có độ đo thông tin lớn nhất, xét trên lưới bước 0,05.

Độ đo thông tin (entropy) của ảnh xám 8 bit, với $p_k$ là tỉ lệ điểm có mức xám $k$, xem bài [Nén ảnh: entropy và mã không mất thông tin](/#/lesson/xla-13):

$$
H = -\sum_k p_k \log_2 p_k
$$

> [!hint] Gợi ý
> Biểu đồ có sáu cột rộng bằng nhau. Nếu sáu cột cho sáu mức xám khác nhau thì $p_k = 1/6$ cho sáu mức, $H = \log_2 6 \approx 2{,}585$ bit, lớn nhất có thể. Nếu nhiều cột chung một mức xám, $H$ giảm. Ngoài $H$, xem thêm hai cột gần nhau nhất cách nhau bao nhiêu mức.

> [!solution] Lời giải
> ```snippet
> bt56
> ```
>
> ```output
> Y BT.601: 0.000 bit
>   mức xám gần nhau nhất cách 0
> trung bình: 2.585 bit
>   mức xám gần nhau nhất cách 1
> chỉ R: 2.585 bit
>   mức xám gần nhau nhất cách 25
> tốt nhất trên lưới 0,05:
>   trọng số (0.95, 0.00, 0.05)
>   mức xám gần nhau nhất cách 28
> ảnh phi hành gia:
>   Y BT.601: 7.463 bit
>   trung bình: 7.477 bit
>   chỉ G: 7.419 bit
> ```
>
> Đổi theo $Y$ thì cả sáu cột thành cùng một màu xám: 0 bit, biểu đồ mất hết. Lấy trung bình ba kênh thì $H$ đạt tối đa 2,585 bit, nhưng có hai cột chỉ cách nhau 1 mức, mắt không phân biệt được. Entropy chỉ đếm có bao nhiêu mức khác nhau, không đo các mức cách nhau xa hay gần. Vì vậy ta thêm tiêu chí thứ hai: trong các trọng số đạt entropy lớn nhất, chọn trọng số làm hai cột gần nhau nhất cách xa nhất. Kết quả $(0{,}95;\ 0;\ 0{,}05)$, hai cột gần nhất cách 28 mức.
>
> Trên ảnh phi hành gia, ba cách chuyển cho entropy gần như nhau (7,42 đến 7,48 bit), vì ảnh có hàng chục nghìn màu trải khắp các mức. Cách chuyển chỉ quan trọng khi ảnh có những màu khác nhau mà cùng độ sáng, như biểu đồ này. Với đề gốc, trả lời theo đúng hai ý: tiêu chí là entropy của ảnh xám, nhưng nên kèm khoảng cách giữa các mức.

```figure
cols: 2
/images/xla/fig/c5-bt-chart.png | Biểu đồ sáu màu cùng độ sáng
/images/xla/fig/c5-bt-chart-y.png | Đổi theo Y: một màu xám
/images/xla/fig/c5-bt-chart-mean.png | Trung bình ba kênh
/images/xla/fig/c5-bt-chart-best.png | Trọng số (0,95; 0; 0,05)
caption: Đổi theo Y, sáu cột biến mất. Trung bình ba kênh tách được về số nhưng cột đầu và cột cuối chỉ cách nhau 1 mức, trông như một. Trọng số tốt nhất cho sáu mức xám dễ phân biệt.
```

### Bài 5.7: tọa độ L\*a\*b\*

**Đề sách hỏi gì.** Tính các thành phần L\*a\*b\* của các điểm ảnh trong bài 5.5, với ma trận đổi $(R, G, B)$ sang $(X, Y, Z)$ cho trước (tr.175).

**Bài tương tự.** Dùng đúng ma trận của sách, tính $XYZ$ và L\*a\*b\* của ba màu trong bài tương tự 5.5: đỏ $(1, 0, 0)$, đỏ tươi $(1, 0, 1)$, vàng $(1, 1, 0)$.

> [!book] Đối chiếu giáo trình
> Chương 5 không trình bày mô hình L\*a\*b\*, và đề không cho điểm trắng $(X_n, Y_n, Z_n)$ cần cho công thức. Bài này dùng công thức CIE L\*a\*b\* như tài liệu OpenCV ghi, và chọn điểm trắng là ảnh của màu trắng $(1, 1, 1)$ qua ma trận của sách. Nếu giảng viên dùng điểm trắng hoặc công thức khác, kết quả sẽ khác; hãy hỏi giảng viên trước khi làm đề gốc.

Công thức, với $t$ là một trong ba tỉ số $X/X_n$, $Y/Y_n$, $Z/Z_n$:

$$
f(t) = \begin{cases} t^{1/3} & t > 0{,}008856\\ 7{,}787\,t + 16/116 & \text{ngược lại} \end{cases}
$$

$$
L^* = 116\, f(Y/Y_n) - 16
$$

$$
a^* = 500\,[f(X/X_n) - f(Y/Y_n)]
$$

$$
b^* = 200\,[f(Y/Y_n) - f(Z/Z_n)]
$$

Khi $Y/Y_n \le 0{,}008856$, OpenCV tính $L^* = 903{,}3\, Y/Y_n$. $L^*$ là độ sáng từ 0 đến 100; $a^*$ dương là ngả đỏ, âm là ngả lục; $b^*$ dương là ngả vàng, âm là ngả lam.

> [!hint] Gợi ý
> Với màu thuần, $XYZ$ chỉ là tổng của một vài cột ma trận: đỏ là cột đầu, đỏ tươi là cột đầu cộng cột cuối. Điểm trắng là tổng cả ba cột. Đỏ có $Y/Y_n = 0{,}290/1{,}001$; thử tính $L^*$ bằng tay.

> [!solution] Lời giải
> ```snippet
> bt57
> ```
>
> ```output
> điểm trắng: (0.950, 1.001, 1.089)
> đỏ: XYZ (0.588, 0.290, 0.000)
>   L*a*b* (60.8, 95.3, 104.8)
> đỏ tươi: XYZ (0.771, 0.395, 1.021)
>   L*a*b* (69.1, 99.6, -49.1)
> vàng: XYZ (0.767, 0.896, 0.068)
>   L*a*b* (95.8, -16.3, 113.4)
> công thức khớp OpenCV: True
> ```
>
> Tính tay cho đỏ: $Y/Y_n = 0{,}290/1{,}001 \approx 0{,}2897$, căn bậc ba là 0,6616, nên $L^* = 116 \cdot 0{,}6616 - 16 \approx 60{,}8$. Các dấu đúng như mong đợi: đỏ ngả đỏ và vàng ($a^*$, $b^*$ đều dương); đỏ tươi ngả đỏ và lam ($b^*$ âm); vàng sáng nhất ($L^* = 95{,}8$) và ngả vàng mạnh. Dòng cuối: với ma trận của OpenCV, hàm của bài cho cùng kết quả với `cv2.cvtColor(..., cv2.COLOR_LRGB2Lab)` trên 500 màu ngẫu nhiên.

## Ứng dụng

### Bài 5.8: hiệu chỉnh màu trước khi in

**Đề sách hỏi gì.** Màn hình và máy in chưa được hiệu chỉnh, ảnh in ra ngả vàng. Tìm cách hiệu chỉnh ảnh trước khi in để màu in ra chính xác hơn (tr.175).

**Bài tương tự.** Giả định máy in biến màu gửi đi $c$ thành $Pc$, với

$$
P = \begin{pmatrix} 0{,}97 & 0{,}03 & 0\\ 0{,}02 & 0{,}96 & 0{,}02\\ 0{,}06 & 0{,}08 & 0{,}80 \end{pmatrix}
$$

tức kênh lam chỉ còn khoảng 80%. Ta không biết $P$. In một bảng 27 ô màu (mỗi kênh nhận 0; 0,5 hoặc 1), đo bằng máy quét, ước lượng $P$, rồi hiệu chỉnh.

> [!hint] Gợi ý
> Mỗi ô cho một cặp (màu gửi, màu đo), và màu đo $\approx P \cdot$ màu gửi. 27 cặp, 9 ẩn: giải bằng bình phương tối thiểu. Muốn in ra $c$ thì gửi $\hat P^{-1} c$. Nhưng màu gửi đi phải nằm trong $[0, 1]$: thử với ô trắng.

> [!solution] Lời giải
> ```snippet
> bt58
> ```
>
> ```output
> P^  0.971  0.026  0.002
> P^  0.020  0.961  0.021
> P^  0.060  0.077  0.802
> ô trắng in ra: (1.00, 1.00, 0.94)
>   ngả vàng (R + G)/2 - B = 0.063
> chỉnh rồi kẹp: 25/27 ô vượt dải
>   lỗi 0.086 -> 0.075
> thu dải mục tiêu: s = 0.64
>   lỗi so với mục tiêu mới 0.007
>   ô trắng in ra (0.81, 0.81, 0.83)
>   ngả vàng -0.015
> ```
>
> - Bình phương tối thiểu tìm lại $P$, mỗi phần tử lệch không quá 0,004.
> - Ô trắng in ra thiếu lam: ngả vàng 0,063.
> - Gửi thẳng $\hat P^{-1} c$ thì 25 trên 27 ô cần giá trị ngoài $[0, 1]$. Ví dụ muốn in trắng thật thì phải gửi $B > 1$, máy in không làm được. Kẹp lại thì lỗi chỉ giảm từ 0,086 xuống 0,075.
> - Cách đơn giản để có màu đúng: thu cả dải màu mục tiêu về quanh xám 0,5, mỗi màu thành $0{,}5 + s(c - 0{,}5)$, với $s$ lớn nhất mà mọi ô vẫn in được. Ở đây $s = 0{,}64$; lỗi so với mục tiêu mới chỉ 0,007, ô trắng in ra gần như trung tính.
>
> Cái giá là ảnh in nhạt hơn: trắng thành xám nhạt 0,81. Dải màu máy in hẹp hơn màn hình, nên không thể vừa đúng màu vừa giữ nguyên độ tương phản. Có thể chỉ thu những màu nằm ngoài dải, nhưng bài không đi sâu. Với đề gốc, các bước là: in bảng màu mẫu, đo, ước lượng mô hình của máy in, rồi hiệu chỉnh ngược trong giới hạn máy in làm được.

```figure
/images/xla/fig/c5-bt-print.png | Hàng trên: màu mục tiêu. Hàng giữa: in không chỉnh. Hàng dưới: in sau khi hiệu chỉnh và thu dải.
caption: Chín ô của bảng: trắng, xám, đen, đỏ, lục, lam, vàng, đỏ tươi, lục lam. Hàng giữa ngả vàng nhẹ; hàng dưới trung tính nhưng nhạt hơn.
```

### Bài 5.9: tách người khỏi nền xanh

**Đề sách hỏi gì.** Người dẫn chương trình đứng trước một nền màu đồng nhất, ví dụ lam; máy tính bỏ vùng nền và thay bằng hình khác. Phân tích các yếu tố cần quan tâm và hạn chế của phương pháp (tr.175).

**Bài tương tự.** Một khung hình $120 \times 160$ mô phỏng: nền lam được chiếu sáng lệch (bên trái tối, bên phải sáng), người mặc áo sáng màu, đeo cà vạt lam, biên người hơi mềm như ảnh thật. So sánh hai luật nhận nền: luật 1 là $B > 0{,}5$; luật 2 là $H$ trong khoảng $230° \pm 25°$ và $S \ge 0{,}4$. Đếm tỉ lệ nền bị giữ lại, người bị xóa (không kể cà vạt) và cà vạt bị xóa.

> [!hint] Gợi ý
> Đèn chiếu lệch nhân cả ba kênh của nền với một hệ số. $B$ đổi theo hệ số đó, còn $H$ và $S$ thì không. Áo trắng và da có $B$ lớn hay nhỏ?

> [!solution] Lời giải
> ```snippet
> bt59
> ```
>
> ```output
> luật B > 0,5: sai 27.2% điểm
>   nền bị giữ: 6.8%
>   người bị xóa: 95.6%
>   cà vạt bị xóa: 100.0%
> luật H, S: sai 4.4% điểm
>   nền bị giữ: 1.5%
>   người bị xóa: 0.0%
>   cà vạt bị xóa: 100.0%
> ```
>
> - Luật $B > 0{,}5$ hỏng cả hai phía: áo trắng và da cũng có $B$ lớn nên gần hết người bị xóa, còn phần nền tối bên trái có $B < 0{,}5$ nên bị giữ lại.
> - Luật theo $H$, $S$ không phụ thuộc độ sáng nên chịu được đèn chiếu lệch, và áo trắng có $S$ nhỏ nên được giữ. Phần còn sót là những điểm ở biên, nơi màu người và màu nền trộn vào nhau.
> - Cà vạt cùng màu nền nên bị xóa hoàn toàn với cả hai luật. Không luật nào theo màu sửa được điều này.
>
> Các yếu tố cần quan tâm, rút ra từ bài tương tự: nền đều màu và chiếu sáng đều; màu nền khác xa mọi màu trên người, kể cả quần áo; luật nhận nền nên dựa vào sắc màu ($H$, $S$) thay vì độ sáng; xử lý riêng vùng biên. Hạn chế: vật cùng màu nền bị xóa; biên trộn màu để lại viền lam quanh người khi ghép sang nền mới.

```figure
cols: 2
/images/xla/fig/c5-bt-key-frame.png | Khung hình mô phỏng | pixelated
/images/xla/fig/c5-bt-key-mask-b.png | Luật B > 0,5 (trắng: bị coi là nền) | pixelated
/images/xla/fig/c5-bt-key-mask-hs.png | Luật H, S (trắng: bị coi là nền) | pixelated
/images/xla/fig/c5-bt-key-comp.png | Ghép sang nền mới theo luật H, S | pixelated
caption: Luật B xóa gần hết người và giữ một dải nền bên trái. Luật H, S giữ đúng người trừ cà vạt; ảnh ghép còn viền lam mảnh quanh đầu và vai.
```

## Câu hỏi vấn đáp

Các câu dưới đây hỏi ý chứ không hỏi phép tính. Tự trả lời thành tiếng, trong khoảng một phút, rồi mới mở lời giải.

**Câu 1.** Vì sao không được lấy trung bình độ màu $H$ như lấy trung bình một số bình thường?

> [!solution] Lời giải
> $H$ là một góc: 0° và 360° là cùng một màu đỏ. Trung bình số học của 0° và 300° là 150°, một màu lục lam, trong khi hai màu đó chỉ cách nhau 60° trên vòng màu và trung bình đúng phải là 330°. Muốn lấy trung bình $H$ thì lấy trung bình các vectơ $(\cos H, \sin H)$ rồi tính lại góc.

**Câu 2.** Ảnh chỉ gồm các màu thuần. Làm mờ thành phần $S$ thì ảnh đổi thế nào?

> [!solution] Lời giải
> Không đổi. Màu thuần có một kênh bằng 0 nên $S = 1$; cả ảnh có $S$ là hằng số, và trung bình của hằng số là chính nó.

**Câu 3.** Vì sao tách nền theo $H$ và $S$ chịu được ánh sáng không đều tốt hơn tách theo một kênh màu?

> [!solution] Lời giải
> Ánh sáng mạnh hay yếu gần như nhân cả ba kênh với cùng một hệ số. $H$ và $S$ là tỉ lệ giữa các kênh nên không đổi; còn giá trị của từng kênh, như $B$, thay đổi theo hệ số đó.

**Câu 4.** Một biểu đồ nhiều màu in ra máy in đen trắng thì không đọc được. Vì sao, và nên chuyển sang xám thế nào?

> [!solution] Lời giải
> Các màu có thể khác sắc mà cùng độ sáng, nên khi đổi theo $Y$ chúng thành cùng một mức xám. Nên chọn trọng số sao cho các màu của biểu đồ cho những mức xám cách xa nhau, như bài 5.6: entropy lớn nhất, rồi khoảng cách nhỏ nhất giữa các mức lớn nhất.

**Câu 5.** Vì sao hiệu chỉnh không làm máy in in ra đúng mọi màu của màn hình?

> [!solution] Lời giải
> Máy in chỉ in được những màu nằm trong dải của nó. Muốn bù kênh lam bị yếu ở màu trắng, ta phải gửi giá trị lam lớn hơn 1, điều máy in không làm được. Chỉ có thể đổi mục tiêu: thu dải màu lại cho vừa, chấp nhận ảnh nhạt hơn để màu đúng tỉ lệ.

> [!sources]
> - Lê Thanh Hà, Giáo trình Xử lý ảnh: bài tập 5.1-5.9, tr.173-175; công thức HSI (5.2)-(5.12).
> - OpenCV, tài liệu đổi màu RGB sang CIE L\*a\*b\* và hàm `cv2.cvtColor` với `COLOR_LRGB2Lab`.
> - NumPy, `numpy.linalg.lstsq` và `numpy.linalg.solve`; SciPy, `scipy.ndimage.uniform_filter`.
> - Ảnh phi hành gia: NASA, phạm vi công cộng (xem `public/images/xla/samples/LICENSES.md`). Các ảnh khác do chúng tôi tạo bằng mã; mô hình camera, máy in và khung hình là giả định.
