---
id: xla-07
title: Khôi phục ảnh khi chỉ có nhiễu
format: lecture
---

Ảnh bên trái bị nhiễu tiêu: một phần mười số điểm thành đen. Ảnh bên phải là kết quả của một bộ lọc 3 × 3 chọn đúng loại cho kiểu nhiễu này.

```figure
cols: 2
/images/xla/fig/c4-rs-pepper.png | Nhiễu tiêu, 10% số điểm thành 0
/images/xla/fig/c4-rs-contra-pepper-pos.png | Điều hòa nghịch Q = 1,5
caption: Cùng một ảnh, một bộ lọc 3 × 3 chọn đúng loại. Nếu đổi dấu Q, chính bộ lọc này biến ảnh thành một mảng đen lốm đốm (xem mục điều hòa nghịch).
```

Bài [Mô hình suy giảm và các loại nhiễu](/#/lesson/xla-30) viết ảnh thu được là $g = h * f + \eta$. Mục 4.2.3 (tr.123) xét trường hợp đơn giản nhất: không có hàm suy giảm, ảnh chỉ bị cộng nhiễu, $g(x, y) = f(x, y) + \eta(x, y)$, hay trong miền tần số $G(u, v) = F(u, v) + N(u, v)$, công thức (4.37)-(4.38).

Nếu biết $\eta$ thì chỉ cần trừ đi. Với nhiễu tuần hoàn điều đó gần làm được, vì $N(u, v)$ đọc ra được từ phổ (tr.124). Còn nhiễu ngẫu nhiên thì không ai biết trước giá trị của nó ở từng điểm, nên ta chỉ có thể **đoán** $f(x, y)$ từ các điểm quanh $(x, y)$. Toàn bộ bài này là các cách đoán khác nhau, và câu hỏi chính là: cách nào hợp với loại nhiễu nào.

Ký hiệu chung cho cả bài: $S_{xy}$ là tập các điểm trong cửa sổ $m \times n$ có tâm tại $(x, y)$, $\hat f(x, y)$ là giá trị khôi phục. Ở mép ảnh, cửa sổ lặp lại điểm gần nhất (tr.62).

## Bốn kiểu trung bình

Mục 4.2.3.1 (tr.124-126) mở rộng lọc trung bình của bài [Làm mượt: lọc trung bình và lọc Gaussian](/#/lesson/xla-26) thành bốn công thức:

Số học (4.39):

$$
\hat f = \frac{1}{mn} \sum_{(s, t) \in S_{xy}} g(s, t)
$$

Hình học (4.40):

$$
\hat f = \Big[\prod_{(s, t) \in S_{xy}} g(s, t)\Big]^{1/mn}
$$

Điều hòa (4.41):

$$
\hat f = \frac{mn}{\sum_{(s, t) \in S_{xy}} 1/g(s, t)}
$$

Điều hòa nghịch (4.42):

$$
\hat f = \frac{\sum_{(s, t) \in S_{xy}} g(s, t)^{Q + 1}}{\sum_{(s, t) \in S_{xy}} g(s, t)^{Q}}
$$

$Q$ là **bậc** của bộ lọc điều hòa nghịch (contraharmonic). $Q = 0$ cho lại trung bình số học, $Q = -1$ cho lại trung bình điều hòa (tr.125).

### Làm tay với một hạt muối

Vùng 3 × 3 trên nền xám khoảng 20, chính giữa bị một hạt muối 255:

```matrix
[Cửa sổ có hạt muối | shade=255]
20 22 19
21 *255 20
18 23 21
```

- Số học: tổng 419, chia 9 được 46,56. Hạt muối không biến mất mà bị chia đều cho cả vùng.
- Điều hòa cộng các nghịch đảo $1/g$. Số $1/255$ rất nhỏ so với các số $1/20$, nên hạt muối gần như không góp gì: kết quả 22,71.
- Điều hòa nghịch với $Q = -1{,}5$: lũy thừa âm làm các giá trị nhỏ áp đảo, hạt muối bị lấn át, kết quả 20,99. Với $Q = +1{,}5$ thì ngược lại, giá trị lớn áp đảo: 218,80, tệ hơn không lọc.

```snippet
salt
```

```output
số học (4.39): 419/9 = 46.56
hình học (4.40): 27.06
điều hòa (4.41): 22.71
điều hòa nghịch Q = +1.5: 218.80
điều hòa nghịch Q = -1.5: 20.99
```

### Làm tay với hai hạt tiêu

Bây giờ hai điểm bị đẩy về 0:

```matrix
[Cửa sổ có hai hạt tiêu | shade=255]
120 118 *0
121 119 122
*0 120 117
```

```snippet
pepper
```

```output
xếp thứ tự: [0, 0, 117, 118, 119, 120, 120, 121, 122]
số học: 93.00, trung vị: 119, cực đại: 122
hình học: 0.00, điều hòa: 0.00
điều hòa nghịch Q = +1: 119.59, Q = -1: 0.00
```

Hình học và điều hòa sụp về 0: tích có một thừa số 0 thì bằng 0, còn $1/0$ làm mẫu số vô cùng lớn. Chấm đen không biến mất mà **lan ra** cả vùng. Điều hòa nghịch với $Q = +1$ thì hai số 0 không góp gì vào cả tử lẫn mẫu, kết quả 119,59, gần bằng trung bình của bảy số còn lại.

Gộp hai phép thử lại được đúng nhận xét của sách (tr.125): điều hòa xử lý tốt nhiễu muối nhưng không dùng được với nhiễu tiêu; điều hòa nghịch với $Q > 0$ khử tiêu, $Q < 0$ khử muối, và không khử được cả hai cùng lúc.

Tự nhập chín giá trị khác, hoặc chọn một tình huống có sẵn, để xem từng bộ lọc trả về bao nhiêu:

```sim
filter-window
```

### Trên ảnh thật: nhiễu Gaussian

Để so trên ảnh, ta cần một con số. Bài dùng **RMSE** (công thức (7.9), tr.209): căn bậc hai của trung bình bình phương chênh lệch giữa ảnh lọc và ảnh sạch; càng nhỏ càng tốt. Ảnh camera được đưa về khoảng 50..230 để giống ảnh X quang mạch điện của sách, rồi thêm nhiễu Gaussian $\sigma = 15$ (cùng ý với Hình 4.31, tr.126).

```figure
cols: 2
/images/xla/fig/c4-rs-clean.png | Ảnh sạch, mức xám 50..230
/images/xla/fig/c4-rs-gauss.png | Thêm nhiễu Gaussian σ = 15
/images/xla/fig/c4-rs-arith3.png | Trung bình số học 3 × 3
/images/xla/fig/c4-rs-geo3.png | Trung bình hình học 3 × 3
caption: Hai bộ lọc cho ảnh gần như nhau. Nhìn kỹ, bản hình học tối hơn một chút và các chi tiết tối (áo, chân máy) đậm hơn.
```

```snippet
gauss
```

```output
điểm bằng 0 sau khi thêm nhiễu: 0
RMSE ảnh nhiễu: 14.98
số học 3 x 3: 8.52, hình học 3 x 3: 8.81
trung bình cả ảnh: sạch 141.09, số học 141.06, hình học 139.71
```

Cả hai bộ lọc giảm sai số gần một nửa. Trung bình hình học luôn nhỏ hơn hoặc bằng trung bình số học của cùng các số dương, nên ảnh hình học tối đi khoảng 1,4 mức. Dòng đầu kiểm tra rằng không có điểm nào bằng 0; nếu có, lọc hình học sẽ khoét một lỗ đen 3 × 3 quanh điểm đó.

> [!book] Đối chiếu giáo trình
> Tr.124 viết lọc hình học "đạt độ mịn cao hơn" lọc số học "nhưng ảnh thường bị mất đi các chi tiết". Ngay sau đó, tr.125 lại nói lọc số học làm mờ ảnh nhiều hơn, và các cầu nối trong Hình 4.31 (phải dưới, lọc hình học) sắc nét hơn. Hai câu này ngược nhau. Phép đo dưới đây gợi ý một cách hiểu, nhưng hãy hỏi giảng viên câu nào là ý của sách.

Phép đo: một nét mảnh rộng 1 điểm, lọc 3 × 3. Cửa sổ đặt giữa nét chứa 3 cột: nét và hai cột nền.

```snippet
lines
```

```output
nét tối 60 trên nền 200: số học 153.3 (tương phản 46.7), hình học 133.9 (tương phản 66.1)
nét sáng 200 trên nền 60: số học 106.7 (tương phản 46.7), hình học 89.6 (tương phản 29.6)
```

```figure
cols: 3
/images/xla/fig/c4-rs-lines.png | Nét tối bên trái, nét sáng bên phải | pixelated
/images/xla/fig/c4-rs-lines-arith.png | Trung bình số học 3 × 3 | pixelated
/images/xla/fig/c4-rs-lines-geo.png | Trung bình hình học 3 × 3 | pixelated
caption: Ảnh 48 × 96 phóng to 4 lần. Số học làm hai loại nét nhạt đi như nhau. Hình học giữ nét tối đậm hơn nhưng làm nét sáng nhạt hơn.
```

Lọc hình học nghiêng về giá trị nhỏ, nên **giữ chi tiết tối và làm mất chi tiết sáng**. Trên ảnh X quang của sách, các cầu nối là nét tối trên nền sáng, nên bản hình học trông sắc hơn (tr.125); với chi tiết sáng trên nền tối thì nhận xét ở tr.124 lại đúng.

### Trên ảnh thật: nhiễu muối, nhiễu tiêu

Hình 4.32 (tr.127) thêm nhiễu tiêu với xác suất 0,1 vào một ảnh, nhiễu muối cùng xác suất vào ảnh kia, rồi lọc bằng điều hòa nghịch $Q = 1{,}5$ và $Q = -1{,}5$. Làm lại, kèm cả trường hợp chọn sai dấu:

```figure
cols: 2
/images/xla/fig/c4-rs-pepper.png | Nhiễu tiêu, xác suất 0,1
/images/xla/fig/c4-rs-salt.png | Nhiễu muối, xác suất 0,1
/images/xla/fig/c4-rs-contra-pepper-pos.png | Tiêu, Q = 1,5: đúng dấu
/images/xla/fig/c4-rs-contra-salt-neg.png | Muối, Q = −1,5: đúng dấu
/images/xla/fig/c4-rs-contra-pepper-neg.png | Tiêu, Q = −1,5: sai dấu
/images/xla/fig/c4-rs-contra-salt-pos.png | Muối, Q = 1,5: sai dấu
caption: Hàng giữa: chấm nhiễu gần như biến mất. Hàng dưới: chọn sai dấu thì mỗi chấm nhiễu nở thành một mảng 3 × 3.
```

```snippet
contra
```

```output
RMSE ảnh nhiễu tiêu 47.17, nhiễu muối 39.29
nhiễu tiêu, Q = +1.5: RMSE 8.50
nhiễu tiêu, Q = -1.5: RMSE 116.35
nhiễu muối, Q = -1.5: RMSE 9.92
nhiễu muối, Q = +1.5: RMSE 49.72
```

Đúng dấu, sai số giảm từ khoảng 40-47 xuống còn 8,5-9,9. Sai dấu, sai số còn lớn hơn ảnh chưa lọc. Đó là nhược điểm sách nêu ở tr.126: phải biết trước nhiễu sáng hay tối mới chọn được $Q$, chọn sai thì ảnh càng hỏng.

## Các bộ lọc thống kê thứ tự

Mục 4.2.3.2 (tr.127-132) xếp các giá trị trong cửa sổ theo thứ tự rồi chọn theo vị trí, thay vì cộng hay nhân:

- **Trung vị** (4.43): giá trị đứng giữa. Bài [Lọc trung vị](/#/lesson/xla-27) đã trình bày kỹ.
- **Cực đại** (4.44) và **cực tiểu** (4.45): giá trị lớn nhất, nhỏ nhất. Nếu coi trung vị là vị trí 50% của dãy, cực đại là 100%, cực tiểu là 0% (tr.128).
- **Điểm giữa** (4.46): trung bình của lớn nhất và nhỏ nhất.
- **Trung bình alpha thu gọn** (4.47): bỏ $d/2$ giá trị nhỏ nhất và $d/2$ giá trị lớn nhất, lấy trung bình $mn - d$ giá trị còn lại.

Điểm giữa (4.46) và alpha thu gọn (4.47):

$$
\hat f = \frac{1}{2}\Big[\max_{S_{xy}} g + \min_{S_{xy}} g\Big]
$$

$$
\hat f = \frac{1}{mn - d} \sum_{(s, t) \in S_{xy}^r} g(s, t)
$$

với $S_{xy}^r$ là tập các điểm còn lại sau khi bỏ. Áp vào cửa sổ có hạt muối ở trên:

```snippet
order
```

```output
xếp thứ tự: [18, 19, 20, 20, 21, 21, 22, 23, 255]
trung vị 21, cực đại 255, cực tiểu 18, điểm giữa 136.5
alpha thu gọn d = 2: 20.86
alpha thu gọn d = 4: 20.80
alpha thu gọn d = 8: 21.00
```

Điểm giữa cho 136,5: nó chỉ dựa vào hai giá trị đầu và cuối dãy, đúng chỗ nhiễu xung nằm, nên tuyệt đối tránh với nhiễu xung. Alpha thu gọn với $d = 2$ đã bỏ được 255 và cho 20,86.

> [!book] Đối chiếu giáo trình
> Tr.129 viết: với $d = (mn - 1)/2$, alpha thu gọn trở thành lọc trung vị. Với cửa sổ 3 × 3 đó là $d = 4$, còn 5 giá trị, trung bình 20,80, khác trung vị 21. Phải đến $d = mn - 1 = 8$ mới còn đúng một giá trị ở giữa. Câu ngay trước trong sách nói $d$ chạy từ 0 tới $mn - 1$, khớp với cách hiểu này. Hãy hỏi giảng viên trước khi dùng trong bài thi.

### Trung vị lặp nhiều lần

Hình 4.33 (tr.129-130) lọc trung vị 3 × 3 một ảnh có nhiễu muối tiêu $P_a = P_b = 0{,}1$, rồi lọc tiếp kết quả thêm hai lần. Làm lại và đếm số điểm còn bằng 0 hoặc 255:

```figure
cols: 2
/images/xla/fig/c4-rs-sp.png | Muối tiêu, Pa = Pb = 0,1
/images/xla/fig/c4-rs-med1.png | Trung vị 3 × 3, lần 1
/images/xla/fig/c4-rs-med2.png | Lần 2
/images/xla/fig/c4-rs-med3.png | Lần 3
caption: Sau lần 1 còn lác đác vài chấm đen trắng, sau lần 2 gần như sạch. Ảnh vốn chỉ có mức 50..230, nên mọi điểm 0 hoặc 255 đều là nhiễu còn sót.
```

```snippet
repeat
```

```output
nhiễu muối tiêu Pa = Pb = 0,1: còn 13283 điểm 0 hoặc 255, RMSE 62.41
trung vị 3 x 3 lần 1: còn 136 điểm 0 hoặc 255, RMSE 10.01
trung vị 3 x 3 lần 2: còn 9 điểm 0 hoặc 255, RMSE 7.97
trung vị 3 x 3 lần 3: còn 0 điểm 0 hoặc 255, RMSE 8.20
```

Lần 3 xóa nốt 9 điểm cuối nhưng RMSE **tăng** từ 7,97 lên 8,20: mỗi lần lọc lại làm mờ thêm một chút, tới lúc phần mờ thêm nặng hơn phần nhiễu xóa được. Đúng như sách dặn (tr.130): lặp lại nhiều lần thì ảnh mờ đáng kể, nên giữ số lần ít nhất có thể.

### Cực đại cho tiêu, cực tiểu cho muối

Lọc cực đại tìm điểm sáng nhất trong cửa sổ, nên các điểm tiêu (rất tối) không bao giờ được chọn. Lọc cực tiểu thì ngược lại với muối (tr.128, Hình 4.34 tr.130).

```figure
cols: 2
/images/xla/fig/c4-rs-max.png | Cực đại 3 × 3 trên ảnh nhiễu tiêu
/images/xla/fig/c4-rs-min.png | Cực tiểu 3 × 3 trên ảnh nhiễu muối
caption: Nhiễu biến mất ở cả hai ảnh. Cái giá: cực đại làm phần sáng nở ra, vùng tối co lại (chân máy thành những vệt trắng to); cực tiểu ngược lại, chân máy tối hẳn và các vệt sáng trên nó mất đi.
```

```snippet
maxmin
```

```output
cực đại trên ảnh nhiễu tiêu: RMSE 17.91, trung bình 149.17 (sạch 141.09)
cực tiểu trên ảnh nhiễu muối: RMSE 17.58, trung bình 133.16
```

Sai số cao gấp đôi điều hòa nghịch đúng dấu, vì cả ảnh bị đẩy về một phía: trung bình tăng 8 mức với cực đại, giảm 8 mức với cực tiểu. Sách mô tả đúng điều này: cực đại xóa thêm một số điểm tối ở biên vùng tối, cực tiểu làm vùng sáng nhỏ đi, vùng tối lớn lên (tr.130).

> [!book] Đối chiếu giáo trình
> Tr.130 viết lọc cực đại áp cho nhiễu tiêu "trong Hình 4.34 (trái trên)" và lọc cực tiểu cho nhiễu muối "trong Hình 4.34 (phải trên)". Hình 4.34 chỉ có hai ảnh kết quả, trái và phải; hai ảnh đầu vào là Hình 4.32 (trái trên) và (phải trên) ở tr.127.

### Nhiễu hỗn hợp

Hình 4.35 (tr.131-132) là phép thử khó nhất: ảnh có nhiễu uniform, rồi thêm nhiễu xung $P_a = P_b = 0{,}1$, lọc bằng cửa sổ 5 × 5. Ở đây nhiễu uniform trên $[-30, 30]$ (sách không ghi tham số).

```figure
cols: 2
/images/xla/fig/c4-rs-u.png | Nhiễu uniform [−30, 30]
/images/xla/fig/c4-rs-mix.png | Thêm muối tiêu 0,1 + 0,1
/images/xla/fig/c4-rs-cmp-arith.png | Số học 5 × 5
/images/xla/fig/c4-rs-cmp-geo.png | Hình học 5 × 5
/images/xla/fig/c4-rs-cmp-median.png | Trung vị 5 × 5
/images/xla/fig/c4-rs-cmp-alpha.png | Alpha thu gọn 5 × 5, d = 14
caption: Thứ tự giống Hình 4.35 của sách. Lọc hình học gần như đen toàn ảnh: với 10% điểm tiêu, gần như cửa sổ 5 × 5 nào cũng chứa ít nhất một số 0.
```

```snippet
compare
```

```output
RMSE: chỉ uniform 17.26, thêm xung 64.01
số học, 5 x 5: RMSE 20.13
hình học, 5 x 5: RMSE 144.19
trung vị, 5 x 5: RMSE 12.55
alpha thu gọn d = 6, 5 x 5: RMSE 15.49
alpha thu gọn d = 14, 5 x 5: RMSE 12.22
điểm giữa, 5 x 5: RMSE 53.56
alpha thu gọn d = 24 trùng trung vị: True
```

Đọc kết quả:

- Số học và hình học không xử lý được nhiễu xung (tr.132); hình học còn tệ hơn cả ảnh chưa lọc.
- Trung vị và alpha thu gọn tốt nhất. Alpha thu gọn chỉ thắng trung vị khi $d$ đủ lớn để bỏ hết các điểm xung trong cửa sổ: với 20% nhiễu xung, một cửa sổ 25 điểm chứa trung bình 5 điểm xung, nên $d = 6$ (bỏ 3 mỗi đầu) còn sót, $d = 14$ thì đủ. Phần còn lại sau khi bỏ được lấy trung bình, nên nhiễu uniform cũng được làm mượt thêm.
- Với $d = mn - 1 = 24$, alpha thu gọn chính là trung vị, đúng như phép thử ở mục trên.

> [!book] Đối chiếu giáo trình
> Tr.132 dùng alpha thu gọn với $d = 5$. Theo (4.47), bộ lọc bỏ $d/2$ giá trị ở mỗi đầu, nên $d$ phải là số chẵn; với $d = 5$ không rõ bỏ 2 hay 3 giá trị mỗi đầu. Bài này dùng $d$ chẵn và in kết quả cho hai giá trị. Hỏi giảng viên nếu đề bài cho $d$ lẻ.

Còn điểm giữa: sách nói nó hợp nhất với nhiễu phân bố ngẫu nhiên như Gaussian và uniform (tr.128). Điều đó đúng trên vùng phẳng, nhưng không đúng ở biên:

```snippet
midpoint
```

```output
số học 5 x 5: ảnh phẳng 3.49, ảnh camera 11.16
trung vị 5 x 5: ảnh phẳng 5.88, ảnh camera 11.35
điểm giữa 5 x 5: ảnh phẳng 1.64, ảnh camera 14.17
```

Trên ảnh phẳng có nhiễu uniform, điểm giữa thắng xa: nhiễu bị chặn trong $[-30, 30]$, nên giá trị lớn nhất và nhỏ nhất của cửa sổ nằm gần hai đầu khoảng và trung bình của chúng rất sát giá trị thật. Trên ảnh camera, cửa sổ nằm vắt qua biên có lớn nhất và nhỏ nhất đến từ hai vùng khác nhau, nên điểm giữa kém nhất.

## Thử trên ảnh

Mô phỏng dưới đây dùng cùng ảnh camera (mức 0..255, chưa nén khoảng). Con số bên dưới là RMSE so với ảnh gốc; nhiễu sinh từ một hạt giống cố định nên lần nào mở cũng thấy cùng một ảnh.

```sim
noise-lab
```

Vài thí nghiệm nên làm:

1. Nhiễu muối tiêu, so trung bình số học với trung vị cùng cỡ 3 × 3. Rồi tăng trung vị lên 5 × 5: nhiễu không còn gì để xóa thêm nhưng chi tiết mất đi.
2. Chỉ nhiễu tiêu: thử điều hòa nghịch $Q = 1{,}5$ rồi $Q = -1{,}5$, sau đó thử cực đại và cực tiểu.
3. Nhiễu Gaussian: so số học, trung vị và điểm giữa. Không bộ lọc nào xóa sạch được, chỉ đổi một phần nhiễu lấy một phần độ nét.

## Chọn bộ lọc theo loại nhiễu

| Nhiễu | Nên thử | Tránh |
|---|---|---|
| Muối tiêu lẫn lộn | trung vị, alpha thu gọn | hình học, điều hòa, điểm giữa |
| Chỉ tiêu (đen) | trung vị, Q > 0, cực đại | hình học, điều hòa, Q < 0 |
| Chỉ muối (trắng) | trung vị, Q < 0, điều hòa, cực tiểu | Q > 0, cực đại |
| Gaussian, uniform | số học, hình học, alpha thu gọn | cực đại, cực tiểu |
| Uniform, vùng phẳng | điểm giữa | |

Q ở đây là bậc của điều hòa nghịch. Sách tóm lại ở tr.126: số học và hình học hợp với nhiễu Gaussian, uniform; điều hòa nghịch hợp với nhiễu xung nhưng phải biết nhiễu sáng hay tối.

## Tự kiểm tra

**Câu 1.** Cửa sổ 3 × 3 có các giá trị 30, 32, 255, 31, 29, 30, 28, 33, 31. Tính trung bình số học, trung vị, trung bình điều hòa và alpha thu gọn với $d = 2$. Bộ lọc nào khử được hạt muối?

> [!hint] Gợi ý
> Với điều hòa, $1/255 \approx 0{,}0039$ còn các số còn lại đều khoảng $1/30 \approx 0{,}033$.

> [!solution] Lời giải
> Số học: tổng 499, chia 9 được 55,44, hạt muối kéo cả vùng sáng lên 25 mức. Xếp lại: 28, 29, 30, 30, **31**, 31, 32, 33, 255, trung vị 31. Điều hòa 33,73, gần đúng. Alpha $d = 2$ bỏ 28 và 255, trung bình 7 số còn lại là $216/7 \approx 30{,}86$. Trung vị, alpha thu gọn và điều hòa đều khử được hạt muối; số học thì không.
>
> ```snippet
> exercise
> ```
>
> ```output
> câu 1: số học 55.44, trung vị 31, điều hòa 33.73, alpha d = 2: 30.86
> câu 2: số học 160.00, hình học 124.63
> ```

**Câu 2.** Một nét tối rộng 1 điểm, mức 40, trên nền 220. Tính giá trị ở tâm nét sau lọc trung bình số học và hình học 3 × 3. Bộ lọc nào giữ nét rõ hơn?

> [!solution] Lời giải
> Cửa sổ có ba hàng giống nhau, mỗi hàng 220, 40, 220. Số học: $(220 + 40 + 220)/3 = 160$. Hình học: $(220 \cdot 40 \cdot 220)^{1/3} = 1936000^{1/3} \approx 124{,}63$. Tương phản với nền là 60 so với khoảng 95: hình học giữ nét tối rõ hơn.

**Câu 3.** Ảnh chỉ có nhiễu muối. Một bạn dùng điều hòa nghịch $Q = 1{,}5$. Chuyện gì xảy ra, và nên sửa thế nào?

> [!solution] Lời giải
> $Q > 0$ làm giá trị lớn áp đảo, nên mỗi hạt muối kéo cả cửa sổ lên gần 255: chấm trắng nở thành mảng 3 × 3, sai số còn lớn hơn ảnh chưa lọc (49,72 so với 39,29 ở phép thử trên). Đổi sang $Q < 0$, ví dụ $-1{,}5$, hoặc dùng trung vị nếu không chắc nhiễu là muối hay tiêu.

**Câu 4 (hỏi đáp miệng).** Vì sao lặp lọc trung vị nhiều lần lại có lúc làm sai số tăng?

> [!solution] Lời giải
> Lần lọc đầu xóa phần lớn nhiễu. Các lần sau chỉ còn ít nhiễu để xóa, nhưng lần nào cũng làm tròn thêm góc và xóa thêm chi tiết nhỏ hơn nửa cửa sổ. Khi phần chi tiết mất đi nặng hơn phần nhiễu xóa được, sai số tăng (7,97 lên 8,20 ở lần 3 trong phép thử).

**Câu 5 (hỏi đáp miệng).** Khi nào điểm giữa là lựa chọn tốt nhất, khi nào là tệ nhất?

> [!solution] Lời giải
> Tốt nhất khi nhiễu bị chặn trong một khoảng (uniform) và vùng ảnh phẳng: giá trị lớn nhất và nhỏ nhất đối xứng quanh giá trị thật. Tệ nhất với nhiễu xung (nó chọn đúng hai giá trị nhiễu ở hai đầu dãy) và ở biên ảnh (lớn nhất, nhỏ nhất đến từ hai vùng khác nhau).

Các bài tập 4.1-4.5 của sách về lọc ảnh sọc trắng và về dấu của $Q$ có bài tương tự và lời giải trong bài [Bài tập chương 4](/#/lesson/xla-32).

> [!sources]
> - Lê Thanh Hà, Giáo trình Xử lý ảnh: mục 4.2.3.1-4.2.3.2, tr.123-132; công thức (4.37)-(4.47); Hình 4.31-4.35; RMSE (7.9) tr.209.
> - NumPy, `numpy.lib.stride_tricks.sliding_window_view`, `numpy.random.Generator`.
> - Ảnh camera: Lav Varshney, CC0 (xem `public/images/xla/samples/LICENSES.md`).
