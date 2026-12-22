---
id: xla-32
title: Bài tập chương 4
format: lecture
---

Chương 4 kết thúc bằng mười ba bài tập (tr.148-150): năm bài lọc một ảnh sọc, một bài ước lượng nhiễu, một bài về hệ suy giảm, hai bài lập trình bộ lọc thích nghi, một bài khôi phục ảnh thiên văn và ba bài về bộ lọc Gaussian trong miền tần số. Bài này đi qua từng bài theo cùng một khuôn:

- **Đề sách hỏi gì**: tóm tắt yêu cầu, kèm số trang để mở sách ra đọc.
- **Bài tương tự**: cùng kiểu, số liệu riêng.
- **Gợi ý** rồi **lời giải**, đều gập sẵn. Tự làm trước, mở gợi ý khi bí, mở lời giải sau cùng.

Làm xong bài tương tự thì quay lại làm đề gốc theo đúng các bước đó. Sách không in đáp án. Lời giải ở đây do chúng tôi tính và kiểm chứng bằng mã chạy được; nếu cách hiểu đề của giảng viên khác, hãy theo giảng viên.

## Lọc một ảnh sọc

Bài 4.1-4.4 của sách dùng chung một ảnh: nền đen, các sọc trắng dọc có độ rộng, khe hở và chiều cao cho trước (tr.148). Bài tương tự cũng dùng chung một ảnh, với số đo khác:

```figure
/images/xla/fig/c4-bt-stripes.png | Ảnh của bài tương tự: 6 sọc rộng 5 điểm, khe 11 điểm, cao 60 điểm, mức 255 trên nền 0 | pixelated
caption: Ảnh 96 × 110, phóng 3 lần. Mọi bộ lọc lặp lại điểm gần nhất ở biên (tr.62), nhưng các sọc nằm xa biên nên điều này không ảnh hưởng.
```

Mẹo cho cả bốn bài: ở giữa chiều cao sọc, các hàng giống hệt nhau, nên cửa sổ $n \times n$ chỉ còn là $n$ cột liền nhau, mỗi cột hoặc toàn 0 hoặc toàn 255. Chỉ cần đếm số cột trắng trong cửa sổ. Kết quả in ra là 13 giá trị của hàng giữa ảnh quanh sọc thứ ba (4 cột khe, 5 cột sọc, 4 cột khe), rồi bốn con số: bao nhiêu cột còn đúng 255, bao nhiêu cột khác 0, bao nhiêu cột trong khe 11 còn đen, và ở cột giữa sọc còn bao nhiêu hàng bằng 255.

### Bài 4.1: trung bình số học

**Đề sách hỏi gì.** Ảnh sọc thay đổi thế nào qua bộ lọc trung bình số học $3 \times 3$, $7 \times 7$, $9 \times 9$ (tr.148).

**Bài tương tự.** Lọc ảnh trên bằng trung bình số học $3 \times 3$, $5 \times 5$ và $7 \times 7$. Với mỗi cỡ: cột giữa sọc còn 255 không? Sọc rộng ra thành bao nhiêu cột? Các sọc có dính vào nhau không?

> [!hint] Gợi ý
> Đặt cửa sổ rộng $n$ ở một cột. Nếu nó chứa $c$ cột trắng thì kết quả là $255c/n$. Sọc rộng 5 nên cửa sổ rộng 3 vừa lọt trong sọc, cửa sổ rộng 5 vừa khít, cửa sổ rộng 7 thì không bao giờ toàn trắng.

> [!solution] Lời giải
> ```snippet
> bt41
> ```
>
> ```output
> ảnh gốc: 0 0 0 0 255 255 255 255 255 0 0 0 0
>   bằng 255: 5 cột, khác 0: 5 cột, khe đen: 11/11, cao 255: 60 hàng
> số học 3 x 3: 0 0 0 85 170 255 255 255 170 85 0 0 0
>   bằng 255: 3 cột, khác 0: 7 cột, khe đen: 9/11, cao 255: 58 hàng
> số học 5 x 5: 0 0 51 102 153 204 255 204 153 102 51 0 0
>   bằng 255: 1 cột, khác 0: 9 cột, khe đen: 7/11, cao 255: 56 hàng
> số học 7 x 7: 0 36.4 72.9 109.3 145.7 182.1 182.1 182.1 145.7 109.3 72.9 36.4 0
>   bằng 255: 0 cột, khác 0: 11 cột, khe đen: 5/11, cao 255: 0 hàng
> ```
>
> - **3 × 3**: 3 cột giữa sọc còn 255. Cột mép sọc có 2 cột trắng trong 3: $2 \cdot 255/3 = 170$; cột đen sát sọc có 1: $85$. Sọc nhòe mép và rộng thành 7 cột.
> - **5 × 5**: chỉ cột chính giữa còn 255, mép thành bậc thang $204, 153, 102, 51$. Sọc rộng 9 cột.
> - **7 × 7**: không cột nào còn 255. Ba cột giữa đều chứa đủ 5 cột trắng trong 7: $5 \cdot 255/7 \approx 182{,}1$. Sọc thành một dải mờ rộng 11 cột.
>
> Khe rộng 11 lớn hơn cả cửa sổ 7 nên các sọc chưa dính nhau, nhưng khe đen thu hẹp từ 11 cột còn 5. Hai đầu trên dưới của sọc cũng nhòe theo cùng cách. Với đề gốc, đổi 5 thành độ rộng sọc của sách và làm lại đúng các bước này.

```figure
cols: 2
/images/xla/fig/c4-bt-mean3.png | Số học 3 × 3 | pixelated
/images/xla/fig/c4-bt-mean7.png | Số học 7 × 7 | pixelated
caption: Cửa sổ càng to, sọc càng mờ và càng rộng, khe càng hẹp.
```

```figure
/images/xla/fig/c4-bt-profile.png | Hàng giữa ảnh quanh sọc thứ ba
caption: Sọc vuông thành hình thang (3 × 3) rồi hình thang thấp và rộng (7 × 7). Diện tích dưới đường cong không đổi: lọc trung bình chỉ chia lại độ sáng, không làm mất.
```

### Bài 4.2: trung bình hình học và điều hòa

**Đề sách hỏi gì.** Làm lại bài 4.1 với trung bình hình học và trung bình điều hòa (tr.148).

**Bài tương tự.** Lọc ảnh sọc bằng trung bình hình học (4.40) và điều hòa (4.41), cỡ $3 \times 3$ và $5 \times 5$.

> [!hint] Gợi ý
> Hình học là căn bậc $mn$ của một tích; điều hòa có $\sum 1/g$ ở mẫu. Chỉ cần một điểm 0 trong cửa sổ là cả hai cho 0. Vậy một cột ra 255 khi và chỉ khi cả cửa sổ nằm trong sọc.

> [!solution] Lời giải
> ```snippet
> bt42
> ```
>
> ```output
> hình học 3 x 3: 0 0 0 0 0 255 255 255 0 0 0 0 0
>   bằng 255: 3 cột, khác 0: 3 cột, khe đen: 11/11, cao 255: 58 hàng
> hình học 5 x 5: 0 0 0 0 0 0 255 0 0 0 0 0 0
>   bằng 255: 1 cột, khác 0: 1 cột, khe đen: 11/11, cao 255: 56 hàng
> điều hòa 3 x 3: 0 0 0 0 0 255 255 255 0 0 0 0 0
>   bằng 255: 3 cột, khác 0: 3 cột, khe đen: 11/11, cao 255: 58 hàng
> điều hòa 5 x 5: 0 0 0 0 0 0 255 0 0 0 0 0 0
>   bằng 255: 1 cột, khác 0: 1 cột, khe đen: 11/11, cao 255: 56 hàng
> ```
>
> Hai bộ lọc cho kết quả giống hệt nhau trên ảnh chỉ có 0 và 255. Sọc **thu hẹp** chứ không nhòe: mất $(n - 1)/2$ cột mỗi bên và $(n - 1)/2$ hàng mỗi đầu, mép vẫn sắc. Với $5 \times 5$ chỉ còn một vạch rộng 1 cột. Nếu cửa sổ rộng hơn sọc (như $7 \times 7$), sọc biến mất hẳn. Khe vẫn đen hoàn toàn.

### Bài 4.3: điều hòa nghịch

**Đề sách hỏi gì.** Làm lại bài 4.1 với lọc điều hòa nghịch (4.42), $Q = 1$ và $Q = -1$ (tr.148).

**Bài tương tự.** Lọc ảnh sọc bằng điều hòa nghịch $3 \times 3$ với $Q = 1$ và $Q = -1$.

> [!hint] Gợi ý
> Với $Q = 1$, kết quả là $\sum g^2 / \sum g$. Thử cửa sổ có $c \ge 1$ điểm 255, còn lại là 0. Với cửa sổ toàn 0, mẫu bằng 0: cần một quy ước.

> [!solution] Lời giải
> ```snippet
> bt43
> ```
>
> ```output
> Q = 1, 3 x 3: 0 0 0 255 255 255 255 255 255 255 0 0 0
>   bằng 255: 7 cột, khác 0: 7 cột, khe đen: 9/11, cao 255: 62 hàng
> Q = -1, 3 x 3: 0 0 0 0 0 255 255 255 0 0 0 0 0
>   bằng 255: 3 cột, khác 0: 3 cột, khe đen: 11/11, cao 255: 58 hàng
> ```
>
> Với $Q = 1$: cửa sổ có $c \ge 1$ điểm trắng cho $c \cdot 255^2 / (c \cdot 255) = 255$, bất kể bao nhiêu điểm đen. Chỉ cần chạm sọc là ra 255, nên sọc **nở** thêm một cột mỗi bên (thành 7) và một hàng mỗi đầu (thành 62), mép vẫn sắc. Cửa sổ toàn đen cho $0/0$; ta quy ước bằng 0.
>
> Với $Q = -1$, (4.42) chính là trung bình điều hòa, nên kết quả giống bài 4.2. Hai trường hợp cho thấy $Q > 0$ nghiêng về giá trị sáng, $Q < 0$ nghiêng về giá trị tối.

```figure
cols: 2
/images/xla/fig/c4-bt-geo3.png | Hình học 3 × 3: sọc thu hẹp | pixelated
/images/xla/fig/c4-bt-q1.png | Điều hòa nghịch Q = 1: sọc nở ra | pixelated
caption: Cùng cỡ cửa sổ, hai bộ lọc đẩy mép sọc theo hai hướng ngược nhau.
```

### Bài 4.4: các bộ lọc thống kê thứ tự

**Đề sách hỏi gì.** Làm lại bài 4.1 với lọc trung vị, cực đại, cực tiểu và điểm giữa (tr.148).

**Bài tương tự.** Lọc ảnh sọc bằng trung vị $3 \times 3$, $7 \times 7$, $11 \times 11$, và cực đại, cực tiểu, điểm giữa $3 \times 3$. Cỡ trung vị lớn nhất mà sọc còn sống sót là bao nhiêu?

> [!hint] Gợi ý
> Trung vị ra 255 khi hơn một nửa cửa sổ là trắng. Cửa sổ $n \times n$ chứa $c$ cột trắng thì có $cn$ điểm trắng trong $n^2$, tức tỉ lệ $c/n$. Cực đại cho 255 khi có ít nhất một điểm trắng; cực tiểu cho 0 khi có ít nhất một điểm đen.

> [!solution] Lời giải
> ```snippet
> bt44
> ```
>
> ```output
> trung vị 3 x 3: 0 0 0 0 255 255 255 255 255 0 0 0 0
>   bằng 255: 5 cột, khác 0: 5 cột, khe đen: 11/11, cao 255: 60 hàng
> trung vị 7 x 7: 0 0 0 0 255 255 255 255 255 0 0 0 0
>   bằng 255: 5 cột, khác 0: 5 cột, khe đen: 11/11, cao 255: 58 hàng
> trung vị 11 x 11: 0 0 0 0 0 0 0 0 0 0 0 0 0
>   bằng 255: 0 cột, khác 0: 0 cột, khe đen: 11/11, cao 255: 0 hàng
> cực đại 3 x 3: 0 0 0 255 255 255 255 255 255 255 0 0 0
>   bằng 255: 7 cột, khác 0: 7 cột, khe đen: 9/11, cao 255: 62 hàng
> cực tiểu 3 x 3: 0 0 0 0 0 255 255 255 0 0 0 0 0
>   bằng 255: 3 cột, khác 0: 3 cột, khe đen: 11/11, cao 255: 58 hàng
> điểm giữa 3 x 3: 0 0 0 127.5 127.5 255 255 255 127.5 127.5 0 0 0
>   bằng 255: 3 cột, khác 0: 7 cột, khe đen: 9/11, cao 255: 58 hàng
> trung vị 3 x 3 ở góc trên trái của sọc: 0.0 | điểm kề trong sọc: 255.0
> ```
>
> - **Trung vị** giữ nguyên độ rộng sọc chừng nào sọc còn rộng hơn nửa cửa sổ. Cột mép sọc với cửa sổ $7 \times 7$ có 4 cột trắng trong 7, hơn một nửa, nên vẫn trắng; cột đen sát sọc có 3 trong 7, nên vẫn đen. Với $11 \times 11$, cột giữa sọc chỉ có 5 cột trắng trong 11, chưa tới một nửa: **sọc biến mất hoàn toàn**. Trung vị xóa mọi vật mảnh hơn nửa cửa sổ. Ngay cả $3 \times 3$ cũng gọt mất bốn góc của mỗi sọc (dòng cuối: góc thành 0), vì ở góc chỉ có 4 trong 9 điểm là trắng.
> - **Cực đại** làm sọc nở một cột mỗi bên, **cực tiểu** làm sọc hẹp một cột mỗi bên, giống điều hòa nghịch $Q = 1$ và $Q = -1$ ở trên.
> - **Điểm giữa** $(\max + \min)/2$: ở mép, cửa sổ vừa có 0 vừa có 255, cho $127{,}5$. Sọc giữ 3 cột trắng, mỗi bên thêm hai cột xám.

```figure
cols: 3
/images/xla/fig/c4-bt-med7.png | Trung vị 7 × 7: đủ rộng, hai đầu bị gọt tròn | pixelated
/images/xla/fig/c4-bt-med11.png | Trung vị 11 × 11: mất hết | pixelated
/images/xla/fig/c4-bt-mid3.png | Điểm giữa 3 × 3: viền xám | pixelated
caption: Bước nhảy từ 7 × 7 sang 11 × 11 là ranh giới "sọc rộng hơn nửa cửa sổ".
```

### Bài 4.5: dấu của Q trong lọc điều hòa nghịch

**Đề sách hỏi gì.** Với lọc điều hòa nghịch (4.42), giải thích: (a) vì sao $Q > 0$ loại được nhiễu tiêu; (b) vì sao $Q < 0$ loại được nhiễu muối; (c) vì sao chọn sai $Q$ cho kết quả kém; (d) bộ lọc thành gì khi $Q = -1$; (e) chuyện gì xảy ra trên ảnh có độ sáng là hằng số (tr.148-149).

**Bài tương tự.** Cho ba cửa sổ $3 \times 3$: một cửa sổ quanh mức 80 có hai hạt tiêu (0), một cửa sổ quanh mức 80 có hai hạt muối (255), và một cửa sổ hằng 80. Tính (4.42) với $Q = 1{,}5$ và $Q = -1{,}5$ trên hai cửa sổ đầu, và với vài $Q$ trên cửa sổ hằng.

> [!hint] Gợi ý
> Viết (4.42) thành trung bình có trọng số của các $g$, trọng số tỉ lệ với $g^Q$. $Q > 0$ thì điểm sáng được trọng số lớn, điểm 0 có trọng số 0. $Q < 0$ thì ngược lại.

> [!solution] Lời giải
> ```snippet
> bt45
> ```
>
> ```output
> Q = +1.5: cửa sổ có tiêu 80.48, cửa sổ có muối 188.20
> Q = -1.5: cửa sổ có tiêu 0.00, cửa sổ có muối 88.79
> Q = -1 là điều hòa: True
> ảnh hằng 80: Q = -2: 80.00, Q = -1: 80.00, Q = 0: 80.00, Q = 1: 80.00, Q = 3: 80.00
> ```
>
> (a) Với $Q > 0$, điểm 0 có $0^{Q} = 0$ nên góp 0 vào cả tử lẫn mẫu: hạt tiêu bị bỏ qua, kết quả 80,48. (b) Với $Q < 0$, điểm 255 có trọng số $255^{Q}$ rất nhỏ so với điểm 80, nên hạt muối gần như bị bỏ qua: 88,79. (c) Sai dấu thì ngược lại: $Q = 1{,}5$ để muối kéo kết quả lên 188,20, còn $Q = -1{,}5$ cho hạt tiêu trọng số vô hạn, kéo kết quả về 0. (d) $Q = -1$ là trung bình điều hòa (4.41). $Q = 0$ là trung bình số học. (e) Cửa sổ hằng $c$ cho $9c^{Q+1}/(9c^Q) = c$ với mọi $Q$: bộ lọc không đổi ảnh hằng. Ngoại lệ là $c = 0$ với $Q \le 0$, khi $0^Q$ không xác định; phải có quy ước riêng.

## Ước lượng nhiễu và hệ suy giảm

### Bài 4.6: ước lượng mô hình và tham số nhiễu

**Đề sách hỏi gì.** Cho một ảnh chân dung có nhiễu: (a) nêu ý tưởng ước lượng nhiễu; (b) viết mã giả; (c) nếu nhiễu là Gaussian cộng thì nên dùng bộ lọc nào, vì sao (tr.149).

**Bài tương tự.** Ảnh camera bị cộng một nhiễu chưa biết. Ước lượng loại nhiễu và tham số của nó.

```figure
/images/xla/fig/c4-bt-noisy46.png | Ảnh có nhiễu chưa biết, khung cam là vùng S được chọn
caption: Vùng S là một mảng trời gần như phẳng trong ảnh gốc (độ lệch chuẩn 2,89), nên mọi dao động ở đó đến từ nhiễu.
```

> [!hint] Gợi ý
> Đây chính là mục 4.2.2.2 (tr.122-123). Trong vùng phẳng, hình dạng lược đồ xám là hình dạng $p(z)$ của nhiễu; trung bình và phương sai của vùng đó là tham số. Nhớ lại tỉ lệ 68% và 95% của phân bố Gaussian.

> [!solution] Lời giải
> (a) Chọn một vùng nhỏ $S$ có độ sáng gần như đồng nhất, vẽ lược đồ xám của nó để đoán loại nhiễu, rồi tính trung bình và phương sai theo (4.35)-(4.36). (b) Mã giả:
>
> ```text
> chọn vùng S phẳng (xem ảnh, hoặc tìm cửa sổ có phương sai nhỏ nhất)
> h = lược đồ xám của S, chuẩn hóa thành p(z)
> m = tổng z * p(z);  var = tổng (z - m)^2 * p(z)
> nếu h có hai vạch ở 0 và 255: nhiễu xung, đếm tỉ lệ để có Pa, Pb
> ngược lại so hình dạng h với các mật độ (Gaussian, Rayleigh, ...)
> trả về loại nhiễu, m, var
> ```
>
> ```snippet
> bt46
> ```
>
> ```output
> vùng S: hàng 8..39, cột 150..229, 2560 điểm; ảnh gốc ở đó có độ lệch chuẩn 2.89
> trung bình 198.69, độ lệch chuẩn 12.45; trong 1σ: 67.7%, trong 2σ: 95.6%
> ```
>
> Lược đồ đối xứng, một bướu, và tỉ lệ trong $1\sigma$, $2\sigma$ rất gần 68,27% và 95,45% của Gaussian: nhiễu Gaussian, độ lệch chuẩn khoảng 12,45 (giá trị dùng để tạo là 12; phần dư đến từ chính vùng S không phẳng tuyệt đối). (c) Với nhiễu Gaussian cộng, dùng trung bình số học hoặc hình học, tốt hơn là bộ lọc thích nghi địa phương (4.48) vì nó giữ được biên; xem bài 4.8 bên dưới.

```figure
/images/xla/fig/c4-bt-hist46.png | Lược đồ xám của vùng S và đường Gaussian cùng trung bình, độ lệch chuẩn
caption: Hai đường khớp nhau: cùng hình dạng với các lược đồ của Hình 4.30 (tr.122).
```

### Bài 4.7: một đường thẳng qua hệ làm nhòe

**Đề sách hỏi gì.** Hệ tuyến tính, bất biến vị trí có hàm suy giảm Gaussian $e^{-[(x - \alpha)^2 + (y - \beta)^2]}$. Ảnh vào là một đường thẳng dọc vô hạn $f(x, y) = \delta(x - a)$. Không có nhiễu, ảnh ra có dạng gì? Sách gợi ý dùng tính chất tích chập (A.15) ở phụ lục (tr.149).

**Bài tương tự.** Hệ có $h(x, y) = e^{-(x^2 + y^2)/2}$. Ảnh vào là đường **ngang** $f(x, y) = \delta(y - b)$ với $b = 3$. Tìm $g(x, y)$.

> [!hint] Gợi ý
> $g(x, y) = \iint f(\alpha, \beta)\, h(x - \alpha, y - \beta)\, d\alpha\, d\beta$. Hàm delta "chọn" $\beta = b$, chỉ còn một tích phân theo $\alpha$. Tích phân Gaussian: $\int e^{-t^2/2} dt = \sqrt{2\pi}$.

> [!solution] Lời giải
> Thay $f$ vào, tích phân theo $\beta$ cho $\beta = b$:
>
> $$
> g(x, y) = e^{-(y - b)^2/2} \int e^{-(x - \alpha)^2/2} d\alpha
> $$
>
> Tích phân còn lại bằng $\sqrt{2\pi}$ với mọi $x$, nên
>
> $$
> g(x, y) = \sqrt{2\pi}\, e^{-(y - b)^2/2}
> $$
>
> Ảnh ra là một **dải ngang nhòe**: không đổi theo $x$, theo $y$ có dạng Gaussian quanh $y = b$, cao nhất $\sqrt{2\pi} \approx 2{,}5066$ trên đường cũ. Kiểm tra bằng tích phân số tại vài điểm:
>
> ```snippet
> bt47
> ```
>
> ```output
> g(0.7, 4.2): tích phân số 1.220107, công thức 1.220107
> g(-5.0, 4.2): tích phân số 1.220107, công thức 1.220107
> g(0.7, 3.0): tích phân số 2.506628, công thức 2.506628
> ```
>
> Hai dòng đầu cùng $y$, khác $x$, cho cùng giá trị: ảnh không phụ thuộc $x$. Với đề gốc, làm y hệt nhưng đường dọc và hàm mũ không có số 2 ở mẫu: ảnh ra là dải dọc $\sqrt{\pi}\, e^{-(x - a)^2}$.

### Bài 4.8 và 4.9: lập trình hai bộ lọc thích nghi

**Đề sách hỏi gì.** Viết chương trình lọc thích nghi địa phương (4.8) và trung vị thích nghi (4.9), thử với nhiễu muối tiêu và nhiễu Gaussian (tr.149).

**Bài tương tự.** Hai hàm `local_adaptive` và `adaptive_median` đã viết và giải thích từng dòng trong bài [Lọc thích nghi và nhiễu tuần hoàn](/#/lesson/xla-31). Chạy cả hai trên ảnh camera (mức 50..230) với nhiễu Gaussian $\sigma = 20$ và với nhiễu muối tiêu $P_a = P_b = 0{,}1$. Bộ lọc nào hợp với loại nhiễu nào?

> [!hint] Gợi ý
> Đoán trước khi chạy, theo giả định của từng bộ lọc. Thích nghi địa phương so phương sai trong cửa sổ với phương sai nhiễu, nên nó cần nhiễu cộng có phương sai đều. Trung vị thích nghi tìm những điểm bằng giá trị nhỏ nhất hoặc lớn nhất của cửa sổ. Loại nhiễu nào sinh ra nhiều điểm như vậy?

> [!solution] Lời giải
> ```snippet
> bt489
> ```
>
> ```output
> Gaussian σ = 20: ảnh nhiễu 20.08
>   thích nghi địa phương 7 x 7: 8.43
>   trung vị thích nghi S_max = 7: 14.71
> muối tiêu 10% + 10%: ảnh nhiễu 61.70
>   thích nghi địa phương 7 x 7: 21.23
>   trung vị thích nghi S_max = 7: 5.10
> ```
>
> Mỗi bộ lọc thắng hẳn trên loại nhiễu của mình. Thích nghi địa phương giả định nhiễu cộng có phương sai đều; với muối tiêu, mỗi hạt làm phương sai cửa sổ vọt lên, bộ lọc tưởng đó là biên và giữ lại. Trung vị thích nghi tìm và thay các giá trị cực trị; với nhiễu Gaussian, hầu như không điểm nào là cực trị nên nó chỉ còn là lọc trung vị thường. Bài học: ước lượng nhiễu (bài 4.6) trước, chọn bộ lọc sau.

## Khôi phục ảnh thiên văn

### Bài 4.10: làm nét ảnh từ kính viễn vọng

**Đề sách hỏi gì.** Ảnh từ một kính viễn vọng lớn bị mờ nhẹ. Không thể tháo lắp hệ thấu kính, và chỉ có các bức ảnh bầu trời với các vì sao. Đề xuất cách làm nét (tr.150).

**Bài tương tự.** Một ảnh mô phỏng $128 \times 128$: nền trời mức 20, 14 ngôi sao ở vị trí ngẫu nhiên và một cặp sao cách nhau 4 điểm ảnh, làm nhòe bằng một PSF Gaussian chưa biết, cộng nhiễu. Hãy ước lượng PSF, nhiễu, rồi khôi phục.

> [!hint] Gợi ý
> Một ngôi sao ở xa là một **điểm sáng**, tức gần như một xung. Ảnh của một xung qua hệ là gì? Nhớ lại cách ước lượng bằng thí nghiệm (4.65) trong bài [Hàm suy giảm, lọc ngược và lọc Wiener](/#/lesson/xla-09): ở đây trời làm sẵn thí nghiệm cho ta.

> [!solution] Lời giải
> Các bước:
>
> 1. **Nhiễu**: nền trời là vùng phẳng lớn nhất. Trung vị của ảnh cho mức nền, độ lệch chuẩn của các điểm nền cho $\sigma$ của nhiễu (như bài 4.6).
> 2. **PSF**: chọn một ngôi sao sáng, đứng riêng. Cắt một ô quanh nó, trừ nền, chia cho tổng: đó là $h$ ước lượng, theo đúng tinh thần (4.65).
> 3. **Khôi phục**: dùng lọc Wiener (4.71) hoặc bình phương tối thiểu có ràng buộc, với $H$ ước lượng. Thử vài $K$.
> 4. **Kiểm tra**: sao có gọn lại không, cặp sao gần nhau có tách ra không, nền có bị nhiễu tràn ngập không.
>
> ```snippet
> bt410
> ```
>
> ```output
> nền ước lượng 20.20, nhiễu ước lượng σ = 2.04; sao sáng nhất tại (51, 30)
> PSF ước lượng lệch PSF thật nhiều nhất 0.00204, đỉnh PSF thật 0.04912
> sao mờ tại (70, 93), độ sáng thật 1112, đỉnh trong ảnh thu được 55
> cặp sao (hàng 100, cột 40..44): 80 81 78 81 82, trũng / đỉnh = 0.95
> Wiener K = 0.001: đỉnh sao mờ 164, nhiễu nền σ = 19.05
>   cặp sao: 224 158 95 150 249, trũng / đỉnh = 0.38
> Wiener K = 0.01: đỉnh sao mờ 129, nhiễu nền σ = 4.62
>   cặp sao: 157 146 134 146 158, trũng / đỉnh = 0.85
> Wiener K = 0.1: đỉnh sao mờ 64, nhiễu nền σ = 1.64
>   cặp sao: 90 98 99 98 91, trũng / đỉnh = 1.10
> ```
>
> PSF lấy từ một ngôi sao chỉ lệch PSF thật khoảng 4% ở đỉnh. Trong ảnh thu được, cặp sao gần như dính thành một vệt (chỗ trũng giữa hai sao còn 95% đỉnh). Với $K = 0{,}001$, chỗ trũng sâu xuống 38%: hai sao tách rõ, nhưng nhiễu nền tăng từ 2 lên 19. $K = 0{,}1$ thì an toàn với nhiễu nhưng không tách được gì. Nhà thiên văn chọn $K$ theo mục đích: muốn tách sao đôi thì chấp nhận nền nhiễu, muốn đo độ sáng sao mờ thì giữ nhiễu thấp.

```figure
cols: 3
/images/xla/fig/c4-bt-sky.png | Ảnh thu được | pixelated
/images/xla/fig/c4-bt-sky-k2.png | Wiener K = 0,01 | pixelated
/images/xla/fig/c4-bt-sky-k3.png | Wiener K = 0,001 | pixelated
caption: Ba ảnh cùng một thang độ sáng. K nhỏ làm sao gọn và sáng hơn nhưng nền lấm tấm nhiễu.
```

```figure
cols: 2
/images/xla/fig/c4-bt-pair.png | Cặp sao trong ảnh thu được | pixelated
/images/xla/fig/c4-bt-pair-k3.png | Sau Wiener K = 0,001 | pixelated
caption: Phóng 12 lần vùng quanh cặp sao ở hàng 100, mỗi ảnh giãn độ sáng riêng để thấy hình dạng. Từ một vệt dài thành hai chấm.
```

## Bộ lọc Gaussian trong hai miền

### Bài 4.11: biến đổi ngược của Gaussian thông thấp

**Đề sách hỏi gì.** Chứng minh $H(u, v) = A e^{-(u^2 + v^2)/2\sigma^2}$ có hàm lọc trong miền không gian là $h(x, y) = A\, 2\pi\sigma^2 e^{-2\pi^2\sigma^2(x^2 + y^2)}$ (tr.150).

**Bài tương tự.** Với $A = 1$, $\sigma = 0{,}5$, tính $h(0{,}3;\ 0{,}2)$ bằng hai cách: công thức, và tích phân số của biến đổi Fourier ngược. Rồi chứng minh công thức.

> [!hint] Gợi ý
> $e^{-(u^2 + v^2)/2\sigma^2} = e^{-u^2/2\sigma^2} \cdot e^{-v^2/2\sigma^2}$, nên tích phân hai chiều tách thành tích hai tích phân một chiều. Dùng $\int e^{-a w^2} e^{j 2\pi w t} dw = \sqrt{\pi/a}\; e^{-\pi^2 t^2/a}$.

> [!solution] Lời giải
> Với $a = 1/(2\sigma^2)$, mỗi tích phân một chiều cho $\sqrt{2\pi\sigma^2}\, e^{-2\pi^2\sigma^2 t^2}$. Nhân hai chiều $x$ và $y$ được $2\pi\sigma^2 e^{-2\pi^2\sigma^2(x^2 + y^2)}$, nhân thêm $A$: đúng công thức của sách. Ý nghĩa: $\sigma$ trong miền tần số càng lớn (lọc càng "rộng") thì $h$ càng hẹp, và ngược lại.
>
> ```snippet
> bt411
> ```
>
> ```output
> h(0.0, 0.0): tích phân số 1.570796, công thức 1.570796
> h(0.3, 0.2): tích phân số 0.827007, công thức 0.827007
> h(0.5, -0.4): tích phân số 0.207695, công thức 0.207695
> ```
>
> Tại gốc, $h(0, 0) = 2\pi \cdot 0{,}25 = \pi/2 \approx 1{,}5708$.

### Bài 4.12: Gaussian thông cao trong miền điểm ảnh

**Đề sách hỏi gì.** Với $H_{hp} = 1 - H_{lp}$, tìm hàm lọc Gaussian thông cao trong miền điểm ảnh (tr.150).

**Bài tương tự.** Làm câu hỏi của sách với $A = 1$, rồi kiểm tra trên lưới rời rạc $64 \times 64$, $D_0 = 8$: hàm lọc thông cao có bằng xung trừ hàm lọc thông thấp không, và tổng các hệ số của nó bằng bao nhiêu?

> [!hint] Gợi ý
> Biến đổi ngược là tuyến tính. Biến đổi ngược của hằng số 1 là xung $\delta(x, y)$. Tổng mọi hệ số của $h$ bằng $H(0, 0)$.

> [!solution] Lời giải
> $h_{hp}(x, y) = \delta(x, y) - 2\pi\sigma^2 e^{-2\pi^2\sigma^2(x^2 + y^2)}$: một xung ở tâm trừ đi một "quả chuông" Gaussian. Đó đúng là dạng của mặt nạ làm sắc: điểm giữa dương, xung quanh âm.
>
> ```snippet
> bt412
> ```
>
> ```output
> h_hp = δ - h_lp: True
> h_hp tại tâm 0.9018, tổng mọi hệ số 0.0000, tổng hệ số của h_lp 1.0000
> ```
>
> Tổng các hệ số thông thấp bằng $H_{lp}(0, 0) = 1$, nên tổng các hệ số thông cao bằng $1 - 1 = 0$: vùng phẳng cho ra 0, như mọi bộ lọc tìm chi tiết.

### Bài 4.13: lọc thông thấp nhiều lần

**Đề sách hỏi gì.** Áp dụng liên tiếp nhiều lần một bộ lọc thông thấp thì kết quả thay đổi thế nào? Giải thích cho bộ lọc lý tưởng, Butterworth và Gaussian (tr.150).

**Bài tương tự.** Với $D_0 = 40$, lọc ảnh camera 4 lần liên tiếp bằng mỗi loại (Butterworth bậc 2). Lọc lý tưởng 4 lần khác lọc 1 lần ở đâu? Gaussian 4 lần tương đương Gaussian 1 lần với $D_0$ bằng bao nhiêu? Butterworth 4 lần có $H = 0{,}5$ tại đâu?

> [!hint] Gợi ý
> Lọc $k$ lần trong miền tần số là nhân phổ với $H^k$. Với lý tưởng, $H$ chỉ có 0 và 1. Với Gaussian, $(e^{-D^2/2D_0^2})^k = e^{-kD^2/2D_0^2}$.

> [!solution] Lời giải
> ```snippet
> bt413
> ```
>
> ```output
> lý tưởng D0 = 40, lọc 4 lần = lọc 1 lần: True
> Gaussian D0 = 40 lọc 4 lần trùng Gaussian D0 = 20 lọc 1 lần: True
> Butterworth n = 2, D0 = 40, lọc 4 lần: H = 0,5 tại D = 26.38 (dò số: 26.38)
>   ảnh camera, Butterworth lọc 1 lần: RMSE so với ảnh gốc 12.24
>   ảnh camera, Butterworth lọc 4 lần: RMSE so với ảnh gốc 16.48
> ```
>
> - **Lý tưởng**: $0^k = 0$, $1^k = 1$, nên $H^k = H$: lọc lần thứ hai trở đi không đổi gì nữa.
> - **Gaussian**: $H^k$ vẫn là Gaussian, với $D_0$ chia cho $\sqrt{k}$. Lọc 4 lần với $D_0 = 40$ đúng bằng lọc một lần với $D_0 = 20$. Trong miền điểm ảnh, đây là việc chập Gaussian với chính nó: độ lệch chuẩn tăng $\sqrt{k}$ lần.
> - **Butterworth**: $H^k$ không còn là Butterworth nữa, nhưng giảm nhanh hơn và cắt sớm hơn. Điểm nửa biên độ lùi từ 40 về $40\,(2^{1/4} - 1)^{1/4} \approx 26{,}38$, ảnh nhòe thêm (RMSE từ 12,24 lên 16,48).

```figure
/images/xla/fig/c4-bt-repeat.png | H và H⁴ của Butterworth bậc 2 và Gaussian, D0 = 40
caption: Lọc nhiều lần làm hàm truyền hẹp lại. Đường lý tưởng không vẽ vì H⁴ trùng hẳn với H.
```

## Câu hỏi vấn đáp

Các câu dưới đây hỏi ý chứ không hỏi phép tính. Tự trả lời thành tiếng, trong khoảng một phút, rồi mới mở lời giải.

**Câu 1.** Trên ảnh sọc, trung bình số học và trung vị cùng cỡ $7 \times 7$ khác nhau thế nào? Bộ lọc nào hợp với ảnh văn bản quét bị lấm tấm?

> [!solution] Lời giải
> Số học làm sọc nhòe và rộng ra, không còn điểm nào trắng tuyệt đối. Trung vị giữ sọc sắc, đúng độ rộng, chỉ gọt góc, miễn là sọc rộng hơn nửa cửa sổ. Ảnh văn bản quét có nét chữ sắc và nhiễu lấm tấm (gần với nhiễu xung) nên hợp với trung vị, với cửa sổ nhỏ hơn hai lần độ dày nét chữ.

**Câu 2.** Vì sao trung bình hình học và điều hòa làm hẹp vật sáng, còn điều hòa nghịch với $Q > 0$ làm vật sáng nở ra?

> [!solution] Lời giải
> Một số 0 trong cửa sổ làm tích (hình học) bằng 0 và làm $\sum 1/g$ (điều hòa) vô hạn, nên chỉ cần chạm nền đen là ra 0. Điều hòa nghịch với $Q > 0$ cho điểm 0 trọng số 0, nên chỉ cần chạm một điểm trắng là ra trắng. Cả ba đều "thiên vị" một phía; chiều thiên vị quyết định vật co hay nở.

**Câu 3.** Trước khi lọc một ảnh nhiễu chưa biết, bạn làm gì đầu tiên, và vì sao?

> [!solution] Lời giải
> Ước lượng nhiễu trên một vùng phẳng: xem lược đồ để biết loại nhiễu, tính trung bình và phương sai (hoặc đếm tỉ lệ điểm 0 và 255). Vì mỗi bộ lọc chỉ tốt với loại nhiễu của nó: bài 4.8 cho thấy thích nghi địa phương thắng trên nhiễu Gaussian (8,43 so với 14,71) nhưng thua xa trên muối tiêu (21,23 so với 5,10).

**Câu 4.** Một ngôi sao trong ảnh thiên văn giúp gì cho việc khôi phục ảnh?

> [!solution] Lời giải
> Sao ở rất xa là một điểm sáng, gần như xung, nên ảnh của nó chính là PSF $h$ của cả hệ kính và khí quyển. Đó là thí nghiệm (4.65) mà tự nhiên làm sẵn. Có $h$ thì dùng được Wiener hoặc bình phương tối thiểu có ràng buộc.

**Câu 5.** Lọc thông thấp lý tưởng hai lần có khác một lần không? Gaussian thì sao?

> [!solution] Lời giải
> Lý tưởng thì không khác, vì $H$ chỉ có 0 và 1 nên $H^2 = H$. Gaussian thì có: hai lần với $D_0$ bằng một lần với $D_0/\sqrt 2$, ảnh nhòe thêm.

> [!sources]
> - Lê Thanh Hà, Giáo trình Xử lý ảnh: bài tập 4.1-4.13, tr.148-150; công thức (4.35)-(4.36), (4.39)-(4.48), (4.65), (4.71).
> - NumPy, `numpy.fft`, `numpy.lib.stride_tricks.sliding_window_view`.
> - SciPy, `scipy.integrate.quad`.
> - Ảnh camera: Lav Varshney, CC0 (xem `public/images/xla/samples/LICENSES.md`). Ảnh sọc và ảnh sao do chúng tôi tạo bằng mã.
