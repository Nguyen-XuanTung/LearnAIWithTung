---
id: xla-22
title: Ảnh âm tính và luật số mũ
format: lecture
---

Ảnh tên lửa dưới đây chụp ban đêm: gần hai phần ba số điểm ảnh tối hơn mức 64, và các tháp phóng gần như chìm vào nền trời. Bài này giới thiệu hai cách chữa đơn giản nhất. **Ảnh âm tính** đảo sáng thành tối; **luật số mũ** kéo vùng tối sáng lên mà vẫn giữ nguyên hai đầu thang xám (tr.65-67).

```figure
cols: 3
/images/xla/fig/c3-neg-rocket-orig.png | Ảnh gốc | hist
/images/xla/fig/c3-neg-rocket.png | Ảnh âm tính | hist
/images/xla/fig/c3-gamma-rocket-04.png | Luật số mũ, γ = 0,4 | hist
caption: Ảnh tên lửa của SpaceX (public domain), thang xám 0..255. Dưới mỗi ảnh là lược đồ xám (histogram): số điểm ảnh ở từng mức, tối bên trái, sáng bên phải. Ảnh âm tính lật lược đồ; luật số mũ kéo dãn phần tối.
```

## Biến đổi một điểm, theo một bảng

Giáo trình đặt hai phép này trong mục biến đổi phi tuyến dùng cửa sổ (3.11), tr.65: giá trị mới tại $(x, y)$ là một hàm của chín điểm trong cửa sổ 3 × 3. Ảnh âm tính và luật số mũ là trường hợp riêng: hàm **chỉ dùng điểm ở tâm**. Mức xám vào $f$ được đổi thành mức ra $s = T(f)$, bất kể điểm đó nằm đâu hay hàng xóm của nó là gì. Các phép như vậy gọi là **biến đổi điểm** (point operation).

Vì $T$ chỉ phụ thuộc vào một con số từ 0 đến 255, ta có thể tính trước 256 giá trị, rồi mỗi điểm ảnh chỉ cần **tra bảng** (lookup table):

```snippet
lut
```

```output
bảng có 256 phần tử; lut[64] = 147
tra bảng bằng tính trực tiếp: True
cv2.LUT cho cùng kết quả: True
```

Một ảnh 1 triệu điểm vẫn chỉ cần tính lũy thừa 256 lần.

## Ảnh âm tính

Công thức (3.12), tr.65, với ảnh 8 bit:

$$
s = 255 - f
$$

Đen thành trắng, trắng thành đen, xám 128 thành xám 127. Trên một ma trận nhỏ:

```matrix
[Ảnh B | shade=255]
12 80 200
45 255 0
130 64 220
op: →
[255 − B | shade=255]
243 175 55
210 0 255
125 191 35
caption: Mỗi ô được trừ khỏi 255. Ô sáng nhất (255) thành 0, ô tối nhất (0) thành 255.
```

```output
255 - B:
[[243 175  55]
 [210   0 255]
 [125 191  35]]
```

### Dùng để làm gì

Ảnh âm tính không thêm thông tin nào. Nhưng nó đổi cách ta nhìn: một chi tiết sáng nhỏ lọt thỏm trong vùng tối rộng trở thành chi tiết tối trên nền sáng, thường dễ nhận ra hơn. Giáo trình gợi ý dùng phép này khi cần làm nổi chi tiết trắng hoặc xám nằm trong vùng tối, nhất là khi vùng đen chiếm phần lớn ảnh (tr.66). Ảnh tên lửa là đúng trường hợp đó:

```output
ảnh tên lửa: trung bình 61.0, 64% điểm tối hơn 64
ảnh âm tính: trung bình 194.0, 64% điểm sáng hơn 191
lược đồ của ảnh âm tính là lược đồ cũ đọc ngược: True
```

```figure
cols: 2
/images/xla/fig/c3-neg-rocket-orig.png | Ảnh gốc
/images/xla/fig/c3-neg-rocket.png | Ảnh âm tính
caption: Trong ảnh âm tính, khung thép của hai tháp hai bên và các cột cao ở giữa hiện thành nét tối trên nền sáng, dễ nhìn hơn hẳn.
```

Giáo trình còn nêu ví dụ phim âm bản của máy ảnh phim: chỗ nhận nhiều ánh sáng thì sau khi tráng sẽ đen hơn, nên phim là ảnh âm tính của cảnh thật; in lại một lần nữa lên giấy ảnh thì được ảnh thật.

> [!book] Đối chiếu giáo trình
> Công thức (3.12) viết $s = L - f$, và giải thích $L$ là "giá trị mức xám tối đa trong bức ảnh", ngay sau khi nói mức xám nằm trong $[0, L - 1]$. Theo câu đầu thì giá trị tối đa là $L - 1$, nên dạng nhất quán là $s = (L - 1) - f$, tức $255 - f$ với ảnh 8 bit. Nếu thay $L = 256$ vào $s = L - f$ thì điểm đen thành 256, ra ngoài thang. Ngoài ra sách gọi lớp nhạy sáng của phim là phốt pho; phim ảnh thông thường dùng muối bạc halogenua, nhưng điều này không ảnh hưởng đến phép toán. Khi làm bài, hãy ghi rõ giá trị tối đa bạn dùng.

Viết sai $L$ trong chương trình còn gây lỗi thật. Với ảnh kiểu `uint8`, NumPy không cho trừ từ 256:

```snippet
overflow
```

```output
OverflowError: Python integer 256 out of bounds for uint8
tính bằng số nguyên thường: 256 - 12 = 244, 256 - 0 = 256, ngoài thang 0..255
```

## Luật số mũ

Công thức (3.13), tr.66:

$$
s = c \cdot f^{\gamma}
$$

với $c$ và $\gamma$ (gamma) là hằng số dương. Sách không nói chọn $c$ thế nào. Cách thường dùng là chọn sao cho 0 vẫn là 0 và 255 vẫn là 255, tức $c = 255^{1 - \gamma}$. Khi đó công thức tương đương với

$$
s = 255 \left( \frac{f}{255} \right)^{\gamma}
$$

nghĩa là: đưa $f$ về khoảng 0..1, lũy thừa, rồi nhân trở lại 255.

### Vì sao số mũ nhỏ hơn 1 làm sáng ảnh

Một số trong khoảng $(0, 1)$, lũy thừa với số mũ nhỏ hơn 1 thì **lớn lên**; với số mũ lớn hơn 1 thì **nhỏ đi**. Ví dụ $0{,}25^{0{,}4} \approx 0{,}57$ nhưng $0{,}25^{2{,}5} \approx 0{,}03$. Tính tay cho $f = 64$, $\gamma = 0{,}4$:

```output
f / 255 = 0.2510
(0.2510) ^ 0.4 = 0.5752
255 · 0.5752 = 146.69  -> làm tròn 147
```

Mức 64 được kéo lên thành 147. Bảng cho sáu mức xám và ba giá trị $\gamma$:

```output
mức vào:             0      32      64     128     192     255
gamma = 0.4:      0.00  111.17  146.69  193.56  227.64  255.00
gamma = 1.0:      0.00   32.00   64.00  128.00  192.00  255.00
gamma = 2.5:      0.00    1.42    8.05   45.52  125.44  255.00
```

```figure
cols: 1
/images/xla/fig/c3-point-curves.png | Đường cong s theo f
caption: Với γ = 0,4, khoảng tối 0..64 được trải ra thành 0..147, nhưng khoảng sáng 192..255 bị nén lại còn 228..255. Với γ = 2,5 thì ngược lại. Đường nét đứt là ảnh âm tính.
```

Quy tắc dễ nhớ:

- $\gamma < 1$: đường cong vồng lên, **làm sáng**, tách các mức tối ra xa nhau. Dùng cho ảnh thiếu sáng.
- $\gamma > 1$: đường cong võng xuống, **làm tối**, tách các mức sáng ra xa nhau. Dùng cho ảnh bị bạc, quá sáng.
- $\gamma = 1$: không đổi.

Cái giá phải trả luôn nằm ở đầu kia của thang: tách vùng này ra thì vùng kia bị nén lại.

### Trên ảnh thật

```output
gamma = 1.00: trung bình   61.0,  64% điểm tối hơn 64
gamma = 0.67: trung bình   95.5,  11% điểm tối hơn 64
gamma = 0.40: trung bình  140.4,   0% điểm tối hơn 64
```

```figure
cols: 3
/images/xla/fig/c3-neg-rocket-orig.png | γ = 1 (gốc) | hist
/images/xla/fig/c3-gamma-rocket-067.png | γ = 0,67 | hist
/images/xla/fig/c3-gamma-rocket-04.png | γ = 0,4 | hist
caption: Càng giảm γ, khối lược đồ dồn ở bên trái càng được kéo sang phải. Với γ = 0,4 các tháp phóng hiện rõ, nhưng nền trời thành xám và ảnh trông bạc đi.
```

Với ảnh quá sáng thì làm ngược lại. Ảnh nhuộm mô (IHC) dưới đây có nền gần trắng; $\gamma = 2{,}5$ làm tối nền và tách các sắc độ sáng của mô ra:

```figure
cols: 2
/images/xla/fig/c3-gamma-ihc-orig.png | Ảnh gốc | hist
/images/xla/fig/c3-gamma-ihc-25.png | γ = 2,5 | hist
caption: Ảnh nhuộm hóa mô miễn dịch từ bộ dữ liệu scikit-image, chuyển sang xám. Lược đồ bị dồn ở bên phải được kéo dãn ra.
```

### Gamma trong màn hình

Luật số mũ không chỉ là công cụ chỉnh ảnh, nó có sẵn trong thiết bị (tr.66-67). Màn hình CRT phát sáng theo điện áp với số mũ khoảng $\gamma = 2{,}5$, nên ảnh hiện lên tối hơn ảnh gốc. Cách chữa là biến đổi ảnh **trước** khi đưa ra màn hình với $\gamma = 1/2{,}5 = 0{,}4$. Hai lũy thừa triệt tiêu nhau vì $(f^{0{,}4})^{2{,}5} = f$:

```figure
cols: 4
/images/xla/fig/c3-crt-orig.png | 1. Ảnh gốc
/images/xla/fig/c3-crt-shown.png | 2. CRT hiện thẳng
/images/xla/fig/c3-crt-pre.png | 3. Bù trước, γ = 0,4
/images/xla/fig/c3-crt-final.png | 4. CRT hiện ảnh đã bù
caption: Làm lại Hình 3.6 của giáo trình trên một ảnh khác (ảnh mèo Chelsea, CC0). Ảnh 3 trông bạc vì đã được làm sáng trước; khi qua màn hình, ảnh 4 gần như trùng ảnh gốc.
```

```output
ảnh gốc: trung bình 119.5
CRT hiện thẳng (mũ 2,5): trung bình 43.3
bù trước bằng 0,4 rồi CRT hiện: trung bình 119.4, lệch lớn nhất so với gốc 0.92
```

Lệch dưới 1 mức xám là do ảnh đã bù được làm tròn về số nguyên trước khi đưa ra màn hình. Đây là nguồn gốc của thuật ngữ **hiệu chỉnh gamma** (gamma correction) gặp trong cài đặt màn hình, máy ảnh và định dạng ảnh.

## Thử trên ảnh

Chọn "Luật số mũ" và kéo γ, hoặc chọn "Âm tính". Thử với "Ảnh tối" rồi "Tương phản thấp" để thấy γ chữa được ảnh tối nhưng không chữa được ảnh co cụm ở giữa thang; trường hợp đó cần phép tăng tương phản.

```sim
point-transform op=gamma
```

## Tự kiểm tra

**Câu 1.** Ảnh $C$ có hai hàng $[0, 51, 102]$ và $[153, 204, 255]$. Tính ảnh âm tính và kết quả luật số mũ với $\gamma = 0{,}5$, chọn $c$ để 255 vẫn là 255.

> [!hint] Gợi ý
> Luật số mũ: $s = 255 \sqrt{f/255}$. Các giá trị của $C$ là $255 \cdot k/5$, nên $f/255$ lần lượt là 0; 0,2; 0,4; 0,6; 0,8; 1.

> [!solution] Lời giải
> Âm tính: $[255, 204, 153]$ và $[102, 51, 0]$. Luật số mũ: $255\sqrt{0{,}2} \approx 114{,}04$, $255\sqrt{0{,}4} \approx 161{,}28$, v.v.
>
> ```output
> 255 - C: [[255, 204, 153], [102, 51, 0]]
> gamma 0,5: [[0.0, 114.04, 161.28], [197.52, 228.08, 255.0]]
> ```
>
> Để ý khoảng cách giữa hai mức đầu tăng từ 51 lên 114, còn giữa hai mức cuối giảm từ 51 xuống 27: vùng tối được tách ra, vùng sáng bị nén lại.

**Câu 2.** Chọn $\gamma$ để mức 64 thành 128 (vẫn giữ 0 và 255).

> [!hint] Gợi ý
> Giải $128 = 255 (64/255)^{\gamma}$. Lấy logarit hai vế.

> [!solution] Lời giải
> $\gamma = \ln(128/255) / \ln(64/255) \approx 0{,}4986$, gần bằng 0,5.
>
> ```output
> gamma để 64 thành 128: 0.4986; kiểm tra: 128.00
> ```

**Câu 3.** Một bạn viết `anh_am = 256 - anh` với `anh` là mảng `uint8`. Chuyện gì xảy ra, và sửa thế nào?

> [!solution] Lời giải
> NumPy báo lỗi vì 256 không nằm trong thang của `uint8`. Nếu đổi sang số nguyên lớn hơn rồi trừ thì điểm đen thành 256, ngoài thang. Sửa: dùng giá trị tối đa 255, tức `255 - anh`, hoặc `cv2.bitwise_not(anh)`.

**Câu 4.** Ảnh chụp ngược sáng, khuôn mặt tối nhưng bầu trời đã gần trắng. Dùng $\gamma < 1$ hay $\gamma > 1$? Có nhược điểm gì?

> [!solution] Gợi ý trả lời
> Dùng $\gamma < 1$ để kéo sáng vùng tối của khuôn mặt. Nhược điểm: vùng sáng bị nén lại, chi tiết mây trên bầu trời vốn đã gần trắng càng khó phân biệt. Luật số mũ là một đường cong cố định cho cả ảnh, không thể cùng lúc tách cả vùng tối lẫn vùng sáng.

**Câu 5.** Vì sao biến đổi điểm có thể tính bằng tra bảng, còn lọc trung bình thì không?

> [!solution] Gợi ý trả lời
> Kết quả của biến đổi điểm chỉ phụ thuộc vào một giá trị từ 0 đến 255, nên chỉ có 256 trường hợp, tính trước được hết. Lọc trung bình phụ thuộc vào chín giá trị cùng lúc, số trường hợp quá lớn để lập bảng.

> [!sources]
> - Lê Thanh Hà, *Giáo trình Xử lý ảnh*, mục 3.2, tr.65-67: công thức (3.11)-(3.13), Hình 3.5, Hình 3.6.
> - Ảnh mẫu từ bộ dữ liệu scikit-image, nguồn và giấy phép ghi trong `public/images/xla/samples/LICENSES.md`.
> - OpenCV, tài liệu hàm `LUT`.
