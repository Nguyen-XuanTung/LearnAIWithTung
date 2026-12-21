---
id: xla-26
title: "Làm mượt: lọc trung bình và lọc Gaussian"
format: lecture
---

Ảnh giữa là ảnh camera bị cộng thêm **nhiễu Gaussian**: điểm ảnh nào cũng lệch khỏi giá trị thật một chút, lúc lên lúc xuống, ngẫu nhiên. Nhìn gần thì thấy cả ảnh lấm tấm như hạt cát, kể cả vùng trời vốn phẳng.

```figure
cols: 3
/images/xla/camera.png | Ảnh gốc
/images/xla/fig/c4-gn-noisy.png | Cộng nhiễu Gaussian, độ lệch 20
/images/xla/fig/c4-gn-gauss.png | Sau lọc Gaussian 5 × 5
caption: Nhiễu sinh với hạt giống cố định. Ảnh cuối là kết quả thật của cửa sổ (4.4) trong giáo trình.
```

Giáo trình tách hai việc ở đầu chương 4 (tr.90). **Khử nhiễu** là bỏ những thành phần làm sai lệch ảnh. **Làm mượt** là giảm các chênh lệch độ sáng quá gắt. Hai mục đích khác nhau, nhưng nhiễu và biên sắc có chung một tính chất: chúng là những thay đổi nhanh trong ảnh. Vì vậy cùng một bộ lọc thường làm cả hai việc, và đó vừa là ưu điểm vừa là cái giá phải trả, như bài này sẽ cho thấy.

## Ý tưởng: lấy trung bình với hàng xóm

Lấy một cửa sổ 3 × 3 thật trên vùng trời của ảnh nhiễu, đặt cạnh đúng chỗ đó trong ảnh gốc:

```matrix
[Ảnh nhiễu | shade=255]
178 238 166
187 *216 183
249 203 188
[Ảnh gốc | shade=255]
204 204 204
205 *205 205
205 206 206
caption: Hàng 21, cột 31 của ảnh (đếm từ 1). Ở ảnh gốc, chín điểm gần như bằng nhau.
```

Điểm giữa đáng lẽ là 205 thì thành 216. Các hàng xóm cũng lệch, có điểm lên (238, 249), có điểm xuống (166, 178). Vì nhiễu lên xuống ngẫu nhiên, khi cộng chín giá trị lại, phần lệch lên và phần lệch xuống bù trừ nhau một phần:

```output
tổng 1808, trung bình 200.89
```

Kết quả 200,89, gần giá trị thật hơn 216. Đó là **lọc trung bình** (*average filter*, mục 4.1.1.1, tr.90): thay mỗi điểm ảnh bằng trung bình các điểm trong cửa sổ. Chính là cửa sổ $w_{a9}$ ở công thức (3.10), chín hệ số bằng $1/9$, mà bài [Cửa sổ đơn vị, đạo hàm và trung bình](/#/lesson/xla-04) đã giới thiệu. Giáo trình còn gọi nó là bộ lọc thông thấp (*lowpass filter*), vì nó giữ lại các thay đổi chậm và bỏ đi các thay đổi nhanh.

## Nhiễu giảm đi bao nhiêu

Đo trên cả một mảng trời rộng 40 × 55 điểm ảnh, độ lệch của nhiễu trước và sau khi lọc:

```output
độ lệch của nhiễu: 19.77
sau trung bình 3 x 3: 6.68
sau trung bình 5 x 5: 4.02
```

Cửa sổ 3 × 3 giảm nhiễu khoảng 3 lần, cửa sổ 5 × 5 khoảng 5 lần. Quy luật là: lấy trung bình $n$ giá trị nhiễu độc lập thì độ lệch còn lại chia cho $\sqrt{n}$. Với 9 giá trị là chia 3, với 25 giá trị là chia 5. Số đo khớp với dự đoán: $19{,}77/3 \approx 6{,}59$ và $19{,}77/5 \approx 3{,}95$.

> [!deep] Đào sâu: vì sao lại là căn bậc hai
> Gọi nhiễu ở $n$ điểm là $e_1, \dots, e_n$, độc lập, cùng độ lệch $\sigma$. Phương sai của tổng là tổng các phương sai, bằng $n\sigma^2$. Chia tổng cho $n$ thì phương sai chia cho $n^2$, còn $\sigma^2/n$. Độ lệch là căn của phương sai, nên còn $\sigma/\sqrt{n}$. Điều kiện "độc lập" quan trọng: nếu nhiễu ở các điểm gần nhau giống nhau (ví dụ nhiễu thành vệt), trung bình giảm nhiễu kém hơn nhiều.

## Cái giá: biên bị mờ

Nếu cửa sổ to thì giảm nhiễu nhiều, vậy cứ chọn cửa sổ thật to? Nhìn kết quả trên cả ảnh:

```figure
cols: 4
pixelated
/images/xla/fig/c4-gn-noisy-zoom.png | Ảnh nhiễu
/images/xla/fig/c4-gn-mean3-zoom.png | Trung bình 3 × 3
/images/xla/fig/c4-gn-mean5-zoom.png | Trung bình 5 × 5
/images/xla/fig/c4-gn-mean7-zoom.png | Trung bình 7 × 7
caption: Phóng to vùng máy ảnh. Cửa sổ càng to, ảnh càng phẳng nhưng các đường viền càng nhòe.
```

```output
RMSE ảnh nhiễu: 19.29
RMSE trung bình 3 x 3: 11.85
RMSE trung bình 5 x 5: 15.58
RMSE trung bình 7 x 7: 17.97
```

RMSE là độ lệch trung bình so với ảnh gốc (công thức (7.9), tr.209), càng nhỏ càng tốt. Từ 3 × 3 lên 5 × 5, nhiễu giảm thêm nhưng sai số chung lại **tăng**. Lý do: ở một đường biên, cửa sổ chứa cả điểm sáng bên này lẫn điểm tối bên kia, nên kết quả là một giá trị lưng chừng. Một bậc nhảy độ sáng biến thành con dốc, rộng gần bằng cửa sổ. Ảnh có càng nhiều biên thì cái giá này càng lớn.

Giáo trình mô tả điều này qua Hình 4.1 (tr.92), với các cửa sổ cỡ 3, 5, 9, 15 và 35: chi tiết nào có kích thước cỡ cửa sổ thì bị ảnh hưởng mạnh nhất.

## Làm mờ có chủ đích

Cái "giá" ở trên đôi khi lại chính là thứ ta cần. Giáo trình đưa ví dụ ảnh vệ tinh (Hình 4.2, tr.93): làm mờ bằng cửa sổ 15 × 15 để các vật nhỏ hòa vào nền, rồi tách ngưỡng để chỉ giữ lại vật lớn. Dưới đây là cùng cách làm trên ảnh đáy mắt. Vật cần tìm là **đĩa thị**, vùng sáng tròn bên trái, nơi các mạch máu tỏa ra.

```figure
cols: 4
/images/xla/fig/c4-app-retina.png | Ảnh đáy mắt
/images/xla/fig/c4-app-blur15.png | Trung bình 15 × 15
/images/xla/fig/c4-app-thr-orig.png | Tách ngưỡng ngay trên ảnh gốc
/images/xla/fig/c4-app-thr-blur.png | Tách ngưỡng sau khi làm mờ
caption: Khung cam là vùng được phóng to ở hai ảnh sau. Màu cam ở hai ảnh sau là các điểm vượt ngưỡng 85% độ sáng lớn nhất của từng ảnh. Ảnh đáy mắt của Mikael Häggström, CC0.
```

```output
ngưỡng 85% trên ảnh gốc: 2 vùng, 337 điểm ảnh
ngưỡng 85% trên sau trung bình 15 x 15: 1 vùng, 528 điểm ảnh
```

Trên ảnh gốc, mạch máu chạy qua đĩa thị cắt nó thành nhiều mảnh vụn. Sau khi làm mờ, mạch máu (nhỏ so với cửa sổ 15 × 15) bị hòa vào, đĩa thị thành một vùng liền. Cách tách ngưỡng được trình bày kỹ trong bài [Tăng tương phản và tách ngưỡng](/#/lesson/xla-02).

## Trung bình có trọng số

Cửa sổ trung bình coi chín điểm như nhau. Nhưng điểm ở giữa mới là điểm ta đang tính, có lẽ nó nên được tin hơn. Giáo trình đưa ra cửa sổ $w_{a16}$ (4.1), tr.91:

```matrix
[w_a16 = 1/16 × | shade=4]
1 2 1
2 *4 2
1 2 1
caption: Hệ số giảm dần khi xa tâm. Tổng là 16, chia 16 để vùng phẳng giữ nguyên độ sáng.
```

> [!book] Đối chiếu giáo trình
> Ở tr.91, hàng cuối của $w_{a16}$ được in là 1 1 1. Khi đó tổng các hệ số là 15, không khớp với hệ số $1/16$ đứng trước, và cũng không đối xứng như đoạn mô tả ngay dưới ("trọng số giảm dần theo khoảng cách tới tâm"). Bài này dùng hàng cuối 1 2 1. Nếu đề bài trên lớp dùng đúng bản in, hãy hỏi lại giảng viên.

Tính trên cùng cửa sổ ở đầu bài: nhân từng điểm với hệ số rồi cộng.

$$
\begin{aligned}
& 1 \cdot 178 + 2 \cdot 238 + 1 \cdot 166 \\
+\ & 2 \cdot 187 + 4 \cdot 216 + 2 \cdot 183 \\
+\ & 1 \cdot 249 + 2 \cdot 203 + 1 \cdot 188 = 3267
\end{aligned}
$$

```output
có trọng số w_a16: 3267/16 = 204.19
```

Giáo trình nhận xét hai điều (tr.91): trọng số giảm dần theo khoảng cách giúp **giảm hiệu ứng làm mờ cạnh**, nhưng trên ảnh thật rất khó thấy khác biệt giữa $w_{a9}$ và $w_{a16}$, vì cả hai đều chỉ rộng 3 × 3. Mắt khó thấy, nhưng con số thì thấy. Đo trên ảnh nhiễu của bài:

```output
sau w_a16: 7.44
RMSE w_a16: 10.75
```

So với trung bình 3 × 3 (còn 6,68 trên vùng trời, RMSE 11,85): $w_{a16}$ để lại nhiều nhiễu hơn một chút trên vùng phẳng, vì tâm được tin nhiều hơn, nhưng sai số trên cả ảnh lại nhỏ hơn, vì biên ít bị mờ hơn. Đó đúng là sự đánh đổi giáo trình mô tả.

## Lọc Gaussian

Đẩy ý tưởng "xa tâm thì ít quan trọng" đi xa hơn: để trọng số giảm theo hình quả chuông của hàm Gaussian. Một chiều, với độ lệch chuẩn $\sigma$ (công thức (4.2), tr.93):

$$
G(x) = \frac{1}{\sigma\sqrt{2\pi}}\, e^{-x^2/(2\sigma^2)}
$$

Hai chiều (công thức (4.3), tr.94), với $x, y$ là khoảng cách tới tâm cửa sổ theo hai trục:

$$
G(x, y) = \frac{1}{2\pi\sigma^2}\, e^{-(x^2 + y^2)/(2\sigma^2)}
$$

$\sigma$ quyết định độ rộng của quả chuông: $\sigma$ lớn thì nhiều điểm xa tâm vẫn có trọng số đáng kể, ảnh mờ nhiều. Ảnh là các điểm rời rạc nên ta lấy giá trị của $G$ tại các vị trí nguyên rồi làm tròn. Giáo trình cho bảng số nguyên với $\sigma = 1$ (công thức (4.4), tr.95):

```matrix
[w_G = 1/273 × | shade=41]
1 4 7 4 1
4 16 26 16 4
7 26 *41 26 7
4 16 26 16 4
1 4 7 4 1
caption: Ô càng đậm thì trọng số càng lớn. Tâm nặng gấp 41 lần góc.
```

```output
tổng các hệ số: 273
tâm: 41/273 = 0.150, góc: 1/273 = 0.0037
```

Chia cho 273 vì đó là tổng các hệ số, để vùng phẳng giữ nguyên độ sáng.

### So với trung bình cùng cỡ

Giáo trình nói lọc Gaussian làm mờ cạnh ít hơn lọc trung bình **cùng kích thước** (tr.95). Kiểm tra trên một bậc thang độ sáng, từ 40 nhảy lên 200:

```output
hàng vào:         [40, 40, 40, 40, 200, 200, 200, 200]
trung bình 5 x 5: [40.0, 40.0, 72.0, 104.0, 136.0, 168.0, 200.0, 200.0]
Gaussian (4.4):   [40.0, 40.0, 50.0, 88.6, 151.4, 190.0, 200.0, 200.0]
```

```matrix
[Trung bình 5 × 5 | shade=200]
40 40 72 104 136 168 200 200
[Gaussian (4.4) | shade=200]
40 40 50 89 151 190 200 200
caption: Cả hai đều biến bậc thang thành dốc. Dốc của trung bình đều đặn, mỗi bước tăng 32. Dốc của Gaussian dồn vào giữa, các bước tăng 10, 39, 63, 39, 10: biên trông sắc hơn.
```

Và trên ảnh nhiễu, cùng cửa sổ 5 × 5:

```figure
cols: 3
pixelated
/images/xla/fig/c4-gn-noisy-zoom.png | Ảnh nhiễu
/images/xla/fig/c4-gn-mean5-zoom.png | Trung bình 5 × 5
/images/xla/fig/c4-gn-gauss-zoom.png | Gaussian 5 × 5 (4.4)
caption: Gaussian để lại chút nhiễu hơn, nhưng các đường viền của máy ảnh rõ hơn.
```

```output
sau Gaussian (4.4): 5.57
RMSE Gaussian 5 x 5 (4.4): 11.77
```

Trên vùng trời, Gaussian (4.4) giảm nhiễu ở mức giữa trung bình 3 × 3 và 5 × 5. Trên cả ảnh, sai số của nó nhỏ hơn hẳn trung bình 5 × 5 cùng cỡ (11,77 so với 15,58). Cả hai cửa sổ có trọng số trong bài đều thắng cửa sổ trung bình cùng cỡ: tin điểm gần tâm hơn giúp giữ biên mà vẫn khử được phần lớn nhiễu.

> [!deep] Đào sâu: lọc Gaussian nhiều lần
> Giáo trình nhắc (tr.95) rằng có thể lọc Gaussian với $\sigma$ lớn bằng cách lọc nhiều lần với $\sigma$ nhỏ. Lý do: lọc liên tiếp hai lần với $\sigma_1$ rồi $\sigma_2$ cho kết quả như lọc một lần với $\sigma = \sqrt{\sigma_1^2 + \sigma_2^2}$. Lọc hai lần với $\sigma = 1$ tương đương một lần với $\sigma = \sqrt 2 \approx 1{,}41$. Cửa sổ nhỏ tính nhanh hơn nhiều, nên cách này có ích khi cần mờ mạnh.

## Thử trên ảnh

Chọn nhiễu Gaussian, đổi cỡ cửa sổ, so trung bình với Gaussian. Thử cả nhiễu muối tiêu để thấy hai bộ lọc này đều bất lực, lý do có trong bài [Lọc trung vị](/#/lesson/xla-27).

```sim
noise-lab noise=gauss filter=gaussian filters=basic
```

> [!note] Bộ lọc Gaussian trong phần thử
> Phần thử dùng hệ số nhị thức (hàng 1 4 6 4 1 với cửa sổ 5 × 5), một cách xấp xỉ quả chuông Gaussian khác với bảng (4.4). Hai bảng rất gần nhau: tâm của bảng nhị thức là $36/256 \approx 0{,}141$, của (4.4) là $41/273 \approx 0{,}150$. Với cửa sổ 3 × 3, hệ số nhị thức (hàng 1 2 1) cho đúng cửa sổ $w_{a16}$ ở trên.

## Trong OpenCV

`cv2.blur` là lọc trung bình. Mặc định nó xử lý mép ảnh bằng phản xạ, không phải sao chép biên như giáo trình khuyên (tr.62), nên cần chỉ rõ:

```output
cv2.blur(ảnh, (3, 3), BORDER_REPLICATE) giống trung bình 3 x 3: True
```

`cv2.GaussianBlur(anh, (5, 5), 1)` tính cửa sổ trực tiếp từ công thức Gaussian rồi chuẩn hóa, không làm tròn ra số nguyên như sách. Nhân với 273 để so với (4.4):

```output
cửa sổ của cv2.GaussianBlur(ảnh, (5, 5), 1) nhân 273, hàng giữa: [6.0, 26.8, 44.3, 26.8, 6.0]
```

Gần với hàng giữa 7 26 41 26 7 của sách nhưng không trùng khít, nên kết quả tính tay theo (4.4) và kết quả của OpenCV sẽ lệch nhau chút ít.

## Tự kiểm tra

**Câu 1.** Một điểm sáng 100 nằm giữa nền 10: vùng 3 × 3 là $[10, 10, 10;\ 10, 100, 10;\ 10, 10, 10]$. Tính kết quả tại tâm với $w_{a9}$ và với $w_{a16}$. Cửa sổ nào giữ điểm sáng tốt hơn?

> [!hint] Gợi ý
> Với $w_{a16}$: bốn góc nhân 1, bốn cạnh nhân 2, tâm nhân 4, rồi chia 16.

> [!solution] Lời giải
> $w_{a9}$: $(8 \cdot 10 + 100)/9 = 180/9 = 20$.
>
> $w_{a16}$: góc $4 \cdot 1 \cdot 10 = 40$, cạnh $4 \cdot 2 \cdot 10 = 80$, tâm $4 \cdot 100 = 400$, tổng 520, chia 16 được $32{,}5$.
>
> $w_{a16}$ giữ điểm sáng tốt hơn vì tâm có trọng số $4/16 = 0{,}25$, lớn hơn $1/9 \approx 0{,}11$. Đổi lại, nếu điểm sáng đó là nhiễu thì $w_{a16}$ khử nó kém hơn.

**Câu 2.** Nhiễu có độ lệch 30. Sau lọc trung bình 3 × 3, độ lệch còn khoảng bao nhiêu trên vùng phẳng? Muốn còn khoảng 6 thì cần cửa sổ cỡ nào?

> [!solution] Lời giải
> Cửa sổ 3 × 3 có 9 điểm: còn $30/\sqrt 9 = 10$. Muốn còn 6 thì cần $30/\sqrt n = 6$, tức $\sqrt n = 5$, $n = 25$: cửa sổ 5 × 5. Đó là trên vùng phẳng. Ở biên, cửa sổ to sẽ làm mờ nhiều hơn.

**Câu 3.** Vì sao các hệ số của (4.4) được chia cho 273 mà không phải một số khác?

> [!solution] Lời giải
> 273 là tổng của 25 số nguyên trong bảng. Chia cho tổng thì các hệ số mới cộng lại bằng 1, và một vùng phẳng có độ sáng $a$ sẽ cho kết quả đúng bằng $a$. Nếu tổng lớn hơn 1, ảnh sẽ sáng lên; nhỏ hơn 1 thì tối đi.

**Câu 4.** Vì sao làm mượt ảnh lại làm mất độ sắc của biên? Trả lời trong hai câu, như khi giảng viên hỏi miệng.

> [!solution] Gợi ý trả lời
> Tại biên, cửa sổ chứa cả điểm sáng bên này lẫn điểm tối bên kia, nên kết quả trung bình là một giá trị lưng chừng. Bậc nhảy độ sáng vì thế biến thành một con dốc rộng gần bằng cửa sổ, và cửa sổ càng to thì biên càng nhòe.

**Câu 5.** Trong ba kết quả ở đầu bài (trung bình 3 × 3, 5 × 5, 7 × 7), cửa sổ to nhất khử nhiễu mạnh nhất nhưng lại có RMSE lớn nhất. Điều đó có mâu thuẫn không?

> [!solution] Lời giải
> Không. RMSE đo tổng sai lệch so với ảnh gốc, gồm hai phần: nhiễu còn sót (giảm khi cửa sổ to) và sai lệch do làm mờ biên (tăng khi cửa sổ to). Với ảnh camera nhiều chi tiết, từ 5 × 5 trở lên phần làm mờ lấn át phần nhiễu giảm được.

> [!sources]
> - Lê Thanh Hà, *Giáo trình Xử lý ảnh*, mục 4.1.1, tr.90-95: công thức (3.10), (4.1)-(4.4), Hình 4.1, 4.2, 4.5; RMSE theo (7.9), tr.209.
> - OpenCV, tài liệu hàm `blur`, `GaussianBlur`, `getGaussianKernel`.
> - Ảnh đáy mắt: Mikael Häggström, CC0, qua bộ dữ liệu của scikit-image.
