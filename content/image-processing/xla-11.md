---
id: xla-11
title: Bộ tách cạnh Canny
format: lecture
---

Bài [Roberts, Prewitt và Sobel](/#/lesson/xla-40) cho độ lớn gradient. Để có bản đồ cạnh, ta đặt một ngưỡng: điểm nào lớn hơn là cạnh. Kết quả thường có ba tật: **nét dày** vài điểm ảnh quanh mỗi cạnh, **chấm vụn** do nhiễu và vân bề mặt, và **đường viền đứt** từng khúc. Phương pháp của John Canny (1986) sửa cả ba trong năm bước (tr.186-187).

```figure
cols: 3
/images/xla/fig/c6-edge-sobel.png | Sobel, một ngưỡng
/images/xla/fig/c6-canny-edges.png | Canny
/images/xla/fig/c6-canny-zoom-thin.png | Canny sau bước 3, phóng to | pixelated
caption: Cùng ảnh camera. Sobel với một ngưỡng (25% độ lớn lớn nhất) cho nét dày. Canny cho nét mảnh đúng một điểm ảnh và ít chấm vụn hơn.
```

```pipeline
Làm mượt | Gaussian, σ = 1,4
Gradient | Sobel: độ lớn M, hướng α
*Giữ cực đại | so với hai láng giềng theo hướng α
Ngưỡng kép | cạnh mạnh, cạnh yếu
Nối cạnh | giữ cạnh yếu nối với cạnh mạnh
caption: Năm bước của Canny theo tr.186-187. Bước 3 làm nét mảnh, bước 4 và 5 bỏ chấm vụn mà không làm đứt đường viền.
```

## Bước 1 và 2: làm mượt, rồi lấy gradient

Bước 1 làm mượt ảnh bằng bộ lọc Gaussian với $\sigma = 1{,}4$ để nhiễu không bị đạo hàm khuếch đại, như đã thấy trong bài [Làm mượt: lọc trung bình và lọc Gaussian](/#/lesson/xla-26). Bước 2 tính $G_x$, $G_y$ bằng Sobel, rồi độ lớn và hướng như trong bài [Cạnh và gradient](/#/lesson/xla-39):

$$
M = \sqrt{G_x^2 + G_y^2}, \qquad \alpha = \arctan \frac{G_y}{G_x}
$$

```figure
cols: 4
/images/xla/fig/c6-canny-smooth.png | Bước 1: làm mượt
/images/xla/fig/c6-canny-mag.png | Bước 2: độ lớn M
/images/xla/fig/c6-canny-crop-box.png | Vùng phóng to (khung cam)
/images/xla/fig/c6-canny-zoom-mag.png | M phóng to quanh đầu | pixelated
caption: Ở ảnh cuối, mỗi cạnh là một dải sáng dày vài điểm ảnh, sáng nhất ở giữa và mờ dần ra hai bên.
```

Đặt một ngưỡng lên ảnh độ lớn thì giữ cả dải, nên nét dày. Bước 3 giữ lại đúng đỉnh của dải.

## Bước 3: giữ cực đại theo hướng gradient

Gradient chỉ hướng **cắt ngang** cạnh, từ tối sang sáng. Đi theo hướng đó, độ lớn tăng lên đến đỉnh rồi giảm. Điểm nằm ở đỉnh là cạnh; các điểm hai bên sườn thì không. Bước 3 (non-maximum suppression) làm như sau (tr.186):

1. Làm tròn $\alpha$ về bội gần nhất của 45°. Hướng ngược nhau chỉ đến cùng một cặp láng giềng, nên chỉ còn bốn trường hợp: 0°, 45°, 90°, 135°.
2. So $M$ của điểm đang xét với hai láng giềng nằm trên hướng đó, một ở phía trước, một ở phía sau.
3. Nếu điểm đang xét lớn nhất thì giữ, ngược lại đặt bằng 0.

```matrix
[Trái và phải]
. . .
*• !0° *•
. . .
[Chéo xuống phải]
*• . .
. !45° .
. . *•
[Trên và dưới]
. *• .
. !90° .
. *• .
[Chéo xuống trái]
. . *•
. !135° .
*• . .
caption: Ô giữa là điểm đang xét, ghi hướng gradient đã làm tròn. Hai ô tô đậm là hai láng giềng được so. Trục y hướng xuống như tr.52, nên góc 45° chỉ về phía dưới bên phải.
```

```snippet
rounding
```

```output
Gx =  50, Gy =   5:    5.7° →   0°, so với ô (+0, +1) và ô đối diện
Gx =  40, Gy =  30:   36.9° →  45°, so với ô (+1, +1) và ô đối diện
Gx = -20, Gy =  60:  108.4° →  90°, so với ô (+1, +0) và ô đối diện
Gx =  30, Gy = -35:  -49.4° → 135°, so với ô (+1, -1) và ô đối diện
Gx = -40, Gy = -10: -166.0° →   0°, so với ô (+0, +1) và ô đối diện
```

Cặp số trong ngoặc là độ lệch (hàng, cột) từ điểm đang xét tới một láng giềng; láng giềng kia nằm đối xứng qua tâm.

Hai dòng cuối đáng để ý: góc âm được cộng 180° trước khi làm tròn ($-49{,}4° + 180° = 130{,}6°$, gần 135° nhất), vì hướng ngược lại chỉ đến cùng cặp láng giềng.

### Tính tay trên một dải cạnh

Một cạnh dọc cho dải độ lớn dưới đây. Gradient nằm ngang (0°), nên mỗi điểm chỉ so với hai láng giềng trái và phải:

```matrix
[Độ lớn M | shade=131]
12 48 118 72 20
15 55 *131 80 24
10 51 126 77 18
op: →
[Sau bước 3, hàng giữa]
~0 0 *131 0 ~0
caption: 55 nhỏ hơn 131 bên phải nên bị bỏ; 131 lớn hơn cả 55 và 80 nên được giữ; 80 nhỏ hơn 131 bên trái nên bị bỏ. Hai ô ở mép không đủ láng giềng để so, cũng thành 0.
```

```snippet
nms
```

```output
độ lớn hàng giữa:      [15, 55, 131, 80, 24]
sau bước 3, hàng giữa: [0, 0, 131, 0, 0]
điểm 100, hướng  0°: giữ = False
điểm 100, hướng 90°: giữ = True
```

Hai dòng cuối nói rằng **hướng quyết định so với ai**. Một điểm có $M = 100$, láng giềng trái 120, phải 80, trên 60, dưới 50. Nếu gradient nằm ngang, nó thua 120 nên bị bỏ. Nếu gradient thẳng đứng, nó lớn hơn 60 và 50 nên được giữ.

```figure
cols: 2
/images/xla/fig/c6-canny-zoom-mag.png | Trước bước 3 | pixelated
/images/xla/fig/c6-canny-zoom-thin.png | Sau bước 3 | pixelated
caption: Cùng vùng quanh đầu. Mỗi dải dày còn lại một đường mảnh đi dọc đỉnh của nó. Các gợn nhỏ trong tóc cũng là đỉnh nên vẫn còn, nhưng mờ.
```

## Bước 4: ngưỡng kép

Sau bước 3, nét đã mảnh, nhưng gợn nào cũng có đỉnh nên vẫn còn rất nhiều điểm:

```output
sau bước 3 còn 23.5% điểm khác 0
```

Cần một ngưỡng để bỏ chúng. Canny dùng **hai** ngưỡng (tr.187):

- $M \ge$ ngưỡng cao: **cạnh mạnh**, chắc chắn là cạnh.
- ngưỡng thấp $\le M <$ ngưỡng cao: **cạnh yếu**, có thể là cạnh thật, có thể là nhiễu.
- $M <$ ngưỡng thấp: bỏ.

```figure
cols: 2
/images/xla/fig/c6-canny-double.png | Trắng: mạnh, xám: yếu
/images/xla/fig/c6-canny-zoom-double.png | Phóng to. Trắng: mạnh, cam: yếu | pixelated
caption: Ngưỡng thấp 40, ngưỡng cao 100, trên thang độ lớn của Sobel. Viền đầu gần như toàn cạnh mạnh. Các nét trong tóc là cạnh yếu.
```

## Bước 5: nối cạnh

Cạnh mạnh được giữ ngay. Cạnh yếu chỉ được giữ nếu **nối được với một cạnh mạnh**. Lý do: cạnh thật thường là một đường dài, có chỗ mạnh chỗ yếu, nên đoạn yếu của nó vẫn dính vào đoạn mạnh. Còn chấm nhiễu thì đứng riêng lẻ.

Ví dụ trên một hàng, ngưỡng thấp 50, ngưỡng cao 100:

```snippet
hysteresis
```

```output
độ lớn sau bước 3:   [0, 120, 70, 60, 75, 0, 65, 70, 0]
mạnh (>= 100):       [0, 1, 0, 0, 0, 0, 0, 0, 0]
yếu (50 đến 99):     [0, 0, 1, 1, 1, 0, 1, 1, 0]
nối theo chuỗi:      [0, 1, 1, 1, 1, 0, 0, 0, 0]
chỉ láng giềng kề:   [0, 1, 1, 0, 0, 0, 0, 0, 0]
```

Ba điểm yếu 70, 60, 75 nối liền với 120 nên được giữ cả. Hai điểm yếu 65, 70 bị số 0 ngăn cách, không chạm điểm mạnh nào, nên bị bỏ dù chúng lớn hơn 60.

> [!book] Đối chiếu giáo trình
> Bước 5 ở tr.187 viết rằng điểm cạnh yếu được chọn "khi và chỉ khi nó nằm cạnh một điểm cạnh mạnh". Đọc theo nghĩa hẹp thì chỉ xét tám láng giềng trực tiếp, như dòng cuối ở trên: chỉ số 70 đứng sát 120 được giữ. Cách cài đặt thông dụng, và Hình 6.6(f) của sách gọi là "edge tracking by hysteresis", đi tiếp theo chuỗi: điểm yếu nối được với điểm mạnh qua các điểm yếu khác cũng được giữ. Bài này, sim và OpenCV đều dùng cách nối theo chuỗi. Nếu đề yêu cầu làm tay trên ma trận nhỏ, hãy hỏi giảng viên muốn cách nào.

Trên ảnh camera, khác biệt giữa hai cách không nhỏ:

```output
cạnh mạnh (>= 100): 2414 điểm
cạnh yếu (40 đến 99): 1560 điểm
cạnh cuối cùng: 2908 điểm (4.44% ảnh)
nếu chỉ nhận cạnh yếu kề cạnh mạnh: 2549 điểm
```

```figure
cols: 2
/images/xla/fig/c6-canny-zoom-double.png | Trước bước 5 | pixelated
/images/xla/fig/c6-canny-zoom-edges.png | Sau bước 5. Nâu: cạnh yếu bị bỏ | pixelated
caption: Các nét yếu trong tóc không chạm viền đầu nên bị bỏ. Những đoạn yếu nằm nối tiếp viền đầu được giữ, lấp chỗ đứt.
```

## Vì sao cần hai ngưỡng

So Canny với cách chỉ dùng một ngưỡng, đếm số điểm cạnh và số mảnh rời (các nhóm điểm cạnh không chạm nhau):

```snippet
single
```

```output
Bước 1-2 rồi một ngưỡng 40 : 12583 điểm,   99 mảnh rời
Bước 1-2 rồi một ngưỡng 100:  6670 điểm,   33 mảnh rời
Bước 3 rồi một ngưỡng 40   :  3974 điểm,  206 mảnh rời
Bước 3 rồi một ngưỡng 100  :  2414 điểm,   74 mảnh rời
Canny, ngưỡng 40 và 100    :  2908 điểm,   41 mảnh rời
```

```figure
cols: 3
/images/xla/fig/c6-canny-single40.png | Một ngưỡng 40
/images/xla/fig/c6-canny-single100.png | Một ngưỡng 100
/images/xla/fig/c6-canny-edges.png | Hai ngưỡng 40 và 100
caption: Cả ba đều sau bước 3. Ngưỡng 40 giữ nhiều chấm vụn trên cỏ (206 mảnh). Ngưỡng 100 sạch nhưng đường viền đứt (74 mảnh). Hai ngưỡng giữ đường viền liền hơn mà không nhận chấm vụn (41 mảnh).
```

Một ngưỡng buộc ta chọn giữa hai cái dở: thấp thì nhận nhiễu, cao thì đứt nét. Hai ngưỡng tách hai việc ra: ngưỡng cao quyết định **đường nào được bắt đầu**, ngưỡng thấp quyết định **đường đó được đi tiếp đến đâu**.

### Chọn cặp ngưỡng

```output
ngưỡng  20 và  50:  4580 điểm cạnh,  106 mảnh rời
ngưỡng  40 và 100:  2908 điểm cạnh,   41 mảnh rời
ngưỡng  80 và 200:  2312 điểm cạnh,   22 mảnh rời
```

```figure
cols: 3
/images/xla/fig/c6-canny-edges-20-50.png | 20 và 50
/images/xla/fig/c6-canny-edges.png | 40 và 100
/images/xla/fig/c6-canny-edges-80-200.png | 80 và 200
caption: Ngưỡng thấp quá thì vân cỏ thành cạnh. Ngưỡng cao quá thì mất bớt chi tiết: các tòa nhà phía xa và nhiều nét quanh máy ảnh biến mất.
```

Không có cặp ngưỡng đúng cho mọi ảnh. Ngưỡng phụ thuộc thang độ lớn: Sobel ở bài này cho độ lớn gấp 4 lần hiệu mức xám của bậc thang, nên nếu đổi toán tử hoặc chia độ lớn cho một hằng số thì ngưỡng cũng phải đổi theo. Trong thực tế, người ta hay chọn ngưỡng cao trước rồi lấy ngưỡng thấp bằng khoảng một nửa hoặc một phần ba ngưỡng cao. Đây là kinh nghiệm thực hành, giáo trình không nêu.

## Với ảnh có nhiễu

```output
ảnh nhiễu: 3075 điểm cạnh, vùng trời 0.0% thành cạnh giả
ảnh gốc:   2908 điểm cạnh, vùng trời 0.0% thành cạnh giả
```

```figure
cols: 3
/images/xla/fig/c6-noisy.png | Ảnh nhiễu, σ = 20
/images/xla/fig/c6-noisy-lap4.png | Laplace, một ngưỡng
/images/xla/fig/c6-noisy-canny.png | Canny 40 và 100
caption: Cùng ảnh nhiễu như trong bài Toán tử la bàn và Laplace. Laplace rải chấm khắp ảnh. Canny vẫn cho đường viền gần như ảnh gốc, vùng trời không có cạnh giả nào.
```

Hai cơ chế cùng chống nhiễu: Gaussian ở bước 1 làm nhỏ các dao động, và bước 5 bỏ những chấm còn sót vì chúng không nối được với cạnh mạnh.

## Thử trên ảnh

Chọn Canny, đổi ngưỡng thấp, ngưỡng cao và mức nhiễu. Thử để ngưỡng thấp sát ngưỡng cao: Canny khi đó gần như chỉ còn một ngưỡng, và đường viền bắt đầu đứt.

```sim
edge-detect op=canny
```

## Trong OpenCV

`cv2.Canny(anh, nguong_thap, nguong_cao)` làm bước 2 đến bước 5, **không** làm mượt. Muốn giống giáo trình phải tự gọi `cv2.GaussianBlur` trước. Mặc định OpenCV tính độ lớn bằng $\lvert G_x \rvert + \lvert G_y \rvert$ như (6.21); đặt `L2gradient=True` để dùng căn bậc hai như bài này.

```output
cv2.Canny: 2863 điểm, của bài: 2908 điểm, trùng nhau 93.6%
cv2.Canny không làm mượt trước: 8584 điểm
```

Hai kết quả trùng nhau khoảng 94% số điểm. Phần khác nằm ở chi tiết cài đặt, chẳng hạn `cv2.GaussianBlur` trả ảnh mượt đã làm tròn về số nguyên 0..255 và mặc định xử lý mép ảnh bằng phản xạ, còn bài này giữ số thực và lặp lại điểm biên. Bỏ bước làm mượt thì số điểm cạnh gấp gần ba lần, phần lớn là vân cỏ.

## Tự kiểm tra

**Câu 1.** Độ lớn gradient quanh một điểm là ma trận dưới đây, điểm đang xét ở giữa. Với mỗi hướng gradient 0°, 45°, 90°, 135°, điểm 110 có được giữ ở bước 3 không?

```matrix
[Độ lớn M | shade=120]
30 115 40
70 *110 120
20 85 60
```

> [!hint] Gợi ý
> 0°: so với trái và phải. 45°: trên trái và dưới phải. 90°: trên và dưới. 135°: trên phải và dưới trái.

> [!solution] Lời giải
> - 0°: so với 70 và 120. Thua 120, **bỏ**.
> - 45°: so với 30 và 60. Lớn hơn cả hai, **giữ**.
> - 90°: so với 115 và 85. Thua 115, **bỏ**.
> - 135°: so với 40 và 20. Lớn hơn cả hai, **giữ**.
>
> ```output
> hướng   0°: so 110 với (120, 70), giữ = False
> hướng  45°: so 110 với (60, 30), giữ = True
> hướng  90°: so 110 với (85, 115), giữ = False
> hướng 135°: so 110 với (20, 40), giữ = True
> ```

**Câu 2.** Độ lớn sau bước 3 cho dưới đây (các ô trống bằng 0). Ngưỡng thấp 50, ngưỡng cao 100. Điểm nào là cạnh cuối cùng nếu nối theo chuỗi? Nếu chỉ nhận cạnh yếu kề trực tiếp cạnh mạnh?

```matrix
[Sau bước 3 | shade=130]
. . . . . .
. *130 . . . .
. . 80 70 . .
. . . . 90 .
. 60 . . . .
```

> [!hint] Gợi ý
> Chỉ 130 là cạnh mạnh. Lần theo tám láng giềng: 80 chạm 130 theo đường chéo, 70 chạm 80, 90 chạm 70 theo đường chéo. Còn 60 thì sao?

> [!solution] Lời giải
> Nối theo chuỗi: 130, 80, 70, 90 được giữ; 60 đứng riêng nên bị bỏ. Chỉ láng giềng kề: chỉ 130 và 80 được giữ, vì 70 và 90 không đứng sát điểm mạnh nào.
>
> ```output
> giữ lại (nối theo chuỗi):
>    [0, 0, 0, 0, 0, 0]
>    [0, 1, 0, 0, 0, 0]
>    [0, 0, 1, 1, 0, 0]
>    [0, 0, 0, 0, 1, 0]
>    [0, 0, 0, 0, 0, 0]
> giữ lại (chỉ láng giềng kề):
>    [0, 0, 0, 0, 0, 0]
>    [0, 1, 0, 0, 0, 0]
>    [0, 0, 1, 0, 0, 0]
>    [0, 0, 0, 0, 0, 0]
>    [0, 0, 0, 0, 0, 0]
> ```

**Câu 3.** Nêu năm bước của Canny và tác dụng của từng bước. Trả lời như khi giảng viên hỏi miệng.

> [!solution] Gợi ý trả lời
> (1) Làm mượt Gaussian $\sigma = 1{,}4$ để giảm nhiễu. (2) Tính gradient bằng Sobel, được độ lớn và hướng. (3) Giữ cực đại theo hướng gradient, làm nét cạnh mảnh còn một điểm ảnh. (4) Ngưỡng kép, chia thành cạnh mạnh và cạnh yếu. (5) Nối cạnh: giữ cạnh mạnh và những cạnh yếu nối được với cạnh mạnh, bỏ chấm nhiễu mà không làm đứt đường viền.

**Câu 4.** Vì sao bước 3 phải biết hướng gradient? Nếu luôn so với hai láng giềng trái và phải thì chuyện gì xảy ra với một cạnh nằm ngang?

> [!solution] Gợi ý trả lời
> Đỉnh của dải độ lớn nằm theo hướng cắt ngang cạnh, tức hướng gradient. Với cạnh nằm ngang, dải chạy ngang và các điểm dọc theo nó có độ lớn gần bằng nhau. So với trái và phải thì điểm nào cũng chỉ ngang ngửa láng giềng, nên kết quả là giữ hoặc bỏ lung tung dọc đường cạnh, và nét theo chiều dọc vẫn dày. Phải so với trên và dưới mới tìm được đỉnh.

**Câu 5.** Một bạn đặt ngưỡng thấp bằng ngưỡng cao. Canny khi đó còn khác gì "bước 3 rồi một ngưỡng"?

> [!solution] Lời giải
> Không khác gì: không còn điểm nào là cạnh yếu, nên bước 5 không có gì để nối. Kết quả bằng đúng "bước 3 rồi một ngưỡng", với nhược điểm đã thấy ở trên.

> [!sources]
> - Lê Thanh Hà, *Giáo trình Xử lý ảnh*, mục 6.1.4, tr.186-188: năm bước, Hình 6.5, Hình 6.6.
> - J. Canny, "A Computational Approach to Edge Detection", IEEE Transactions on Pattern Analysis and Machine Intelligence, 1986.
> - OpenCV, tài liệu hàm `Canny`.
