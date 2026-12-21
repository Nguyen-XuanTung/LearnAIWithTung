---
id: xla-02
title: Tăng tương phản và tách ngưỡng
format: lecture
---

Ảnh bức tường gạch dưới đây chỉ dùng các mức xám từ 69 đến 207, hơn một nửa thang. Không có điểm nào thật đen hay thật trắng, nên ảnh trông xám bạc, các viên gạch không tách khỏi mạch vữa. Bài này dùng cùng ý tưởng với bài [Ảnh âm tính và luật số mũ](/#/lesson/xla-22): đổi mỗi mức xám thành một mức khác theo một hàm cố định. Lần này hàm được chọn để **kéo giãn** khoảng mức xám đang dùng (tr.107-108), hoặc để **tách** một khoảng ra khỏi phần còn lại (tr.109-110).

```figure
cols: 2
/images/xla/fig/c4-con-brick-orig.png | Ảnh gốc, mức 69 đến 207 | hist
/images/xla/fig/c4-con-brick-minmax.png | Sau khi kéo giãn ra 0 đến 255 | hist
caption: Ảnh gạch (CC0). Lược đồ xám của ảnh gốc chỉ chiếm khúc giữa; sau khi kéo giãn nó trải ra hết thang, viên gạch và mạch vữa tách nhau rõ hơn.
```

Ảnh tương phản thấp thường do chụp thiếu sáng, do cảm biến có dải đo hẹp, hoặc do đặt sai khẩu độ khi chụp (tr.107). Ý tưởng chung: **tăng dải động** của mức xám, tức cho các mức đang dùng chiếm nhiều chỗ hơn trên thang 0..255.

## Hàm ba đoạn (4.13)

Giáo trình dùng một hàm gấp khúc, điều khiển bằng hai điểm $(r_1, s_1)$ và $(r_2, s_2)$ (tr.107):

$$
s = \begin{cases}
s_1 f / r_1 & f \le r_1 \\[2pt]
\dfrac{f - r_1}{r_2 - r_1}(s_2 - s_1) + s_1 & r_1 < f \le r_2 \\[8pt]
\dfrac{f - r_2}{L - r_2}(L - s_2) + s_2 & r_2 < f
\end{cases}
$$

Đọc theo hình: ba đoạn thẳng nối $(0, 0)$ với $(r_1, s_1)$, rồi tới $(r_2, s_2)$, rồi tới góc trên phải. Đoạn nào **dốc hơn** đường chéo thì khoảng mức xám đó được kéo giãn; đoạn nào thoải hơn thì bị nén lại.

```figure
cols: 1
/images/xla/fig/c4-con-curve.png | Hàm (4.13) với (r1, s1) = (85, 20), (r2, s2) = (125, 200)
caption: Đoạn giữa rất dốc: 40 mức vào (85 đến 125) được trải ra 180 mức ra (20 đến 200). Hai đoạn hai bên thoải, nên vùng tối và vùng sáng bị nén lại.
```

### Tính tay

Với $(r_1, s_1) = (85, 20)$ và $(r_2, s_2) = (125, 200)$, xét $f = 105$. Điểm này nằm ở đoạn giữa vì $85 < 105 \le 125$:

$$
s = \frac{105 - 85}{125 - 85} (200 - 20) + 20 = \frac{20}{40} \cdot 180 + 20 = 110
$$

```snippet
hand
```

```output
f =  50 ->   11.76
f =  85 ->   20.00
f = 105 ->  110.00
f = 125 ->  200.00
f = 170 ->  219.24
f = 255 ->  255.57
```

Độ dốc của từng đoạn cho biết khoảng nào được kéo giãn:

```output
đoạn 1: 20/85 = 0.24
đoạn 2: (200 - 20)/(125 - 85) = 4.50
đoạn 3: (256 - 200)/(256 - 125) = 0.43
```

Hai mức vào chênh nhau 1 ở đoạn giữa sẽ chênh nhau 4,5 ở đầu ra. Ở hai đoạn hai bên, chúng chỉ còn chênh dưới 0,5: nhiều mức vào khác nhau bị gộp thành cùng một mức ra sau khi làm tròn.

Hai điểm điều khiển được chọn theo lược đồ của ảnh gạch: mặt gạch nằm gọn trong một khoảng hẹp, mạch vữa sáng hơn hẳn.

```output
80% điểm nằm trong 85..125, 20% sáng hơn 125
```

```figure
cols: 2
/images/xla/fig/c4-con-brick-orig.png | Ảnh gốc
/images/xla/fig/c4-con-brick-mid.png | (85, 20) và (125, 200)
caption: Mặt gạch nằm ở đoạn giữa nên vân gạch được kéo giãn mạnh hơn cả cách trải theo nhỏ nhất, lớn nhất. Đổi lại, mạch vữa nằm ở đoạn trên bị nén thành gần như cùng một màu trắng.
```

> [!book] Đối chiếu giáo trình
> Đoạn cuối của (4.13) dùng $L$ chứ không dùng $L - 1$. Với $L = 256$, đoạn này đi tới điểm $(256, 256)$, nên mức vào 255 cho ra hơn 255 và phải kẹp lại, như hai dòng cuối ở trên. Một số tài liệu dùng $L - 1 = 255$ và không gặp chuyện này:
>
> ```output
> L = 256: f = 255 -> 255.66 -> 8 bit 255
> L = 255: f = 255 -> 255.00 -> 8 bit 255
> ```
>
> Khác biệt nhỏ hơn 1 mức xám. Khi làm bài có điểm rơi vào đoạn cuối, hãy ghi rõ mình dùng $L$ hay $L - 1$, hoặc hỏi giảng viên.

### Ba trường hợp đặc biệt

Giáo trình nêu ba cách đặt hai điểm điều khiển (tr.107-108):

- $r_1 = s_1$ và $r_2 = s_2$: ba đoạn nằm trên đường chéo, ảnh **không đổi**.
- $(r_1, s_1) = (r_{min}, 0)$ và $(r_2, s_2) = (r_{max}, L - 1)$, với $r_{min}$, $r_{max}$ là mức nhỏ nhất và lớn nhất trong ảnh: khoảng mức xám đang dùng được **trải ra hết** $[0, 255]$. Đây là phép đã dùng cho ảnh gạch ở đầu bài.
- $r_1 = r_2$, $s_1 = 0$, $s_2 = L - 1$: đoạn giữa dựng đứng, ta được **tách ngưỡng**, phần sau của bài.

Ngoài ra, hàm chỉ giữ đúng thứ tự sáng tối khi $r_1 \le r_2$ và $s_1 \le s_2$ (tr.107). Đặt ngược thì ảnh bị đảo sáng tối một phần, sinh ra những chỗ trông rất lạ:

```output
(85, 20), (125, 200): tăng đều = True
(85, 200), (125, 60): tăng đều = False
```

## Trải theo nhỏ nhất và lớn nhất

Với ảnh gạch, $r_{min} = 69$, $r_{max} = 207$. Mọi điểm nằm ở đoạn giữa nên $s = (f - 69)/(207 - 69) \cdot 255$, ví dụ $f = 100$ thành $31/138 \cdot 255 \approx 57{,}28$:

```snippet
minmax
```

```output
ảnh gạch: mức xám từ 69 đến 207, độ lệch chuẩn 25.9
sau khi trải: từ 0 đến 255, độ lệch chuẩn 47.9
f = 100 -> 57.28
```

Độ lệch chuẩn của mức xám, một thước đo độ tương phản, tăng gần gấp đôi.

### Khi vài điểm chiếm hết thang

Cách này hỏng khi ảnh có vài điểm rất tối hoặc rất sáng. Ảnh tên lửa ban đêm có mấy ngọn đèn sáng 255 và vài điểm gần đen, nên $r_{min}$ và $r_{max}$ đã ở sát hai đầu thang, và phép trải gần như không làm gì:

```output
ảnh tên lửa: nhỏ nhất 1, lớn nhất 255, nhưng 98% điểm nằm trong 18..187
trải theo nhỏ nhất, lớn nhất: độ lệch chuẩn 29.9 -> 30.0
trải theo phân vị 1% và 99%: độ lệch chuẩn 29.9 -> 43.0
```

```figure
cols: 2
/images/xla/fig/c4-con-rocket-minmax.png | Trải theo nhỏ nhất, lớn nhất | hist
/images/xla/fig/c4-con-rocket-pct.png | Trải theo phân vị 1% và 99% | hist
caption: Ảnh đầu gần như y hệt ảnh gốc. Ảnh thứ hai bỏ qua 1% điểm tối nhất và 1% điểm sáng nhất khi chọn r1, r2, nên phần lớn điểm ảnh được kéo giãn; vài ngọn đèn bị kẹp về 255.
```

Chọn $r_1$, $r_2$ theo phân vị là cách làm phổ biến trong thực tế; giáo trình không nêu cách này.

## Tách ngưỡng

Đặt $r_1 = r_2 = T$, $s_1 = 0$, $s_2 = 255$: đoạn giữa dựng đứng, hàm chỉ còn hai giá trị.

$$
s = \begin{cases} 255 & f > T \\ 0 & f \le T \end{cases}
$$

Kết quả là **ảnh nhị phân** (binary image): sáng hơn ngưỡng thành trắng, còn lại thành đen. Với $T = 128$:

```matrix
[D | shade=255]
35 120 200
90 128 129
250 60 140
op: →
[D > 128 | shade=255]
0 0 255
0 *0 *255
255 0 255
caption: 128 không lớn hơn 128 nên thành 0; 129 thành 255. Một mức xám chênh nhau 1 là đủ để nằm ở hai phía ngưỡng.
```

```figure
cols: 2
/images/xla/fig/c4-thr-coins-orig.png | Ảnh đồng xu | hist
/images/xla/fig/c4-thr-coins-mean.png | Ngưỡng bằng mức trung bình 96,9
caption: Ảnh đồng xu từ bộ sưu tập Bảo tàng Brooklyn. Đồng xu thành trắng, nhưng nền góc trên trái cũng sáng hơn ngưỡng nên dính vào thành một mảng trắng lớn.
```

Trong ví dụ ở tr.108, giáo trình đặt ngưỡng bằng mức xám trung bình của ảnh. Với ảnh đồng xu, cách đó không đủ vì nền sáng không đều:

```output
ảnh đồng xu: ngưỡng bằng mức xám trung bình 96.9
góc trên trái (nền): trung bình 125.7; góc dưới trái (nền): trung bình 74.1
```

Nền ở góc trên sáng hơn ngưỡng, nên không một ngưỡng chung nào tách được cả đồng xu lẫn nền ở mọi chỗ. Chọn ngưỡng thế nào, và làm gì khi một ngưỡng không đủ, là chủ đề của bài [Phân vùng ảnh](/#/lesson/xla-12). Ảnh nhị phân sau khi tách ngưỡng thường còn lỗ thủng và chấm vụn; giáo trình xử lý chúng bằng hình thái học ở mục 4.1.4.

## Cắt lát mức xám

Đôi khi ta chỉ quan tâm một khoảng $(A, B)$, ví dụ vùng nước trong ảnh vệ tinh hay chỗ bất thường trong ảnh X-quang (tr.109). Có hai cách:

- (4.14): điểm trong khoảng thành sáng, **mọi điểm khác thành tối**. Ra ảnh nhị phân.
- (4.15): điểm trong khoảng thành sáng, **các điểm khác giữ nguyên**. Vẫn nhìn được bối cảnh.

Với $A = 100$, $B = 210$ trên ma trận $D$:

```snippet
slicing
```

```output
(4.14), chỉ còn hai mức:
[[  0 255 255]
 [  0 255 255]
 [  0   0 255]]
(4.15), giữ nền:
[[ 35 255 255]
 [ 90 255 255]
 [250  60 255]]
```

Điểm 250 rất sáng nhưng nằm ngoài khoảng nên bị đặt về 0 trong cách thứ nhất và giữ nguyên trong cách thứ hai.

```figure
cols: 3
/images/xla/fig/c4-thr-coins-orig.png | Ảnh gốc
/images/xla/fig/c4-slice-coins-bin.png | (4.14), A = 140, B = 230
/images/xla/fig/c4-slice-coins-keep.png | (4.15), A = 140, B = 230
caption: Khoảng 140..230 chủ yếu là mặt đồng xu. Cách thứ hai giữ nền xám để vẫn thấy vị trí từng đồng xu và phần hoa văn tối trên mặt.
```

> [!book] Đối chiếu giáo trình
> (4.14) và (4.15) ở tr.110 ghi giá trị trong khoảng là 1. Với (4.14) ra ảnh nhị phân thì 1 nghĩa là trắng. Với (4.15), các điểm ngoài khoảng giữ mức gốc từ 0 đến 255, nên số 1 phải hiểu là "một mức sáng cố định" như Hình 4.18 vẽ, không phải mức xám 1 gần như đen. Bài này dùng 255.

## Thử trên ảnh

Chọn "Tương phản" với ảnh "Tương phản thấp" rồi bấm trải hết khoảng; chọn "Tách ngưỡng" và kéo $T$; chọn "Cắt lát" và đổi giữa giữ nền và về 0.

```sim
point-transform op=stretch
```

## Trong OpenCV

`cv2.normalize(anh, None, 0, 255, cv2.NORM_MINMAX)` trải theo nhỏ nhất và lớn nhất; `cv2.threshold(anh, T, 255, cv2.THRESH_BINARY)` tách ngưỡng với quy tắc "lớn hơn $T$ thành 255", giống bài này.

```output
cv2.normalize(NORM_MINMAX) bằng trải nhỏ nhất, lớn nhất: True
cv2.threshold(128, THRESH_BINARY) bằng f > 128: True
```

## Tự kiểm tra

**Câu 1.** Hàm (4.13) với $(r_1, s_1) = (60, 20)$, $(r_2, s_2) = (140, 230)$, $L = 256$. Tính $s$ cho $f = 40, 75, 120, 150$.

> [!hint] Gợi ý
> Xác định mỗi $f$ thuộc đoạn nào trước: $f \le 60$, $60 < f \le 140$, hay $f > 140$.

> [!solution] Lời giải
> - $f = 40$, đoạn 1: $20 \cdot 40/60 \approx 13{,}33$.
> - $f = 75$, đoạn 2: $(75 - 60)/80 \cdot 210 + 20 \approx 59{,}38$.
> - $f = 120$, đoạn 2: $(120 - 60)/80 \cdot 210 + 20 = 177{,}5$.
> - $f = 150$, đoạn 3: $(150 - 140)/(256 - 140) \cdot (256 - 230) + 230 \approx 232{,}24$.
>
> ```output
> Câu 1: [13.33, 59.38, 177.5, 232.24]
> ```

**Câu 2.** Ảnh có mức xám trong $[50, 150]$. Chọn hai điểm điều khiển để trải ra $[0, 255]$, rồi tính kết quả cho $f = 75$ và $f = 150$.

> [!solution] Lời giải
> $(r_1, s_1) = (50, 0)$, $(r_2, s_2) = (150, 255)$. Mọi điểm thuộc đoạn giữa: $s = (f - 50)/100 \cdot 255$. $f = 75$ thành $63{,}75 \approx 64$; $f = 150$ thành 255.
>
> ```output
> Câu 2: [0.0, 63.75, 255.0]
> ```

**Câu 3.** Ma trận $E$ có ba hàng $[12, 55, 180]$, $[95, 140, 230]$, $[60, 200, 101]$. Tách ngưỡng với $T = 100$, rồi cắt lát khoảng $(50, 150)$ theo (4.15).

> [!solution] Lời giải
> ```output
> Câu 3, ngưỡng 100: [[0, 0, 255], [0, 255, 255], [0, 255, 255]]
> Câu 3, cắt lát (50, 150), giữ nền: [[12, 255, 180], [255, 255, 230], [255, 200, 255]]
> ```
>
> 101 lớn hơn 100 nên thành 255 khi tách ngưỡng. Khi cắt lát, 12, 180, 230, 200 nằm ngoài khoảng nên giữ nguyên.

**Câu 4.** Vì sao trải theo nhỏ nhất và lớn nhất không cải thiện được ảnh tên lửa? Đề xuất cách sửa.

> [!solution] Gợi ý trả lời
> Ảnh có vài điểm gần 0 và vài ngọn đèn 255, nên $r_{min}$ và $r_{max}$ đã ở hai đầu thang và hàm gần như là đường chéo. Sửa bằng cách chọn $r_1$, $r_2$ bỏ qua một phần nhỏ điểm cực trị, ví dụ phân vị 1% và 99%; các điểm ngoài khoảng bị kẹp về 0 hoặc 255.

**Câu 5.** Phóng đại tương phản có tạo ra chi tiết mới không? Trả lời như khi giảng viên hỏi miệng.

> [!solution] Gợi ý trả lời
> Không. Đây là biến đổi điểm: hai điểm có cùng mức xám ở ảnh vào vẫn có cùng mức xám ở ảnh ra. Nó chỉ trải các mức sẵn có ra xa nhau cho mắt dễ phân biệt, và ở đoạn thoải còn gộp một số mức lại, tức mất bớt thông tin.

> [!sources]
> - Lê Thanh Hà, *Giáo trình Xử lý ảnh*, mục 4.1.2-4.1.3, tr.107-110: công thức (4.13)-(4.15), Hình 4.17, Hình 4.18.
> - Ảnh mẫu từ bộ dữ liệu scikit-image, nguồn và giấy phép ghi trong `public/images/xla/samples/LICENSES.md`.
> - OpenCV, tài liệu hàm `normalize` và `threshold`.
