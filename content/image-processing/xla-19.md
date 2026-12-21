---
id: xla-19
title: Lượng tử hóa và mức xám
format: lecture
---

Bốn ảnh dưới đều có đủ 256 × 256 điểm. Khác nhau ở chỗ mỗi điểm được phép nhận bao nhiêu giá trị: 256 mức xám, rồi 16, 4 và 2 mức.

```figure
cols: 4
/images/xla/fig/c2-quant-256.png | 256 mức (8 bit)
/images/xla/fig/c2-quant-16.png | 16 mức (4 bit)
/images/xla/fig/c2-quant-4.png | 4 mức (2 bit)
/images/xla/fig/c2-quant-2.png | 2 mức (1 bit)
caption: Lượng tử hóa tuyến tính theo công thức (2.5)-(2.6) của giáo trình. Với 4 mức, bầu trời và bãi cỏ thành những mảng phẳng có đường viền rõ rệt.
```

Bài [Lấy mẫu và độ phân giải](/#/lesson/xla-18) trả lời câu hỏi đo ở **những điểm nào**. Bài này trả lời câu hỏi còn lại: đo xong thì **làm tròn** độ sáng thế nào.

## Làm tròn độ sáng

Cảm biến cho ra một điện áp, tức một số thực. Ảnh số chỉ cất được $L = 2^k$ giá trị nguyên, với $k$ là số bit mỗi điểm. **Lượng tử hóa** (*quantization*) là gán mỗi số thực vào một trong $L$ mức đó (tr.47). Giáo trình mô tả nó là xấp xỉ một tập rất nhiều giá trị bằng một tập ít giá trị hơn.

Ít mức thì ảnh nhẹ hơn, nhưng sai lệch nhiều hơn:

```output
L = 256: k = 8 bit, ảnh 256 x 256 cần 64 KiB
L =  16: k = 4 bit, ảnh 256 x 256 cần 32 KiB
L =   4: k = 2 bit, ảnh 256 x 256 cần 16 KiB
L =   2: k = 1 bit, ảnh 256 x 256 cần 8 KiB
```

```output
L = 256: RMSE 0.00
L =  16: RMSE 4.55
L =   4: RMSE 15.93
L =   2: RMSE 34.75
```

RMSE là độ lệch trung bình so với ảnh gốc. Từ 256 xuống 16 mức, ảnh nhẹ đi một nửa mà sai số chỉ khoảng 4,5 mức xám, mắt gần như không thấy. Từ 4 mức trở xuống thì sai số tăng vọt.

## Bộ lượng tử tuyến tính

Một bộ lượng tử gồm hai dãy số (tr.49):

- các **giá trị chuyển** $t_k$ (*transition levels*) chia trục độ sáng thành $L$ khoảng;
- các **giá trị khôi phục** $r_k$ (*reconstructed levels*): mọi $x$ nằm giữa $t_k$ và $t_{k+1}$ đều được thay bằng $r_k$.

**Bộ lượng tử tuyến tính** (*uniform quantizer*) chia đều. Với độ sáng vào từ 0 đến $M = 255$ và $L$ mức (công thức (2.5), (2.6), tr.49-50):

$$
t_k = \frac{M(k-1)}{L}, \quad k = 1, \dots, L+1
\qquad\qquad
r_k = \frac{Mk}{L} - \frac{M}{2L}, \quad k = 1, \dots, L
$$

Nghĩa là: chia đoạn $[0, 255]$ thành $L$ khoảng dài bằng nhau, mỗi khoảng dài $M/L$, và thay mọi giá trị trong khoảng bằng **điểm giữa** của khoảng đó.

### Tính tay với L = 4

```output
t_k: [0.0, 63.75, 127.5, 191.25, 255.0]
r_k: [31.875, 95.625, 159.375, 223.125]
r_k làm tròn: [32, 96, 159, 223]
```

| $k$ | khoảng $[t_k, t_{k+1})$ | $r_k$ | lưu thành |
|---|---|---|---|
| 1 | từ 0 đến dưới 63,75 | 31,875 | 32 |
| 2 | từ 63,75 đến dưới 127,5 | 95,625 | 96 |
| 3 | từ 127,5 đến dưới 191,25 | 159,375 | 159 |
| 4 | từ 191,25 đến 255 | 223,125 | 223 |

Khoảng cuối gồm cả 255. Muốn biết $x$ rơi vào khoảng nào, tính $x \cdot L/M$ rồi lấy phần nguyên cộng 1. Ví dụ $x = 94$: $94 \cdot 4/255 \approx 1{,}47$, phần nguyên là 1, nên $k = 2$ và $x$ được thay bằng 96.

Áp cho khối 6 × 6 điểm của ảnh camera trong bài [Pixel và ma trận ảnh](/#/lesson/xla-20):

```matrix
[Trước: 256 mức | shade=255]
94 58 70 98 113 78
135 153 124 107 98 116
222 214 106 105 119 196
221 192 112 144 142 199
220 200 73 87 113 164
220 196 88 77 60 133
[Sau: 4 mức | shade=255]
96 32 96 96 96 96
159 159 96 96 96 96
223 223 96 96 96 223
223 223 96 159 159 223
223 223 96 96 96 159
223 223 96 96 32 159
op: →
caption: 36 giá trị khác nhau chỉ còn 4. Những điểm 58 và 60 rơi vào khoảng đầu nên thành 32, tối hơn hẳn giá trị thật.
```

## Viền giả

Ảnh thật hay có những vùng độ sáng thay đổi rất từ từ, như bầu trời. Khi ít mức, cả một dải độ sáng bị ép về cùng một giá trị, rồi đột ngột nhảy sang giá trị kế tiếp. Mắt nhìn thấy chỗ nhảy đó như một đường viền dù trong cảnh không hề có. Giáo trình gọi đó là **viền giả** (*false contouring*, tr.50).

```figure
cols: 1
/images/xla/fig/c2-ramp-256.png | Dải sáng dần, 256 mức
/images/xla/fig/c2-ramp-8.png | Cùng dải đó, 8 mức
caption: Dải trên đổi độ sáng đều đặn. Dải dưới thành 8 bậc, và mắt thấy 7 đường ranh giới không có thật.
```

Vì sao 8 bit (256 mức) thường là đủ? Mắt người chỉ phân biệt được những chênh lệch độ sáng đủ lớn so với độ sáng nền (mục 2.1 của giáo trình), nên khi hai mức kề nhau đủ gần, chỗ nhảy không còn nhìn thấy được. Ảnh y tế hay ảnh chụp để chỉnh sửa nhiều thì hay dùng 10 đến 16 bit, vì sau khi kéo giãn độ sáng, các bậc nhỏ có thể lộ ra.

## Lượng tử hóa phi tuyến

Bộ lượng tử tuyến tính không quan tâm ảnh cụ thể ra sao. Với ảnh con mèo dưới đây, 90% điểm ảnh chỉ nằm trong khoảng 62 đến 168:

```output
ảnh mèo: 90% điểm ảnh nằm trong 62..168
  đều, mức  32:   5.4% điểm ảnh
  đều, mức  96:  52.3% điểm ảnh
  đều, mức 159:  42.3% điểm ảnh
  đều, mức 223:   0.1% điểm ảnh
```

Chia đều thành 4 mức thì gần 95% điểm ảnh bị dồn vào hai mức 96 và 159, còn mức 223 gần như bỏ phí. Giáo trình gợi ý (tr.50-52): nhìn **lược đồ xám** (*histogram*), đặt nhiều mức ở vùng có nhiều điểm ảnh và ít mức ở vùng ít điểm. Các khoảng không còn bằng nhau nữa, nên gọi là **bộ lượng tử phi tuyến** (*non-uniform quantizer*).

Một cách đơn giản: đặt các giá trị chuyển sao cho mỗi khoảng chứa đúng một phần tư số điểm ảnh, và lấy giá trị khôi phục là trung bình các điểm trong khoảng.

```figure
cols: 3
/images/xla/fig/c2-nonuni-orig.png | Ảnh gốc | hist
/images/xla/fig/c2-nonuni-uniform.png | 4 mức chia đều | hist
/images/xla/fig/c2-nonuni-quartile.png | 4 mức đặt theo lược đồ xám | hist
caption: Dải dưới mỗi ảnh là lược đồ xám của nó. Chia đều chỉ dùng thật sự hai mức; đặt theo lược đồ xám dùng cả bốn mức, giữ được nhiều vằn lông hơn. Ảnh mèo của Stefan van der Walt, CC0.
```

```output
phi tuyến: ngưỡng [101, 122, 142] mức [78, 112, 132, 158]
RMSE đều: 18.19, phi tuyến: 12.90
```

Cùng 4 mức, cùng 2 bit mỗi điểm, sai số giảm gần một phần ba.

> [!book] Đối chiếu giáo trình
> Ví dụ của giáo trình (Hình 2.26, 2.27, tr.51-52) là ảnh một đồng xu, với bốn giá trị 141, 208, 227 và 237. Sách không nói rõ đó là giá trị chuyển $t_k$ hay giá trị khôi phục $r_k$. Bài này dùng một ảnh khác có giấy phép rõ ràng, và tách bạch hai loại giá trị. Nếu đề bài trên lớp dùng ví dụ của sách, hãy hỏi giảng viên bốn số đó là loại nào.

> [!deep] Đào sâu: chọn mức tốt nhất
> Chia theo tứ phân vị là một cách dễ làm, chưa phải tốt nhất. Nếu mục tiêu là sai số bình phương nhỏ nhất, thuật toán **Lloyd-Max** lặp hai bước đến khi ổn định: đặt mỗi $r_k$ là trung bình các điểm trong khoảng của nó, rồi đặt mỗi $t_k$ ở chính giữa hai $r$ kề nhau. Đây chính là thuật toán k-means chạy trên một chiều độ sáng.

## Thử trên ảnh

Giữ nguyên 256 × 256 mẫu và giảm dần số mức. Biểu đồ bậc thang bên cạnh là ánh xạ $x \mapsto r_k$ của bộ lượng tử tuyến tính.

```sim
quantize-sample levels=8
```

## Tự kiểm tra

**Câu 1.** Với bộ lượng tử tuyến tính $L = 4$, $M = 255$, các giá trị 10, 70, 128, 200 và 255 được lưu thành bao nhiêu?

> [!hint] Gợi ý
> Tính $x \cdot 4/255$, lấy phần nguyên cộng 1 để ra $k$ (tối đa là 4), rồi tra bảng $r_k$ ở trên.

> [!solution] Lời giải
> - $10 \cdot 4/255 \approx 0{,}16$, $k = 1$, lưu thành 32.
> - $70 \cdot 4/255 \approx 1{,}10$, $k = 2$, lưu thành 96.
> - $128 \cdot 4/255 \approx 2{,}01$, $k = 3$, lưu thành 159. Để ý 128 vừa vượt $t_3 = 127{,}5$.
> - $200 \cdot 4/255 \approx 3{,}14$, $k = 4$, lưu thành 223.
> - $255 \cdot 4/255 = 4$, phần nguyên cộng 1 là 5, vượt $L$ nên lấy $k = 4$, lưu thành 223.
>
> ```output
> L = 4: [32, 96, 159, 223, 223]
> ```

**Câu 2.** Với $L = 8$, hai giá trị khôi phục kề nhau cách nhau bao nhiêu? Viết cả 8 giá trị khôi phục đã làm tròn.

> [!solution] Lời giải
> Khoảng cách là $M/L = 255/8 = 31{,}875$. Theo (2.5), $r_k = 31{,}875k - 15{,}9375$:
>
> ```output
> L = 8, r_k làm tròn: [16, 48, 80, 112, 143, 175, 207, 239]
> ```

**Câu 3.** Giả sử mắt thấy được một chỗ nhảy độ sáng khi hai mức kề nhau chênh từ 6 trở lên. Một ảnh dùng bộ lượng tử tuyến tính với $k$ bit, $M = 255$. Với những giá trị $k$ nào thì vùng sáng dần đều sẽ có viền giả?

> [!hint] Gợi ý
> Hai mức kề nhau cách $255/2^k$. Tính với $k = 4, 5, 6$.

> [!solution] Lời giải
> ```output
> k = 4: hai mức kề nhau cách 15.94
> k = 5: hai mức kề nhau cách 7.97
> k = 6: hai mức kề nhau cách 3.98
> ```
>
> Với $k = 5$, bước là 7,97, từ 6 trở lên nên thấy được. Với $k = 6$, bước 3,98 dưới 6 nên không thấy. Vậy $k \le 5$ gây viền giả. Bài tập 2.9 của giáo trình hỏi cùng ý này với ngưỡng 8, xem bài tập chương 2.

**Câu 4.** Vì sao với ảnh con mèo, đặt mức theo lược đồ xám lại tốt hơn chia đều? Có ảnh nào mà chia đều đã là tốt không?

> [!solution] Gợi ý trả lời
> Ảnh mèo dồn gần hết điểm ảnh vào khoảng 62 đến 168, nên chia đều lãng phí mức ở những vùng gần như không có điểm nào, và gộp nhiều sắc độ khác nhau vào cùng một mức. Đặt theo lược đồ xám dành mức cho nơi có nhiều điểm. Nếu lược đồ xám của ảnh trải đều trên cả 0 đến 255 thì hai cách gần như như nhau, và chia đều đã là tốt.

> [!sources]
> - Lê Thanh Hà, *Giáo trình Xử lý ảnh*, mục 2.3.2, tr.47-52: công thức (2.5), (2.6), Hình 2.24-2.27, viền giả; bài tập 2.9, tr.56-57.
