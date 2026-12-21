---
id: xla-18
title: Lấy mẫu và độ phân giải
format: lecture
---

Bốn ảnh dưới chụp cùng một cảnh. Khác nhau duy nhất là số điểm được đo: 256 × 256, rồi 64 × 64, 32 × 32 và 16 × 16. Để dễ so, ảnh ít điểm được phóng to bằng cách lặp lại mỗi điểm thành một ô vuông.

```figure
cols: 4
pixelated
/images/xla/fig/c2-res-256.png | 256 × 256 mẫu
/images/xla/fig/c2-res-64.png | 64 × 64 mẫu
/images/xla/fig/c2-res-32.png | 32 × 32 mẫu
/images/xla/fig/c2-res-16.png | 16 × 16 mẫu
caption: Lấy một điểm trong mỗi khối 4 × 4, 8 × 8, 16 × 16 của ảnh gốc. Chân máy mảnh biến mất trước, rồi đến khuôn mặt.
```

```output
bước  1: 256 x 256 = 65536 mẫu
bước  4: 64 x 64 = 4096 mẫu
bước  8: 32 x 32 = 1024 mẫu
bước 16: 16 x 16 = 256 mẫu
```

Câu hỏi của bài: đo thưa đến mức nào thì vẫn còn đúng là cảnh ban đầu, và khi đo quá thưa thì chuyện gì xảy ra?

## Hai bước biến cảnh thật thành con số

Cảnh trước ống kính là liên tục: vị trí nào cũng có độ sáng, và độ sáng là một số thực bất kỳ. Máy tính chỉ giữ được hữu hạn con số nguyên, nên phải rời rạc hóa hai thứ (mục 2.3, tr.41-42):

```pipeline
Cảnh liên tục | f(x, y): vị trí và độ sáng đều là số thực
*Lấy mẫu | chỉ đo tại các vị trí cách đều nhau một bước T
Lượng tử hóa | làm tròn mỗi độ sáng về một trong L mức
Ảnh số | ma trận M × N số nguyên
caption: Lấy mẫu quyết định có bao nhiêu điểm ảnh, lượng tử hóa quyết định mỗi điểm có bao nhiêu mức xám.
```

**Lấy mẫu** (*sampling*) rời rạc hóa vị trí. **Lượng tử hóa** (*quantization*) rời rạc hóa giá trị, là chủ đề của bài [Lượng tử hóa và mức xám](/#/lesson/xla-19). Trong máy ảnh, việc lấy mẫu do cách xếp các cảm biến đảm nhận (tr.42-43): mỗi cảm biến trong mảng cho một mẫu, nên một mảng 4000 × 3000 cảm biến cho ảnh 4000 × 3000 điểm.

Số mẫu chính là **độ phân giải không gian** của ảnh. Ít mẫu thì chi tiết nhỏ hơn khoảng cách giữa hai mẫu không còn chỗ để hiện ra, và các đường biên chéo thành bậc thang.

## Lấy mẫu quá thưa: sọc giả

Mất chi tiết còn chưa phải điều tệ nhất. Thử với một hàng ảnh gồm sọc đen trắng xen kẽ từng điểm, rồi chỉ giữ một điểm trong mỗi hai điểm:

```matrix
[Hàng gốc: sọc rộng 1 điểm ảnh | shade=255]
*0 255 *0 255 *0 255 *0 255 *0 255
caption: Các ô tô viền là vị trí được giữ khi lấy mẫu với bước T = 2, bắt đầu từ 0.
```

```output
hàng gốc:       [0, 255, 0, 255, 0, 255, 0, 255, 0, 255, 0, 255, 0, 255, 0, 255]
giữ 0, 2, 4...: [0, 0, 0, 0, 0, 0, 0, 0]
giữ 1, 3, 5...: [255, 255, 255, 255, 255, 255, 255, 255]
```

Các mẫu thu được toàn đen, hoặc toàn trắng nếu bắt đầu lệch một điểm. Sọc biến mất hẳn, và ảnh nói dối: nó trông như một vùng phẳng.

Thử một sọc thô hơn, chu kỳ 4 điểm (hai đen, hai trắng), lấy mẫu với bước 3:

```matrix
[Hàng gốc: sọc chu kỳ 4 | shade=255]
*0 0 255 *255 0 0 *255 255 0 *0
[Các mẫu, bước 3 | shade=255]
0 255 255 0
caption: Mười điểm đầu của hàng và bốn mẫu lấy từ đó. Sọc thật lặp lại sau 4 điểm, còn các mẫu lặp lại sau 4 mẫu, tức 12 điểm của ảnh gốc: một sọc giả rộng gấp ba.
```

```output
bước 3:   [0, 255, 255, 0, 0, 255, 255, 0]
```

Hiện tượng các chi tiết nhỏ giả dạng thành chi tiết lớn hơn như vậy gọi là **răng cưa** (*aliasing*, tr.45). Nó chính là các vân lạ (*moiré*) khi chụp màn hình máy tính hay vải sọc nhỏ bằng điện thoại.

## Thưa đến mức nào thì đủ

Gọi số chu kỳ sọc trên một điểm ảnh là **tần số** $f$: sọc chu kỳ 4 điểm có $f = 1/4$. Lấy mẫu với bước $T$ nghĩa là $1/T$ mẫu trên một điểm. Giáo trình nêu **định lý Shannon** (tr.46): tín hiệu khôi phục được từ các mẫu mà không mất thông tin nếu nó không có tần số nào lớn hơn một nửa tần số lấy mẫu. Viết gọn:

$$
f_{\max} \le \frac{1}{2T}
$$

Nói cách khác, mỗi chu kỳ sọc phải được đo ít nhất hai lần.

```output
sọc chu kỳ 2, f = 0.500; bước T = 2, 1/(2T) = 0.250: sinh sọc giả
sọc chu kỳ 4, f = 0.250; bước T = 3, 1/(2T) = 0.167: sinh sọc giả
sọc chu kỳ 6, f = 0.167; bước T = 2, 1/(2T) = 0.250: không sinh sọc giả
sọc chu kỳ 8, f = 0.125; bước T = 3, 1/(2T) = 0.167: không sinh sọc giả
```

Kéo tần số của sóng dưới đây vượt qua giới hạn $1/(2T)$ để thấy các mẫu bỗng khớp với một sóng chậm hơn hẳn:

```sim
aliasing
```

> [!deep] Đào sâu: vì sao lại là một nửa
> Giáo trình mô tả lấy mẫu bằng **hàm lược Dirac** $\Delta_T(x)$, một dãy xung cách nhau $T$ (công thức (2.1), tr.43). Nhân $f(x)$ với $\Delta_T(x)$ thì chỉ giữ lại các giá trị $f(kT)$ (công thức (2.2), tr.44). Biến đổi Fourier của lược Dirac chu kỳ $T$ lại là một lược Dirac chu kỳ $1/T$ (2.3), nên phổ của tín hiệu đã lấy mẫu là phổ gốc **lặp lại** cách nhau $1/T$ (2.4). Mỗi bản sao chiếm khoảng $[-f_{\max}, f_{\max}]$. Hai bản sao kề nhau không chồng lên nhau khi $2 f_{\max} \le 1/T$, tức $f_{\max} \le 1/(2T)$. Chồng lên nhau thì không tách ra được nữa: đó là aliasing (Hình 2.19, 2.20). Phần phụ lục về Fourier giải thích phép biến đổi này.

## Chống răng cưa: làm mờ trước khi lấy mẫu

Nếu ảnh có chi tiết nhỏ hơn mức bước lấy mẫu giữ được, cách duy nhất là **bỏ chúng đi trước khi lấy mẫu**, bằng một bộ lọc làm mờ. Với sọc rộng 1 điểm, lấy trung bình hai điểm kề nhau rồi mới lấy mẫu:

```output
trung bình 2 điểm kề: [127.5, 127.5, 127.5, 127.5, 127.5, 127.5, 127.5, 127.5]
rồi lấy mẫu bước 2:  [127.5, 127.5, 127.5, 127.5, 127.5, 127.5, 127.5, 127.5]
```

Kết quả là một vùng xám đều. Sọc vẫn mất, vì bước lấy mẫu này không thể biểu diễn nó, nhưng ảnh không còn nói dối là toàn đen hay toàn trắng: xám 127,5 đúng là độ sáng trung bình của vùng sọc.

Trên ảnh, dùng một hình vân tròn có vòng càng ra ngoài càng mau:

```figure
cols: 3
pixelated
/images/xla/fig/c2-alias-zone.png | Ảnh gốc 256 × 256
/images/xla/fig/c2-alias-step4.png | Lấy mẫu bước 4
/images/xla/fig/c2-alias-step4-blur.png | Làm mờ Gaussian (σ = 2) rồi lấy mẫu bước 4
caption: Ở giữa vòng thưa, lấy mẫu bước 4 vẫn đủ. Ra ngoài, vòng mau hơn giới hạn 1/8 nên sinh ra những vòng tròn giả. Làm mờ trước thì phần đó thành xám thay vì thành vòng giả.
```

Giáo trình có cùng thí nghiệm ở Hình 2.21 (tr.46), với bước $T = 2$.

> [!book] Đối chiếu giáo trình
> Tr.46 viết rằng aliasing "có thể được loại bỏ bằng cách xóa bỏ các tần số cao hơn tần số $f_{\max}$". Theo định nghĩa thì không có tần số nào cao hơn $f_{\max}$, nên câu này cần hiểu là: xóa các tần số cao hơn **một nửa tần số lấy mẫu**, $1/(2T)$, **trước khi** lấy mẫu. Đó cũng là cách làm ở Hình 2.21 (phải dưới).

Khi thu nhỏ ảnh bằng OpenCV, `cv2.resize(anh, kich_thuoc, interpolation=cv2.INTER_AREA)` lấy trung bình cả khối điểm, tức có bước làm mờ, nên được tài liệu OpenCV khuyên dùng khi thu nhỏ. `cv2.INTER_NEAREST` chỉ nhặt một điểm, giống hệt ảnh giữa ở trên.

## Thử trên ảnh

Đổi số mẫu và xem từ mức nào khuôn mặt không còn nhận ra được. Để nguyên 256 mức xám để chỉ thấy tác động của lấy mẫu.

```sim
quantize-sample size=32
```

## Tự kiểm tra

**Câu 1.** Một hàng ảnh là sọc $[0, 0, 0, 255, 255, 255]$ lặp lại (chu kỳ 6). Lấy mẫu với bước 4 có sinh sọc giả không? Viết ra các mẫu đầu tiên để kiểm tra.

> [!hint] Gợi ý
> So $f = 1/6$ với $1/(2T)$. Để viết mẫu, điểm ở vị trí $i$ có giá trị bằng điểm ở vị trí $i \bmod 6$.

> [!solution] Lời giải
> $f = 1/6 \approx 0{,}167$, còn $1/(2 \cdot 4) = 0{,}125$. Vì $f > 1/(2T)$ nên sinh sọc giả.
>
> Các mẫu ở vị trí 0, 4, 8, 12, 16, 20, 24, 28 ứng với vị trí 0, 4, 2, 0, 4, 2, 0, 4 trong một chu kỳ:
>
> ```output
> chu kỳ 6, bước 4: [0, 255, 0, 0, 255, 0, 0, 255]
> ```
>
> Các mẫu lặp lại sau 3 mẫu, tức 12 điểm của ảnh gốc: sọc giả rộng gấp đôi sọc thật.

**Câu 2.** Một ảnh 4000 × 3000 được thu nhỏ còn 1000 × 750 bằng cách giữ một điểm trong mỗi khối 4 × 4. Sọc có chu kỳ ít nhất bao nhiêu điểm ảnh (của ảnh gốc) thì không bị biến thành sọc giả?

> [!solution] Lời giải
> Bước $T = 4$, cần $f \le 1/8$, tức chu kỳ $1/f \ge 8$ điểm ảnh. Sọc mau hơn thế phải được làm mờ đi trước khi thu nhỏ.

**Câu 3.** Lấy mẫu và lượng tử hóa khác nhau thế nào? Trả lời như khi giảng viên hỏi miệng.

> [!solution] Gợi ý trả lời
> Lấy mẫu rời rạc hóa vị trí: chọn đo ở những điểm nào, quyết định số điểm ảnh $M \times N$. Lượng tử hóa rời rạc hóa giá trị: làm tròn độ sáng đo được về một trong $L$ mức, quyết định số bit mỗi điểm. Lấy mẫu thưa gây mất chi tiết và răng cưa; lượng tử hóa thô gây viền giả.

**Câu 4.** Vì sao làm mờ trước khi thu nhỏ ảnh lại cho kết quả tốt hơn, dù làm mờ là làm mất chi tiết?

> [!solution] Gợi ý trả lời
> Chi tiết nhỏ hơn mức bước lấy mẫu giữ được thì đằng nào cũng mất. Nếu không làm mờ, chúng không mất đi một cách im lặng mà biến thành sọc giả, vân giả, sai hẳn với cảnh thật. Làm mờ trước biến chúng thành màu trung bình của vùng, đúng với những gì ảnh nhỏ có thể biểu diễn.

> [!sources]
> - Lê Thanh Hà, *Giáo trình Xử lý ảnh*, mục 2.3 và 2.3.1, tr.41-46: Hình 2.16, công thức (2.1)-(2.4), định lý Shannon, Hình 2.21.
> - OpenCV, tài liệu hàm `resize` và các kiểu nội suy.
