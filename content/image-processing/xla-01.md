---
id: xla-01
title: Ảnh số, lấy mẫu và lượng tử hóa
format: lecture
---

Máy ảnh nhìn thấy một bức tranh liên tục: độ sáng thay đổi mượt từ chỗ này sang chỗ khác, và ở mỗi chỗ có thể nhận vô số giá trị. Máy tính thì chỉ lưu được một bảng số nguyên hữu hạn. Muốn đi từ bức tranh thật tới bảng số đó, ta phải quyết định hai việc:

1. **Lấy bao nhiêu điểm.** Chỉ đo độ sáng tại các vị trí cách đều nhau, gọi là **lấy mẫu** (*sampling*).
2. **Ghi độ sáng bằng bao nhiêu mức.** Làm tròn mỗi giá trị đo được về một trong $L$ mức cho trước, gọi là **lượng tử hóa** (*quantization*).

Hai quyết định này định ra mọi thứ về sau: ảnh nét hay vỡ hạt, mượt hay có vệt, nặng bao nhiêu byte. Cả môn học, từ lọc nhiễu tới nén ảnh, đều làm việc trên bảng số sinh ra ở bước này.

Giáo trình chia công việc xử lý ảnh thành ba mức (tr.18). Mức thấp nhận ảnh và trả ra ảnh, ví dụ khử nhiễu, tăng độ nét. Mức trung nhận ảnh và trả ra thông tin như cạnh, vùng đối tượng. Mức cao hiểu xem trong ảnh có gì. Môn học tập trung vào hai mức đầu.

## Ảnh số là một ma trận

Sau khi lấy mẫu và lượng tử hóa, ảnh là một ma trận $M$ hàng, $N$ cột (tr.52). Phần tử $f(x, y)$ là độ sáng của điểm ảnh (*pixel*) ở hàng $x$, cột $y$, gốc $(0, 0)$ ở góc trên bên trái. Với ảnh xám thông thường, $f$ nhận các giá trị nguyên từ $0$ (đen) đến $L - 1$ (trắng), và $L$ thường là lũy thừa của 2: $L = 2^k$, mỗi điểm ảnh tốn $k$ bit.

Một ảnh 4 × 4 có thể trông như sau, số càng lớn càng sáng:

$$
f = \begin{bmatrix}
12 & 40 & 200 & 210\\
15 & 45 & 198 & 205\\
14 & 50 & 190 & 201\\
10 & 48 & 185 & 199
\end{bmatrix}
$$

Chỉ nhìn số đã đoán được: nửa trái tối, nửa phải sáng, có một đường biên dọc giữa cột 2 và cột 3.

Dung lượng của ảnh suy ra trực tiếp: $M$ hàng, $N$ cột, mỗi điểm $k$ bit, có $c$ kênh màu thì cần

$$
b = M \cdot N \cdot k \cdot c \ \text{bit}.
$$

Ảnh nhị phân có $k = 1$, $c = 1$. Ảnh xám có $k = 8$, $c = 1$. Ảnh màu RGB có $k = 8$, $c = 3$ (tr.53). Tính thử:

```output
  Ảnh nhị phân 512 x 512: 262144 bit = 32768 byte
  Ảnh xám 512 x 512: 2097152 bit = 262144 byte
  Ảnh màu 1920 x 1080: 49766400 bit = 6220800 byte
```

Một khung hình Full HD chưa nén đã hơn 6 MB. Phim 30 khung mỗi giây sẽ là gần 190 MB mỗi giây. Đó là lý do chương nén ảnh tồn tại.

## Lượng tử hóa: làm tròn độ sáng

Cảm biến cho ra một giá trị $x$ bất kỳ trong đoạn $[0, M]$, giáo trình lấy $M = 255$. Bộ lượng tử chia đoạn này thành $L$ khoảng bằng nhau bởi các **giá trị chuyển** (*transition levels*) $t_k$, và mỗi khoảng có một **giá trị khôi phục** (*reconstruction level*) $r_k$ nằm chính giữa (tr.49-50):

$$
t_k = \frac{M(k-1)}{L},\quad k = 1, \dots, L+1
\qquad\qquad
r_k = \frac{Mk}{L} - \frac{M}{2L},\quad k = 1, \dots, L
$$

Nếu $t_k \le x < t_{k+1}$ thì $x$ được thay bằng $r_k$. Ý nghĩa rất đơn giản: bước giữa hai mức là $M/L$, còn $r_k$ là điểm giữa của khoảng thứ $k$, nên sai số không bao giờ vượt quá nửa bước, tức $M/(2L)$.

### Tính tay với L = 8

Bước là $255/8 = 31{,}875$. Các giá trị chuyển và khôi phục:

```output
  t_k: 0.000, 31.875, 63.750, 95.625, 127.500, 159.375, 191.250, 223.125, 255.000
  r_k: 15.938, 47.812, 79.688, 111.562, 143.438, 175.312, 207.188, 239.062
```

Lấy $x = 100$. Ta có $95{,}625 \le 100 < 127{,}5$ nên $x$ thuộc khoảng thứ 4 và được thay bằng $r_4 = 4 \cdot 255/8 - 255/16 = 111{,}5625$. Muốn lưu thành số nguyên thì làm tròn thành 112. Một vài giá trị khác:

```output
  x =   0 -> 15.938 (làm tròn 16)
  x =  30 -> 15.938 (làm tròn 16)
  x = 100 -> 111.562 (làm tròn 112)
  x = 255 -> 239.062 (làm tròn 239)
```

Để ý hai điều. Thứ nhất, 0 và 30 vốn khác nhau nhưng giờ thành một: thông tin đã mất và không lấy lại được. Thứ hai, ảnh ra không còn màu đen tuyệt đối 0 hay trắng tuyệt đối 255, vì $r_1$ và $r_L$ là điểm giữa khoảng chứ không phải đầu mút.

> [!book] Đối chiếu giáo trình
> Giáo trình ghi (2.5) cho $r_k$ và (2.6) cho $t_k$ ở tr.49-50, có hình bậc thang 2.24. Trong thực tế, nhiều phần mềm làm cách khác: chia cho bước rồi nhân lại, nên mức thấp nhất vẫn là 0. Khi làm bài kiểm tra trên lớp, hãy dùng đúng công thức của giáo trình trừ khi giảng viên nói khác.

### Ít mức quá thì sinh viền giả

Kéo thanh "Số mức xám" trong mô phỏng dưới đây từ 256 xuống 8. Bầu trời vốn chuyển sáng tối rất mượt bắt đầu tách thành từng dải, có ranh giới rõ như đường đồng mức trên bản đồ. Hiện tượng này gọi là **viền giả** (*false contouring*, tr.50). Nó xuất hiện khi hai mức kề nhau chênh nhau đủ lớn để mắt nhận ra.

Đổi số điểm ảnh mỗi chiều thì thấy tác dụng của lấy mẫu: ảnh vỡ thành các ô vuông, chi tiết nhỏ như tay máy quay biến mất trước.

```sim
quantize-sample
```

Đo bằng sai số trung bình bình phương (RMSE, càng nhỏ càng giống ảnh gốc) trên chính ảnh này:

```output
  L = 32: còn 32 mức, RMSE = 2.32
  L =  8: còn 8 mức, RMSE = 9.42
  L =  2: còn 2 mức, RMSE = 34.75
```

Với 32 mức, sai số trung bình chỉ khoảng 2 trên thang 255 mà vùng trời đã bắt đầu có vệt nếu nhìn kỹ. Mắt người nhạy với vệt ở vùng phẳng hơn là với sai số trung bình. Vì vậy ảnh xám thông dụng dùng 8 bit.

Giáo trình cũng nhắc đến **lượng tử không đều** (tr.50-52): dồn nhiều mức vào vùng độ sáng hay gặp và ít mức vào vùng hiếm gặp. Cùng số mức, sai số tổng sẽ nhỏ hơn. Ý tưởng này quay lại trong bài nén ảnh.

## Lấy mẫu: bao nhiêu điểm là đủ

Lấy mẫu là chỉ giữ giá trị tại các vị trí $x = 0, T, 2T, \dots$ cách nhau một bước $T$. Câu hỏi là: bước $T$ lớn tới đâu thì còn dựng lại được tín hiệu ban đầu?

Cách dễ hình dung nhất là xem một tín hiệu một chiều: một hàng điểm ảnh đi qua các sọc sáng tối xen kẽ, độ sáng biến đổi như $\cos(2\pi f x)$. Ở đây $f$ là **tần số**, tức số chu kỳ sáng tối trên một đơn vị dài. Sọc càng sít, $f$ càng lớn.

Lấy mẫu với $T = 1$ ba sóng có tần số 0,2; 0,8 và 1,2:

```output
  f = 0.2: mẫu = +1.000 +0.309 -0.809 -0.809 +0.309 +1.000 +0.309 -0.809
  f = 0.8: mẫu = +1.000 +0.309 -0.809 -0.809 +0.309 +1.000 +0.309 -0.809
  f = 1.2: mẫu = +1.000 +0.309 -0.809 -0.809 +0.309 +1.000 +0.309 -0.809
```

Ba dãy mẫu giống hệt nhau. Nhìn các mẫu, không có cách nào biết sóng gốc là sóng nào. Tự kiểm tra bằng tay với $n = 1$: $\cos(2\pi \cdot 0{,}8) = \cos(2\pi - 2\pi \cdot 0{,}2) = \cos(2\pi \cdot 0{,}2) \approx 0{,}309$. Sóng nhanh "giả dạng" thành sóng chậm, hiện tượng này gọi là **chồng phổ** hay **răng cưa** (*aliasing*, tr.45-46).

**Định lý lấy mẫu Shannon** (tr.46) nói rằng nếu tín hiệu không chứa tần số nào lớn hơn $f_{max}$ thì lấy mẫu với

$$
T < \frac{1}{2 f_{max}}
$$

là đủ để dựng lại đúng tín hiệu. Nói cách khác, mỗi chu kỳ của thành phần nhanh nhất phải có nhiều hơn hai mẫu. Ngưỡng $1/(2T)$ gọi là **tần số Nyquist**. Với $T = 1$, mọi tần số trên 0,5 đều bị gập về một tần số trong $[0;\ 0{,}5]$:

```output
  f = 0.6: trông như tần số 0.4
  f = 0.8: trông như tần số 0.2
  f = 1.0: trông như tần số 0.0
  f = 1.2: trông như tần số 0.2
```

Quy tắc gập: tần số giả bằng khoảng cách từ $f$ tới bội số gần nhất của $1/T$. Ví dụ $f = 0{,}8$ gần 1 nhất, cách 0,2. Kéo thanh tần số trong mô phỏng để thấy lúc nào đường gạch màu cam (sóng giả) xuất hiện:

```sim
aliasing
```

Trên ảnh, chồng phổ hiện ra thành các vân lạ (*moiré*) khi chụp vải sọc nhỏ, màn hình máy tính hay mái ngói ở xa. Cách chữa là làm mờ ảnh trước khi giảm số điểm ảnh, để loại bớt thành phần tần số cao. Giáo trình gọi đó là lọc chống chồng phổ (*anti-aliasing*) và minh họa ở Hình 2.21, tr.46. Lý do làm mờ lại loại được tần số cao sẽ rõ trong bài [Làm mượt trong miền tần số](/#/lesson/xla-28).

## Tự làm trên giấy

Đáp án được kiểm tra bằng file ví dụ của bài.

**Bài 1.** Ảnh xám 1024 × 768, mỗi điểm ảnh 8 bit. Ảnh chiếm bao nhiêu byte? Nếu giảm xuống 16 mức xám thì còn bao nhiêu?

> [!solution] Lời giải
> $1024 \cdot 768 \cdot 8 = 6\,291\,456$ bit, chia 8 được $786\,432$ byte. 16 mức cần $k = 4$ bit, dung lượng giảm một nửa: $393\,216$ byte.

**Bài 2.** Lượng tử với $L = 8$, $M = 255$ theo (2.5)-(2.6). Giá trị $x = 200$ được thay bằng bao nhiêu?

> [!solution] Lời giải
> Bước là 31,875. Ta có $t_7 = 191{,}25 \le 200 < 223{,}125 = t_8$, nên $x$ thuộc khoảng thứ 7 và được thay bằng $r_7 = 7 \cdot 31{,}875 - 15{,}9375 = 207{,}1875$, làm tròn 207.

**Bài 3** (theo ý bài tập 2.9, tr.56-57). Một bề mặt được chiếu sáng có độ sáng giảm dần mượt từ tâm ra ngoài, từ 255 xuống gần 0. Ảnh chụp dùng $k$ bit mỗi điểm ảnh, các mức chia đều trên $[0, 255]$. Giả sử mắt nhận ra một bước nhảy độ sáng khi hai mức kề nhau chênh nhau từ 8 trở lên. Với $k$ bao nhiêu thì ảnh xuất hiện viền giả?

> [!solution] Lời giải
> Có $2^k$ mức trải trên $[0, 255]$ nên hai mức kề nhau cách nhau $255/(2^k - 1)$. Tính lần lượt:
 Với $k = 4$ bước là 17, với $k = 5$ là 8,23, với $k = 6$ chỉ còn 4,05.
>
> Với $k \le 5$ bước nhảy từ 8 trở lên nên thấy viền giả. Từ $k = 6$ trở đi bước nhảy dưới 8, mắt không còn nhận ra. Nếu tính bước theo $256/2^k$ thì $k = 5$ cho đúng 8, kết luận không đổi.

**Bài 4.** Một tấm vải có sọc lặp lại với tần số 0,7 chu kỳ trên một điểm ảnh của cảm biến. Lấy mẫu với $T = 1$ thì ảnh thu được có sọc với tần số bao nhiêu? Muốn chụp đúng thì cần bước lấy mẫu nhỏ hơn bao nhiêu?

> [!solution] Lời giải
> 0,7 vượt tần số Nyquist 0,5. Bội số gần nhất của $1/T = 1$ là 1, nên ảnh hiện sọc với tần số $\lvert 0{,}7 - 1 \rvert = 0{,}3$, thưa hơn hẳn sọc thật. Muốn chụp đúng cần $T < 1/(2 \cdot 0{,}7) \approx 0{,}714$.

> [!book] Đối chiếu giáo trình
> Bài tập 2.10 (tr.57) hỏi độ phân giải tối đa khi chuyển phim 1920 × 1080 từ TV xem ở 5 m sang điện thoại xem ở 30 cm. Đề không cho kích thước hai màn hình nên chưa đủ dữ kiện để ra một con số. Hướng nghĩ là giữ nguyên góc nhìn của một điểm ảnh; hãy hỏi giảng viên giả thiết về kích thước màn hình trước khi tính.
