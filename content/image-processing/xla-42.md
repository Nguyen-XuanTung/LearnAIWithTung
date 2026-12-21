---
id: xla-42
title: Bài tập chương 6
format: lecture
---

Chương 6 kết thúc bằng sáu bài tập (tr.199-200): hai bài về cửa sổ tách cạnh, ba bài về miền tần số và một bài vẽ gradient. Bài này đi qua từng bài theo cùng một khuôn:

- **Đề sách hỏi gì**: tóm tắt yêu cầu, kèm số trang để mở sách ra đọc.
- **Bài tương tự**: cùng kiểu, số liệu riêng.
- **Gợi ý** rồi **lời giải**, đều gập sẵn. Tự làm trước, mở gợi ý khi bí, mở lời giải sau cùng.

Làm xong bài tương tự thì quay lại làm đề gốc theo đúng các bước đó. Sách không in đáp án. Lời giải ở đây do chúng tôi tính và kiểm chứng bằng mã chạy được; nếu cách hiểu đề của giảng viên khác, hãy theo giảng viên. Quy ước như các bài chương 6: $x$ là cột, tăng sang phải; $y$ là hàng, tăng xuống dưới; biên ảnh lặp lại (tr.62).

## Cửa sổ tách cạnh

### Bài 6.1: Laplace trên ảnh 4 × 4

**Đề sách hỏi gì.** Nêu nguyên lý xây dựng bộ lọc tách cạnh Laplace, rồi áp mặt nạ Laplace 3 × 3 cho một ảnh 4 × 4 cho sẵn (tr.199).

**Bài tương tự.** Nêu nguyên lý, rồi áp hai cửa sổ $L_4$ và $L_8$ của sách, công thức (6.28) và (6.30), cho ảnh sau. Hai cửa sổ này được giải thích trong bài [Toán tử la bàn và Laplace](/#/lesson/xla-41).

```matrix
[I | shade=6]
1 1 1 5
1 1 5 5
1 5 5 5
5 5 5 6
caption: Ảnh 4 × 4 của bài tương tự: vùng tối 1 ở góc trên trái, vùng sáng 5 ở góc dưới phải, một điểm 6 ở góc.
```

> [!hint] Gợi ý
> Laplace là tổng hai đạo hàm bậc hai (6.26). Viết đạo hàm bậc hai theo $x$ bằng (6.3) thành một cửa sổ $1, -2, 1$ nằm ngang, theo $y$ thành cửa sổ đó dựng đứng, rồi cộng hai cửa sổ. Với ô ở mép, lấy giá trị của ô ngay cạnh trong ảnh.

> [!solution] Lời giải
> **Nguyên lý.** Cạnh là nơi đạo hàm bậc một đạt cực trị, tức nơi đạo hàm bậc hai **đổi dấu** (cắt không). Cộng hai cửa sổ của (6.3) cho cửa sổ có $-4$ ở tâm và $1$ ở bốn lân cận, đúng bằng $-L_4$. $L_4$ của sách đổi dấu toàn bộ, nhưng điểm cắt không vẫn ở nguyên chỗ. Tổng các hệ số bằng 0 nên vùng phẳng cho 0. Thêm bốn lân cận chéo thì được $L_8$.
>
> ```snippet
> bt61
> ```
>
> ```output
> d2/dx2 + d2/dy2 cho cửa sổ:
>     0   1   0
>     1  -4   1
>     0   1   0
> bằng -L4 (6.28): True
> L4 * I, biên lặp lại:
>     0   0  -8   4
>     0  -8   8   0
>    -8   8   0  -1
>     4   0  -1   2
> L8 * I, biên lặp lại:
>     0  -4 -16   8
>    -4 -12  12   4
>   -16  12   3  -2
>     8   4  -2   5
> ```
>
> Với $L_4$, các ô tối nằm sát cạnh cho $-8$, các ô sáng sát cạnh cho $8$, riêng hai ô sáng ở mép ảnh cho $4$ vì biên lặp lại. Cạnh chạy theo đường chéo, giữa hai dải $-8$ và $8$, đúng chỗ đổi dấu. Góc trên trái phẳng nên cho 0. Điểm 6 ở góc dưới phải chỉ khác lân cận 1 mức mà đã cho $2$ và $-1$: Laplace phản ứng với cả những thay đổi rất nhỏ, đó là lý do nó nhạy với nhiễu.

### Bài 6.2: Prewitt và Sobel với cạnh nghiêng

**Đề sách hỏi gì.** Chứng minh cửa sổ Prewitt (6.15), (6.16) và Sobel (6.19), (6.20) chỉ cho kết quả tách cạnh đẳng hướng với các cạnh ngang, dọc và nghiêng $\pm 45$ độ (tr.199).

Sách không nói rõ "đẳng hướng" ở đây là gì. Bài này hiểu là: **hướng gradient tính ra trùng với hướng thật**. Phần cuối lời giải xét thêm cách hiểu theo độ lớn.

**Bài tương tự.** Một cạnh bậc thang thẳng đi qua tâm cửa sổ 3 × 3. Phía sáng có giá trị 1, phía tối 0; ô nào có tâm nằm đúng trên cạnh thì lấy 0,5. Gradient thật chỉ từ tối sang sáng theo hướng $\theta$. Với $\theta = 0, 15, 30, \dots, 90$ độ, tính hướng và độ lớn gradient của Prewitt và Sobel.

> [!hint] Gợi ý
> Viết cửa sổ cho $\theta = 15$ độ và $\theta = 30$ độ rồi so hai cửa sổ. Hai cửa sổ giống hệt nhau thì Prewitt hay Sobel cũng cho cùng một kết quả.

> [!solution] Lời giải
> ```matrix
> [0 độ]
> 0 0.5 1
> 0 0.5 1
> 0 0.5 1
> [15 độ và 30 độ]
> 0 0 1
> 0 0.5 1
> 0 1 1
> [45 độ]
> 0 0 0.5
> 0 0.5 1
> 0.5 1 1
> caption: Cửa sổ của ba hướng. Mọi hướng từ 1 đến 44 độ đều cho đúng cửa sổ ở giữa.
> ```
>
> ```output
> th: hướng gradient thật (độ)
> aP, aS: hướng Prewitt, Sobel tính ra
> th     aP     aS   |P|   |S|
> 0     0.0    0.0   3.00  4.00
> 15   18.4   26.6   3.16  4.47
> 30   18.4   26.6   3.16  4.47
> 45   45.0   45.0   2.83  4.24
> 60   71.6   63.4   3.16  4.47
> 75   71.6   63.4   3.16  4.47
> 90   90.0   90.0   3.00  4.00
> 1..44 độ chung một cửa sổ: True
> ```
>
> **Ngang, dọc, chéo luôn đúng.** Với $\theta = 0$, cửa sổ đối xứng trên dưới, còn cửa sổ $G_y$ đổi dấu khi lật trên dưới, nên $G_y = 0$ và hướng tính ra là 0 độ. Với $\theta = 45$ độ, cửa sổ đối xứng qua đường chéo chính, còn cửa sổ $G_y$ là chuyển vị của cửa sổ $G_x$, nên $G_x = G_y$ và hướng là 45 độ. Các hướng 90 độ và $-45$ độ làm tương tự.
>
> **Các hướng khác thì không.** Mọi $\theta$ giữa 0 và 45 độ cho **cùng một cửa sổ**, nên cho cùng một hướng: 18,4 độ với Prewitt, 26,6 độ với Sobel. Một hằng số không thể bằng mọi $\theta$ trong khoảng đó. Nó chỉ trùng ngẫu nhiên tại đúng một góc, còn ở các góc khác thì sai, có khi gần tới 26,6 độ.
>
> ```figure
> /images/xla/fig/c6-bt-angle.png | Hướng tính ra theo hướng thật
> caption: Hai đường bậc thang chỉ chạm đường chéo nét đứt tại 0, 45 và 90 độ, cộng một điểm cắt ngẫu nhiên trên mỗi bậc.
> ```
>
> **Nếu hiểu theo độ lớn.** Độ lớn cũng đổi theo hướng: Prewitt cho 3 với cạnh dọc nhưng 2,83 với cạnh chéo, Sobel cho 4 và 4,24. Hiểu "đẳng hướng" là cùng độ lớn thì với mô hình cạnh này, ngay cả cạnh chéo cũng không đạt. Đây là chỗ nên hỏi giảng viên.
>
> ```snippet
> bt62
> ```

## Miền tần số

### Bài 6.3: hàm lọc của hiệu tiến

**Đề sách hỏi gì.** Đạo hàm đơn giản nhất là $f(x + 1, y) - f(x, y)$. Tính hàm lọc $H(u, v)$ tương ứng trong miền tần số và chỉ ra đó là bộ lọc thông cao (tr.199).

**Bài tương tự.** Dãy 8 mẫu $f = [2, 2, 2, 6, 6, 6, 6, 2]$, lấy chỉ số quay vòng như biến đổi Fourier rời rạc. Tính $g(x) = f(x + 1) - f(x)$, tìm $H(u)$ sao cho $G = HF$, và tính $\lvert H(u) \rvert$ với $u = 0, \dots, 4$.

> [!hint] Gợi ý
> Theo tính chất dịch chuyển (A.27), dời $f$ đi một mẫu làm $F(u)$ nhân với $e^{j2\pi u/M}$. Sau đó dùng $e^{j\varphi} - 1 = 2j\, e^{j\varphi/2} \sin(\varphi/2)$.

> [!solution] Lời giải
> $f(x + 1)$ có biến đổi $F(u)\, e^{j2\pi u/M}$, nên $G(u) = (e^{j2\pi u/M} - 1)\, F(u)$:
>
> $$
> H(u) = e^{j2\pi u/M} - 1
> $$
>
> $$
> \lvert H(u) \rvert = 2 \lvert \sin(\pi u/M) \rvert
> $$
>
> ```output
> g = 0 0 4 0 0 0 -4 0
> G = H F: True
> H(u) = e^(j2 pi u/8) - 1: True
> u   |H(u)|  2|sin(pi u/8)|
> 0   0.000   0.000
> 1   0.765   0.765
> 2   1.414   1.414
> 3   1.848   1.848
> 4   2.000   2.000
> ```
>
> $H(0) = 0$: thành phần trung bình bị bỏ hẳn. $\lvert H \rvert$ tăng dần theo $u$ và lớn nhất bằng 2 tại $u = M/2$, tần số cao nhất. Vậy đây là bộ lọc thông cao. Với ảnh, $H(u, v) = e^{j2\pi u/M} - 1$ **không phụ thuộc** $v$: một mẫu sọc chỉ thay đổi theo $y$ cho kết quả 0. Đây là bộ lọc thông cao theo một hướng, đúng như đạo hàm theo $x$ chỉ thấy các cạnh dọc.
>
> ```snippet
> bt63
> ```

### Bài 6.4: lọc thông cao nhiều lần

**Đề sách hỏi gì.** Áp liên tiếp nhiều lần một bộ lọc thông cao lên ảnh thì kết quả thay đổi thế nào? Giải thích tương tự với Butterworth và Gaussian (tr.199). Đề nói "bộ lọc thông cao" trước rồi mới nhắc Butterworth và Gaussian, nên bài này hiểu bộ lọc đầu là bộ lọc lý tưởng.

**Bài tương tự.** Ảnh thử của bài [Tách cạnh trong miền tần số](/#/lesson/xla-08), lọc 1, 2, 4 và 8 lần với $D_0 = 30$. Với $D_0 = 40$, tìm khoảng cách $D$ tại đó bộ lọc lặp $k$ lần giữ lại một nửa.

> [!hint] Gợi ý
> Lọc $k$ lần là nhân phổ với $H$ đúng $k$ lần, tức nhân với $H^k$. Bộ lọc lý tưởng chỉ có hai giá trị 0 và 1. Với Gaussian, giải $1 - e^{-D^2/2D_0^2} = 0{,}5^{1/k}$.

> [!solution] Lời giải
> ```output
> D0 = 40, D tại đó H^k = 0,5
> k   Butterworth  Gaussian
> 1          40.0      47.1
> 2          49.9      62.7
> 4          60.6      76.7
> 8          72.9      89.2
> lý tưởng: 2 lần khác 1 lần 0.000000
> Gaussian D0 = 30, trung bình |g|
> k   sọc rộng  sọc mảnh
> 1       18.5      38.1
> 2       13.0      32.4
> 4       12.1      25.6
> 8       11.8      18.2
> H(60) = 0.865, H(60)^8 = 0.312
> ```
>
> **Lý tưởng:** $0^k = 0$ và $1^k = 1$, nên lọc thêm bao nhiêu lần cũng không đổi gì.
>
> **Butterworth và Gaussian:** $H$ nằm giữa 0 và 1, nên $H^k$ nhỏ hơn $H$ ở mọi chỗ $H < 1$. Điểm giữ một nửa dời ra xa tâm: 40 thành 72,9 với Butterworth sau 8 lần. Lọc nhiều lần giống như dùng một $D_0$ lớn hơn và sườn dốc hơn, nên chỉ chi tiết càng nhỏ mới còn lại. Tại $D = 60$, Gaussian giữ 86,5% sau một lần nhưng chỉ còn 31,2% sau 8 lần.
>
> ```figure
> /images/xla/fig/c6-bt-hk.png | H mũ k của bộ lọc Gaussian, D0 = 30
> caption: Mỗi lần lọc kéo đường cong sang phải. H luôn nhỏ hơn 1 nên về lý thuyết mọi tần số đều yếu dần, nhưng ở tần số cao H gần 1 tới mức gần như không đổi.
> ```
>
> ```figure
> cols: 3
> /images/xla/fig/c6-bt-hp-1.png | 1 lần
> /images/xla/fig/c6-bt-hp-2.png | 2 lần
> /images/xla/fig/c6-bt-hp-8.png | 8 lần
> caption: Gaussian, D0 = 30, hiển thị độ lớn nhân 2,5. Lưới chấm và sọc mảnh mờ dần, viền các ô vuông vẫn còn.
> ```
>
> Sọc rộng mất gần hết phần tần số thấp ngay lần đầu; phần còn lại là các mép sắc, nằm ở tần số cao nơi $H$ gần 1, nên sau đó giảm rất ít (13,0 xuống 11,8). Sọc mảnh có nhiều năng lượng ở tần số trung bình, nơi $H$ còn nhỏ hơn 1 rõ rệt, nên mỗi lần lọc lại mất thêm (38,1 xuống 18,2).
>
> ```snippet
> bt64
> ```

### Bài 6.5: ảnh lai

**Đề sách hỏi gì.** Ảnh lai (*hybrid image*) ghép thông tin tần số cao của một ảnh với tần số thấp của một ảnh khác. Hiệu ứng thị giác của loại ảnh này là gì (tr.199)? Sách in một ảnh lai làm ví dụ; bài này tự tạo một ảnh lai từ hai ảnh có giấy phép tự do.

**Bài tương tự.** Lấy thông thấp Gaussian $D_0 = 8$ của khuôn mặt phi hành gia, cộng với thông cao Gaussian $D_0 = 24$ của mặt mèo. Nhìn ảnh lai ở cỡ đầy đủ, rồi thu nhỏ 4 lần.

```figure
cols: 2
/images/xla/fig/c6-bt-hyb-person.png | Ảnh cho phần tần số thấp
/images/xla/fig/c6-bt-hyb-cat.png | Ảnh cho phần tần số cao
caption: Hai ảnh nguồn, mỗi ảnh 256 × 256.
```

> [!hint] Gợi ý
> Thu nhỏ ảnh bằng cách lấy trung bình từng khối, hay lùi ra xa, đều làm mất các chi tiết nhỏ. Đó là một phép lọc thông thấp.

> [!solution] Lời giải
> ```figure
> cols: 2
> /images/xla/fig/c6-bt-hyb-low.png | Phần thông thấp, người
> /images/xla/fig/c6-bt-hyb-high.png | Phần thông cao, mèo, xám là 0
> /images/xla/fig/c6-bt-hyb.png | Ảnh lai, cỡ đầy đủ
> /images/xla/fig/c6-bt-hyb-64.png | Ảnh lai thu nhỏ 4 lần
> caption: Nhìn gần ảnh lai, mắt bám vào ria và viền mắt mèo. Ảnh thu nhỏ chỉ còn 64 × 64 điểm, phóng to lại cho bằng ảnh kia: còn lại khuôn mặt người.
> ```
>
> ```output
> độ lệch chuẩn của hai phần
> thu nhỏ  người   mèo
> 1 lần     58.6    8.6
> 4 lần     58.3    4.2
> 8 lần     57.6    2.2
> ```
>
> Nhìn gần, mắt thấy rõ chi tiết nhỏ và bị hút vào những nét sắc của phần tần số cao. Nhìn từ xa, hay khi ảnh nhỏ lại, những chi tiết nhỏ hơn khả năng phân giải của mắt hòa vào nhau; chỉ phần tần số thấp còn lại. Bảng trên đo đúng điều đó: thu nhỏ 8 lần, phần mèo giảm từ 8,6 xuống 2,2, phần người gần như giữ nguyên. Ảnh lai cho hai cách hiểu tùy khoảng cách nhìn. Kỹ thuật này được trình bày trong bài báo *Hybrid Images* của Oliva, Torralba và Schyns (2006).
>
> ```snippet
> bt65
> ```

## Gradient của một hình chữ nhật

### Bài 6.6: vectơ gradient và lược đồ hướng

**Đề sách hỏi gì.** Ảnh nhị phân chứa một hình chữ nhật $m \times n$ ở chính tâm. (a) Vẽ vectơ gradient của ảnh theo các công thức (6.1) đến (6.6). (b) Vẽ lược đồ theo hướng của các vectơ gradient và xác định chính xác độ lớn các điểm cực đại (tr.200).

**Bài tương tự.** Ảnh 8 × 10, nền 0, hình chữ nhật mức 1 cao 4, rộng 6, nằm ở hàng 2 đến 5, cột 2 đến 7. Dùng hiệu tiến (6.4), (6.5). Đề hỏi "độ lớn các điểm cực đại"; bài này hiểu là chiều cao các cột của lược đồ, tức số điểm có cùng hướng.

> [!hint] Gợi ý
> $G_x$ khác 0 chỉ ở những ô mà đi sang phải một ô thì giá trị đổi. Đếm theo từng cạnh của hình chữ nhật. Để ý góc dưới phải: ô ở đó có cả $G_x$ lẫn $G_y$.

> [!solution] Lời giải
> ```output
> Gx (+ là 1, - là -1, . là 0):
>   . . . . . . . . . .
>   . . . . . . . . . .
>   . + . . . . . - . .
>   . + . . . . . - . .
>   . + . . . . . - . .
>   . + . . . . . - . .
>   . . . . . . . . . .
>   . . . . . . . . . .
> Gy (+ là 1, - là -1, . là 0):
>   . . . . . . . . . .
>   . . + + + + + + . .
>   . . . . . . . . . .
>   . . . . . . . . . .
>   . . . . . . . . . .
>   . . - - - - - - . .
>   . . . . . . . . . .
>   . . . . . . . . . .
> hướng   số điểm  độ lớn
>  -135         1  1.414
>   -90         5  1.000
>     0         4  1.000
>    90         6  1.000
>   180         3  1.000
> tổng: 19 điểm có gradient khác 0
> ```
>
> ```figure
> /images/xla/fig/c6-bt-rect.png | (a) Vectơ gradient
> caption: Chấm xanh là điểm có gradient khác 0, mũi tên cam là vectơ gradient. Mọi mũi tên đều chỉ vào hình chữ nhật sáng.
> ```
>
> ```figure
> /images/xla/fig/c6-bt-rect-hist.png | (b) Lược đồ hướng
> caption: Số điểm có gradient theo từng hướng.
> ```
>
> **(a)** Hiệu tiến đặt gradient ở ô **bên trái** và **bên trên** chỗ đổi giá trị. Cạnh trái và cạnh trên của hình chữ nhật cho các ô nằm ngoài hình, cạnh phải và cạnh dưới cho các ô nằm trong hình. Ô góc dưới phải, hàng 5 cột 7, có $G_x = G_y = -1$: hướng $-135$ độ, độ lớn $\sqrt{2}$.
>
> **(b)** Lược đồ có bốn cực đại lớn ở bốn hướng 0, 90, 180 và $-90$ độ, cao lần lượt 4, 6, 3 và 5, cộng một cột cao 1 ở $-135$ độ. Với hình chữ nhật cao $h$, rộng $w$: cột 0 độ cao $h$, cột 180 độ cao $h - 1$, cột 90 độ cao $w$, cột $-90$ độ cao $w - 1$. Hai cạnh đối nhau chênh nhau 1 vì ô góc dưới phải đã chuyển sang cột $-135$ độ.
>
> ```snippet
> bt66
> ```

## Câu hỏi vấn đáp

**Câu 1.** Vì sao Laplace ít khi được dùng một mình để tách cạnh?

> [!solution] Lời giải
> Ba lý do giáo trình nêu ở tr.186: rất nhạy với nhiễu, vì đạo hàm bậc hai là hiệu của hiệu; mỗi cạnh cho hai vạch trái dấu; và không cho biết hướng cạnh. Bài 6.1 cho thấy một điểm chỉ lệch 1 mức đã sinh phản ứng. Muốn dùng thì làm mượt trước rồi tìm điểm cắt không.

**Câu 2.** Cửa sổ Sobel và bộ lọc thông cao Gaussian trong miền tần số giống và khác nhau ở đâu?

> [!solution] Lời giải
> Giống: cả hai cho 0 trên vùng phẳng và phản ứng mạnh ở cạnh, tức đều là bộ lọc thông cao. Khác: Sobel là một cặp cửa sổ có hướng, mỗi cửa sổ chỉ thấy cạnh vuông góc với hướng của nó, như $H$ trong bài 6.3; bộ lọc Gaussian chỉ phụ thuộc khoảng cách $D$ tới tâm phổ nên như nhau theo mọi hướng, nhưng không cho biết hướng cạnh. Sobel nhỏ nên trượt trực tiếp rất rẻ.

**Câu 3.** Trong bài 6.6, nếu thay hiệu tiến bằng cửa sổ Sobel thì lược đồ hướng có còn chênh 1 giữa hai cạnh đối nhau không?

> [!solution] Lời giải
> Không, vì cửa sổ Sobel lấy hiệu hai bên ô đang xét, đối xứng quanh nó: hai cạnh đối nhau cho cùng số ô. Bù lại, ở bốn góc cửa sổ 3 × 3 chạm cả hai cạnh nên sinh thêm nhiều hướng chéo. Hãy sửa snippet `bt66` để đếm.

> [!sources]
> - Lê Thanh Hà, Giáo trình Xử lý ảnh: bài tập chương 6, tr.199-200; công thức (6.1)-(6.8), (6.15)-(6.20), (6.26)-(6.30), (6.32)-(6.34); tính chất dịch chuyển (A.27).
> - A. Oliva, A. Torralba, P. G. Schyns (2006), Hybrid Images, ACM Transactions on Graphics 25(3).
> - Ảnh phi hành gia: NASA, public domain; ảnh mèo: Stefan van der Walt, CC0 (xem `public/images/xla/samples/LICENSES.md`). Ảnh thử và ảnh hình chữ nhật do chúng tôi tạo bằng mã.
