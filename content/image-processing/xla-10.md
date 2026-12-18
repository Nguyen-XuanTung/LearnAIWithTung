---
id: xla-10
title: Ảnh màu và các hệ màu
format: lecture
---

Mắt người có ba loại tế bào nón, nhạy nhất với ánh sáng đỏ, lục và lam. Vì vậy chỉ cần ba con số là mô tả được một màu mà ta nhìn thấy, và một điểm ảnh màu là một bộ ba số. Câu hỏi của bài này là: **ba con số nào?**

Máy ảnh và màn hình dùng ba lượng ánh sáng đỏ, lục, lam (RGB). Máy in dùng ba lượng mực (CMY). Người chỉnh ảnh muốn nói "đỏ hơn một chút, nhạt hơn một chút, sáng hơn một chút" (HSI). Chuẩn nén video muốn tách độ sáng ra khỏi màu để bớt dữ liệu màu (YCbCr). Cùng một màu, bốn cách ghi. Đổi qua lại giữa chúng là phép tính trên từng điểm ảnh, không cần nhìn hàng xóm.

Trong cả bài, mọi giá trị được chuẩn hóa về đoạn $[0, 1]$: lấy giá trị 8 bit chia cho 255.

## RGB và CMY

**RGB** (tr.154) là một khối lập phương: ba trục là ba lượng ánh sáng đỏ, lục, lam. Gốc $(0, 0, 0)$ là đen, đỉnh đối diện $(1, 1, 1)$ là trắng, đường chéo nối hai đỉnh đó là các mức xám. Đây là hệ màu **cộng**: chiếu đỏ và lục lên cùng một chỗ ra vàng.

**CMY** (tr.155) là hệ màu **trừ** của máy in. Mực lục lam (*cyan*) hấp thụ ánh sáng đỏ, mực đỏ tươi (*magenta*) hấp thụ lục, mực vàng hấp thụ lam. Công thức (5.1) đơn giản là lấy phần bù:

$$
C = 1 - R, \qquad M = 1 - G, \qquad Y = 1 - B
$$

Trộn đủ ba mực về lý thuyết ra đen, nhưng thực tế ra màu nâu đục, nên máy in thêm mực đen riêng (K), thành **CMYK**.

## HSI: tách màu khỏi độ sáng

Nhìn một quả cam, ta không nghĩ "80% đỏ, 40% lục, 20% lam". Ta nghĩ "màu cam, khá đậm, sáng vừa". HSI ghi màu đúng theo ba ý đó (tr.156-158):

- **Độ màu** $H$ (*hue*): màu gì, đo bằng góc quanh vòng tròn màu. Đỏ ở 0°, lục ở 120°, lam ở 240°.
- **Độ bão hòa** $S$ (*saturation*): màu đậm hay nhạt. $S = 1$ là màu thuần, $S = 0$ là xám.
- **Cường độ** $I$ (*intensity*): sáng hay tối.

Hình dung: dựng khối RGB đứng trên đỉnh đen, trục thẳng đứng là đường chéo xám. Cắt ngang khối bằng một mặt phẳng vuông góc trục xám; $I$ là độ cao của mặt cắt, $S$ là khoảng cách từ tâm mặt cắt tới điểm màu, $H$ là góc của điểm đó so với hướng đỏ (Hình 5.3, 5.4).

### Từ RGB sang HSI

Công thức (5.2)-(5.4), tr.158-159:

$$
\theta = \cos^{-1}\left\{\frac{\tfrac{1}{2}[(R - G) + (R - B)]}{\sqrt{(R - G)^2 + (R - B)(G - B)}}\right\}, \qquad
H = \begin{cases} \theta & B \le G\\ 360° - \theta & B > G \end{cases}
$$

$$
S = 1 - \frac{3}{R + G + B}\min(R, G, B), \qquad I = \frac{R + G + B}{3}
$$

Ý nghĩa: $I$ là trung bình ba kênh. $S$ đo xem thành phần nhỏ nhất kém trung bình bao xa; nếu cả ba bằng nhau thì $\min = I$ và $S = 0$, tức xám. $\theta$ là góc giữa vectơ màu (đã bỏ phần xám) và hướng đỏ. Hàm $\cos^{-1}$ chỉ cho góc từ 0° đến 180°, nên phải dùng điều kiện $B > G$ để biết màu nằm ở nửa vòng nào.

**Tính tay** với màu cam $(R, G, B) = (0{,}8;\ 0{,}4;\ 0{,}2)$:

- $I = (0{,}8 + 0{,}4 + 0{,}2)/3 = 1{,}4/3 \approx 0{,}4667$.
- $S = 1 - 3 \cdot 0{,}2/1{,}4 = 1 - 0{,}4286 = 0{,}5714$.
- Tử số: $\tfrac{1}{2}[(0{,}8 - 0{,}4) + (0{,}8 - 0{,}2)] = \tfrac{1}{2}(0{,}4 + 0{,}6) = 0{,}5$.
- Mẫu số: $\sqrt{0{,}4^2 + 0{,}6 \cdot 0{,}2} = \sqrt{0{,}16 + 0{,}12} = \sqrt{0{,}28} \approx 0{,}5292$.
- $\theta = \cos^{-1}(0{,}5/0{,}5292) = \cos^{-1}(0{,}9449) \approx 19{,}11°$. Vì $B = 0{,}2 \le G = 0{,}4$ nên $H = 19{,}11°$.

```output
  H = 19.11 độ, S = 0.5714, I = 0.4667
```

Cam nằm giữa đỏ (0°) và vàng (60°), gần đỏ hơn. Đúng như mắt thấy.

### Từ HSI về RGB

Vòng màu chia thành ba cung 120°. Trong cung đầu, $0° \le H < 120°$, công thức (5.5)-(5.7), tr.159:

$$
B = I(1 - S), \qquad R = I\left[1 + \frac{S \cos H}{\cos(60° - H)}\right], \qquad G = 3I - (R + B)
$$

Với cung thứ hai thì trừ $H$ đi 120°, cung thứ ba trừ đi 240°, rồi dùng cùng dạng công thức nhưng **xoay vai trò của ba kênh**: ở cung hai, $R = I(1 - S)$, $G$ dùng công thức có cos, $B = 3I - (R + G)$; ở cung ba, $G = I(1 - S)$, $B$ dùng công thức có cos, $R = 3I - (G + B)$. Lý do: trong mỗi cung, kênh nhỏ nhất là kênh đối diện với cung đó.

> [!book] Đối chiếu giáo trình
> Ở tr.159, sau khi trừ $H$ đi 120° hoặc 240°, giáo trình viết "các thành phần $R$, $G$ và $B$ được tính theo các công thức (5.5), (5.6) và (5.7)", tức vẫn $B = I(1 - S)$ như cung đầu. Làm đúng như vậy với màu $(0{,}2;\ 0{,}7;\ 0{,}4)$, $H \approx 143°$, sẽ ra $(0{,}7;\ 0{,}4;\ 0{,}2)$: ba kênh bị hoán vị, sai màu. Phải xoay vai trò các kênh như mô tả ở trên mới về được màu ban đầu (file ví dụ kiểm tra cả ba cung). Số thứ tự công thức cũng nhảy từ (5.8) sang (5.12). Hãy hỏi giảng viên nếu đề thi dùng đúng cách viết của sách.

**Tại sao HSI có ích.** Vì màu và độ sáng đã tách riêng, ta có thể:

- Tăng độ sáng hay cân bằng lược đồ xám trên riêng kênh $I$ mà không làm lệch màu. Làm trên từng kênh R, G, B riêng lẻ thì tỷ lệ giữa ba kênh đổi, màu bị lệch.
- Tách vật theo màu bằng điều kiện trên $H$, gần như không bị ảnh hưởng bởi bóng râm, vì bóng chỉ làm giảm $I$.

Một điểm cần nhớ: $H$ là một góc, nên 359° và 1° rất gần nhau dù hai con số cách xa. Lấy trung bình độ màu như lấy trung bình số thường sẽ cho kết quả sai, xem bài tập 4.

## YCbCr: tách độ sáng để nén

Mắt người nhạy với độ sáng hơn nhiều so với màu. YCbCr tận dụng điều đó (tr.161-162). Kênh **độ sáng** $Y$ là tổng có trọng số của ba kênh (5.13), còn hai kênh **màu** là hiệu giữa lam, đỏ với độ sáng:

$$
Y = k_r R + k_g G + k_b B, \qquad k_r + k_g + k_b = 1
$$

$$
C_b = \frac{0{,}5}{1 - k_b}(B - Y), \qquad C_r = \frac{0{,}5}{1 - k_r}(R - Y)
$$

Khuyến nghị ITU-R BT.601 chọn $k_r = 0{,}299$, $k_b = 0{,}114$, nên $k_g = 0{,}587$. Lục nặng ký nhất vì mắt nhạy nhất với lục. Thay vào được (5.17):

```output
  Y = 0.299R + 0.587G + 0.114B, Cb = 0.564(B - Y), Cr = 0.713(R - Y)
  R = Y + 1.402Cr, G = Y - 0.344Cb - 0.714Cr, B = Y + 1.772Cb
```

Với màu cam: $Y = 0{,}299 \cdot 0{,}8 + 0{,}587 \cdot 0{,}4 + 0{,}114 \cdot 0{,}2 = 0{,}4968$. $C_b = 0{,}564 \cdot (0{,}2 - 0{,}4968) \approx -0{,}167$: thiếu lam so với độ sáng. $C_r = 0{,}713 \cdot (0{,}8 - 0{,}4968) \approx 0{,}216$: thừa đỏ.

```output
  Y = 0.4968, Cb = -0.1675, Cr = 0.2163
```

(Chữ số cuối khác một chút vì file ví dụ dùng hệ số chính xác $0{,}5/0{,}886$ thay vì $0{,}564$.)

Lợi ích lớn nhất: $C_b$ và $C_r$ có thể lưu ở **độ phân giải thấp hơn** $Y$, ví dụ chỉ giữ một giá trị màu cho mỗi khối 2 × 2 điểm ảnh, mà mắt hầu như không nhận ra. Chuẩn JPEG làm đúng như vậy (xem bài Nén JPEG và biến đổi cosin rời rạc).

> [!book] Đối chiếu giáo trình
> Hai chỗ ở tr.161-162 nên kiểm tra với giảng viên. (1) Công thức (5.18) in hệ số $0{,}244$ trước $C_b$ trong hàng $G$. Thay $k_b = 0{,}114$, $k_r = 0{,}299$ vào chính (5.16) của sách thì được $2 \cdot 0{,}114 \cdot 0{,}886/0{,}587 \approx 0{,}344$, khớp với chuẩn BT.601. (2) Câu "tổng của 3 thành phần màu $Cb$, $Cr$ và $Cg$ luôn bằng 1" không đúng: với các hiệu màu ở (5.14), đại lượng luôn bằng 0 là tổng có trọng số $k_r C_r + k_g C_g + k_b C_b$. Ví dụ với màu cam, $C_b + C_r + C_g = -0{,}0904$, còn tổng có trọng số bằng 0. Kết luận của sách vẫn đúng: chỉ cần truyền hai kênh màu, kênh thứ ba suy ra được.

## Thử đổi hệ màu

Kéo các thanh R, G, B hoặc bấm một màu mẫu, xem bốn cách ghi cùng lúc. Phần dưới tách một bảng màu thành ba kênh; mỗi kênh hiện như một ảnh xám.

```sim
color-space
```

Để ý ở chế độ H, S, I: kênh $H$ thay đổi theo chiều ngang (theo màu), kênh $S$ thay đổi theo chiều dọc. Kênh $I$ có các sọc ở phía trên: tại cột vàng, lục lam và đỏ tươi có hai kênh RGB cùng lớn nên trung bình cao hơn tại cột đỏ, lục, lam; xuống dưới, màu nhạt dần thành xám và các sọc biến mất. Ở chế độ Y, Cb, Cr: kênh $Y$ trông như ảnh xám bình thường của bảng màu, vàng sáng hơn hẳn lam dù cả hai đều là màu thuần.

## Xử lý ảnh màu

Giáo trình tóm tắt các hướng xử lý chính ở mục 5.3 (tr.163-172):

- **Chọn hệ màu cho phù hợp với phép xử lý** (tr.163-165). Mỗi điểm ảnh màu là một vectơ ba thành phần, phép xử lý là một hàm biến vectơ này thành vectơ khác. Ví dụ giảm độ sáng $g = k f$ với $0 < k < 1$: trong HSI chỉ cần nhân kênh $I$ với $k$ (5.24), trong RGB phải nhân cả ba kênh (5.25).
- **Bù màu** (tr.166): thay mỗi màu bằng màu đối diện trên vòng tròn màu, tương tự ảnh âm tính cho ảnh xám.
- **Tách ngưỡng màu** (tr.167): chọn một màu đặc trưng của vật, ví dụ đỏ của lá cờ, rồi đưa mọi màu nằm ngoài một vùng quanh màu đó về một giá trị cố định.
- **Làm mịn ảnh màu** (tr.169): làm mịn từng kênh RGB, hoặc chỉ làm mịn kênh $I$ của HSI để giữ nguyên màu.
- **Ảnh màu giả** (*pseudocolor*, tr.171): tô màu cho ảnh vốn không có màu thật, ví dụ ảnh vệ tinh đa phổ hay ảnh nhiệt, để mắt phân biệt các vùng dễ hơn.

## Tự làm trên giấy

Các đáp án được kiểm tra bằng file ví dụ của bài.

**Bài 1** (bài tập 5.4, tr.174). Chuyển tám màu cơ bản sang CMY và HSI.

> [!solution] Lời giải
> CMY là $1 - $ RGB. HSI tính theo (5.2)-(5.4); với đen và trắng, $H$ không xác định (mẫu số của $\theta$ bằng 0), với đen thì $S$ cũng không xác định ($R + G + B = 0$), bảng dưới quy ước các giá trị đó bằng 0.
>
> | Màu | CMY | H | S | I |
> |---|---|---|---|---|
> | Black | (1, 1, 1) | 0° | 0 | 0 |
> | White | (0, 0, 0) | 0° | 0 | 1 |
> | Red | (0, 1, 1) | 0° | 1 | 1/3 |
> | Green | (1, 0, 1) | 120° | 1 | 1/3 |
> | Blue | (1, 1, 0) | 240° | 1 | 1/3 |
> | Yellow | (0, 0, 1) | 60° | 1 | 2/3 |
> | Cyan | (1, 0, 0) | 180° | 1 | 2/3 |
> | Magenta | (0, 1, 0) | 300° | 1 | 2/3 |
>
> Ví dụ với Yellow $(1, 1, 0)$: tử số $\tfrac{1}{2}(0 + 1) = 0{,}5$, mẫu số $\sqrt{0 + 1 \cdot 1} = 1$, $\theta = 60°$, $B \le G$ nên $H = 60°$. $S = 1 - 3 \cdot 0/2 = 1$, $I = 2/3$.

**Bài 2** (bài tập 5.2, tr.173). Theo ba đồ thị trong đề, ở cột giữa ảnh, cường độ đỏ là 0,5, lục là 1, lam là 0,5. Cột đó có màu gì?

> [!solution] Lời giải
> $(R, G, B) = (0{,}5;\ 1;\ 0{,}5)$: lục nhạt. Đổi sang HSI cho $H = 120°$ (lục), $S = 0{,}25$ (khá nhạt), $I \approx 0{,}667$.

**Bài 3** (bài tập 5.3, tr.174). Viết công thức RGB sang YCbCr dạng ma trận.

> [!solution] Lời giải
> Thay $Y$ vào $C_b$, $C_r$ rồi gom hệ số theo $R$, $G$, $B$. Ví dụ hệ số của $R$ trong $C_b$ là $0{,}564 \cdot (-0{,}299) \approx -0{,}1687$.
>
> $$\begin{bmatrix} Y\\ C_b\\ C_r \end{bmatrix} = \begin{bmatrix} 0{,}299 & 0{,}587 & 0{,}114\\ -0{,}1687 & -0{,}3313 & 0{,}5\\ 0{,}5 & -0{,}4187 & -0{,}0813 \end{bmatrix} \begin{bmatrix} R\\ G\\ B \end{bmatrix}$$
>
> Mỗi hàng của hai kênh màu có tổng bằng 0: màu xám ($R = G = B$) cho $C_b = C_r = 0$.

**Bài 4** (bài tập 5.5, tr.174). Ảnh gồm bốn ô vuông: lục và đỏ ở hàng trên, lam và lục ở hàng dưới. Chuyển sang HSI, làm mờ riêng kênh $H$ bằng cửa sổ trung bình 20 × 20, rồi chuyển về RGB. Kết quả trông thế nào? Nếu làm mờ kênh $S$ thì sao?

> [!solution] Lời giải
> Bên trong mỗi ô, $H$ không đổi nên màu giữ nguyên. Ở biên giữa hai ô, cửa sổ lấy trung bình hai độ màu. Biên lục ($120°$) với đỏ ($0°$) cho $60°$, đổi về RGB được $(0{,}5;\ 0{,}5;\ 0)$, một dải **vàng**. Biên lục với lam ($240°$) cho $180°$, được $(0;\ 0{,}5;\ 0{,}5)$, một dải **lục lam**.
>
> Ảnh không mờ đi theo nghĩa thông thường mà xuất hiện màu mới không có trong ảnh gốc. Nếu đỏ nằm cạnh lam, trung bình của $0°$ và $240°$ là $120°$, tức lục, một màu hoàn toàn sai: đỏ và lam thực ra cách nhau chỉ $120°$ nếu đi vòng qua $360°$. Đó là cái bẫy khi coi một góc như một số thường.
>
> Làm mờ $S$: cả bốn màu đều thuần, $S = 1$ ở mọi điểm, trung bình vẫn là 1, nên ảnh không thay đổi gì.
