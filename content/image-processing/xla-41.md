---
id: xla-41
title: Toán tử la bàn và Laplace
format: lecture
---

Bài [Roberts, Prewitt và Sobel](/#/lesson/xla-40) tìm cạnh bằng hai cửa sổ: một đo thay đổi theo chiều ngang, một theo chiều dọc, rồi ghép lại thành độ lớn và hướng. Giáo trình giới thiệu thêm hai cách khác (tr.184-186). **La bàn** thử luôn tám mẫu cạnh theo tám hướng và chọn mẫu khớp nhất. **Laplace** không dùng đạo hàm bậc nhất mà dùng đạo hàm bậc hai, chỉ với một cửa sổ.

```figure
cols: 3
/images/xla/fig/c6-mag-sobel.png | Sobel: độ lớn gradient
/images/xla/fig/c6-compass-mag.png | La bàn: lớn nhất của 8 cửa sổ
/images/xla/fig/c6-laplace4.png | Laplace: trị tuyệt đối
caption: Cùng ảnh camera, mỗi ảnh được giãn sao cho 99,5% điểm nằm trong 0..255. Sobel và la bàn gần như giống nhau. Laplace cho nét mảnh hơn nhưng vân cỏ phía dưới nổi lên rất rõ.
```

## La bàn: tám mẫu cạnh

Một cạnh có thể nằm theo nhiều hướng: tối trên sáng dưới, tối trái sáng phải, tối góc trên trái sáng góc dưới phải, v.v. Ý tưởng của **tách cạnh la bàn** (compass edge detection) là chuẩn bị sẵn một cửa sổ cho mỗi hướng, đặt cả tám cửa sổ lên cùng một điểm, và xem cửa sổ nào cho kết quả lớn nhất (tr.184):

$$
\lvert G \rvert = \max_{i} \lvert G_i \rvert
$$

trong đó $G_i$ là kết quả của cửa sổ thứ $i$ tại điểm đang xét. Hướng cạnh là hướng của cửa sổ thắng. Vì thế giáo trình còn gọi cách này là **ghép mẫu cạnh** (edge template matching).

### Sinh tám cửa sổ bằng cách xoay

Không cần nhớ tám ma trận. Lấy cửa sổ Sobel $S_0$, rồi **trượt tám hệ số ở vòng ngoài đi một ô** theo vòng tròn, ô tâm giữ nguyên. Mỗi lần trượt là xoay mẫu cạnh đi 45°:

```matrix
[S_0 (Sobel)]
-1 -2 -1
0 0 0
*1 *2 *1
[S_1]
-2 -1 0
-1 0 *1
0 *1 *2
[S_2]
-1 0 *1
-2 0 *2
-1 0 *1
caption: Các ô tô đậm là phía dương. Từ S_0 sang S_1, phía dương xoay từ cạnh dưới sang góc dưới phải; sang S_2 thì nằm hẳn bên phải.
```

```snippet
ring
```

```output
S0 = [[-1, -2, -1], [0, 0, 0], [1, 2, 1]]
S1 = [[-2, -1, 0], [-1, 0, 1], [0, 1, 2]]
S2 = [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]
S6 = [[1, 0, -1], [2, 0, -2], [1, 0, -1]]
S(i+4) = -S(i) với mọi i: True
```

Xoay 4 lần là xoay 180°, nên $S_4 = -S_0$, $S_5 = -S_1$, v.v. Bốn cửa sổ sau chỉ là bốn cửa sổ đầu đổi dấu. Hình dưới đặt tên mỗi cửa sổ vào ô có hệ số $+2$ của nó, tức phía mà cửa sổ "muốn" sáng:

```figure
cols: 2
/images/xla/fig/c6-compass-legend.png | Phía sáng của từng cửa sổ | pixelated
/images/xla/fig/c6-compass-dir.png | Cửa sổ thắng tại mỗi điểm
caption: Ảnh thứ hai tô mỗi điểm cạnh bằng màu của cửa sổ cho kết quả có dấu lớn nhất, theo bảng màu ở ảnh đầu; điểm có độ lớn dưới 15% giá trị lớn nhất để đen. Dọc mép áo giáp trời, phần lớn các điểm mang màu S5 hoặc S4: phía trên trái hoặc phía trên sáng hơn, đúng là phía trời.
```

> [!book] Đối chiếu giáo trình
> Ở (6.25), tr.185, ba cửa sổ $S_5$, $S_6$, $S_7$ được in giống hệt nhau. Theo đúng quy tắc xoay mà tr.184 mô tả thì $S_5 = -S_1$, $S_6 = -S_2$, $S_7 = -S_3$, như kết quả chạy ở trên. Chép nguyên như sách thì ba cửa sổ cho cùng một kết quả, nên nhiều khả năng bảng in chưa đúng. Nếu đề thi chép lại bảng này, hãy hỏi giảng viên.

### Mỗi cửa sổ thấy một nhóm cạnh

```figure
cols: 4
/images/xla/fig/c6-compass-0.png | S0: dưới sáng hơn
/images/xla/fig/c6-compass-2.png | S2: phải sáng hơn
/images/xla/fig/c6-compass-4.png | S4: trên sáng hơn
/images/xla/fig/c6-compass-6.png | S6: trái sáng hơn
caption: Chỉ giữ phần dương của từng kết quả, giãn theo 99,5%. S0 và S4 là một cặp đổi dấu: một cạnh ngang chỉ sáng ở một trong hai ảnh, tùy phía nào sáng hơn. Mép trên của vai áo (trời sáng ở trên) hiện rõ trong S4. S2 và S6 thấy chân máy và các mép dọc.
```

### Tính tay trên một vùng

Lấy lại vùng có cạnh chéo trong bài [Roberts, Prewitt và Sobel](/#/lesson/xla-40): tối ở góc trên trái, sáng ở góc dưới phải.

```matrix
[Vùng ví dụ | shade=110]
10 10 60
10 *60 110
60 110 110
op: ×
[S_1]
-2 -1 0
-1 0 1
0 1 2
caption: Nhân từng ô rồi cộng: −20 − 10 − 10 + 110 + 110 + 220 = 400.
```

```snippet
hand
```

```output
G0..G7 = [300, 400, 300, 0, -300, -400, -300, 0]
lớn nhất: |G1| = 400
Sobel: Gx = 300, Gy = 300, độ lớn 424.26
```

$S_1$ thắng với 400: cạnh chéo, phía sáng ở góc dưới phải. Gradient Sobel cho độ lớn 424,26 và hướng 45°, cùng một kết luận về hướng nhưng **độ lớn khác nhau**. Trên cả ảnh camera, ở các điểm cạnh mạnh, hai con số chênh nhau khá nhiều:

```output
điểm cạnh mạnh: 4189, tỉ số la bàn / Sobel: nhỏ nhất 0.805, lớn nhất 1.310
số phép nhân chập mỗi điểm: la bàn 8, gradient 2
```

Vì vậy ngưỡng chọn cho Sobel không dùng nguyên cho la bàn được.

### Khi nào dùng la bàn

Giáo trình so hai cách như sau (tr.184-185):

- La bàn cho **hướng ngay lập tức**: là số thứ tự của cửa sổ thắng, không phải tính $\arctan$. Nhưng hướng chỉ có tám giá trị, cách nhau 45°.
- La bàn cần **8 phép nhân chập** cho mỗi điểm, gradient chỉ cần 2. Thực ra nhờ $S_{i+4} = -S_i$, chỉ cần tính 4 cửa sổ rồi đổi dấu, nhưng vẫn gấp đôi gradient.

> [!book] Đối chiếu giáo trình
> Hai chi tiết ở tr.184 khó khớp với nhau. Thứ nhất, sách viết 0° ứng với cạnh thẳng đứng, nhưng $S_0$ ở (6.25) là hàng 3 trừ hàng 1, phản ứng mạnh nhất với cạnh **nằm ngang** trên ảnh. Có thể sách đo góc theo hướng gradient, hoặc theo quy ước $x$ là hàng như Hình 3.1. Thứ hai, (6.24) lấy trị tuyệt đối $\lvert G_i \rvert$, mà $\lvert G_i \rvert = \lvert G_{i+4} \rvert$ luôn hòa nhau, nên chỉ phân biệt được 4 hướng; muốn ra 8 hướng như sách nói phải chọn $G_i$ có dấu lớn nhất. Bài này mô tả mỗi cửa sổ bằng phía sáng của nó và chọn theo giá trị có dấu. Khi làm bài trên lớp, hãy hỏi giảng viên dùng quy ước nào.

## Laplace: đạo hàm bậc hai

Bài [Cạnh và gradient](/#/lesson/xla-39) đã cho thấy trên một lát cắt qua cạnh, đạo hàm bậc nhất có **đỉnh** tại cạnh, còn đạo hàm bậc hai **đổi dấu** tại cạnh. Laplace dùng tính chất thứ hai. Với ảnh hai chiều, cộng đạo hàm bậc hai theo cả hai trục (6.26):

$$
\nabla^2 f = \frac{\partial^2 f}{\partial x^2} + \frac{\partial^2 f}{\partial y^2}
$$

Đạo hàm bậc hai theo một trục được xấp xỉ bằng "hai điểm hai bên trừ hai lần điểm giữa". Cộng cho hai trục rồi đổi dấu, giáo trình được dạng (6.27) và cửa sổ (6.28):

$$
4z_5 - (z_2 + z_4 + z_6 + z_8)
$$

Nếu tính cả bốn điểm chéo thì được dạng (6.29) và cửa sổ (6.30):

$$
8z_5 - (z_1 + z_2 + z_3 + z_4 + z_6 + z_7 + z_8 + z_9)
$$

```matrix
[L_4 (6.28)]
0 -1 0
-1 *4 -1
0 -1 0
[L_8 (6.30)]
-1 -1 -1
-1 *8 -1
-1 -1 -1
caption: Hai cửa sổ Laplace. Tổng hệ số bằng 0 nên vùng phẳng cho 0. Đọc nghĩa: điểm giữa sáng hơn trung bình các điểm lân cận bao nhiêu.
```

Laplace **chỉ cần một cửa sổ** và không phụ thuộc hướng: xoay ảnh đi 90° thì kết quả cũng xoay theo, không đổi giá trị.

### Một cạnh thành hai vạch

Cho cửa sổ $L_4$ chạy qua một bậc thang từ 20 lên 180:

```snippet
step
```

```output
hàng giữa của ảnh:   [20, 20, 20, 180, 180, 180]
L4 trên hàng giữa:   [0, 0, -160, 160, 0, 0]
```

```matrix
[Hàng giữa của ảnh | shade=100]
20 20 *20 *180 180 180
[L4]
0 0 *-160 *160 0 0
caption: Ở điểm cuối của phía tối, lân cận phải sáng hơn nên ra −160. Ở điểm đầu của phía sáng, lân cận trái tối hơn nên ra +160.
```

Một cạnh cho **hai giá trị lớn trái dấu** nằm cạnh nhau. Cạnh thật nằm ở chỗ đổi dấu, gọi là **điểm cắt không** (zero crossing). Nếu đặt tâm đúng trên cạnh, kết quả bằng 0. Trên vùng chéo ở trên:

```output
L4 tại tâm vùng chéo: 0.0
L8 tại tâm vùng chéo: 0.0
```

Trên ảnh thật, hiện tượng này thấy rõ khi phóng to:

```figure
cols: 2
/images/xla/fig/c6-lap4-zoom-orig.png | Mép áo và trời, phóng to 6 lần | pixelated
/images/xla/fig/c6-lap4-zoom.png | L4 có dấu | pixelated
caption: Xám giữa là 0, sáng là dương, tối là âm. Dọc mép áo có một vạch trắng ở phía trời và một vạch đen ở phía áo: một cạnh thành hai vạch.
```

```figure
cols: 2
/images/xla/fig/c6-lap4-signed.png | L4 (6.28), có dấu
/images/xla/fig/c6-lap8-signed.png | L8 (6.30), có dấu, nhân 0,5
caption: Trên cả ảnh. L8 dùng thêm bốn điểm chéo nên giá trị lớn hơn nhiều; ảnh của nó được nhân 0,5 cho dễ so với ảnh L4.
```

### Vì sao không dùng Laplace trực tiếp

Giáo trình nêu ba lý do (tr.186):

1. **Rất nhạy với nhiễu.** Đạo hàm bậc hai là lấy hiệu của hiệu, nên nhiễu bị khuếch đại hai lần.
2. **Cạnh đôi.** Mỗi cạnh cho hai vạch như trên, gây khó cho các bước xử lý tiếp theo.
3. **Không có hướng.** Laplace chỉ cho biết cường độ cạnh.

Lý do đầu tiên thấy rõ nhất. Cùng ảnh nhiễu (Gaussian, độ lệch 20) và cùng cách chọn ngưỡng ở bài trước:

```figure
cols: 3
/images/xla/fig/c6-noisy.png | Ảnh nhiễu
/images/xla/fig/c6-noisy-lap4.png | Laplace 4
/images/xla/fig/c6-noisy-sobel.png | Sobel
caption: Giữ các điểm có giá trị tuyệt đối từ 25% giá trị lớn nhất. Laplace biến nhiễu thành chấm khắp ảnh, kể cả vùng trời vốn phẳng. Sobel vẫn cho đường viền gần như sạch.
```

```output
Laplace 4 ngưỡng 25% giá trị lớn nhất: 16.7% vùng trời thành cạnh giả
Sobel     ngưỡng 25% giá trị lớn nhất:  0.0% vùng trời thành cạnh giả
```

> [!deep] Đào sâu: Laplace vẫn được dùng ở đâu
> Cách chữa nhiễu tự nhiên là làm mượt trước bằng Gaussian rồi mới lấy Laplace, sau đó tìm các điểm cắt không thay vì đặt ngưỡng. Đó là ý tưởng của bộ lọc **Laplace của Gaussian** (LoG) do Marr và Hildreth đề xuất. Giáo trình không trình bày phương pháp này. Laplace còn dùng để làm sắc nét ảnh: cộng thêm một phần kết quả Laplace (theo dấu của giáo trình) vào ảnh gốc thì mép sáng sáng thêm, mép tối tối thêm.

### Dấu của Laplace

> [!book] Đối chiếu giáo trình
> Viết đạo hàm bậc hai đúng theo (6.26) thì được $(z_2 + z_4 + z_6 + z_8) - 4z_5$. Dạng (6.27) của giáo trình là số đối của biểu thức này, nhưng vẫn ghi là $\nabla^2 f$. Cả hai dạng đều được dùng trong thực tế; đổi dấu chỉ làm vạch trắng và vạch đen đổi chỗ, vị trí điểm cắt không giữ nguyên. Ngoài ra (6.28) và (6.30) cùng mang tên $L_4$; bài này gọi cửa sổ thứ hai là $L_8$. Khi làm bài, hãy chép đúng cửa sổ mà đề cho.

Các thư viện dùng dấu theo (6.26), ngược với giáo trình:

```output
cv2.Laplacian(ksize=1) bằng -L4 (6.28): True
scipy.ndimage.laplace bằng -L4 (6.28): True
```

## Thử trên ảnh

Chọn Laplace 4 hoặc Laplace 8, rồi thêm nhiễu và so với Sobel. Để ý ngay ở nhiễu σ = 10, Laplace đã có chấm rải rác trên vùng trời, còn Sobel thì chưa.

```sim
edge-detect op=laplace4
```

## So ba cách

| | Sobel | La bàn | Laplace |
| --- | --- | --- | --- |
| Số cửa sổ | 2 | 8 | 1 |
| Hướng cạnh | Liên tục | 8 hướng | Không có |
| Một cạnh cho | 1 vạch | 1 vạch | 2 vạch |
| Với nhiễu | Ổn | Ổn | Rất nhạy |

La bàn chỉ cần tính 4 cửa sổ rồi đổi dấu; hướng của Sobel phải tính bằng $\arctan$.

## Tự kiểm tra

**Câu 1.** Áp dụng cửa sổ $L_4$ (6.28) cho ảnh 4 × 4 dưới đây. Tính tay bốn điểm bên trong, rồi cho biết cạnh nằm ở đâu.

```matrix
[Ảnh I | shade=7]
2 2 6 6
2 2 6 6
2 3 7 6
3 3 7 7
```

> [!hint] Gợi ý
> Tại mỗi điểm: 4 lần giá trị điểm đó trừ tổng bốn điểm trên, dưới, trái, phải. Điểm bên trong là hàng 2-3, cột 2-3 (đếm từ 1).

> [!solution] Lời giải
> - Hàng 2, cột 2: $4 \cdot 2 - (2 + 2 + 6 + 3) = -5$.
> - Hàng 2, cột 3: $4 \cdot 6 - (6 + 2 + 6 + 7) = 3$.
> - Hàng 3, cột 2: $4 \cdot 3 - (2 + 2 + 7 + 3) = -2$.
> - Hàng 3, cột 3: $4 \cdot 7 - (6 + 3 + 6 + 7) = 6$.
>
> Trên cả hai hàng, giá trị đổi dấu từ âm sang dương giữa cột 2 và cột 3: cạnh dọc nằm giữa hai cột này, phía phải sáng hơn. Nếu đề yêu cầu cả các điểm biên, lặp lại biên như tr.62:
>
> ```output
> bốn điểm bên trong: [[-5, 3], [-2, 6]]
> cả ảnh, biên lặp lại:
>    [0, -4, 4, 0]
>    [0, -5, 3, 0]
>    [-2, -2, 6, -2]
>    [1, -4, 4, 1]
> ```

**Câu 2.** Vùng 3 × 3 có hai cột trái bằng 200 và cột phải bằng 20. Cửa sổ la bàn nào cho kết quả có dấu lớn nhất, và bằng bao nhiêu?

> [!hint] Gợi ý
> Phía sáng ở bên trái. Xem hình phía sáng của từng cửa sổ.

> [!solution] Lời giải
> $S_6$, cửa sổ có phía dương bên trái: $(200 + 2 \cdot 200 + 200) - (20 + 2 \cdot 20 + 20) = 800 - 80 = 720$. $S_2 = -S_6$ cho $-720$; trị tuyệt đối hòa nhau, nên phải xét dấu mới biết phía nào sáng.
>
> ```output
> vùng sáng bên trái: G0..G7 = [0, -540, -720, -540, 0, 540, 720, 540] | có dấu lớn nhất ở S6
> ```

**Câu 3.** Từ $S_2$, viết $S_3$ bằng quy tắc xoay.

> [!solution] Lời giải
> Trượt vòng ngoài đi một ô theo cùng chiều như từ $S_0$ sang $S_1$: phía dương đi từ bên phải lên góc trên phải.
>
> ```matrix
> [S_3]
> 0 1 2
> -1 0 1
> -2 -1 0
> ```
>
> Đối chiếu: đây đúng là $S_3$ in ở (6.25), tr.185.

**Câu 4.** Vì sao không dùng Laplace trực tiếp để tách cạnh? Trả lời như khi giảng viên hỏi miệng.

> [!solution] Gợi ý trả lời
> Ba lý do theo giáo trình: đạo hàm bậc hai khuếch đại nhiễu; mỗi cạnh cho hai vạch trái dấu (cạnh đôi); và Laplace không cho hướng cạnh. Muốn dùng thì phải làm mượt trước, rồi tìm điểm cắt không.

**Câu 5.** La bàn và gradient Sobel khác nhau thế nào khi cần cả độ lớn lẫn hướng?

> [!solution] Gợi ý trả lời
> Gradient cần 2 cửa sổ, cho hướng liên tục nhưng phải tính $\arctan$. La bàn cần 8 cửa sổ (4 nếu tận dụng đổi dấu), cho hướng ngay là số thứ tự cửa sổ thắng, nhưng chỉ có 8 hướng cách nhau 45°. Độ lớn của hai cách cũng ở hai thang khác nhau.

> [!sources]
> - Lê Thanh Hà, *Giáo trình Xử lý ảnh*, mục 6.1.2-6.1.3, tr.184-186: công thức (6.24)-(6.30); bài tập 6.1, tr.199.
> - OpenCV, tài liệu hàm `Laplacian`; SciPy, tài liệu `ndimage.laplace`.
