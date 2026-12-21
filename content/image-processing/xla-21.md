---
id: xla-21
title: "Cửa sổ trượt: nhân rồi cộng"
format: lecture
---

Ba ảnh dưới đây được làm ra từ cùng một ảnh chụp, bằng cùng một thao tác. Ảnh giữa mờ đi, ảnh phải chỉ còn những đường viền nổi lên trên nền xám. Thứ khác nhau duy nhất giữa hai lần làm là chín con số.

```figure
cols: 3
/images/xla/camera.png | Ảnh gốc
/images/xla/fig/c3-win-mean7.png | Cửa sổ trung bình 7 × 7
/images/xla/fig/c3-win-dx.png | Cửa sổ đạo hàm ngang
caption: Cùng một cách tính, chỉ đổi các hệ số trong cửa sổ. Ảnh cuối có giá trị âm nên được vẽ quanh màu xám giữa: xám là 0, sáng hơn là dương, tối hơn là âm.
```

Bài này giải thích thao tác đó. Nó là nền của gần như cả chương 3 và chương 4: làm mờ, khử nhiễu, làm nét, tìm cạnh đều dùng lại đúng cách tính này.

## Vấn đề: tính một điểm ảnh từ các điểm xung quanh

Nhìn riêng một điểm ảnh có giá trị 6, ta chưa biết gì nhiều. Nếu xung quanh nó toàn số 6, đó là một vùng phẳng. Nếu bên trái là 1 còn bên phải là 6, đó có thể là một đường biên. Nếu xung quanh toàn số 2, nhiều khả năng nó là một hạt nhiễu. Muốn hiểu hay sửa một điểm ảnh, phải nhìn cả những điểm sát bên nó.

Vậy cần một quy tắc: lấy giá trị của điểm đó và các hàng xóm, trộn lại thành một số mới. Quy tắc đơn giản nhất là **trộn tuyến tính**: mỗi hàng xóm được nhân với một hệ số, rồi cộng tất cả lại.

## Cách làm: đặt, nhân, cộng

Ta chuẩn bị một bảng hệ số nhỏ, thường là 3 × 3, gọi là **cửa sổ** (tài liệu tiếng Anh gọi là *kernel*, *mask* hoặc *filter*). Với mỗi điểm ảnh:

1. Đặt cửa sổ lên ảnh sao cho ô giữa của cửa sổ nằm đúng trên điểm cần tính.
2. Nhân từng cặp số chồng lên nhau: hệ số của cửa sổ nhân với giá trị điểm ảnh bên dưới.
3. Cộng chín tích lại. Tổng đó là giá trị mới của điểm ảnh, ghi vào ảnh ra.

Rồi dịch cửa sổ sang điểm kế tiếp và làm lại, cho tới khi đi hết ảnh. Ảnh vào không bị sửa trong lúc tính: mọi phép nhân đều dùng giá trị gốc, kết quả ghi sang một ảnh khác.

Làm thử với ma trận 6 × 6 trong bài tập 3.2 của giáo trình (tr.85). Chọn điểm ở hàng 3, cột 3 (đếm từ 1), giá trị 6. Dùng **cửa sổ trung bình**: chín hệ số đều bằng 1/9.

```matrix
[Vùng 3 × 3 quanh điểm đang tính | shade=7]
3 3 2
5 *6 5
5 7 7
op: ×
[Cửa sổ trung bình]
1/9 1/9 1/9
1/9 *1/9 1/9
1/9 1/9 1/9
op: =
[Kết quả]
*4,78
caption: Nhân chín cặp số rồi cộng: (3 + 3 + 2 + 5 + 6 + 5 + 5 + 7 + 7)/9 = 43/9 ≈ 4,78.
```

```output
vùng 3 x 3: [[3, 3, 2], [5, 6, 5], [5, 7, 7]]
tổng chín giá trị: 43
kết quả: 4.7778
```

Điểm sáng 6 bị kéo xuống gần mức chung của hàng xóm. Làm vậy ở mọi điểm thì những chỗ chênh lệch đột ngột dịu đi: ảnh mờ hơn một chút. Đó chính là ảnh giữa ở đầu bài, chỉ khác là cửa sổ to hơn (7 × 7).

Hình dưới làm đúng phép tính ấy trên cả ma trận. Bấm vào một ô để xem chín phép nhân tại ô đó, hoặc bấm **Tự chạy từ đầu** để xem cửa sổ trượt qua từng điểm và ảnh ra được điền dần.

```sim
window-grid kernel=mean border=replicate
```

## Viết thành công thức

Giáo trình viết cách tính trên ở công thức (3.2), tr.61. Với $f$ là ảnh vào, $g$ là ảnh ra, $w$ là cửa sổ cỡ $m \times n$ với $m = 2a + 1$, $n = 2b + 1$:

$$
g(x, y) = \sum_{s=-a}^{a} \sum_{t=-b}^{b} w(s, t)\, f(x + s,\ y + t)
$$

Đọc công thức như sau: $s$ và $t$ là độ lệch so với tâm, chạy từ $-1$ tới $1$ khi cửa sổ là 3 × 3. $w(0, 0)$ là hệ số nằm ngay trên điểm đang tính, nó nhân với $f(x, y)$; $w(-1, -1)$ là hệ số ở góc, nhân với hàng xóm ở góc tương ứng. Tổng hai lớp chỉ là cách viết gọn của "nhân chín cặp rồi cộng".

Giáo trình còn viết gọn hơn nữa ở (3.3) và (3.4): đánh số các hệ số $w_1, \ldots, w_9$ và các giá trị bên dưới $z_1, \ldots, z_9$ theo cùng thứ tự, khi đó

$$
r = w_1 z_1 + w_2 z_2 + \cdots + w_9 z_9 = \sum_{i=1}^{9} w_i z_i
$$

Khi làm bài trên giấy, cách viết này là cách nhanh nhất: chép vùng 3 × 3, chép cửa sổ, nhân từng ô cùng vị trí rồi cộng.

> [!book] Đối chiếu giáo trình
> Giáo trình gọi phép tính này là biến đổi tuyến tính dùng cửa sổ và ký hiệu $f \otimes w$ (tr.61). Hình 3.1 (tr.60) vẽ trục $x$ hướng xuống và trục $y$ sang phải, tức $x$ là chỉ số hàng; còn mục 2.4 (tr.52) lại nói điểm $(x, y)$ nằm ở hàng $y$, cột $x$. Hai chỗ đặt trục ngược nhau, nên bài trên web nói "hàng" và "cột" cho khỏi nhầm. Khi làm bài thi, hãy theo đúng cách đặt trục của đề hoặc hỏi lại giảng viên.

## Ở mép ảnh thì sao

Đặt cửa sổ lên góc trên trái, năm ô của cửa sổ thò ra ngoài ảnh, không có giá trị nào để nhân. Giáo trình nêu ba cách xử lý (tr.62):

1. **Không tính ở biên.** Chỉ đặt cửa sổ ở những chỗ nó nằm trọn trong ảnh. Ảnh 6 × 6 cho ra kết quả 4 × 4, nhỏ hơn ảnh gốc.
2. **Chèn 0.** Coi mọi ô bên ngoài bằng 0. Góc trên trái khi đó là $(0+0+0+0+1+2+0+1+3)/9 = 7/9 \approx 0{,}78$, tối hẳn đi vì năm số 0 kéo trung bình xuống.
3. **Sao chép điểm gần nhất.** Ô bên ngoài lấy giá trị của điểm ảnh gần nó nhất. Góc trên trái thành $(1+1+2+1+1+2+1+1+3)/9 = 13/9 \approx 1{,}44$, gần các giá trị xung quanh hơn.

```matrix
[Chèn 0]
~0 ~0 ~0
~0 *1 2
~0 1 3
op: hoặc
[Sao chép điểm gần nhất]
~1 ~1 ~2
~1 *1 2
~1 1 3
caption: Vùng 3 × 3 quanh góc trên trái. Ô nét đứt nằm ngoài ảnh, giá trị của nó tùy cách xử lý biên.
```

```output
góc trên trái, chèn 0: 0.7778
góc trên trái, sao chép biên: 1.4444
không tính ở biên: ảnh ra cỡ (4, 4)
4 x 4 ô giữa giống nhau ở cả ba cách: True
```

Giáo trình khuyên dùng cách thứ ba, vì các điểm ảnh gần nhau thường có giá trị gần nhau. Mẹo khi làm bài: cả ba cách cho cùng kết quả ở phần bên trong, chỉ hàng và cột ngoài cùng là khác. Quay lại hình tính tay phía trên, đổi giữa ba cách xử lý biên và nhìn hàng ngoài cùng thay đổi.

## Tương quan và tích chập

Công thức (3.2) đặt cửa sổ lên ảnh đúng như nó được viết ra. Cách này có tên là **tương quan** (*correlation*). Phụ lục A.3 của giáo trình (tr.248-253) định nghĩa **tích chập** (*convolution*) hơi khác: trước khi đặt lên ảnh, cửa sổ được xoay 180 độ, tức là lật cả trên dưới lẫn trái phải. Sách dùng chung ký hiệu $\otimes$ cho cả hai nên rất dễ lẫn.

Với cửa sổ đối xứng như cửa sổ trung bình, xoay 180 độ vẫn là chính nó, hai cách cho cùng kết quả. Với cửa sổ không đối xứng thì khác. Lấy cửa sổ đạo hàm ngang, số $-1$ ở tâm và số $1$ ngay bên phải:

```matrix
[Tương quan: dùng nguyên cửa sổ]
0 0 0
0 -1 *1
0 0 0
op: và
[Tích chập: cửa sổ đã xoay 180°]
0 0 0
*1 -1 0
0 0 0
caption: Xoay 180 độ đưa số 1 từ bên phải tâm sang bên trái tâm.
```

Áp lên hàng 3 của ma trận, $[1, 5, 6, 5, 5, 1]$. Tương quan lấy điểm bên phải trừ điểm đang xét; tích chập lấy điểm bên trái trừ điểm đang xét:

```output
hàng 3: [1, 5, 6, 5, 5, 1]
tương quan, hàng 3: [4, 1, -1, 0, -4, 0]
tích chập, hàng 3: [0, -4, -1, 1, 0, 4]
```

Ở cột 2, tương quan cho $6 - 5 = 1$, tích chập cho $1 - 5 = -4$. Hai phép tính khác nhau thật. Ở cột 3 chúng tình cờ cùng ra $-1$ vì hai hàng xóm của số 6 đều bằng 5, nên khi tự kiểm tra hãy chọn điểm có hai hàng xóm khác nhau.

Ngoài thực tế, phần lớn thư viện tính **tương quan** dù tên gọi có chữ *filter* hay *convolution*. `cv2.filter2D` của OpenCV là một ví dụ, kiểm tra trực tiếp:

```output
filter2D giống tương quan: True
filter2D giống tích chập: False
```

Lớp `Conv2d` của PyTorch cũng ghi rõ trong tài liệu rằng nó tính tương quan chéo (*cross-correlation*). `scipy.ndimage` có riêng hai hàm `correlate` và `convolve`. Khi làm bài với cửa sổ không đối xứng, việc đầu tiên là xác định đề dùng phép nào.

> [!deep] Đào sâu: vì sao toán học lại thích lật cửa sổ
> Tích chập có những tính chất đẹp mà tương quan không có: đổi chỗ được ($f * h = h * f$), và qua biến đổi Fourier nó trở thành phép nhân thường (định lý tích chập, công thức (3.33) tr.84). Bài [Đọc thêm: tích chập](/#/lesson/xla-49) đi qua định nghĩa đầy đủ và ví dụ tính tay.

## Tự kiểm tra

**Câu 1.** Lọc trung bình 3 × 3 tại hàng 4, cột 4 của ma trận bài tập 3.2 (giá trị 7). Kết quả là bao nhiêu?

> [!hint] Gợi ý
> Vùng 3 × 3 quanh điểm đó gồm hàng 3 đến 5, cột 3 đến 5 của ma trận. Cộng chín số rồi chia 9.

> [!solution] Lời giải
> Vùng là $[6, 5, 5;\ 7, 7, 4;\ 3, 2, 3]$. Tổng $6+5+5+7+7+4+3+2+3 = 42$, kết quả $42/9 \approx 4{,}67$.

**Câu 2.** Ảnh 6 × 6, cửa sổ 3 × 3, xử lý biên theo cách không tính ở biên. Ảnh ra có bao nhiêu điểm? Nếu cửa sổ là 5 × 5 thì sao?

> [!solution] Lời giải
> Với 3 × 3, cửa sổ chỉ nằm trọn trong ảnh khi tâm cách mép ít nhất 1 điểm, nên mỗi chiều mất 2: ảnh ra 4 × 4 = 16 điểm. Với 5 × 5, mỗi chiều mất 4: ảnh ra 2 × 2 = 4 điểm.

**Câu 3.** Một ảnh 512 × 512 được lọc bằng cửa sổ 3 × 3. Cần khoảng bao nhiêu phép nhân? Đây là ý của bài tập 3.1 (tr.85).

> [!hint] Gợi ý
> Mỗi điểm ảnh ra cần bao nhiêu phép nhân? Ảnh có bao nhiêu điểm?

> [!solution] Lời giải
> Mỗi điểm cần 9 phép nhân (và 8 phép cộng). Ảnh có $512 \times 512 = 262\,144$ điểm, tổng cộng khoảng $9 \times 262\,144 \approx 2{,}36$ triệu phép nhân. Tổng quát, cửa sổ $n \times n$ trên ảnh $M \times N$ cần khoảng $M N n^2$ phép nhân: tăng cỡ cửa sổ lên gấp đôi thì số phép tính tăng gấp bốn.

**Câu 4.** Một cửa sổ không đối xứng cho kết quả $g_1$ khi tính bằng tương quan. Làm sao có kết quả của tích chập mà không viết công thức mới?

> [!solution] Lời giải
> Xoay cửa sổ 180 độ (lật cả hàng lẫn cột) rồi tính tương quan với cửa sổ đã xoay. Đó cũng là cách hình mô phỏng phía trên hiển thị khi bạn chọn "Tích chập".

> [!sources]
> - Lê Thanh Hà, *Giáo trình Xử lý ảnh*, mục 3.1, tr.59-62; Phụ lục A.3, tr.248-253; bài tập 3.1 và 3.2, tr.85.
> - OpenCV, tài liệu hàm `filter2D` (mục Image Filtering).
> - PyTorch, tài liệu lớp `torch.nn.Conv2d`.
> - SciPy, tài liệu `scipy.ndimage.correlate` và `scipy.ndimage.convolve`.
