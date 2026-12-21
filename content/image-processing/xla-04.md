---
id: xla-04
title: Cửa sổ đơn vị, đạo hàm và trung bình
format: lecture
---

Bài [Cửa sổ trượt: nhân rồi cộng](/#/lesson/xla-21) đã cho cách tính. Bài này đi qua bốn cửa sổ mà giáo trình giới thiệu ở mục 3.1.1 tới 3.1.3 (tr.62-65), và quan trọng hơn: cách nhìn các con số trong cửa sổ để đoán ảnh ra sẽ trông thế nào, trước khi tính.

```figure
cols: 3
/images/xla/fig/c3-win-dx.png | Đạo hàm ngang: hiện các đường dọc
/images/xla/fig/c3-win-dy.png | Đạo hàm dọc: hiện các đường ngang
/images/xla/fig/c3-win-mean7.png | Trung bình 7 × 7: ảnh mờ đi
caption: Kết quả thật trên ảnh chụp, tính bằng tương quan (3.2) với biên sao chép điểm gần nhất. Hai ảnh đạo hàm được vẽ quanh màu xám giữa (xám là 0) và nhân 2 cho dễ thấy.
```

Để ý ảnh đạo hàm ngang: chân máy ảnh là những đường gần thẳng đứng nên hiện rất rõ, còn đường chân trời nằm ngang thì gần như biến mất. Ảnh đạo hàm dọc thì ngược lại. Đến cuối bài bạn sẽ giải thích được vì sao.

## Mẹo đoán nhanh: nhìn tổng các hệ số

Đặt cửa sổ lên một vùng phẳng, mọi điểm đều bằng $c$. Mỗi tích là $w_i \cdot c$, nên kết quả là $c$ nhân với tổng các hệ số.

- Tổng bằng 1: vùng phẳng giữ nguyên độ sáng. Đây là các cửa sổ làm mờ, dịch ảnh, giữ nguyên ảnh.
- Tổng bằng 0: vùng phẳng thành 0, chỉ những chỗ có thay đổi mới còn giá trị. Đây là các cửa sổ tìm chỗ thay đổi, như đạo hàm.

```output
vùng phẳng 120, cửa sổ đơn vị: tổng hệ số 1, kết quả 120
vùng phẳng 120, cửa sổ trung bình: tổng hệ số 1, kết quả 120
vùng phẳng 120, cửa sổ đạo hàm ngang: tổng hệ số 0, kết quả 0
```

Đó là lý do ảnh đạo hàm ở trên toàn màu xám (giá trị 0) ở bầu trời và bãi cỏ: những vùng ấy gần như phẳng.

## Cửa sổ đơn vị và cửa sổ dịch chuyển

**Cửa sổ đơn vị** (3.6) có số 1 ở tâm, còn lại là 0. Chỉ có một tích khác 0 là $1 \cdot f(x, y)$, nên ảnh ra giống hệt ảnh vào. Dùng riêng thì vô ích, nhưng nó là viên gạch để ghép các cửa sổ khác.

**Cửa sổ dịch chuyển** (3.7) đặt số 1 lệch khỏi tâm, ví dụ ngay bên phải:

```matrix
[Cửa sổ đơn vị (3.6)]
0 0 0
0 *1 0
0 0 0
op: và
[Cửa sổ dịch chuyển (3.7)]
0 0 0
0 0 *1
0 0 0
```

Mỗi điểm của ảnh ra lấy giá trị của hàng xóm **bên phải** nó. Thử với hàng 3 của ma trận bài tập 3.2:

```output
hàng 3: [1, 5, 6, 5, 5, 1]
sau cửa sổ dịch chuyển: [5, 6, 5, 5, 1, 1]
```

Dãy số trượt sang **trái** một ô (ô cuối lặp lại vì biên sao chép điểm gần nhất). Đúng như giáo trình viết ở tr.62: ảnh bị dịch sang trái một điểm ảnh. Nhiều bạn đoán ngược thành sang phải, vì số 1 nằm bên phải. Mẹo nhớ: điểm ra lấy giá trị từ bên phải, nên nội dung chạy sang trái.

## Cửa sổ đạo hàm

Đạo hàm đo xem giá trị thay đổi nhanh cỡ nào. Với ảnh số, giáo trình (tr.63) xấp xỉ đạo hàm bằng hiệu của hai điểm kề nhau: điểm bên cạnh trừ điểm đang xét. Viết thành cửa sổ:

```matrix
[w_x (3.8): bên phải trừ tâm]
0 0 0
0 -1 *1
0 0 0
op: và
[w_y (3.9): bên dưới trừ tâm]
0 0 0
0 -1 0
0 *1 0
```

Tổng hệ số bằng 0, đúng loại cửa sổ "chỉ giữ chỗ thay đổi". Áp $w_x$ lên hàng 3 và $w_y$ lên cột 3:

```output
đạo hàm ngang, hàng 3: [4, 1, -1, 0, -4, 0]
cột 3: [1, 3, 6, 7, 3, 1]
đạo hàm dọc, cột 3: [2, 3, 1, -4, -2, 0]
```

Hàng 3 là $[1, 5, 6, 5, 5, 1]$: giá trị lớn nhất xuất hiện đúng ở hai chỗ nhảy bậc, từ 1 lên 5 (được 4) và từ 5 xuống 1 (được $-4$). Dấu cho biết hướng: dương là sáng dần về phía phải, âm là tối dần.

Giờ giải thích được hình đầu bài. $w_x$ so sánh hai điểm cạnh nhau theo chiều ngang. Một đường thẳng đứng, như chân máy ảnh, là chỗ đi ngang qua thì độ sáng đổi đột ngột, nên $w_x$ cho giá trị lớn. Một đường nằm ngang thì đi ngang dọc theo nó độ sáng gần như không đổi, nên $w_x$ gần 0. Tóm lại: **đạo hàm ngang làm hiện các đường dọc, đạo hàm dọc làm hiện các đường ngang.**

Giáo trình còn chỉ ra $w_x = w_t - w_u$ (tr.64): lấy ảnh đã dịch trừ đi ảnh gốc. Phép biến đổi bằng cửa sổ là tuyến tính, nên cộng trừ các cửa sổ cũng chính là cộng trừ các ảnh kết quả.

```output
w_x = w_t - w_u: True
```

Ảnh đạo hàm có cả giá trị âm (trên ảnh chụp, từ khoảng $-183$ tới $176$), không hiển thị trực tiếp được. Vì vậy hình ở đầu bài cộng thêm 128 để 0 thành màu xám giữa. Chương 6 dùng các cửa sổ đạo hàm chắc tay hơn (Prewitt, Sobel) để tìm cạnh.

## Cửa sổ trung bình

Cửa sổ trung bình (3.10, tr.64) có mọi hệ số bằng nhau và tổng bằng 1, cỡ 3 × 3 thì mỗi hệ số là 1/9. Mỗi điểm được thay bằng trung bình của chính nó và các hàng xóm. Cửa sổ càng lớn, mỗi điểm hòa vào càng nhiều hàng xóm, ảnh càng mờ:

```figure
cols: 4
/images/xla/camera.png | Ảnh gốc
/images/xla/fig/c3-win-mean3.png | Trung bình 3 × 3
/images/xla/fig/c3-win-mean7.png | Trung bình 7 × 7
/images/xla/fig/c3-win-mean15.png | Trung bình 15 × 15
caption: Cửa sổ càng to, các chi tiết nhỏ như chân máy và cửa sổ tòa nhà càng tan vào nền.
```

Phóng to vùng máy ảnh để thấy rõ cái giá phải trả:

```figure
cols: 2
pixelated
/images/xla/fig/c3-win-zoom-orig.png | Ảnh gốc, phóng to 4 lần
/images/xla/fig/c3-win-zoom-mean7.png | Sau trung bình 7 × 7
caption: Đường biên giữa máy ảnh và nền không còn sắc. Làm mờ xóa được hạt nhiễu nhỏ, nhưng cũng xóa luôn độ sắc của biên. Chương 4 sẽ tìm cách giữ biên.
```

Giáo trình dùng cửa sổ trung bình để làm mịn đường nét và lọc nhiễu (tr.65). Chương 4 còn có một biến thể đặt trọng số lớn nhất ở tâm, giảm dần ra ngoài; bài [Làm mượt: lọc trung bình và lọc Gaussian](/#/lesson/xla-26) so sánh hai loại trên ảnh có nhiễu.

Thử từng cửa sổ trên ảnh chụp:

```sim
image-window
```

## Tự kiểm tra

**Câu 1.** Cửa sổ có số 1 ngay **phía trên** tâm, còn lại là 0. Ảnh bị dịch theo hướng nào?

> [!hint] Gợi ý
> Điểm ra lấy giá trị của hàng xóm nào? Nếu mỗi điểm lấy giá trị của điểm phía trên nó, nội dung ảnh chạy về đâu?

> [!solution] Lời giải
> Mỗi điểm ra lấy giá trị của điểm ngay phía trên. Một vật ở hàng 10 sẽ xuất hiện ở hàng 11 của ảnh ra, nên ảnh dịch **xuống** một điểm ảnh.

**Câu 2.** Không cần tính, đoán tác dụng của cửa sổ $\begin{bmatrix} 0 & -1 & 0 \\ 0 & 1 & 0 \\ 0 & 0 & 0 \end{bmatrix}$.

> [!solution] Lời giải
> Tổng hệ số bằng 0 nên đây là loại tìm chỗ thay đổi. Nó lấy điểm đang xét trừ điểm phía trên, tức là hiệu theo chiều dọc: làm hiện các đường ngang. Kết quả của nó tại hàng $r$ đúng bằng kết quả của $w_y$ tại hàng $r - 1$, nên hai ảnh chỉ lệch nhau một hàng.

**Câu 3.** Vì sao làm mờ bằng cửa sổ trung bình không làm ảnh tối đi hay sáng lên?

> [!solution] Lời giải
> Tổng các hệ số bằng 1, nên vùng phẳng giữ nguyên giá trị và độ sáng trung bình của cả ảnh gần như không đổi. Nếu quên chia (dùng chín số 1 mà không nhân 1/9), tổng là 9 và ảnh sáng lên gấp 9 lần, vượt quá 255 gần như khắp nơi.

> [!sources]
> - Lê Thanh Hà, *Giáo trình Xử lý ảnh*, mục 3.1.1-3.1.3, tr.62-65; bài tập 3.2, tr.85.
