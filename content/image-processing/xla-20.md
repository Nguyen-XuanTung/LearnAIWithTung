---
id: xla-20
title: Pixel và ma trận ảnh
format: lecture
---

Phóng to một ảnh số đủ gần, đường nét mềm mại biến mất, chỉ còn những ô vuông, mỗi ô một màu xám đồng nhất. Mỗi ô là một **điểm ảnh** (*pixel*, viết tắt của *picture element*). Máy tính không lưu "khuôn mặt" hay "cái máy ảnh", nó chỉ lưu một con số cho mỗi ô.

```figure
cols: 2
/images/xla/fig/c2-pixels-full.png | Ảnh camera 256 × 256, khung cam là vùng 16 × 16 điểm ảnh
/images/xla/fig/c2-pixels-crop-box.png | Vùng đó phóng to 16 lần
pixelated
caption: Ở ảnh thứ hai, mỗi ô là đúng một điểm ảnh. Khung cam bên trong là 6 × 6 điểm ảnh mà ta sẽ đọc số ngay dưới đây.
```

## Ảnh là một bảng số

Đây là 36 con số máy tính lưu cho khung 6 × 6 ở trên. Màu nền của mỗi ô vẽ đúng theo con số của nó:

```matrix
[6 × 6 điểm ảnh của ảnh camera | shade=255]
94 58 70 98 113 78
135 153 124 107 98 116
222 214 *106 105 119 196
221 192 112 144 142 199
220 200 73 87 113 164
220 196 88 77 60 133
caption: Số càng lớn, điểm càng sáng: 0 là đen, 255 là trắng. Góc dưới bên trái toàn số quanh 200 đến 220 nên sáng, cột thứ ba chỉ từ 70 đến 124 nên tối hơn hẳn.
```

Giáo trình viết điều này thành công thức (2.7), tr.52: ảnh số $f(x, y)$ có $M$ hàng và $N$ cột là một ma trận $M \times N$

$$
f(x, y) = \begin{bmatrix}
p_{0,0} & p_{0,1} & \cdots & p_{0,N-1} \\
p_{1,0} & p_{1,1} & \cdots & p_{1,N-1} \\
\vdots & \vdots & \ddots & \vdots \\
p_{M-1,0} & p_{M-1,1} & \cdots & p_{M-1,N-1}
\end{bmatrix}
$$

Mỗi phần tử $p$ là một điểm ảnh. Đọc ảnh bằng Python cũng ra đúng một mảng như vậy:

```output
kích thước (số hàng, số cột): (256, 256)
kiểu dữ liệu: uint8 | nhỏ nhất 0 | lớn nhất 255
```

`uint8` là số nguyên không dấu 8 bit, nhận giá trị từ 0 đến 255.

## Tọa độ: cột trước hay hàng trước

Gốc tọa độ $(0, 0)$ nằm ở **góc trên bên trái**. Giáo trình quy ước (tr.52): điểm $(x, y)$ nằm ở **hàng $y$, cột $x$**. Nghĩa là $x$ đếm sang phải, $y$ đếm xuống dưới, ngược với trục $y$ hướng lên quen thuộc trong toán.

NumPy, OpenCV và hầu hết thư viện viết chỉ số theo thứ tự hàng rồi cột, tức `anh[y, x]`. Điểm được tô viền ở ma trận trên là hàng 76, cột 130 của ảnh:

```output
f(130, 76) = cam[76, 130] = 106
cam[130, 76] là điểm khác: 29
```

Nhầm thứ tự là lỗi rất hay gặp, và nó không báo lỗi gì, chỉ âm thầm lấy sai điểm.

> [!book] Đối chiếu giáo trình
> Quy ước hàng $y$, cột $x$ ở tr.52 không được giữ nhất quán: Hình 3.1 (tr.60) lại vẽ trục $x$ hướng xuống, tức $x$ là hàng. Khi gặp một công thức có $x$ và $y$, hãy xem cửa sổ hay hình đi kèm để biết tác giả đang coi trục nào là hàng. Các bài trên web này dùng quy ước của tr.52. Bài [Cửa sổ trượt: nhân rồi cộng](/#/lesson/xla-21) nói kỹ hơn chỗ này.

Thêm một lưu ý của giáo trình: $(x, y)$ là vị trí hàng, cột trong ma trận, không phải vị trí thật của vật trong khung cảnh. Điểm $(130, 76)$ không có nghĩa là cách mép ảnh 130 cm.

## Bao nhiêu mức xám

Mỗi điểm ảnh được lưu bằng $k$ bit, nên nhận được $L = 2^k$ giá trị khác nhau, gọi là $L$ **mức xám** (tr.52).

- $k = 1$: $L = 2$, chỉ có 0 và 1.
- $k = 4$: $L = 16$, từ 0 đến 15.
- $k = 8$: $L = 256$, từ 0 đến 255. Đây là cách lưu phổ biến nhất.

Dùng ít mức xám thì ảnh nhẹ hơn nhưng xuất hiện các vệt chuyển màu giả. Bài [Lượng tử hóa và mức xám](/#/lesson/xla-19) cho thấy điều đó bằng hình.

## Một ảnh nặng bao nhiêu

Ảnh $M \times N$ điểm, mỗi điểm $c$ kênh màu, mỗi kênh $k$ bit, cần $M \times N \times c \times k$ bit (tr.53). Ảnh xám có $c = 1$, ảnh màu có $c = 3$.

```output
camera 256 x 256, xám 8 bit: 524288 bit = 65536 byte = 64 KiB
ảnh màu 1920 x 1080: 49766400 bit = 6220800 byte, khoảng 5.93 MiB
ảnh nhị phân 256 x 256: 8192 byte
```

Đó là dung lượng khi chưa nén, đúng bằng số ô nhớ cần để giữ ảnh khi xử lý. Tệp trên đĩa thường nhỏ hơn nhiều:

```output
tệp camera.png trên đĩa: 35722 byte (đã nén)
```

PNG nén mà không mất một con số nào, chỉ còn khoảng 55% so với 65536 byte. Vì sao nén được là chủ đề của chương 7.

## Các loại ảnh

```figure
cols: 3
/images/xla/fig/c2-type-color.png | Ảnh màu: c = 3, k = 8
/images/xla/fig/c2-type-gray.png | Ảnh đa cấp xám: c = 1, k = 8
/images/xla/fig/c2-type-binary.png | Ảnh nhị phân: c = 1, k = 1
caption: Cùng một ảnh ở ba dạng. Ảnh nhị phân được tạo bằng cách cho điểm sáng từ 128 trở lên thành trắng. Ảnh của NASA, phạm vi công cộng.
```

Giáo trình phân loại theo $k$ và $c$ (tr.53-55):

- **Ảnh nhị phân** (*binary image*): mỗi điểm chỉ là 0 (tối) hoặc 1 (sáng), $k = 1$, $c = 1$. Hay dùng cho văn bản quét, mặt nạ đánh dấu vật.
- **Ảnh đa cấp xám** (*grayscale image*): $k > 1$, thường là 8, $c = 1$.
- **Ảnh màu** (*color image*): ba ảnh xám cho ba màu đỏ, lục, lam, mỗi ảnh $k = 8$, tức $c = 3$.
- **Ảnh đa phổ** (*multispectral*) và **ảnh siêu phổ** (*hyperspectral*): thu ở nhiều bước sóng, có thể ngoài vùng mắt thấy như hồng ngoại. Siêu phổ có tới hàng trăm, hàng nghìn bước sóng, dùng trong viễn thám, y sinh. Giáo trình chỉ nhắc qua hai loại này.

Một điểm ảnh màu vì thế là ba con số. Lấy một điểm trên bộ đồ cam của phi hành gia:

```output
ảnh màu: (320, 320, 3)
điểm (x=60, y=250) trên bộ đồ cam, thứ tự R, G, B: [219, 101, 63]
cùng điểm đọc bằng cv2.imread, thứ tự B, G, R: [63, 101, 219]
```

Đỏ nhiều, lục vừa, lam ít: ra màu cam. Để ý dòng cuối: **OpenCV đọc ảnh màu theo thứ tự B, G, R**, ngược với gần như mọi thư viện khác. Quên điều này thì bộ đồ cam hiện ra màu xanh. Chương 5 nói kỹ về màu.

> [!book] Đối chiếu giáo trình
> Ở tr.53-54, ba kênh của ảnh màu được gọi là "đỏ, xanh lá cây và xanh lục". Trong tiếng Việt, xanh lá cây và xanh lục đều là màu lục (*green*), nên kênh thứ ba ở đây phải hiểu là **lam** (*blue*). Ở chương 5 (tr.152) sách gọi đúng kênh này là "xanh nước biển". Khi đọc "xanh lục" trong sách, hãy xem ngữ cảnh để biết tác giả muốn nói G hay B.

## Khi phép tính vượt quá 255

Kiểu `uint8` chỉ chứa được 0 đến 255. Cộng hai điểm ảnh, tăng độ sáng hay trừ ảnh cho nhau đều có thể vượt khỏi khoảng đó, và mỗi thư viện xử lý một kiểu:

```output
numpy, kiểu uint8: 250 + 10 = 4
cv2.add:           250 + 10 = 255
đổi sang int rồi cắt về 0..255: 255
```

NumPy **quay vòng**: $260 - 256 = 4$, một điểm gần trắng bỗng thành gần đen. OpenCV **chặn ở biên** (*saturate*): quá 255 thì lấy 255. Cách an toàn khi tự viết công thức là đổi sang kiểu số lớn hơn, tính xong rồi cắt về 0..255. Các bài sau, như ảnh âm tính hay tăng tương phản, đều cần nhớ bước này.

## Tự kiểm tra

**Câu 1.** Một ảnh xám 1024 × 768, 8 bit, chưa nén nặng bao nhiêu byte? Nếu là ảnh màu thì sao?

> [!hint] Gợi ý
> Dùng $M \times N \times c \times k$ bit rồi chia 8 để ra byte. 1 KiB là 1024 byte.

> [!solution] Lời giải
> Ảnh xám: $1024 \cdot 768 \cdot 1 \cdot 8 = 6\,291\,456$ bit, chia 8 được $786\,432$ byte, đúng 768 KiB.
>
> Ảnh màu: gấp 3 lần, $2\,359\,296$ byte, tức 2304 KiB hay 2,25 MiB.

**Câu 2.** Ảnh lưu mỗi điểm bằng 4 bit có bao nhiêu mức xám? Giá trị lớn nhất là bao nhiêu?

> [!solution] Lời giải
> $L = 2^4 = 16$ mức, từ 0 đến 15. Giá trị lớn nhất là 15, ứng với trắng.

**Câu 3.** Đánh số hàng và cột của ma trận 6 × 6 ở đầu bài từ 0. Theo quy ước của giáo trình, $f(4, 1)$ bằng bao nhiêu? Nếu ai đó nhầm thành hàng 4, cột 1 thì sẽ đọc ra số nào?

> [!hint] Gợi ý
> $f(x, y)$ nằm ở hàng $y$, cột $x$.

> [!solution] Lời giải
> $f(4, 1)$ ở hàng 1, cột 4. Hàng 1 là $[135, 153, 124, 107, 98, 116]$, phần tử thứ 4 (đếm từ 0) là **98**. Trong Python viết là `khoi[1, 4]`.
>
> Nhầm thành hàng 4, cột 1: hàng 4 là $[220, 200, 73, 87, 113, 164]$, phần tử thứ 1 là 200, một điểm sáng hơn hẳn.

**Câu 4.** Một bạn đọc ảnh bằng `cv2.imread` rồi hiển thị bằng Matplotlib, thấy bộ đồ cam thành màu xanh lam. Vì sao?

> [!solution] Lời giải
> `cv2.imread` trả về thứ tự B, G, R, còn Matplotlib hiểu ba kênh là R, G, B. Điểm $[63, 101, 219]$ (B, G, R của màu cam) bị hiểu thành R = 63, G = 101, B = 219: lam nhiều nhất. Sửa bằng `cv2.cvtColor(anh, cv2.COLOR_BGR2RGB)` hoặc `anh[:, :, ::-1]`.

**Câu 5.** Trong NumPy với kiểu `uint8`, $200 - 220$ cho kết quả bao nhiêu?

> [!solution] Lời giải
> $200 - 220 = -20$, không nằm trong 0..255, nên NumPy quay vòng: $-20 + 256 = 236$. Một hiệu nhỏ bị biến thành một số lớn. Muốn có $-20$ (ví dụ khi tính đạo hàm), hãy đổi sang `int16` hoặc `float` trước khi trừ.

> [!sources]
> - Lê Thanh Hà, *Giáo trình Xử lý ảnh*, mục 2.4, tr.52-55: công thức (2.7), các loại ảnh, dung lượng $M \times N \times c \times k$.
> - OpenCV, tài liệu hàm `imread`, `add`, `cvtColor`.
> - NumPy, tài liệu về kiểu số nguyên và tràn số.
> - Ảnh phi hành gia: NASA, phạm vi công cộng, qua bộ dữ liệu của scikit-image.
