---
id: xla-52
title: Từ MATLAB sang Python
format: lecture
---

Phụ lục B của sách (tr.254-275) hướng dẫn lập trình xử lý ảnh bằng MATLAB qua 16 ví dụ, từ biến ma trận tới lọc ảnh màu trong HSV. Bài này đi lần lượt các ví dụ đó và viết lại bằng Python, dùng NumPy, SciPy, OpenCV và scikit-image. Trọng tâm là những chỗ hai bên **khác nhau**: chép thẳng cú pháp thì chạy được, nhưng kết quả có thể sai mà không báo lỗi.

Ảnh trong sách được thay bằng ảnh của khóa học: ảnh camera và ảnh tách cà phê, đều CC0. Chúng tôi không chạy MATLAB. Các quy tắc của MATLAB nêu dưới đây lấy từ tài liệu của MathWorks và được mô phỏng bằng ba hàm `matlab_round`, `matlab_uint8`, `matlab_imfilter` trong file ví dụ của bài.

## Bảng tra nhanh

| MATLAB | Python | Cần nhớ |
| --- | --- | --- |
| `f = imread(file)` | `np.asarray(Image.open(file))` | `cv2.imread` trả về thứ tự B, G, R |
| `imshow(f)` | `plt.imshow(f, cmap="gray", vmin=0, vmax=255)` | thiếu `vmin`, `vmax` thì tự co giãn |
| `imwrite(g, file)` | `Image.fromarray(g).save(file)` | đổi `g` về `uint8` trước |
| `f(i, j)`, `f(:,:,1)` | `f[i - 1, j - 1]`, `f[:, :, 0]` | chỉ số tính từ 0 |
| `size(f)`, `ndims(f)` | `f.shape`, `f.ndim` | |
| `A*B`, `A.*B`, `B'` | `A @ B`, `A * B`, `B.T` | `*` của NumPy là nhân từng phần tử |
| `uint8(x)` | `np.clip(np.floor(x + 0.5), 0, 255).astype(np.uint8)` | `astype` một mình chỉ cắt phần lẻ |
| `g(f < A) = 10` | `g[f < A] = 10` | giống hệt |
| `imfilter(f, h)` | `ndimage.correlate(f, h, mode="constant")` | `cv2.filter2D` phản xạ ở biên |
| `imopen`, `imclose` | `cv2.morphologyEx(f, cv2.MORPH_OPEN, se)` | |
| `histeq(f)` | `cv2.equalizeHist(f)` | `histeq` mặc định 64 mức |
| `fft2`, `fftshift`, `ifft2` | `np.fft.fft2`, `np.fft.fftshift`, `np.fft.ifft2` | tâm phổ ở chỉ số `M // 2` |
| `rgb2hsv`, `hsv2rgb` | `skimage.color.rgb2hsv`, `hsv2rgb` | OpenCV cho H từ 0 tới 179 |

## Ma trận và chỉ số

**Ví dụ B.1 đến B.3** (tr.256-257) giới thiệu biến ma trận và các cửa sổ lọc. Trong MATLAB, `*` là nhân ma trận và `.*` là nhân từng phần tử. NumPy làm ngược lại: `*` là từng phần tử, `@` là nhân ma trận. Chuyển vị `B'` thành `B.T`.

```snippet
matrix
```

```output
C =
[[ 3  2  8]
 [10 20 30]
 [ 5 10 15]]
D = A @ B = [[700]], cỡ (1, 1)
E = B @ A có cỡ (3, 3)
G[0, 0] = 5000 = 2 x 50 x 50
```

MATLAB đếm từ 1 và trải ma trận theo cột; NumPy đếm từ 0 và trải theo hàng. Điểm ở hàng 2, cột 3 là `M(2,3)` bên MATLAB nhưng là `M[1, 2]` bên Python.

```snippet
index
```

```output
M(2,3) của MATLAB là M[1, 2] = 6
M(end,end) là M[-1, -1] = 6
M(:) đọc theo cột: [1 4 2 5 3 6]
M.ravel() đọc theo hàng: [1 2 3 4 5 6]
ảnh camera: cỡ (256, 256), kiểu uint8
```

## Ảnh uint8: làm tròn và tràn số

Đây là chỗ dễ sai nhất. Theo tài liệu của MathWorks, khi kết quả phải là số nguyên, MATLAB **làm tròn về số gần nhất**, nửa thì ra xa 0, và **bão hòa**: quá 255 thành 255, dưới 0 thành 0. Phép tính giữa ảnh `uint8` và một số thực vẫn cho `uint8`. NumPy không làm vậy:

- `f / 2` cho số thực, `f // 2` cắt phần lẻ;
- `astype(np.uint8)` cắt phần lẻ chứ không làm tròn;
- `np.round` làm tròn nửa về số chẵn, không phải ra xa 0;
- cộng trừ trên `uint8` thì **quay vòng**: 250 + 10 thành 4.

```snippet
uint8
```

```output
v = [  3   4 255]
v / 2  (Python):  [  1.5   2.  127.5]
v // 2 (Python):  [  1   2 127]
v./2   (MATLAB):  [  2   2 128]
uint8(w) (MATLAB): [  2   3 255   0]
np.clip + astype:  [  1   2 255   0]
np.round([0.5, 1.5, 2.5]) = [0. 2. 2.]
matlab_round(...)        = [1. 2. 3.]
u + 10 (Python):   [  4 110]
u + 10 (MATLAB):   [255 110]
f//2 khác f./2 ở 50.0% số điểm
cộng 60: 27.1% số điểm bị tối đi
```

Ví dụ B.5 giảm độ tương phản bằng `g = f./2`. Viết `f // 2` trong Python thì một nửa số điểm của ảnh camera lệch 1 mức so với MATLAB, vì mọi giá trị lẻ bị làm tròn xuống thay vì lên. Lệch 1 mức thì khó thấy, nhưng tràn số thì thấy ngay:

```figure
cols: 2
/images/xla/fig/pa-ml-wrap.png | f + 60 trên uint8 của NumPy
/images/xla/fig/pa-ml-sat.png | Bão hòa như MATLAB
caption: Làm sáng ảnh camera thêm 60 mức. Trên uint8, NumPy quay vòng: bầu trời quá 255 thành số nhỏ và tối sẫm. Cách an toàn là đổi sang số thực, tính, rồi kẹp về 0 đến 255 trước khi đổi lại uint8.
```

Quy tắc chung: đổi ảnh sang số thực ngay khi đọc vào, tính mọi thứ bằng số thực, chỉ làm tròn và kẹp về 0 đến 255 ở bước cuối. Ví dụ B.6 của sách cũng làm như vậy: `double(f)/255` ở đầu và `uint8(ng*255)` ở cuối.

## Đọc, hiện và ghi ảnh

**Ví dụ B.4 và B.5** (tr.257-260) đọc ảnh bằng `imread`, hiện bằng `imshow` và ghi bằng `imwrite`. Bên Python có hai bẫy. OpenCV đọc ảnh màu theo thứ tự B, G, R. `plt.imshow` với ảnh xám thì tự co giãn từ giá trị nhỏ nhất tới lớn nhất của ảnh, nên một ảnh tối màu vẫn hiện như đủ tương phản.

```snippet
read
```

```output
Pillow: cỡ (240, 360, 3), kênh 0 là R
OpenCV kênh 0 = Pillow kênh 2: True
cvtColor BGR2RGB = Pillow: True
plt.imshow tự co giãn: clim = (90, 166)
ghi vmin, vmax: clim = (0.0, 255.0)
```

Ảnh `low` chỉ có xám từ 90 tới 166. Không ghi `vmin=0, vmax=255` thì 90 hiện thành đen và 166 thành trắng, nên không thấy ảnh thiếu tương phản. Theo tài liệu của MathWorks, `imshow` của MATLAB hiện ảnh số thực theo khoảng 0 đến 1, nên ảnh số thực có giá trị tới 255 sẽ hiện gần như trắng toàn bộ.

## Ảnh xám

### Kéo giãn tương phản và tách ngưỡng

**Ví dụ B.6** (tr.260-261) kéo giãn tương phản bằng ba đoạn thẳng qua hai điểm uốn $(r_1, s_1)$ và $(r_2, s_2)$, như bài [Tăng tương phản và tách ngưỡng](/#/lesson/xla-02). Cách gán theo điều kiện `ng(nf<r1) = ...` viết y hệt trong NumPy. `np.interp` làm cùng việc trong một dòng. **Ví dụ B.7** (tr.262) tách ngưỡng hai mức bằng hai lệnh gán có điều kiện.

```snippet
stretch
```

```output
ảnh vào:  xám 90..166
np.interp cho cùng kết quả: True
ảnh ra:   xám 15..242
```

```snippet
slice
```

```output
giá trị  10:  31.8% số điểm
giá trị 255:  27.3% số điểm
giá trị   0:  40.9% số điểm
```

Thứ tự hai lệnh gán quan trọng: điểm dưới 100 cũng dưới 160 nên đã được gán 255 trước, rồi bị ghi đè thành 10.

### Lọc bằng cửa sổ

**Ví dụ B.3 và B.8** (tr.257, 263-264) dựng các cửa sổ và lọc bằng `imfilter`. Theo tài liệu của MathWorks, khi không ghi tùy chọn, `imfilter` làm phép **tương quan**, coi điểm ngoài ảnh **bằng 0**, và trả về ảnh **cùng kiểu** với ảnh vào. `cv2.filter2D` cũng làm tương quan, nhưng ở biên thì lấy đối xứng. Bên trong ảnh hai cách cho cùng kết quả; ở mép thì khác hẳn.

```snippet
filter
```

```output
Gaussian 5 x 5, tâm 0.1621, tổng 1.0000
imfilter, ở góc: 88; cv2.filter2D: 199
bên trong: khác tối đa 0
BORDER_CONSTANT = imfilter: True
cửa sổ 11 x 11, trung bình cột đầu:
  đệm 0 58.2, phản xạ 107.7
```

```figure
cols: 2
/images/xla/fig/pa-ml-zero.png | Đệm 0, như imfilter
/images/xla/fig/pa-ml-reflect.png | Phản xạ, như cv2.filter2D
caption: Lọc trung bình 11 × 11. Coi ngoài ảnh bằng 0 thì mép ảnh bị kéo tối thành một khung đen. Cách xử lý biên được bàn ở bài Cửa sổ trượt.
```

Muốn giống MATLAB thì dùng `ndimage.correlate(..., mode="constant")`, hoặc `cv2.filter2D` với `borderType=cv2.BORDER_CONSTANT`: dòng cuối của kết quả cho thấy cách sau trùng từng điểm. Còn muốn biên tự nhiên hơn thì chọn lặp lại hoặc phản xạ, như bài [Cửa sổ trượt: nhân rồi cộng](/#/lesson/xla-21).

> [!book] Đối chiếu giáo trình
> Tr.264 viết `imfilter` "thực hiện phép tích chập hai chiều". Theo tài liệu của MathWorks, mặc định của `imfilter` là tương quan; muốn tích chập phải ghi thêm tùy chọn `'conv'`. Với cửa sổ đối xứng như cửa sổ trung bình hay Gaussian, hai phép cho cùng kết quả. Với cửa sổ Sobel, tích chập đổi dấu kết quả.

### Sobel và kiểu uint8

**Ví dụ B.9** (tr.264-265) tính độ lớn gradient Sobel bằng hai lệnh `Gc = double(imfilter(f,hc))` và `Gr = double(imfilter(f,hr))`. Ảnh `f` là `uint8`, nên theo quy tắc ở trên `imfilter` trả về `uint8`: mọi giá trị âm thành 0 **trước khi** được đổi sang `double`. Mà đạo hàm âm ở mọi cạnh tối dần theo chiều của cửa sổ. Mô phỏng quy tắc đó bằng Python:

```snippet
sobel
```

```output
điểm cạnh mạnh (> 100): 9137
  giữ được khi lọc trên uint8: 53.9%
Gc âm ở 45.7% số điểm
tích chập = -tương quan: True
```

```figure
cols: 2
/images/xla/fig/pa-ml-sobel.png | Tính bằng số thực
/images/xla/fig/pa-ml-sobel8.png | Lọc trên uint8 rồi mới đổi
caption: Độ lớn gradient Sobel của ảnh camera. Khi phần âm bị cắt về 0, chỉ còn khoảng một nửa số cạnh mạnh: nhiều mép tối dần sang phải hay xuống dưới bị mất hoặc mảnh đi.
```

Sửa bằng cách đổi sang số thực trước khi lọc: `imfilter(double(f), hc)` trong MATLAB, hoặc `f.astype(float)` trong Python. Cách tính đúng được giải thích ở bài [Roberts, Prewitt và Sobel](/#/lesson/xla-40).

> [!book] Đối chiếu giáo trình
> Mã của Ví dụ B.9 đổi sang `double` sau khi đã lọc trên ảnh `uint8`. Theo tài liệu của MathWorks về `imfilter`, phần âm khi đó đã bị cắt về 0, nên ảnh kết quả chỉ giữ cạnh theo một chiều của mỗi cửa sổ. Chúng tôi không chạy được MATLAB để đối chiếu Hình B.7; con số 53,9% ở trên là của bản mô phỏng. Nếu có MATLAB, hãy chạy thử cả hai cách và so, hoặc hỏi giảng viên.

### Hình thái, cân bằng lược đồ xám, lọc tần số

**Ví dụ B.10** (tr.265-266) nhị phân hóa ảnh rồi làm opening và closing với cấu tử 3 × 3, như bài [Opening và closing](/#/lesson/xla-05). Ở đây ta đảo ngẫu nhiên 3% số điểm của ảnh camera nhị phân để làm nhiễu rồi lọc lại.

```snippet
morph
```

```output
tỉ lệ điểm khác ảnh nhị phân gốc:
  có nhiễu 2.9%, sau lọc 1.9%
```

Nhiễu giảm nhưng không hết, vì opening và closing cũng xóa luôn những chi tiết mảnh của chính ảnh, chẳng hạn chân máy ảnh.

**Ví dụ B.11** (tr.266-267) cân bằng lược đồ xám bằng `histeq`. Theo tài liệu của MathWorks, `histeq(f)` mặc định đưa về 64 mức, còn `cv2.equalizeHist` dùng thang 256 mức, nên hai thư viện cho ảnh hơi khác nhau. `cv2.equalizeHist` cũng không dùng đúng công thức $s = \operatorname{round}\big((L-1)\,T(r)\big)$ của bài [Cân bằng lược đồ xám](/#/lesson/xla-03): nó trừ giá trị nhỏ nhất của hàm phân bố tích lũy trước khi chia, nên mức tối nhất của ảnh luôn thành 0.

```snippet
histeq
```

```output
ảnh vào: 77 mức xám, 90..166
cv2.equalizeHist: 64 mức, 0..255
trừ cdf nhỏ nhất, khác cv2: 0
không trừ: mức tối nhất thành 1
```

Cân bằng chỉ dời các mức xám, không tạo thêm mức mới: 77 mức vào thì ra tối đa 77 mức, ở đây còn 64 vì vài mức gần nhau bị gộp.

**Ví dụ B.12** (tr.268-270) lọc trong miền tần số với bộ lọc Butterworth $D_0 = 30$, bậc 2. Các hàm `fft2`, `fftshift`, `ifftshift`, `ifft2` có tên y hệt trong `np.fft`. Khác biệt là chỉ số: với ảnh cỡ chẵn, sau `fftshift` tần số 0 nằm ở chỉ số `M // 2` khi đếm từ 0, tức `M/2 + 1` khi đếm từ 1.

```snippet
freq
```

```output
phần ảo lớn nhất nhỏ hơn 1e-9: True
tâm lệch một mẫu: phần ảo tới 4.3
ảnh ra khác nhau tối đa 1 mức
độ lệch chuẩn: vào 73.2, ra 70.8
```

Đặt tâm bộ lọc đúng chỗ thì ảnh sau biến đổi ngược gần như không có phần ảo. Đặt lệch một mẫu như `cu = M/2` trong mã sách thì phần ảo tới 4,3, nhưng sau khi lấy phần thực ảnh chỉ khác tối đa 1 mức.

> [!book] Đối chiếu giáo trình
> Ví dụ B.12 có tên "Tách cạnh ảnh trong miền tần số", nhưng $H = 1/\big(1 + (d/D_0)^{2n}\big)$ là bộ lọc Butterworth **thông thấp**: nó làm mượt ảnh, không tách cạnh. Muốn tách cạnh thì dùng $1 - H$, như bài [Tách cạnh trong miền tần số](/#/lesson/xla-08). Tâm `cu = M/2` lệch một mẫu so với tâm phổ, như đã đo ở trên. Ngoài ra, dòng chú thích đầu hàm của Ví dụ B.11 và B.12 chép lại từ ví dụ về hình thái, và số Hình B.10 được dùng cho hai hình khác nhau ở tr.269 và tr.271. Các chỗ này không ảnh hưởng cách viết lại bằng Python.

## Ảnh màu

**Ví dụ B.13 và B.14** (tr.270-273) tách ba kênh màu và làm mượt từng kênh bằng cửa sổ trung bình 5 × 5. `f(:,:,1)` thành `f[..., 0]`, nhưng chỉ khi ảnh được đọc bằng Pillow; đọc bằng OpenCV thì kênh 0 là B.

```snippet
color
```

```output
ndim = 3
trung bình R, G, B: 159, 86, 51
từng kênh = cv2.blur: True
```

```figure
cols: 2
/images/xla/fig/pa-ml-coffee.png | Ảnh màu
/images/xla/fig/pa-ml-r.png | Kênh R
/images/xla/fig/pa-ml-g.png | Kênh G
/images/xla/fig/pa-ml-b.png | Kênh B
caption: Ba kênh của ảnh tách cà phê. Đĩa lót màu đỏ sáng ở kênh R và tối ở hai kênh kia; thành tách màu trắng sáng ở cả ba kênh.
```

**Ví dụ B.15 và B.16** (tr.273-275) làm việc trong mô hình HSV: giảm một nửa kênh V để ảnh tối đi, hoặc lọc riêng kênh H hay kênh V. Theo tài liệu của MathWorks, `rgb2hsv` cho cả ba kênh trong khoảng 0 đến 1, giống `skimage.color.rgb2hsv`. OpenCV thì khác: với ảnh `uint8`, H nằm từ 0 tới 179, tức góc màu chia đôi, còn S và V từ 0 tới 255.

```snippet
hsv
```

```output
skimage H: 0.0000, 0.3333, 0.6667
cv2 H:     0, 60, 120
cv2 S, V của đỏ: [255 255]
giảm V: trung bình 98.6 thành 49.4
H lệch dưới 0.02: 100.0% số điểm
```

```figure
cols: 2
/images/xla/fig/pa-ml-coffee.png | Ảnh gốc
/images/xla/fig/pa-ml-dark.png | Kênh V còn một nửa
caption: Giảm V giữ nguyên độ màu H: ảnh tối đi mà màu đỏ của đĩa vẫn là đỏ.
```

> [!book] Đối chiếu giáo trình
> Trong Ví dụ B.16, chú thích của bước thứ hai ghi "Áp dụng phép lọc trên kênh S", nhưng mã lọc kênh thứ ba, tức V, và lời giải thích ở tr.275 cũng nói kênh V. Chú thích ghi S không khớp với mã và lời giải thích, nên hãy đọc theo mã. Tên hàm của Ví dụ B.15 có chữ HSI trong khi ví dụ dùng HSV.

## Tự kiểm tra

**Câu 1.** Ảnh `uint8` có một điểm bằng 200. Cộng 100 vào ảnh thì điểm đó thành bao nhiêu trong MATLAB, và trong NumPy?

> [!hint] Gợi ý
> MATLAB bão hòa; NumPy quay vòng theo modulo 256.

> [!solution] Lời giải
> MATLAB cho 255. NumPy cho $300 - 256 = 44$.
>
> ```output
> câu 1: Python [44], MATLAB [255]
> ```

**Câu 2.** Viết bằng NumPy lệnh MATLAB `g = uint8(double(f)*1.5)` sao cho ra đúng như MATLAB.

> [!hint] Gợi ý
> Ba việc: tính bằng số thực, làm tròn nửa ra xa 0, kẹp về 0 đến 255. Đừng dùng `np.round`.

> [!solution] Lời giải
> `np.clip(np.floor(f.astype(float) * 1.5 + 0.5), 0, 255).astype(np.uint8)`. Mọi giá trị đều không âm nên cộng 0,5 rồi lấy phần nguyên là làm tròn nửa ra xa 0.
>
> ```output
> câu 2: khớp uint8(double(f)*1.5): True
> ```

**Câu 3.** Đọc ảnh tách cà phê bằng `cv2.imread` rồi hiện thẳng bằng `plt.imshow`. Đĩa lót màu đỏ sẽ hiện thành màu gì?

> [!solution] Lời giải
> Matplotlib hiểu kênh 0 là R, nhưng OpenCV để B ở kênh 0, nên đỏ và lam đổi chỗ: đĩa lót hiện thành màu lam. Gọi `cv2.cvtColor(img, cv2.COLOR_BGR2RGB)` trước khi hiện.
>
> ```output
> câu 3: điểm (147, 28, 6) hiện thành (6, 28, 147)
> ```

**Câu 4.** Giảng viên hỏi: "Đổi tương quan thành tích chập với cửa sổ Sobel thì ảnh độ lớn gradient có đổi không?"

> [!solution] Gợi ý trả lời
> Không, nếu tính bằng số thực: tích chập chỉ đổi dấu kết quả, bình phương thì như nhau. Nhưng nếu lọc trên `uint8` như Ví dụ B.9 thì có: phần bị cắt về 0 đổi từ cạnh tối dần sang cạnh sáng dần, nên ảnh kết quả giữ những cạnh khác nhau.

> [!sources]
> - Lê Thanh Hà, Giáo trình Xử lý ảnh: phụ lục B, tr.254-275, Ví dụ B.1-B.16.
> - Tài liệu MathWorks cho `imfilter`, số nguyên trong MATLAB, `histeq`, `rgb2hsv` và `imshow`, truy cập ngày 22/12/2026.
> - Tài liệu NumPy, SciPy (`scipy.ndimage`), OpenCV và scikit-image (`skimage.color`); mọi khác biệt nêu trong bài đều được đo bằng file ví dụ.
> - Ảnh camera: Lav Varshney, CC0; ảnh tách cà phê: Rachel Michetti, Pikolo Espresso Bar, CC0 (xem `public/images/xla/samples/LICENSES.md`).
