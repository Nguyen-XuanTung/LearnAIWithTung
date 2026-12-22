---
id: xla-44
title: Độ đo thông tin và chất lượng ảnh
format: lecture
---

Bài [Vì sao nén được ảnh](/#/lesson/xla-43) cho thấy một bộ mã khéo chọn ghi được ảnh bốn mức bằng 1,9 bit mỗi điểm thay vì 2. Câu hỏi tự nhiên tiếp theo: **xuống được tới đâu?** Có một con số mà không bộ mã nào vượt qua được, gọi là entropy (tr.207-208). Nửa sau của bài trả lời câu hỏi ngược lại: khi nén có mất mát, **mất bao nhiêu**? (tr.209-210)

## Lượng thông tin của một sự kiện

Tin "sáng nay mặt trời mọc" không cho ta biết gì mới, vì ai cũng chắc nó xảy ra. Tin "hôm nay trúng số" thì bất ngờ, nên mang nhiều thông tin. Lý thuyết thông tin đo đúng cảm giác đó: sự kiện càng hiếm thì càng nhiều thông tin. Một sự kiện $x$ có xác suất $P(x)$ mang lượng thông tin (7.5):

$$
I(x) = \log_2 \frac{1}{P(x)} = -\log_2 P(x)
$$

Lấy log cơ số 2 thì đơn vị là **bit**.

```output
P = 1.0   I = 0.000 bit
P = 0.5   I = 1.000 bit
P = 0.25  I = 2.000 bit
P = 0.1   I = 3.322 bit
```

Sự kiện chắc chắn xảy ra mang 0 bit: biết trước rồi thì không ai cần báo. Tung đồng xu ra mặt ngửa, $P = 1/2$, mang đúng 1 bit (tr.208): một câu trả lời có hoặc không. Xác suất giảm một nửa thì thông tin thêm 1 bit.

## Entropy: số bit trung bình tối thiểu

Một nguồn phát ra các ký hiệu $x_1, \dots, x_n$ độc lập với xác suất $P(x_i)$. Lượng thông tin trung bình của nguồn là **entropy** (7.6):

$$
H = -\sum_{i=1}^{n} P(x_i) \log_2 P(x_i)
$$

Coi ảnh là một nguồn, mỗi điểm ảnh là một ký hiệu, $P(k)$ là tỉ lệ điểm ảnh có mức $k$ (7.7):

$$
\tilde{H} = -\sum_{k=0}^{L-1} P(k) \log_2 P(k)
$$

Mức nào không xuất hiện thì bỏ qua, vì $P \log_2 P \to 0$ khi $P \to 0$. Lý thuyết thông tin chỉ ra: **không cách ghi nào dùng ít hơn $\tilde{H}$ bit mỗi điểm** nếu mỗi điểm được mã theo mức xám của riêng nó (tr.208).

**Tính tay.** Ảnh bốn mức với tỉ lệ 0,5; 0,25; 0,15 và 0,1:

$$
H = 0{,}5 \cdot 1 + 0{,}25 \cdot 2 + 0{,}15 \cdot 2{,}737 + 0{,}1 \cdot 3{,}322 \approx 1{,}743
$$

```output
entropy H = 1.7427 bit
mã 1, 2, 3, 3 bit: L_avg = 1.75 bit
R so với 8 bit: 0.7812
H lớn nhất với 4 mức: 2 bit
```

Bộ mã dài 1, 2, 3, 3 bit đạt 1,75 bit, chỉ hơn giới hạn 0,0073 bit. Giáo trình làm ví dụ tương tự với một ảnh bốn mức khác: entropy 1,444 bit, bộ mã của sách đạt 1,535 bit (tr.207-209).

```figure
/images/xla/fig/c7-q-hbin.png | Entropy của nguồn hai ký hiệu theo xác suất p
caption: Hai ký hiệu ngang nhau thì entropy lớn nhất, đúng 1 bit. Một ký hiệu càng áp đảo, entropy càng nhỏ, và về 0 khi chỉ còn một ký hiệu.
```

Entropy lớn nhất khi mọi mức đều nhau: với $L$ mức là $\log_2 L$ bit. Lược đồ xám càng lệch, entropy càng nhỏ, ảnh càng nén được nhiều.

```snippet
info
```

> [!book] Đối chiếu giáo trình
> Trong (7.7), tr.208, tổng được in là chạy theo $i$ từ 1 tới $L-1$, trong khi biến trong tổng là $k$. Đúng ra tổng chạy theo $k$ từ 0 tới $L-1$, để mức xám 0 cũng được tính. Ví dụ 1,444 bit của sách đã tính lại và đúng.

## Giới hạn đó áp dụng cho cái gì

```output
ảnh camera: H = 7.151 bit/điểm
ảnh hiệu theo hàng: H = 4.706 bit/điểm
bz2 trên ảnh camera: 4.767 bit/điểm
ảnh một màu: H = 0.000 bit/điểm
```

Ảnh camera có entropy 7,151 bit mỗi điểm, vậy mà bz2, một bộ nén không mất thông tin có sẵn trong Python, ghi nó bằng 4,8 bit. Không mâu thuẫn: giáo trình gọi $\tilde{H}$ là độ đo thông tin **dưới góc nhìn cường độ sáng của từng điểm** (tr.208). Giới hạn đó chỉ dành cho cách mã từng điểm riêng lẻ theo lược đồ xám. bz2 nhìn cả các chuỗi điểm lặp lại, tức dùng thêm dư thừa không gian. Đổi sang ảnh hiệu cũng vậy: entropy giảm còn 4,706 bit, vì điểm ảnh đã được đoán từ láng giềng.

```snippet
image
```

## Đo mức sai khác: độ đo khách quan

Nén có mất mát thì ảnh giải nén $\tilde{f}$ khác ảnh gốc $f$. Độ đo **khách quan** tính sai khác bằng công thức (tr.209):

- **Tổng sai khác tuyệt đối** (SAD) (7.8):

$$
E_{SAD} = \sum_{y=1}^{M} \sum_{x=1}^{N} \lvert f(x, y) - \tilde{f}(x, y) \rvert
$$

- **Căn sai số bình phương trung bình** (RMSE) (7.9):

$$
E_{RMSE} = \Bigl[ \frac{1}{MN} \sum_{y} \sum_{x} \bigl(f - \tilde{f}\bigr)^2 \Bigr]^{1/2}
$$

- **Tỉ số tín hiệu trên nhiễu** dạng bình phương trung bình (7.10), tr.210: năng lượng của ảnh giải nén chia năng lượng sai khác,

$$
E_{MS} = \frac{\sum_{y} \sum_{x} \tilde{f}^2}{\sum_{y} \sum_{x} (f - \tilde{f})^2}
$$

SAD cộng dồn trên cả ảnh nên ảnh càng lớn thì SAD càng lớn; vì vậy SAD hợp để so các khối cùng cỡ (tr.209). RMSE là sai khác trung bình, không phụ thuộc cỡ ảnh. $E_{MS}$ càng **lớn** càng tốt, thường được ghi theo decibel, $10 \log_{10} E_{MS}$.

Đo hai bản lượng tử hóa lại của ảnh camera trong bài [Vì sao nén được ảnh](/#/lesson/xla-43):

```output
ảnh         SAD   RMSE   E_MS     dB
5 bit    128902   2.32   4111  36.14
3 bit    543574   9.47    249  23.96
PSNR 5 bit: 40.82 dB
cv2.PSNR cho cùng số: 40.82 dB
```

Ba độ đo đều xếp bản 5 bit tốt hơn hẳn bản 3 bit.

> [!note] PSNR
> Nhiều tài liệu và thư viện dùng PSNR, tỉ số giữa bình phương mức lớn nhất 255 và bình phương RMSE, tính theo decibel: $10 \log_{10}(255^2/E_{RMSE}^2)$. PSNR không có trong giáo trình, nhưng là con số hay gặp nhất khi so các bộ nén. OpenCV có sẵn hàm `cv2.PSNR`, cho đúng số tính tay.

```snippet
quality
```

## Mắt người mới là người chấm cuối

Độ đo khách quan tiện, nhưng ảnh nén là để người xem (tr.210). Hai ảnh dưới đây có **cùng RMSE** so với ảnh gốc:

```output
tối đi 8 mức: RMSE = 7.910
thêm nhiễu:   RMSE = 7.910
```

```figure
cols: 3
/images/xla/fig/c7-rd-cam.png | Ảnh gốc
/images/xla/fig/c7-q-shift.png | Tối đi 8 mức
/images/xla/fig/c7-q-noise.png | Thêm nhiễu
caption: Hai ảnh sai khác cùng một RMSE 7,91. Ảnh tối đi gần như không phân biệt được với ảnh gốc khi đứng riêng; ảnh nhiễu lộ hạt rõ trên bầu trời.
```

Vì vậy giáo trình nêu thêm độ đo **chủ quan**: cho người xem so $\tilde{f}$ với $f$ và cho điểm theo thang $-3$ tới $3$, ứng với rất tồi, tồi, hơi tồi, như nhau, hơi tốt hơn, tốt hơn, tốt hơn nhiều (tr.210). Bài [Chuẩn nén JPEG](/#/lesson/xla-14) dùng cả hai loại độ đo.

```snippet
same
```

## Tự kiểm tra

**Câu 1.** Tính entropy của nguồn hai ký hiệu khi hai xác suất là 0,5 và 0,5; rồi khi là 0,9 và 0,1.

> [!hint] Gợi ý
> $\log_2 0{,}9 \approx -0{,}152$ và $\log_2 0{,}1 \approx -3{,}322$.

> [!solution] Lời giải
> Trường hợp đầu: $H = -2 \cdot 0{,}5 \log_2 0{,}5 = 1$ bit. Trường hợp sau: $H = 0{,}9 \cdot 0{,}152 + 0{,}1 \cdot 3{,}322 \approx 0{,}469$ bit. Một mã mỗi ký hiệu một bit vẫn tốn 1 bit, phí hơn một nửa. Mã số học ở mục 7.2.2 của sách nhắm đúng chỗ này.
>
> ```output
> câu 1: H = 1 bit, H = 0.469 bit
> ```

**Câu 2.** Khối gốc $f$ có hai hàng $[10, 10]$ và $[20, 20]$; khối giải nén $\tilde{f}$ có hai hàng $[12, 10]$ và $[20, 16]$. Tính SAD và RMSE.

> [!hint] Gợi ý
> Các hiệu là $-2, 0, 0, 4$.

> [!solution] Lời giải
> SAD $= 2 + 0 + 0 + 4 = 6$. RMSE $= \sqrt{(4 + 16)/4} = \sqrt{5} \approx 2{,}236$.
>
> ```output
> câu 2: SAD = 6, RMSE = 2.236
> ```

```snippet
check
```

**Câu 3** (hỏi miệng). Ảnh camera có entropy 7,151 bit mỗi điểm. Vì sao bz2 vẫn ghi được nó bằng 4,8 bit mỗi điểm mà không mất gì?

> [!solution] Lời giải
> Entropy (7.7) chỉ là giới hạn cho cách mã từng điểm độc lập theo lược đồ xám. bz2 tìm các chuỗi lặp lại, tức tận dụng việc điểm ảnh giống láng giềng, thứ mà lược đồ xám không thấy. Muốn so cho công bằng phải tính entropy của dạng dữ liệu mà bộ mã thực sự ghi, chẳng hạn ảnh hiệu.

**Câu 4** (hỏi miệng). Khi nào nên dùng SAD, khi nào nên dùng RMSE?

> [!solution] Lời giải
> SAD cộng dồn nên phụ thuộc cỡ ảnh; nó hợp để so các khối cùng cỡ, như khi tìm khối giống nhất trong nén video, và tính rất nhanh vì không cần bình phương. RMSE là sai khác trung bình nên so được giữa các ảnh khác cỡ, và phạt nặng hơn những sai khác lớn.

> [!sources]
> - Lê Thanh Hà, Giáo trình Xử lý ảnh: mục 7.1.4-7.1.5, tr.207-210; công thức (7.5)-(7.10).
> - OpenCV, `cv2.PSNR`.
> - Ảnh camera: Lav Varshney, CC0 (xem `public/images/xla/samples/LICENSES.md`).
