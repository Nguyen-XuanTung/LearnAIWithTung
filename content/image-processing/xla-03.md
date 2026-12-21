---
id: xla-03
title: Cân bằng lược đồ xám
format: lecture
---

Ảnh tên lửa chụp đêm dồn gần hết điểm vào phần tối của thang xám. Ở bài [Tăng tương phản và tách ngưỡng](/#/lesson/xla-02), kéo giãn min-max gần như không đổi gì ảnh này, vì vài đốm đèn đã chạm mức 255. Cân bằng lược đồ xám (histogram equalization) chọn phép biến đổi **tự động từ chính lược đồ của ảnh**, không cần ta chọn tham số nào (mục 3.4.2, tr.76-80).

```figure
cols: 2
/images/xla/fig/c3-hist-dark.png | Ảnh gốc | hist
/images/xla/fig/c3-eq-rocket.png | Sau cân bằng | hist
caption: Ảnh tên lửa của SpaceX (public domain), ảnh xám 0..255. Sau cân bằng, tháp phóng và mây hiện rõ; lược đồ trải ra gần hết thang. Cùng ý với Hình 3.17 của sách.
```

## Ý tưởng: đặt mỗi mức xám theo thứ hạng

Ta cần một phép đổi mức xám $s = T(r)$. Sách đặt hai điều kiện (tr.76):

- (a) $T$ **tăng dần**: điểm nào tối hơn trước thì không sáng hơn sau, ảnh không bị đảo sáng tối.
- (b) Kết quả vẫn nằm trong thang xám.

Nên đặt mỗi mức xám cũ vào đâu trên thang mới? Một cách tự nhiên là theo thứ hạng. Với mỗi mức $r_k$, hỏi: **bao nhiêu phần điểm ảnh tối hơn hoặc bằng nó?** Nếu 25% số điểm có mức từ 2 trở xuống thì đặt mức 2 ở vị trí 25% của thang mới. Làm vậy với mọi mức thì mỗi đoạn của thang mới chứa số điểm tỉ lệ với độ dài của đoạn, tức là phân bố đều.

Tỉ lệ "tối hơn hoặc bằng" chính là lược đồ chuẩn hóa cộng dồn, công thức (3.28), tr.78:

$$
T(r_k) = \sum_{j=0}^{k} p(r_j) = \sum_{j=0}^{k} \frac{n_j}{n}, \qquad k = 0, 1, \dots, L-1
$$

$T(r_k)$ nằm trong $[0, 1]$. Đổi thành mức xám bằng cách nhân với $L - 1$ rồi làm tròn:

$$
s_k = \operatorname{round}\big((L - 1)\, T(r_k)\big)
$$

Chỗ nào nhiều điểm thì $T$ tăng vọt, các mức kề nhau bị kéo ra xa. Chỗ nào ít điểm thì $T$ gần như đứng yên, các mức bị dồn lại. Đường cong $T$ của ảnh tên lửa cho thấy rõ:

```figure
cols: 1
/images/xla/fig/c3-eq-curve.png | Hàm biến đổi của ảnh tên lửa
caption: Đường xanh là s = 255 T(r), đường nét đứt là giữ nguyên. Khoảng tối 20..100, nơi dồn phần lớn số điểm, bị kéo dãn ra gần hết thang; phần sáng trên 120 rất ít điểm nên bị nén sát mức 255. Số liệu cụ thể ở mục Trên ảnh thật.
```

> [!deep] Đào sâu: vì sao ra phân bố đều (tr.76-78)
> Coi mức xám là biến ngẫu nhiên liên tục $r \in [0, 1]$ với mật độ $p_r(r)$. Sách chọn (3.24): $s = T(r) = \int_0^r p_r(w)\, dw$, tức hàm phân phối tích lũy. Theo (3.23), $p_s(s) = p_r(r) \lvert dr/ds \rvert$. Đạo hàm (3.25) cho $ds/dr = p_r(r)$, thế vào được (3.26): $p_s(s) = 1$ trên $[0, 1]$, một phân bố đều, bất kể $p_r$ ban đầu thế nào.
>
> Thử bằng số với $p_r(r) = 2r$ (nhiều điểm sáng): $T(r) = r^2$.
>
> ```snippet
> continuous
> ```
>
> ```output
> r, số điểm trong 5 khoảng bằng nhau: [4008, 12037, 20087, 27834, 36034]
> s, số điểm trong 5 khoảng bằng nhau: [19955, 20184, 19904, 19868, 20089]
> ```
>
> Trước biến đổi, số điểm tăng dần theo độ sáng; sau biến đổi, năm khoảng gần bằng nhau. Với ảnh số, mức xám rời rạc nên chỉ được gần đều, như phần sau cho thấy.

## Tính tay từng bước

Ảnh 3 bit $A$ từ bài [Lược đồ xám](/#/lesson/xla-24), $L - 1 = 7$:

```matrix
[A | shade=7]
2 3 3 2
3 4 4 3
3 4 5 3
2 4 5 2
```

Chỉ cần tính cho các mức có trong ảnh. Cột $T$ là $p$ cộng dồn từ trên xuống:

```snippet
hand
```

```output
r = 2: n = 4, T = 4/16 = 0.250, 7T = 1.750
r = 3: n = 6, T = 10/16 = 0.625, 7T = 4.375
r = 4: n = 4, T = 14/16 = 0.875, 7T = 6.125
r = 5: n = 2, T = 16/16 = 1.000, 7T = 7.000
ánh xạ: {2: 2, 3: 4, 4: 6, 5: 7}
ảnh mới: [[2, 4, 4, 2], [4, 6, 6, 4], [4, 6, 7, 4], [2, 6, 7, 2]]
lược đồ mới: [0, 0, 4, 0, 6, 0, 4, 2]
```

```figure
cols: 2
/images/xla/fig/c3-eq-bars-before.png | Trước: mức 2..5
/images/xla/fig/c3-eq-bars-after.png | Sau: mức 2..7
caption: Các cột được dời ra xa nhau nhưng giữ nguyên chiều cao: 4, 6, 4, 2. Lược đồ mới rộng hơn nhưng không phẳng.
```

Hai điều đáng để ý:

- Mức tối nhất vẫn là 2, không bị kéo về 0. Lý do nằm ngay trong ý tưởng: 25% số điểm ở mức 2, nên mức 2 được đặt ở khoảng 25% của thang. Cân bằng lược đồ **không** giống kéo giãn min-max.
- Lược đồ mới vẫn lồi lõm. Sáu điểm mức 3 cùng đi tới mức 4: phép biến đổi đổi tên cả một cột, không chia một cột ra nhiều mức. Đây là câu trả lời cho bài tập 3.4 (tr.86): vì sao lược đồ sau cân bằng không phẳng tuyệt đối.

## Nhân với L hay L − 1

```snippet
scale_L
```

```output
nhân L - 1 = 7: {2: 2, 3: 4, 4: 6, 5: 7}
nhân L = 8:     {2: 2, 3: 5, 4: 7, 5: 8}
```

> [!book] Đối chiếu giáo trình
> Thuật toán ở Hình 3.16 (tr.79) viết bước ánh xạ là $S[r] = \operatorname{round}(T[r] \cdot L)$, tức nhân với $L$. Với ví dụ trên, mức 5 thành 8, mà ảnh 3 bit chỉ có mức 0 tới 7. Các vòng lặp "For k = 1 to L" và "For r = 0 to L" cũng chạy quá chỉ số cuối $L - 1$ một bước.
>
> Bài này nhân với $L - 1$ để kết quả luôn nằm trong thang, như phần lớn tài liệu và như OpenCV. Khi làm bài kiểm tra, hãy dùng quy ước giảng viên dạy trên lớp và ghi rõ mình nhân với số nào.

## Cân bằng thêm một lần nữa

```snippet
twice
```

```output
ánh xạ lần hai: {2: 2, 4: 4, 6: 6, 7: 7}
ảnh không đổi: True
nhân L, lần hai cũng không đổi: True
```

Đây không phải trùng hợp. Sau lần đầu, các điểm đang ở mức $s_k$ chính là các điểm trước đó ở mức $r_k$ (cùng các mức bị gộp vào), nên tỉ lệ điểm tối hơn hoặc bằng $s_k$ vẫn là $T(r_k)$. Nhân và làm tròn lại cho đúng $s_k$.

> [!book] Đối chiếu giáo trình
> Bài tập 3.5 (tr.86) yêu cầu chứng minh rằng cân bằng lần thứ hai cho kết quả *không* giống hệt lần thứ nhất. Phép tính và lập luận ở trên cho thấy với cùng một quy tắc làm tròn, kể cả khi nhân $L$ như Hình 3.16, lần hai giữ nguyên ảnh. Có thể đề muốn hỏi theo một quy ước khác mà sách chưa ghi rõ. Hãy hỏi lại giảng viên ý của đề trước khi làm bài này.

## Trên ảnh thật: được gì, mất gì

```snippet
rocket
```

```output
ảnh gốc: trung bình 61.0, độ lệch chuẩn 29.9, 98% số điểm trong 18..187
kéo giãn min-max: trung bình 60.2, độ lệch chuẩn 30.0, 98% số điểm trong 17..187
cân bằng: trung bình 129.0, độ lệch chuẩn 73.3, 98% số điểm trong 3..252
số mức xám có dùng: 255 -> 103
khoảng 20..100 chứa 91.5% số điểm, thành 4..237
trên 120 chỉ có 3.4% số điểm, thành 246..255
```

```figure
cols: 3
/images/xla/fig/c4-con-rocket-minmax.png | Kéo giãn min-max | hist
/images/xla/fig/c4-con-rocket-pct.png | Kéo giãn 1%..99% | hist
/images/xla/fig/c3-eq-rocket.png | Cân bằng lược đồ | hist
caption: Cùng ảnh tên lửa. Min-max gần như không đổi gì vì ảnh đã có điểm 1 và 255. Kéo giãn theo phân vị (bài Tăng tương phản và tách ngưỡng) khá hơn. Cân bằng trải lược đồ rộng nhất, nhưng lược đồ thành các vạch thưa: nhiều mức xám bị bỏ trống.
```

Được: ảnh sáng lên, độ lệch chuẩn tăng từ 29,9 lên 73,3; khoảng 20..100 chứa 91,5% số điểm được trải ra thành 4..237. Mất: số mức xám có dùng giảm từ 255 xuống 103. Các mức hiếm nằm cạnh nhau bị gộp chung vào một mức, chi tiết giữa chúng mất hẳn.

Cái giá thứ hai: cân bằng kéo giãn **mọi** chênh lệch nhỏ ở vùng đông điểm, kể cả nhiễu. Ảnh camera vốn đã đủ tương phản; bầu trời của nó gần như đều màu nhưng có rất nhiều điểm, nên bị kéo giãn mạnh:

```snippet
sky
```

```output
bầu trời, độ lệch chuẩn: 4.28 -> 13.56
mức 195 và 208 thành 186 và 229
```

```figure
cols: 3
/images/xla/fig/c3-eq-sky-box.png | Vùng đo trên ảnh camera
/images/xla/fig/c3-eq-sky-orig.png | Bầu trời, gốc | pixelated
/images/xla/fig/c3-eq-sky.png | Bầu trời, sau cân bằng | pixelated
caption: Vùng trời 50 × 100 điểm, phóng to 3 lần. Khoảng 195..208 bị kéo ra thành 186..229: bầu trời vốn trông đều màu lộ ra vệt sáng dần từ trên xuống và các hạt nhỏ.
```

Cân bằng lược đồ là công cụ tự động tốt cho ảnh tối hoặc thiếu tương phản; với ảnh đã đủ tương phản, kết quả thường gắt hơn. Thử với các phiên bản khác nhau trong mô phỏng. Biểu đồ dẹt dưới mỗi lược đồ là $T(r)$; sau cân bằng nó bám sát đường chéo, dấu hiệu của phân bố gần đều.

```sim
histogram-eq
```

## Trong thư viện

```snippet
opencv
```

```output
cv2.equalizeHist khác cách của bài tối đa 1 mức
cv2 dùng (c - c_min) / (n - c_min): True
```

`cv2.equalizeHist` trừ đi số điểm của mức tối nhất có trong ảnh ($c_{\min}$) trước khi chia, nên mức tối nhất luôn thành 0. Khác biệt với (3.28) nhân $L - 1$ chỉ là 1 mức trên ảnh này. Hàm chỉ nhận ảnh 8 bit một kênh.

## Tự kiểm tra

**Câu 1.** Ảnh 3 bit chụp tối $B$. Lập bảng ánh xạ cân bằng (nhân $L - 1 = 7$) và viết ảnh kết quả.

```matrix
[B | shade=7]
0 1 1 0
1 2 2 1
1 2 3 1
0 1 1 4
```

> [!hint] Gợi ý
> Đếm: mức 0 có 3 điểm, mức 1 có 8 điểm. Cộng dồn rồi nhân 7: $T(0) = 3/16$, $7 \cdot 3/16 = 1{,}3125$.

> [!solution] Lời giải
> | $r_k$ | $n_k$ | $T(r_k)$ | $7\,T(r_k)$ | $s_k$ |
> |---|---|---|---|---|
> | 0 | 3 | 3/16 | 1,3125 | 1 |
> | 1 | 8 | 11/16 | 4,8125 | 5 |
> | 2 | 3 | 14/16 | 6,125 | 6 |
> | 3 | 1 | 15/16 | 6,5625 | 7 |
> | 4 | 1 | 16/16 | 7 | 7 |
>
> ```output
> ánh xạ: {0: 1, 1: 5, 2: 6, 3: 7, 4: 7}
> ảnh mới: [[1, 5, 5, 1], [5, 6, 6, 5], [5, 6, 7, 5], [1, 5, 5, 7]]
> ```
>
> Ảnh sáng lên rõ vì mức 1 chiếm một nửa số điểm, được đẩy lên gần giữa thang. Hai mức 3 và 4 bị gộp chung thành 7: ảnh mất một mức xám.

**Câu 2.** Cân bằng thêm một lần cho ảnh kết quả của câu 1. Ảnh có đổi không?

> [!solution] Lời giải
> Lược đồ mới: mức 1 có 3 điểm, mức 5 có 8, mức 6 có 3, mức 7 có 2. Cộng dồn 3/16, 11/16, 14/16, 16/16, nhân 7 rồi làm tròn được 1, 5, 6, 7: ánh xạ giữ nguyên mọi mức.
>
> ```output
> lần hai không đổi: True
> ```

**Câu 3.** Ảnh 3 bit mà mọi điểm đều có mức 3. Cân bằng lược đồ biến nó thành gì? Có hợp lý không?

> [!solution] Lời giải
> Lược đồ chỉ có một cột, $T(3) = 1$, nên mọi điểm thành 7:
>
> ```output
> ảnh toàn mức 3 thành: {3: 7}
> ```
>
> Đúng theo công thức nhưng vô nghĩa về thị giác: ảnh không có chi tiết nào để kéo giãn. `cv2.equalizeHist` xử lý trường hợp này riêng: ảnh một mức được giữ nguyên.

**Câu 4.** Giảng viên hỏi: "Cân bằng lược đồ khác kéo giãn tương phản tuyến tính ở điểm nào?"

> [!solution] Gợi ý trả lời
> Kéo giãn tuyến tính dùng một đường thẳng (hoặc vài đoạn thẳng) do người dùng chọn, giữ nguyên khoảng cách tương đối giữa các mức. Cân bằng lược đồ dùng đường cong $T$ tính từ lược đồ của chính ảnh: vùng nhiều điểm bị kéo giãn, vùng ít điểm bị nén. Nó tự động nhưng có thể gộp mức hiếm và làm nổi nhiễu.

**Câu 5.** Vì sao sau cân bằng, lược đồ của ảnh số thường không phẳng (bài tập 3.4)?

> [!solution] Gợi ý trả lời
> Phép cân bằng đổi theo từng mức, không theo từng điểm. Mọi điểm cùng một mức đi chung tới một mức mới, nên mỗi cột chỉ được dời chỗ, không bị chia nhỏ; phép làm tròn còn có thể gộp vài cột thành một. Chỉ khi mức xám liên tục, như trong chứng minh (3.23)-(3.26), kết quả mới đều tuyệt đối.

> [!sources]
> - Lê Thanh Hà, *Giáo trình Xử lý ảnh*, mục 3.4.2, tr.76-80: công thức (3.22)-(3.29), Hình 3.16, Hình 3.17; bài tập 3.4-3.5, tr.86.
> - Ảnh mẫu từ bộ dữ liệu scikit-image, nguồn và giấy phép ghi trong `public/images/xla/samples/LICENSES.md`.
> - OpenCV, tài liệu `equalizeHist`.
