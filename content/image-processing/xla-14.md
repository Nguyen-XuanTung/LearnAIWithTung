---
id: xla-14
title: Nén JPEG và biến đổi cosin rời rạc
format: lecture
---

Bài Nén ảnh: entropy và mã không mất thông tin dừng ở một giới hạn: không mã nào xuống dưới entropy. Với ảnh camera, kể cả khi đã dùng mã dự đoán, giới hạn đó vẫn quanh 4,5 bit mỗi điểm ảnh. Muốn nén mạnh hơn nữa, phải chấp nhận **bỏ bớt thông tin**, nhưng bỏ đúng chỗ mắt không để ý.

JPEG (1987, tr.218) làm đúng việc đó. Theo giáo trình, nó nén được tới khoảng 20:1 mà mắt khó phân biệt ảnh nén với ảnh gốc. Bài này đi qua từng bước của JPEG (Hình 7.9, tr.219):

1. Đổi ảnh màu sang một hệ tách độ sáng khỏi màu (YUV hoặc YIQ), lấy mẫu thưa hơn ở hai kênh màu vì mắt kém nhạy với màu hơn với độ sáng.
2. Chia mỗi kênh thành các khối 8 × 8.
3. Biến đổi cosin rời rạc (DCT) từng khối.
4. Lượng tử hóa các hệ số DCT. **Đây là bước duy nhất làm mất thông tin.**
5. Quét zig-zag, mã hệ số DC bằng hiệu với khối trước, mã các hệ số AC bằng mã loạt dài, rồi mã Huffman.

Hai bước đầu đã có ở bài Ảnh màu và các hệ màu. Bài này tập trung vào bước 3 đến 5, trên kênh độ sáng.

## Biến đổi cosin rời rạc

### Vì sao cần một phép biến đổi

Trong một khối 8 × 8 của ảnh tự nhiên, các điểm ảnh thường gần giống nhau. Nếu ghi thẳng 64 giá trị, số nào cũng quan trọng ngang nhau, bỏ số nào cũng làm hỏng một điểm ảnh. DCT ghi lại khối đó theo một cách khác: **bao nhiêu phần trung bình, bao nhiêu phần dao động chậm, bao nhiêu phần dao động nhanh**. Với khối mượt, gần như toàn bộ nằm ở phần trung bình và vài dao động chậm. Các dao động nhanh gần bằng 0, và mắt cũng khó thấy chúng (tr.205, tr.246). Bỏ chúng đi là nén.

### Ma trận biến đổi

DCT của một khối vuông $X$ kích thước $n \times n$ viết gọn bằng một ma trận $A$ (A.50)-(A.51), tr.246:

$$
Y = A X A^T, \qquad X = A^T Y A
$$

với các phần tử (A.52):

$$
A_{ij} = C_i \cos\frac{(2j+1)\,i\,\pi}{2n}, \qquad C_0 = \sqrt{1/n},\quad C_i = \sqrt{2/n} \ (i > 0)
$$

Mỗi hàng $i$ của $A$ là một hàm cosin lấy mẫu tại $n$ điểm, hàng sau dao động nhanh hơn hàng trước nửa chu kỳ. Với $n = 4$:

```output
    0.500   0.500   0.500   0.500
    0.653   0.271  -0.271  -0.653
    0.500  -0.500  -0.500   0.500
    0.271  -0.653   0.653  -0.271
A A^T = I: True
```

Hàng đầu là hằng số: nhân với nó là lấy trung bình. Hàng hai đi từ dương sang âm một lần, hàng ba đổi dấu hai lần, hàng bốn ba lần. Dòng cuối cho thấy $A A^T = I$: các hàng vuông góc với nhau và có độ dài 1. Vì thế biến đổi ngược chỉ là nhân với $A^T$, không cần nghịch đảo ma trận, và không mất gì ở bước này.

> [!book] Đối chiếu giáo trình
> Ma trận 4 × 4 in ở (A.55), tr.247, có hai dấu sai. Theo (A.52), hàng thứ hai phải là $0{,}653;\ 0{,}271;\ -0{,}271;\ -0{,}653$ (sách in $+0{,}271$ ở vị trí thứ ba), và hàng thứ tư phải là $0{,}271;\ -0{,}653;\ 0{,}653;\ -0{,}271$ (sách in $-0{,}653;\ 0{,}271$ ở hai vị trí cuối). Có thể tự kiểm tra: với ma trận in trong sách, hàng hai không vuông góc với hàng một. Bài tập 7.7 nhắc tới "ma trận chuyển đổi DCT trong biểu thức (7.19)", nhưng (7.19) là một khối ảnh 8 × 8; ma trận cần dùng là (A.55) đã sửa dấu như trên.

### Tính tay: bài tập 7.7, câu a và b

Bài tập 7.7 (tr.230) cho khối 4 × 4:

$$
X = \begin{bmatrix} 7 & 6 & 6 & 6 \\ 6 & 6 & 6 & 5 \\ 6 & 6 & 5 & 5 \\ 6 & 5 & 5 & 4 \end{bmatrix}
$$

**Hệ số DC.** $Y_{00} = \sum_{i,j} A_{0i} X_{ij} A_{0j} = 0{,}5 \cdot 0{,}5 \cdot \sum X_{ij}$. Tổng 16 số là 90, nên $Y_{00} = 90/4 = 22{,}5$. Hệ số DC tỷ lệ với trung bình của khối.

**Một hệ số AC.** $Y_{01} = \sum_{i,j} A_{0i} X_{ij} A_{1j} = 0{,}5 \sum_j A_{1j} \cdot (\text{tổng cột } j)$. Tổng các cột là 25, 23, 22, 20, nên

$$
Y_{01} = 0{,}5\,(0{,}653 \cdot 25 + 0{,}271 \cdot 23 - 0{,}271 \cdot 22 - 0{,}653 \cdot 20) = 0{,}5\,(0{,}653 \cdot 5 + 0{,}271) \approx 1{,}768
$$

Hệ số này đo độ sáng giảm dần từ trái sang phải. Dùng hệ số chưa làm tròn thì được 1,769. Làm tương tự cho mọi $(u, v)$:

```output
   22.500   1.769   0.000   0.350
    1.769  -0.500   0.191   0.000
    0.000   0.191   0.500   0.462
    0.350   0.000   0.462  -0.500
```

Khối $X$ đối xứng qua đường chéo nên $Y$ cũng đối xứng. Ngoài 22,5 và hai số 1,769, mọi hệ số đều nhỏ hơn 0,5: khối gần như chỉ là một mặt phẳng hơi nghiêng.

**Lượng tử với bước 2** (câu b): chia mỗi hệ số cho 2 rồi làm tròn. $22{,}5/2 = 11{,}25 \to 11$, $1{,}769/2 \approx 0{,}88 \to 1$, các hệ số còn lại có trị tuyệt đối dưới 1 nên chia 2 thành dưới 0,5 và về 0:

```output
    11    1    0    0
     1    0    0    0
     0    0    0    0
     0    0    0    0
```

16 hệ số chỉ còn 3 số khác 0. Giải nén ngược lại, nhân với 2 rồi tính $A^T \hat{Y} A$ và làm tròn, ta được đúng khối $X$ ban đầu:

```output
     7    6    6    6
     6    6    6    5
     6    6    5    5
     6    5    5    4
SAD (7.8) = 0
```

Những hệ số bị bỏ nhỏ tới mức sau khi làm tròn về số nguyên, không điểm ảnh nào thay đổi. Câu c, d, e nằm ở phần tự làm.

```snippet
bt77
```

## Lượng tử hóa: nơi mất thông tin

JPEG chia mỗi hệ số cho một **bước lượng tử** rồi làm tròn (7.17), tr.221:

$$
\hat{F}(u, v) = \operatorname{round}\left(\frac{F(u, v)}{Q(u, v) \cdot Q_s}\right)
$$

Bảng $Q(u, v)$ cho kênh độ sáng, công thức (7.15), có bước nhỏ ở góc trên trái, từ 10 tới 16, và bước lớn ở góc dưới phải, tới 121: tần số càng cao, bước càng thô, vì mắt càng ít nhạy. Kênh màu dùng bảng (7.16) thô hơn nữa. $Q_s$ là núm vặn của người dùng: lớn thì nén mạnh, ảnh xấu hơn.

Khi giải nén, nhân ngược lại (7.18): $\tilde{F}(u, v) = \hat{F}(u, v) \cdot Q(u, v) \cdot Q_s$. Phần bị làm tròn mất hẳn, không cách nào lấy lại.

Như ví dụ trong giáo trình, mỗi khối 8 × 8 được trừ 128 trước khi biến đổi để giá trị nằm quanh 0. So hai khối của ảnh camera với $Q_s = 1$:

```output
bầu trời (hàng 32, cột 224): độ lệch chuẩn 0.78, F(0,0) = 580.75, 1 hệ số khác 0, SAD = 46, RMSE = 0.98
bãi cỏ (hàng 232, cột 192): độ lệch chuẩn 36.99, F(0,0) = 97.63, 21 hệ số khác 0, SAD = 686, RMSE = 13.66
```

Khối bầu trời gần như phẳng, chỉ còn một hệ số khác 0 là hệ số DC: $580{,}75/16 \approx 36{,}3 \to 36$. Giải nén ra một khối đều 200, sai trung bình chưa tới 1 mức xám. Khối bãi cỏ lốm đốm nên năng lượng rải ra nhiều tần số; sau lượng tử vẫn còn 21 hệ số khác 0 và mỗi điểm ảnh sai trung bình khoảng 14 mức xám. Giáo trình đưa ra đúng kết luận này với hai khối của ảnh Lenna (tr.229): **cùng một bảng lượng tử, khối nhiều chi tiết vừa tốn nhiều bit hơn vừa mất nhiều thông tin hơn.**

```snippet
blocks
```

> [!book] Đối chiếu giáo trình
> Công thức (7.18) ở tr.221 viết $F(u, v)$ ở vế phải, nhưng lúc giải nén ta chỉ có $\hat{F}(u, v)$ đã lượng tử; vế phải đúng ra là $\hat{F}(u, v) \cdot Q(u, v) \cdot Q_s$. Ví dụ ở tr.224-229 cũng trừ 128 trước khi biến đổi DCT mà không nói ra: hệ số DC 515 của khối ví dụ chỉ khớp khi đã trừ 128.

## Từ khối hệ số tới chuỗi bit

### Quét zig-zag

Sau lượng tử, các số khác 0 tụ ở góc trên trái. Quét zig-zag (Hình 7.10, tr.222) đi theo từng đường chéo từ góc đó ra, nên các số khác 0 dồn về đầu chuỗi và đuôi chuỗi là một dải số 0 dài. Với bài tập 7.7, thứ tự quét là $(0,0), (0,1), (1,0), (2,0), (1,1), (0,2), \dots$

### Hệ số DC

Hệ số đầu tiên, hệ số DC, thường gần với DC của khối bên cạnh. JPEG mã hiệu $d$ giữa hai DC liên tiếp (tr.222). Giá trị $d$ được tách làm hai phần theo Bảng 7.2 (tr.223):

- **size**: số bit cần để ghi $\lvert d \rvert$. Ví dụ $\lvert d \rvert$ từ 4 tới 7 có size 3. Size được mã bằng Huffman.
- **bit phụ**: $size$ bit cho biết chính xác $d$. Số dương ghi nhị phân bình thường, số âm ghi phần bù một của $\lvert d \rvert$ (đảo mọi bit). Ví dụ $6 \to$ `110`, còn $-5$: $5 =$ `101`, đảo thành `010`.

### Hệ số AC

63 hệ số còn lại được ghi thành các bộ (run, size, bit phụ), trong đó run là số số 0 đứng trước một hệ số khác 0 (tr.224). Run tối đa 15; gặp 16 số 0 liền thì ghi một ký hiệu riêng ZRL. Sau hệ số khác 0 cuối cùng, ký hiệu EOB báo phần còn lại toàn 0. Cặp (run, size) được mã Huffman theo bảng của JPEG (Bảng 7.3). Với khối bãi cỏ:

```output
DC = 6  size, bit phụ: (3, '110')
bộ (run, size, bit phụ): [(0, 3, '101'), (0, 4, '1001'), (0, 4, '0111'), (0, 3, '101'), (0, 4, '1000'), (0, 1, '1'), (0, 1, '0'), (0, 4, '0111'), (0, 1, '1'), (0, 2, '10'), (0, 2, '10'), (0, 2, '00'), (0, 1, '1'), (0, 2, '01'), (1, 2, '10'), (0, 3, '011'), (0, 2, '10'), (5, 2, '10'), (0, 1, '0'), 'ZRL', (0, 1, '1'), 'EOB']
21 hệ số 0 cuối khối gói trong một ký hiệu EOB
```

Hệ số thứ hai, 5, có size 3 và bit phụ `101`; hệ số $-8$ có size 4, $8 =$ `1000` đảo thành `0111`. Khối bầu trời thì gọn hơn nhiều: chỉ có DC rồi EOB ngay sau đó.

```snippet
entropy
```

> [!book] Đối chiếu giáo trình
> Phần ví dụ ở tr.224-229 có vài chỗ đánh số lẫn lộn. Đoạn dẫn nhắc "Ví dụ 7.2 và Ví dụ 7.3" nhưng hai ví dụ được đánh số 7.1 và 7.2, trùng với ví dụ Huffman ở tr.211. Khi tra size và cặp (run, size), lời giải ghi "Bảng 7.1" và "Bảng 7.2", đúng ra là Bảng 7.2 và Bảng 7.3. Trong ví dụ thứ nhất, hệ số AC cuối cùng khác 0 là $+1$, nên bộ cuối phải là $(2, 1)$ với bit phụ `1`, không phải $(2, -1)$. Cộng sai lệch tuyệt đối từ chính hai ma trận (7.19) và (7.23) của giáo trình được 176, không phải $E_1 = 178$ như sách ghi.

## Đánh giá mất mát

Giáo trình dùng ba độ đo khách quan (tr.209-210):

- tổng sai lệch tuyệt đối (7.8): $E_{SAD} = \sum \lvert f - \tilde{f} \rvert$, hợp để so các khối cùng cỡ;
- căn trung bình bình phương sai số (7.9): $E_{RMSE} = \sqrt{\tfrac{1}{MN} \sum (f - \tilde{f})^2}$, sai trung bình mỗi điểm ảnh;
- tỷ số tín hiệu trên nhiễu (7.10): tổng bình phương ảnh giải nén chia tổng bình phương sai số; càng lớn càng tốt.

Chạy JPEG trên cả 1024 khối của ảnh camera với năm mức $Q_s$:

```output
Qs = 0.5: 79.82% hệ số bằng 0, RMSE = 4.23, SNR (7.10) = 1228
Qs = 1: 86.58% hệ số bằng 0, RMSE = 5.68, SNR (7.10) = 682
Qs = 2: 91.52% hệ số bằng 0, RMSE = 7.35, SNR (7.10) = 408
Qs = 4: 94.83% hệ số bằng 0, RMSE = 9.43, SNR (7.10) = 247
Qs = 8: 96.77% hệ số bằng 0, RMSE = 12.43, SNR (7.10) = 143
```

Ngay ở $Q_s = 1$, hơn 86% hệ số đã bằng 0, và chính dải số 0 đó làm cho mã loạt dài và EOB hiệu quả. Tăng $Q_s$, số 0 tăng thêm nhưng sai số cũng tăng. Ở mức nén cao, các khối được nén độc lập nên độ sáng hai khối kề nhau lệch nhau, lộ ra lưới ô vuông 8 × 8. Giáo trình gọi đó là hiện tượng **đứt khối** (*blocking artifact*, tr.220), gặp ở mọi hệ nén theo khối, kể cả video.

Ngoài ba độ đo trên, giáo trình nhấn mạnh rằng người xem mới là thước đo cuối cùng, và mô tả cách đánh giá chủ quan bằng thang điểm từ $-3$ (rất tồi) đến $3$ (tốt hơn nhiều) (tr.210).

```snippet
image
```

## Thử nén ảnh camera

Chọn một khối và một mức $Q_s$. Bảng bên phải là khối hệ số sau lượng tử, hai ô nhỏ là khối gốc và khối giải nén phóng to. Vài thứ nên thử:

- Bầu trời ở mọi $Q_s$: chỉ một hệ số khác 0, khối giải nén là một ô đều.
- Bãi cỏ từ $Q_s = 1$ lên $Q_s = 8$: số hệ số khác 0 giảm, SAD tăng, khối giải nén mất dần các đốm nhỏ.
- $Q_s = 8$ và nhìn bầu trời phía trên vai người quay phim trong ảnh giải nén: các ô vuông 8 × 8 hiện ra ở chỗ độ sáng chuyển dần.

```sim
dct-block block=grass
```

## Tự làm trên giấy

Các đáp án được kiểm tra bằng file ví dụ của bài.

**Bài 1** (bài tập 7.7, câu c, d, e). Từ khối đã lượng tử ở phần tính tay, quét zig-zag thành chuỗi 16 số, tính phân bố xác suất các giá trị, dựng mã Huffman và tính số bit của chuỗi.

> [!solution] Lời giải
> Quét theo thứ tự $(0,0), (0,1), (1,0), (2,0), (1,1), (0,2), \dots$:
>
> ```output
> c. quét zig-zag: [11, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
> d. phân bố: 0: 13/16, 1: 2/16, 11: 1/16
> e. mã Huffman: 0 -> 0, 1 -> 10, 11 -> 11
> ```
>
> Huffman ghép hai giá trị hiếm (11 và 1) trước, rồi ghép với 0. Chuỗi tốn $13 \cdot 1 + 2 \cdot 2 + 1 \cdot 2 = 19$ bit, so với 32 bit nếu dùng mã cố định 2 bit cho ba giá trị, và 128 bit nếu ghi 16 điểm ảnh gốc mỗi điểm 8 bit.

**Bài 2.** Ghi size và bit phụ theo Bảng 7.2 cho các giá trị $6$, $-1$, $-5$, $12$, $0$.

> [!solution] Lời giải
> Size là số bit của $\lvert v \rvert$; số âm thì đảo bit của $\lvert v \rvert$.
>
> | Giá trị | size | bit phụ |
> |---|---|---|
> | 6 | 3 | `110` |
> | −1 | 1 | `0` |
> | −5 | 3 | `010` |
> | 12 | 4 | `1100` |
> | 0 | 0 | không có |

**Bài 3.** Một hệ số DC có $F(0, 0) = -77{,}6$, bước lượng tử $Q(0, 0) = 16$, $Q_s = 2$. Tính $\hat{F}(0, 0)$ và giá trị sau giải lượng tử. Sai bao nhiêu?

> [!solution] Lời giải
> $-77{,}6/(16 \cdot 2) = -2{,}425$, làm tròn được $-2$. Giải lượng tử: $-2 \cdot 32 = -64$. Hệ số sai $13{,}6$; với khối 8 × 8, hệ số DC bằng 8 lần trung bình khối, nên mỗi điểm ảnh lệch khoảng $13{,}6/8 = 1{,}7$ mức xám.

**Bài 4.** Dãy 63 hệ số AC sau quét zig-zag là $3, 0, 0, -2, 0, 0, 0, 0, 1$ rồi toàn số 0. Ghi các bộ (run, size, bit phụ).

> [!solution] Lời giải
>
> ```output
> Bài 4: [(0, 2, '11'), (2, 2, '01'), (4, 1, '1'), 'EOB']
> ```
>
> Số 3 không có số 0 nào đứng trước, size 2, bit `11`. Số $-2$ có hai số 0 đứng trước, size 2, $2 =$ `10` đảo thành `01`. Số 1 có bốn số 0 đứng trước. 54 số 0 còn lại gói trong EOB.

```snippet
check
```

## Điều cần mang theo

- JPEG: đổi hệ màu, chia khối 8 × 8, DCT, lượng tử, quét zig-zag, mã DC bằng hiệu, mã AC bằng (run, size), rồi Huffman.
- DCT $Y = A X A^T$ với $A$ trực giao, nên không mất gì; nó dồn năng lượng của khối mượt về vài hệ số tần số thấp.
- Lượng tử (7.17) là bước duy nhất mất thông tin; bảng $Q$ thô ở tần số cao, $Q_s$ điều chỉnh mức nén.
- Khối nhiều chi tiết vừa tốn bit vừa mất nhiều hơn khối mượt.
- Đo mất mát bằng SAD, RMSE và tỷ số tín hiệu trên nhiễu; nén mạnh sinh hiện tượng đứt khối.
