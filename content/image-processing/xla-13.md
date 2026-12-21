---
id: xla-13
title: Mã loạt dài và mã dự đoán
format: lecture
---

[Mã Huffman](/#/lesson/xla-45) và [Mã số học](/#/lesson/xla-46) mã từng điểm ảnh như thể nó chẳng liên quan gì tới láng giềng. Xáo trộn vị trí mọi điểm ảnh thì lược đồ xám không đổi, nên số bit của hai cách mã đó cũng không đổi. Vậy mà bài [Vì sao nén được ảnh](/#/lesson/xla-43) đã đo được: hơn một phần tư số cặp điểm kề nhau trên ảnh camera bằng nhau đúng từng mức. Bài này là hai cách tận dụng điều đó (tr.214-217). **Mã loạt dài** ghi gọn những đoạn lặp lại y hệt. **Mã dự đoán** chỉ ghi phần mà láng giềng không đoán ra được.

## Mã loạt dài

Mã loạt dài (*run-length coding*) thay một đoạn điểm ảnh liên tiếp có cùng giá trị bằng một cặp (giá trị, độ dài loạt) (tr.214).

```output
hàng: 000000011111001111111111
cặp (giá trị, độ dài):
  [(0, 7), (1, 5), (0, 2), (1, 10)]
chỉ ghi độ dài: [7, 5, 2, 10]
```

Với ảnh nhị phân còn gọn hơn: chỉ có hai giá trị nên loạt 0 và loạt 1 luôn xen kẽ nhau, chỉ cần ghi các độ dài (tr.214). Ta quy ước loạt đầu tiên của mỗi hàng là loạt 0; hàng bắt đầu bằng điểm 1 thì ghi loạt 0 dài 0.

Nhược điểm cũng dễ thấy: ảnh không có đoạn lặp lại **y hệt** thì mã xong còn dài hơn ảnh gốc (tr.214). Một hàng xám 8 điểm chỉ có một cặp điểm bằng nhau:

```output
hàng xám: 118 121 121 125 130 128 131 140
  thành 7 cặp, tức 14 số
```

```snippet
rle
```

### Trên ảnh nhị phân thật

Phân ngưỡng ảnh camera ở mức 100: điểm sáng hơn 100 thành 1, còn lại thành 0. Ảnh có 65536 điểm, ghi thẳng mỗi điểm 1 bit.

```figure
/images/xla/fig/c7-rp-bin.png | Ảnh camera phân ngưỡng ở 100
caption: Bầu trời là những loạt sáng rất dài, áo khoác là những loạt tối dài; bãi cỏ bị cắt thành lốm đốm nên ở đó loạt rất ngắn.
```

```output
ảnh nhị phân 65536 điểm = 65536 bit
2175 loạt, trung bình 30.1 điểm
  9 bit mỗi loạt: 19575 bit
  entropy chung: 5.616 bit/loạt
    tổng 12216 bit
  loạt 0: 4.759, loạt 1: 6.029 bit/loạt
    tổng 11730 bit
```

Độ dài một loạt đi từ 0 tới 256 nên ghi cố định cần 9 bit. Chỉ vậy thôi đã còn 19575 bit, chưa tới 30% ảnh gốc. Giáo trình gợi ý đi thêm một bước (tr.214): mã các độ dài bằng Huffman hoặc mã số học, và mã **riêng** loạt 0 với loạt 1, vì hai loại có thể phân bố rất khác nhau. Entropy cho biết giới hạn của bước đó: mã chung thì 12216 bit, mã riêng thì 11730 bit.

```figure
/images/xla/fig/c7-rp-runs.png | Tỉ lệ các loạt theo độ dài, ảnh nhị phân
caption: Hơn một phần ba số loạt tối chỉ dài 1 hoặc 2 điểm, phần lớn ở bãi cỏ phía dưới ảnh. Loạt sáng trải đều hơn, và khoảng một phần tư số loạt sáng dài hơn 60 điểm, nằm ngoài khung hình.
```

```snippet
binary
```

Trên ảnh xám thì ngược lại. Ảnh camera gần như không có đoạn nào lặp y hệt dài, nên mỗi cặp chỉ thay được rất ít điểm:

```output
ảnh camera: 65536 điểm, 524288 bit
  48196 cặp, 16 bit mỗi cặp: 771136 bit
```

Với mỗi cặp 8 bit giá trị và 8 bit độ dài, ảnh mã xong lớn hơn ảnh gốc gần 50%.

```snippet
grayimg
```

### Trong JPEG

JPEG dùng mã loạt dài theo một cách khác (tr.215): sau biến đổi và lượng tử hóa, một khối ảnh thành một dãy số mà phần lớn là 0. Mỗi cặp ghi **số số 0 đứng trước** và **giá trị khác 0** tiếp theo. Hết các số khác 0 thì báo hết khối.

```output
dãy: 5 0 0 -3 1 0 0 0 2 0 0 0 0 0 0 0
cặp: [(0, 5), (2, -3), (0, 1), (3, 2)]
rồi báo hết khối
```

Bài [Chuẩn nén JPEG](/#/lesson/xla-14) đi vào chi tiết.

```snippet
zigzag
```

## Mã dự đoán

Ý tưởng (tr.215): dựa vào những điểm ảnh **đã mã trước đó**, đoán giá trị của điểm hiện tại, rồi chỉ mã phần sai khác giữa giá trị thật và giá trị đoán. Phần sai khác đó là thông tin mới mà điểm ảnh mang lại.

```pipeline
Ảnh gốc | điểm thứ n
Bộ dự đoán | đoán từ k điểm đã mã
Bộ lượng tử | làm tròn giá trị đoán
*Trừ | sai số bằng điểm thật trừ giá trị đoán
Mã entropy | ra dữ liệu ảnh nén
caption: Bộ mã hóa dự đoán, theo Hình 7.4 (tr.215).
```

```pipeline
Dữ liệu ảnh nén | đọc vào
Giải mã entropy | lấy lại sai số
*Cộng | điểm bằng sai số cộng giá trị đoán
Ảnh giải nén | điểm thứ n
loop: điểm vừa khôi phục đi vào bộ dự đoán, giống hệt bộ ở phía mã, để đoán điểm sau
caption: Bộ giải mã dự đoán, theo Hình 7.5 (tr.215).
```

Bộ mã tính sai số dự đoán (7.11):

$$
e_n = f_n - \hat{f}_n
$$

Bộ giải mã cộng ngược lại (7.12):

$$
f_n = e_n + \hat{f}_n
$$

Cách đoán hay dùng nhất là tổ hợp tuyến tính của $k$ điểm trước đó (7.13):

$$
\hat{f}_n = \sum_{i=1}^{k} \alpha_i f_{n-i}
$$

với $k$ là **bậc** của bộ dự đoán và $\alpha_i$ là các hệ số (tr.216).

**Tính tay.** Trường hợp đơn giản nhất: $k = 1$, $\alpha_1 = 1$, tức đoán mỗi điểm bằng điểm ngay trước nó. Điểm đầu hàng không có điểm trước, ta đoán bằng 0.

```output
hàng:    100 102 103 103 105 110 111 111
sai số:  100   2   1   0   2   5   1   0
giải mã: 100 102 103 103 105 110 111 111
```

Trừ điểm đầu, các sai số đều là số nhỏ quanh 0. Số nhỏ và hay lặp lại thì entropy thấp, mã Huffman hoặc mã số học phía sau sẽ ghi chúng bằng ít bit. Cộng dồn các sai số theo (7.12) lấy lại đúng hàng ban đầu: mã dự đoán **không mất thông tin**, miễn là sai số được mã chính xác.

```snippet
predict1
```

> [!warn] Cần lưu ý
> Bộ dự đoán chỉ được dùng những điểm **đã mã**. Bộ giải mã không có ảnh gốc; nó chỉ có các điểm vừa khôi phục, và phải tính ra đúng giá trị $\hat{f}_n$ mà bộ mã đã dùng. Lấy điểm phía sau để đoán thì bộ mã đoán tốt hơn, nhưng bộ giải mã không làm lại được.

### Dự đoán hai chiều

Ảnh được mã theo kiểu quét mành: từ trên xuống, mỗi hàng từ trái sang. Khi tới điểm $X$, bốn láng giềng $A, B, C, D$ đã được mã xong (tr.217, Hình 7.7):

```matrix
[Vị trí]
B C D
A *X .
op: chẳng hạn
[Giá trị | shade=255]
118 121 125
120 *X .
caption: A bên trái, B chéo trên trái, C ngay trên, D chéo trên phải; ô trống là điểm chưa mã. Đoán bằng trung bình của A và C thì được (120 + 121)/2 = 120,5, làm tròn thành 121.
```

$$
\hat{X} = k_1 A + k_2 B + k_3 C + k_4 D
$$

Đây là (7.13) với bậc 4. Thử vài bộ hệ số trên ảnh camera, lấy entropy của sai số và độ lệch chuẩn của nó. Ở hàng đầu ta đoán bằng $A$, ở cột đầu bằng $C$; giá trị đoán được làm tròn về số nguyên.

```output
                      H  độ lệch
ảnh gốc:          7.151   73.2
X^ = A (1 chiều): 4.706   18.4
X^ = C:           4.693   14.3
X^ = (A + C)/2:   4.482   12.7
X^ = A + C - B:   4.709   13.6
k khớp nhất:      4.471   11.2
k1..k4 = 0.58, -0.36, 0.67, 0.11
```

```figure
cols: 3
/images/xla/fig/c7-rp-ea.png | Đoán bằng A
/images/xla/fig/c7-rp-ec.png | Đoán bằng C
/images/xla/fig/c7-rp-eac.png | Đoán bằng (A + C)/2
caption: Ảnh sai số, xám là 0, độ lợi 2. Đoán bằng điểm bên trái thì sai lớn ở cạnh dọc như chân máy; đoán bằng điểm phía trên thì sai lớn ở cạnh ngang như vạch trên máy ảnh. Lấy trung bình hai láng giềng làm nhỏ cả hai loại.
```

Đọc bảng số:

- Bước lớn nhất là bước đầu tiên: chỉ cần đoán bằng điểm bên trái, entropy đã giảm từ 7,151 xuống 4,706 bit mỗi điểm.
- Thêm láng giềng phía trên giúp thêm một chút: $(A + C)/2$ còn 4,482 bit.
- $A + C - B$ đoán đúng trên mọi mặt phẳng độ sáng nghiêng, và độ lệch của sai số quả có giảm, từ 18,4 xuống 13,6. Nhưng entropy không giảm: ở vùng trời phẳng, đoán bằng $A$ thường trúng y hệt, còn cộng trừ ba điểm thì sai số bị dàn ra quanh 0.
- Bộ hệ số khớp nhất cho 4,471 bit. Hệ số phải chọn **hợp lý** (tr.217) mới có lợi.

```snippet
camera
```

Bộ giải mã đi theo đúng thứ tự quét mành, đoán mỗi điểm từ những điểm đã khôi phục rồi cộng sai số theo (7.12):

```output
giải mã lại đúng ảnh gốc: True
```

```snippet
decode
```

> [!deep] Đào sâu: bộ hệ số khớp nhất tìm thế nào
> Viết mọi điểm $X$ ở trong ảnh thành một phương trình $X \approx k_1 A + k_2 B + k_3 C + k_4 D$, rồi giải bằng phương pháp bình phương tối thiểu: chọn $k_1, \dots, k_4$ để tổng bình phương sai số nhỏ nhất. Đây là tiêu chí về độ lệch, không trực tiếp về entropy, nên bộ hệ số này chưa chắc cho entropy nhỏ nhất. Bộ mã phải gửi kèm bốn hệ số cho bộ giải mã, nhưng bốn số đó không đáng kể so với 65536 điểm ảnh.

> [!book] Đối chiếu giáo trình
> Hình 7.4 (tr.215) có khối "Bộ lượng tử" ngay sau bộ dự đoán: hiểu là làm tròn giá trị dự đoán về số nguyên, không phải lượng tử hóa sai số. Hình 7.5 không vẽ khối này, nhưng bộ giải mã cũng phải làm tròn y hệt, nếu không giá trị dự đoán hai phía lệch nhau và ảnh khôi phục sai. File ví dụ của bài làm tròn ở cả hai phía.
>
> Hình 7.6 và 7.8 (tr.216-217) ghi entropy của ảnh sai số là 3,06 bit mỗi điểm khi dự đoán một chiều và 1,44 bit khi dự đoán hai chiều. Sách không nói đó là ảnh nào, cũng không cho các hệ số $k_1, \dots, k_4$, nên không kiểm lại được hai con số này. Trên ảnh camera, có nhiều cỏ và nhiều cạnh, mức giảm nhỏ hơn nhiều: 4,706 xuống 4,471. Ảnh mượt hơn sẽ có lợi hơn. Khi làm bài, hãy tính trên số liệu của đề, đừng lấy 3,06 và 1,44 làm đáp số chung.

### Trong nén video

Chuẩn H.264 dự đoán cả **khối** chứ không chỉ từng điểm: khối 4×4, 8×8 hay 16×16 được nội suy từ các khối đã nén trong cùng khung hình (tr.217). Dự đoán còn lấy từ các khung hình đã nén trước đó; khi ấy bộ mã tìm vectơ chuyển động, và việc dự đoán trở thành ước lượng và bù chuyển động (tr.218).

## Tự kiểm tra

**Câu 1.** Mã loạt dài hàng nhị phân 1110000011, chỉ ghi độ dài, loạt đầu là loạt 0.

> [!hint] Gợi ý
> Hàng bắt đầu bằng điểm 1, vậy loạt 0 đầu tiên dài bao nhiêu?

> [!solution] Lời giải
> Loạt 0 đầu dài 0, rồi ba điểm 1, năm điểm 0, hai điểm 1.
>
> ```output
> câu 1: [0, 3, 5, 2]
> ```

**Câu 2.** Bộ dự đoán $\hat{f}_n = f_{n-1}$, điểm đầu đoán bằng 0. Bộ giải mã nhận các sai số 90, 2, −1, 0, 4. Khôi phục hàng ảnh.

> [!hint] Gợi ý
> Dùng (7.12): điểm thứ $n$ bằng sai số thứ $n$ cộng điểm thứ $n-1$ vừa khôi phục.

> [!solution] Lời giải
> $90$, $90 + 2 = 92$, $92 - 1 = 91$, $91 + 0 = 91$, $91 + 4 = 95$.
>
> ```output
> câu 2: [90, 92, 91, 91, 95]
> ```

**Câu 3.** Trong khối ảnh dưới đây, điểm cần mã là ô tô đậm. Dùng bộ dự đoán $\hat{X} = A + C - B$, tính giá trị đoán và sai số.

```matrix
[Khối ảnh | shade=255]
50 54 60
52 *57 .
caption: Hàng trên là B, C, D; hàng dưới là A rồi X.
```

> [!hint] Gợi ý
> Đọc đúng vị trí: $A$ bên trái $X$, $B$ chéo trên trái, $C$ ngay trên.

> [!solution] Lời giải
> $A = 52$, $B = 50$, $C = 54$. $\hat{X} = 52 + 54 - 50 = 56$, sai số $e = 57 - 56 = 1$.
>
> ```output
> câu 3: X^ = 56, e = 1
> ```

```snippet
check
```

**Câu 4** (hỏi miệng). Khi nào mã loạt dài làm ảnh lớn hơn, và vì sao nó hợp với ảnh nhị phân?

> [!solution] Lời giải
> Mỗi loạt tốn một cặp số. Nếu hầu hết các loạt chỉ dài 1 điểm, như trên ảnh xám nhiều chi tiết, số cặp gần bằng số điểm và ảnh mã xong lớn gấp gần hai lần. Ảnh nhị phân chỉ có hai giá trị nên điểm kề nhau rất hay bằng nhau, loạt dài, và lại chỉ cần ghi độ dài vì loạt 0 và loạt 1 xen kẽ.

**Câu 5** (hỏi miệng). Xáo trộn ngẫu nhiên vị trí mọi điểm ảnh thì mã Huffman theo lược đồ xám và mã dự đoán thay đổi thế nào?

> [!solution] Lời giải
> Huffman không đổi, vì lược đồ xám không đổi. Mã dự đoán kém hẳn: láng giềng của mỗi điểm giờ là một điểm bất kỳ, đoán theo nó thì sai số lớn, và entropy của sai số còn cao hơn entropy của ảnh gốc.

> [!sources]
> - Lê Thanh Hà, Giáo trình Xử lý ảnh: mục 7.2.3-7.2.4, tr.214-218; Hình 7.4-7.8.
> - Ảnh camera: Lav Varshney, CC0 (xem `public/images/xla/samples/LICENSES.md`).
