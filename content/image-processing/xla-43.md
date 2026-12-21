---
id: xla-43
title: Vì sao nén được ảnh
format: lecture
---

Một khung hình Full HD lưu thẳng, mỗi điểm ảnh ba byte, đã chiếm gần 6 MiB. Video có hàng chục khung hình mỗi giây:

```output
một khung hình: 6220800 byte
  tức 5.93 MiB
một phút, 30 hình/giây: 10.43 GiB
```

Giáo trình làm phép tính tương tự cho cả một bộ phim dài và ra con số hàng terabyte (tr.201). Vậy mà một phút video trên mạng chỉ tốn vài chục MiB. Khoảng cách đó là công của **nén ảnh** (*image compression*), chủ đề của chương 7. Bài này trả lời câu hỏi đầu tiên: ảnh có gì thừa để mà bỏ?

```snippet
size
```

## Dữ liệu và thông tin

Dữ liệu là thứ chứa thông tin; cùng một thông tin có thể ghi bằng nhiều hay ít bit (tr.202). Phần dữ liệu lặp lại hoặc không có ích gọi là **dư thừa**. Nếu hai cách ghi cùng một thông tin dùng $b$ và $b'$ bit, **tỉ lệ dư thừa tương đối** của cách ghi $b$ bit là (7.1):

$$
R = 1 - \frac{b'}{b}
$$

Thử với ảnh camera và zlib, một bộ nén không mất thông tin có sẵn trong Python:

```output
ảnh camera 256 x 256, 8 bit
b  = 524288 bit
b' = 347312 bit sau zlib
b'/b = 0.662, R = 0.338
giải nén ra đúng ảnh gốc: True
```

Khoảng một phần ba số bit của ảnh gốc là thừa: zlib bỏ được chúng mà giải nén vẫn ra đúng từng điểm ảnh.

```snippet
ratio
```

> [!book] Đối chiếu giáo trình
> Tr.202 gọi $b'/b$ là tỉ lệ nén (*compression ratio*). Nhiều tài liệu khác gọi $b/b'$ là tỉ lệ nén và nói "nén 5 lần" khi $b/b' = 5$. Hai cách chỉ nghịch đảo nhau; khi đề hỏi tỉ lệ nén, nên ghi rõ mình dùng phân số nào. Ở ví dụ trên, $b'/b = 0{,}662$, tức $b/b' \approx 1{,}51$.

Giáo trình chia dư thừa làm ba loại (tr.202-203). Ba mục dưới đây đo từng loại trên cùng ảnh camera.

## Dư thừa không gian

Điểm ảnh thường giống điểm bên cạnh. Giáo trình kiểm chứng bằng một thí nghiệm (tr.204, Hình 7.1): lấy hiệu của mọi cặp điểm kề nhau rồi đếm xem mỗi giá trị hiệu xuất hiện bao nhiêu lần. Làm lại trên ảnh camera:

```output
65280 cặp điểm kề nhau theo hàng
  |hiệu| <= 0:  26.6%
  |hiệu| <= 2:  57.3%
  |hiệu| <= 8:  78.6%
độ lệch chuẩn: ảnh 73.2, hiệu 18.4
cộng dồn hiệu lấy lại ảnh: True
zlib trên ảnh hiệu: 309696 bit
```

```figure
/images/xla/fig/c7-rd-diff.png | Tỉ lệ các cặp điểm theo hiệu, ảnh camera
caption: Một đỉnh nhọn ở 0: hơn một phần tư số cặp có hiệu bằng 0, và số cặp giảm rất nhanh khi hiệu xa 0.
```

Vì điểm ảnh đoán được từ láng giềng, thông tin mà riêng nó mang là rất ít (tr.204-205). Muốn bỏ loại dư thừa này, phải đổi ảnh sang một dạng khác rồi mới mã hóa. Cách đơn giản nhất là thay mỗi điểm bằng hiệu của nó với điểm bên trái; cách phức tạp hơn là biến đổi cosin rời rạc (DCT) của bài [Chuẩn nén JPEG](/#/lesson/xla-14). Phép đổi nào cũng phải có phép ngược: ở đây cộng dồn các hiệu theo hàng là lấy lại đúng ảnh.

```figure
cols: 2
/images/xla/fig/c7-rd-cam.png | Ảnh camera
/images/xla/fig/c7-rd-diffimg.png | Ảnh hiệu, xám là 0, độ lợi 2
caption: Ảnh hiệu gần như xám đều, chỉ khác 0 ở mép vật. Độ lệch chuẩn giảm từ 73,2 xuống 18,4, và zlib nén ảnh hiệu nhỏ hơn ảnh gốc khoảng 11%.
```

```snippet
spatial
```

## Dư thừa thị giác

Mắt người không phân biệt được những thay đổi độ sáng quá nhỏ, nhất là khi ánh sáng yếu, và không thấy những chi tiết có tần số không gian vượt quá một ngưỡng (tr.205). Thông tin đó thừa đối với người xem, bỏ đi được. Cách bỏ đơn giản nhất là bớt số mức xám, như bài [Lượng tử hóa và mức xám](/#/lesson/xla-19):

```output
6 bit, 64 mức:
  sai lớn nhất 2, trung bình 1.01
5 bit, 32 mức:
  sai lớn nhất 4, trung bình 1.97
3 bit, 8 mức:
  sai lớn nhất 16, trung bình 8.29
```

```figure
cols: 3
/images/xla/fig/c7-rd-cam.png | 8 bit, 256 mức
/images/xla/fig/c7-rd-q5.png | 5 bit, 32 mức
/images/xla/fig/c7-rd-q3.png | 3 bit, 8 mức
caption: Bản 5 bit khó phân biệt với bản gốc dù mỗi điểm bớt 3 bit. Bản 3 bit lộ một vệt viền giả ở góc trên bầu trời và các mảng loang trên bãi cỏ.
```

Khác hai loại kia, bỏ dư thừa thị giác **không lấy lại được**: từ ảnh 5 bit không biết điểm nào vốn là 100 hay 101. Đây là phần mất thông tin của nén.

```snippet
visual
```

## Dư thừa mã

Ảnh 8 bit dùng 8 bit cho mọi mức xám, mức hay gặp cũng như mức hiếm gặp. Nếu mức $k$ chiếm tỉ lệ $P(k)$ số điểm ảnh và được ghi bằng $l(k)$ bit, số bit trung bình mỗi điểm là (7.2):

$$
L_{avg} = \sum_{k=0}^{L-1} l(k)\,P(k)
$$

Ví dụ một ảnh chỉ có bốn mức $a, b, c, d$ với tỉ lệ 0,4; 0,3; 0,2 và 0,1. Mã cố định cần 2 bit mỗi điểm. Cho mức hay gặp mã ngắn, mức hiếm mã dài, chẳng hạn $a \to 0$, $b \to 10$, $c \to 110$, $d \to 111$:

$$
L_{avg} = 0{,}4 \cdot 1 + 0{,}3 \cdot 2 + 0{,}2 \cdot 3 + 0{,}1 \cdot 3 = 1{,}9
$$

```output
mã 2 bit: L_avg = 2.00 bit
mã 0/10/110/111: L_avg = 1.90 bit
ảnh camera dùng 256 trên 256 mức
16 mức hay gặp nhất: 24.4% điểm ảnh
```

Bộ mã này giải được mà không cần dấu phân cách, vì không mã nào là phần đầu của mã khác. Ảnh camera dùng đủ 256 mức nhưng không đều: 16 mức hay gặp nhất chiếm 24,4% số điểm, gần gấp bốn lần phần 6,25% nếu các mức chia đều. Đó là chỗ mã độ dài thay đổi kiếm lời.

```snippet
coding
```

## Nén không mất và nén mất thông tin

Bỏ dư thừa mã và dư thừa không gian có thể làm sao cho giải nén ra **chính xác** ảnh gốc: đó là **nén không mất thông tin** (*lossless*). Các kỹ thuật này dựa trên phân bố xác suất của các ký hiệu, thường gọi là mã entropy: Huffman, mã số học, mã loạt dài (tr.203). Bỏ dư thừa thị giác thì ảnh giải nén khác ảnh gốc, dù mắt khó nhận ra: đó là **nén mất thông tin** (*lossy*).

Một bộ nén ảnh thường ghép cả hai (tr.203-204):

```pipeline
Ảnh gốc | 8 bit mỗi điểm
Biến đổi | hiệu kề nhau hoặc DCT, có phép ngược
*Lượng tử hóa | bỏ dư thừa thị giác, mất thông tin
Mã entropy | bỏ dư thừa mã, không mất thông tin
caption: Chỉ bước lượng tử hóa làm mất thông tin. Bỏ bước đó thì cả chuỗi là nén không mất thông tin.
```

## Tự kiểm tra

**Câu 1.** Một ảnh 8 bit có đúng bốn mức xám, mỗi mức chiếm một phần tư ảnh. Ghi lại bằng mã cố định 2 bit. Tính tỉ lệ dư thừa $R$ của cách ghi 8 bit.

> [!hint] Gợi ý
> $b$ là 8 bit mỗi điểm, $b'$ là 2 bit mỗi điểm. Số điểm ảnh như nhau ở hai cách nên rút gọn được.

> [!solution] Lời giải
> $R = 1 - 2/8 = 0{,}75$: ba phần tư số bit của cách ghi 8 bit là thừa.
>
> ```output
> câu 1: R = 0.75
> ```

**Câu 2.** Bốn mức $p, q, r, s$ chiếm 1/2, 1/4, 1/8 và 1/8 ảnh, ghi bằng các mã dài 1, 2, 3 và 3 bit. Tính $L_{avg}$ theo (7.2).

> [!hint] Gợi ý
> Nhân độ dài mã với tỉ lệ của từng mức rồi cộng lại.

> [!solution] Lời giải
> $L_{avg} = 0{,}5 \cdot 1 + 0{,}25 \cdot 2 + 0{,}125 \cdot 3 + 0{,}125 \cdot 3 = 1{,}75$ bit, ít hơn 2 bit của mã cố định.
>
> ```output
> câu 2: L_avg = 1.75 bit
> ```

```snippet
check
```

**Câu 3** (hỏi miệng). Với mỗi việc sau, nó bỏ loại dư thừa nào, và có mất thông tin không: (a) thay mỗi điểm bằng hiệu với điểm bên trái; (b) giảm từ 8 bit xuống 5 bit mỗi điểm; (c) cho mức hay gặp mã ngắn hơn.

> [!solution] Lời giải
> (a) Dư thừa không gian, không mất: cộng dồn lấy lại được ảnh. (b) Dư thừa thị giác, có mất: không biết được mức gốc trong mỗi khoảng. (c) Dư thừa mã, không mất, miễn là không mã nào là phần đầu của mã khác.

**Câu 4** (hỏi miệng). Vì sao chỉ đổi ảnh sang ảnh hiệu chưa làm ảnh nhỏ đi, mà phải có bước mã hóa phía sau?

> [!solution] Lời giải
> Ảnh hiệu vẫn có đúng số điểm như ảnh gốc, ghi mỗi điểm bằng số bit cố định thì không nhỏ hơn. Cái lợi là các giá trị hiệu dồn quanh 0, nên một bộ mã cho giá trị hay gặp mã ngắn sẽ ghi chúng bằng ít bit hơn. Biến đổi tạo ra dư thừa mã, mã entropy mới là bước thu nhỏ.

> [!sources]
> - Lê Thanh Hà, Giáo trình Xử lý ảnh: mục 7.1 đến 7.1.3, tr.201-207; công thức (7.1), (7.2); Hình 7.1.
> - Python, mô-đun `zlib`.
> - Ảnh camera: Lav Varshney, CC0 (xem `public/images/xla/samples/LICENSES.md`).
