---
id: xla-05
title: Opening và closing
format: lecture
---

Ở bài [Xói mòn và mở rộng](/#/lesson/xla-23), xói mòn xóa được chấm lẻ nhưng làm cả vật gầy đi; mở rộng lấp được lỗ nhưng làm cả vật béo ra. Ghép hai phép lại theo đúng thứ tự, ta xóa được thứ cần xóa mà vật chính gần như giữ nguyên kích thước. Hai cách ghép đó là **opening** (phép mở) và **closing** (phép đóng), mục 3.3.3, tr.71-74.

```figure
cols: 4
/images/xla/fig/c3-oc-horse-noisy.png | Ảnh có nhiễu
/images/xla/fig/c3-oc-horse-open.png | Opening 3 × 3
/images/xla/fig/c3-oc-horse-close.png | Closing 3 × 3
/images/xla/fig/c3-oc-horse-openclose.png | Opening rồi closing
caption: Hình bóng con ngựa, thêm nhiễu giả lập: 2% điểm thành chấm trắng rải khắp ảnh, 2% điểm bên trong con ngựa thành lỗ đen. Opening dọn chấm trắng ở nền, closing lấp lỗ đen trong thân, làm cả hai thì gần như sạch.
```

## Opening: xói mòn rồi mở rộng

Công thức (3.18), tr.71:

$$
A \circ B = (A \ominus B) \oplus B
$$

Xói mòn xóa mọi thứ nhỏ hơn cấu tử, nhưng làm vật co lại. Mở rộng ngay sau đó trả lại kích thước cho những gì còn sống sót. Thứ đã bị xóa thì không quay lại được, vì không còn điểm nào để phình ra.

Thử với khối 4 × 4 có một chỗ lồi rộng 1 điểm và một chấm lẻ ở góc, cấu tử vuông 3 × 3, ngoài ảnh coi là 0:

```matrix
[A | shade=1]
0 0 0 0 0 0 0
0 1 1 1 1 0 0
0 1 1 1 1 0 0
0 1 1 1 1 1 0
0 1 1 1 1 0 0
0 0 0 0 0 0 1
0 0 0 0 0 0 0
```

```snippet
open_hand
```

```output
A ⊖ B:
   0 0 0 0 0 0 0
   0 0 0 0 0 0 0
   0 0 1 1 0 0 0
   0 0 1 1 0 0 0
   0 0 0 0 0 0 0
   0 0 0 0 0 0 0
   0 0 0 0 0 0 0
(A ⊖ B) ⊕ B:
   0 0 0 0 0 0 0
   0 1 1 1 1 0 0
   0 1 1 1 1 0 0
   0 1 1 1 1 0 0
   0 1 1 1 1 0 0
   0 0 0 0 0 0 0
   0 0 0 0 0 0 0
số điểm 1: 18 -> 4 -> 16
```

Khối 4 × 4 trở về nguyên vẹn, chỗ lồi và chấm lẻ biến mất. So với chỉ xói mòn (còn 4 điểm), opening giữ được 16 điểm của vật chính.

### Lăn quả bóng bên trong vật

Sách cho một hình dung dễ nhớ (Hình 3.11, tr.72): coi cấu tử là một quả bóng tròn, lăn nó sát mặt trong đường bao của vật. Opening là vùng mà quả bóng quét qua được. Chỗ nào quả bóng không lọt vào, như góc nhọn, mỏm hẹp, eo mỏng, thì bị gọt đi. Viết thành công thức (3.20):

$$
A \circ B = \bigcup \{\, (B)_z \mid (B)_z \subseteq A \,\}
$$

tức hợp của mọi bản dời của $B$ nằm gọn trong $A$. Kiểm tra trên khối $A$ ở trên với ba cấu tử khác nhau:

```snippet
union
```

```output
hợp các bản dời bằng opening: True
  với chữ thập: True
  với cấu tử lệch 3 điểm: True
```

```figure
cols: 2
/images/xla/fig/c3-oc-ball-open.png | Opening tam giác bằng đĩa bán kính 14
/images/xla/fig/c3-oc-ball-close.png | Closing khối có rãnh bằng cùng đĩa
caption: Tự vẽ theo ý Hình 3.11 và 3.13. Màu cam: phần opening gọt đi, đĩa không lọt vào ba góc nhọn nên góc bị bo tròn. Màu xanh: phần closing lấp thêm, đĩa lăn bên ngoài không chạm được đáy rãnh nhọn nên đáy rãnh được lấp.
```

## Closing: mở rộng rồi xói mòn

Công thức (3.19), tr.71:

$$
A \bullet B = (A \oplus B) \ominus B
$$

Đổi thứ tự là được phép ngược lại. Mở rộng lấp các lỗ và khe nhỏ hơn cấu tử; xói mòn sau đó đưa đường bao về chỗ cũ. Lỗ đã bị lấp thì không mở ra lại, vì xói mòn chỉ gọt từ mép vật vào, mà lỗ đã thành phần trong của vật.

Lấy khối 5 × 5 có một lỗ ở giữa và một khe ở cạnh dưới:

```matrix
[C | shade=1]
0 0 0 0 0 0 0
0 1 1 1 1 1 0
0 1 1 1 1 1 0
0 1 1 0 1 1 0
0 1 1 1 1 1 0
0 1 0 1 1 1 0
0 0 0 0 0 0 0
```

```snippet
close_hand
```

```output
C ⊕ B:
   1 1 1 1 1 1 1
   1 1 1 1 1 1 1
   1 1 1 1 1 1 1
   1 1 1 1 1 1 1
   1 1 1 1 1 1 1
   1 1 1 1 1 1 1
   1 1 1 1 1 1 1
(C ⊕ B) ⊖ B:
   0 0 0 0 0 0 0
   0 1 1 1 1 1 0
   0 1 1 1 1 1 0
   0 1 1 1 1 1 0
   0 1 1 1 1 1 0
   0 1 1 1 1 1 0
   0 0 0 0 0 0 0
closing với chữ thập:
   0 0 0 0 0 0 0
   0 1 1 1 1 1 0
   0 1 1 1 1 1 0
   0 1 1 1 1 1 0
   0 1 1 1 1 1 0
   0 1 0 1 1 1 0
   0 0 0 0 0 0 0
```

Mở rộng bằng hình vuông phủ kín cả ảnh 7 × 7, xói mòn sau đó gọt lại đúng khối 5 × 5, liền, không lỗ, không khe. Với chữ thập thì lỗ giữa được lấp nhưng khe ở cạnh dưới vẫn còn. Lý do: sau mở rộng, ô $(6, 2)$ ngay dưới khe vẫn là 0, vì cả bốn ô kề theo chữ thập của nó đều là 0. Bước xói mòn đặt chữ thập lên khe thì cánh dưới rơi vào ô đó, nên khe bị xóa trở lại.

Hình dung tương ứng (Hình 3.13, tr.73): lăn quả bóng **bên ngoài** đường bao. Một điểm $w$ thuộc closing khi **mọi** vị trí của quả bóng có chứa $w$ đều chạm vào vật. Kiểm tra cách đọc đó trên khối $C$:

```snippet
closing_point
```

```output
w thuộc closing khi mọi bản dời chứa w đều chạm C (≠ ∅): True
đọc theo bản in (= ∅): False
```

> [!book] Đối chiếu giáo trình
> Sách in ký hiệu opening và closing trong lời văn hơi khác với trong Hình 3.11 và 3.13; bài này dùng $\circ$ và $\bullet$ như hai hình. Ba chỗ cần đọc cẩn thận:
>
> - Tr.72, câu "Openning của A với cấu tử B đơn giản là mở rộng A với B, sau đó lấy xói mòn" mô tả phép **closing**, đúng theo (3.19) ngay trước đó, nên chữ "Openning" ở đây cần đọc là closing.
> - Tr.73 viết điều kiện của closing là $(B)_z \cap A = \varnothing$. Đọc theo bản in thì không khớp với (3.19), như dòng `False` ở trên; điều kiện đúng là $(B)_z \cap A \neq \varnothing$.
> - (3.20) in $(B)_z \in A$; một tập không "thuộc" một tập khác, nên đọc là $(B)_z \subseteq A$, đúng như chú thích của Hình 3.11.
>
> Nếu bài giảng trên lớp viết khác, hãy hỏi lại giảng viên.

## Bốn tính chất

Sách liệt kê ở tr.73-74. Kiểm tra trên hai khối $A$ và $C$:

```snippet
properties
```

```output
opening nằm trong A: True | C nằm trong closing: True
opening hai lần bằng một lần: True
closing hai lần bằng một lần: True
A nằm trong D thì opening của A nằm trong opening của D: True
```

1. **Opening chỉ xóa, closing chỉ thêm**: $A \circ B \subseteq A$ và $A \subseteq A \bullet B$.
2. **Giữ thứ tự**: nếu $C \subseteq D$ thì $C \circ B \subseteq D \circ B$, tương tự với closing. Vật to hơn thì sau opening vẫn to hơn.
3. **Làm lại không đổi gì**: $(A \circ B) \circ B = A \circ B$. Sau lần đầu, mọi thứ còn lại đều đã vừa cấu tử. Sách nhấn mạnh hệ quả ở tr.74: opening hay closing nhiều lần cũng như một lần. Muốn xóa nhiều hơn thì phải dùng **cấu tử to hơn**, lặp lại không có tác dụng.
4. **Đối ngẫu** (3.21): $(A \bullet B)^c = A^c \circ \hat{B}$. Closing vật cũng là opening nền rồi đảo lại, với cấu tử lật.

Kiểm tra tính chất 4 bằng một cấu tử lệch, để thấy dấu mũ không thừa:

```snippet
duality
```

```output
(C • L) bù = (C bù) ∘ L̂: True
nếu quên lật (dùng L): False
```

## Ảnh xám: gọt đỉnh hẹp, lấp hố hẹp

Với ảnh xám và cấu tử phẳng, xói mòn là lấy nhỏ nhất, mở rộng là lấy lớn nhất trong cửa sổ, nên opening là "nhỏ nhất rồi lớn nhất", closing là "lớn nhất rồi nhỏ nhất". Xem trên một hàng điểm cho dễ thấy:

```snippet
gray
```

```output
hàng gốc:       [3, 3, 9, 3, 3, 7, 7, 7, 3, 1, 3, 3]
opening rộng 3: [3, 3, 3, 3, 3, 7, 7, 7, 3, 1, 3, 3]
closing rộng 3: [3, 3, 9, 7, 7, 7, 7, 7, 3, 3, 3, 3]
```

```figure
cols: 2
/images/xla/fig/c3-oc-row-open.png | Opening, cửa sổ rộng 3
/images/xla/fig/c3-oc-row-close.png | Closing, cửa sổ rộng 3
caption: Đường xám là hàng gốc. Opening gọt đỉnh 9 rộng 1 điểm nhưng giữ bậc 7 rộng 3 điểm. Closing lấp hố 1 rộng 1 điểm và cả rãnh rộng 2 điểm nằm giữa hai chỗ sáng.
```

Quy tắc chung: opening xóa **chi tiết sáng** hẹp hơn cấu tử, closing xóa **chi tiết tối** hẹp hơn cấu tử. Phần còn lại giữ nguyên độ sáng.

## Dọn một ảnh thật

Trở lại con ngựa có nhiễu ở đầu bài. Số vùng trắng, số lỗ (vùng đen không chạm mép ảnh), và số điểm sai so với hình bóng sạch:

```snippet
horse
```

```output
ảnh có nhiễu: 1065 vùng, 462 lỗ, sai 1645 điểm
opening: 1 vùng, 378 lỗ, sai 738 điểm
closing: 865 vùng, 6 lỗ, sai 1586 điểm
opening rồi closing: 1 vùng, 3 lỗ, sai 242 điểm
```

Opening dọn sạch chấm trắng ở nền (còn 1 vùng là chính con ngựa) nhưng không động tới lỗ đen. Closing ngược lại. Làm opening trước để bỏ chấm trắng, rồi closing để lấp lỗ, số điểm sai giảm từ 1645 xuống 242.

Giáo trình dùng chính cách ghép này ở chương 4 để làm đầy lỗ và làm mượt biên sau khi tách ngưỡng (mục 4.1.4-4.1.5, tr.110-112). Thử trên ảnh đồng xu tách ngưỡng ở $T = 106$, cùng ngưỡng với mô phỏng bên dưới:

```snippet
coins
```

```output
sau tách ngưỡng     :  103 vùng,  310 lỗ
closing 3 x 3       :   43 vùng,    1 lỗ
opening 3 x 3       :   30 vùng,  133 lỗ
opening rồi closing :   25 vùng,    9 lỗ
```

```figure
cols: 4
/images/xla/fig/c3-oc-coins-bin.png | Sau tách ngưỡng
/images/xla/fig/c3-oc-coins-close.png | Closing 3 × 3
/images/xla/fig/c3-oc-coins-open.png | Opening 3 × 3
/images/xla/fig/c3-oc-coins-openclose.png | Opening rồi closing
caption: Ảnh đồng xu từ bộ ảnh mẫu scikit-image. Hoa văn tối trên mặt đồng xu thành lỗ, nền có đốm sáng lẻ. Sau opening rồi closing còn 25 vùng: 23 đồng xu rời, dải nền sáng ở mép trên dính với đồng xu góc trên trái, và một mảnh nhỏ ở mép trên.
```

Số vùng chưa bằng số đồng xu (24): hình thái học dọn được nhiễu nhỏ, nhưng không sửa được một ngưỡng chọn chưa tốt ở vùng nền sáng phía trên. Kéo thanh ngưỡng trong mô phỏng để thấy điều đó, hoặc chuyển sang "Lưới tự vẽ" để tự vẽ một hình rồi xem từng phép làm gì.

```sim
morph-grid mode=coins op=open-close
```

## Trong thư viện

```snippet
library
```

```output
cv2.morphologyEx OPEN bằng (3.18): True
scipy binary_opening bằng (3.18): True
vật chạm mép, scipy binary_closing còn giữ cột 0: False
vật chạm mép, cv2 MORPH_CLOSE còn giữ cột 0: True
```

> [!warn] Cần lưu ý
> Nếu coi ngoài ảnh là 0 như trong bài, bước xói mòn của closing gọt mất phần vật chạm mép ảnh, nên tính chất "closing chỉ thêm" bị phá ở mép. `scipy.ndimage.binary_closing` mặc định làm như vậy. `cv2.morphologyEx` mặc định coi ngoài ảnh là giá trị không ảnh hưởng tới phép lấy lớn nhất hay nhỏ nhất, nên giữ được mép. Khi vật chạm mép, hãy đệm thêm viền (`np.pad`) trước rồi cắt lại sau.

## Tự kiểm tra

**Câu 1.** Ảnh $X$ gồm một khối 3 × 3 bên trái và một phần rộng 2 điểm bên phải, nối với nhau ở hàng dưới. Tính $X \circ B$ với $B$ vuông 3 × 3, ngoài ảnh coi là 0.

```matrix
[X | shade=1]
0 0 0 0 0 0 0 0
0 1 1 1 0 1 1 0
0 1 1 1 0 1 1 0
0 1 1 1 1 1 1 0
0 0 0 0 0 0 0 0
```

> [!hint] Gợi ý
> Dùng cách nhìn (3.20): tìm mọi vị trí đặt được cả hình vuông 3 × 3 vào trong $X$, rồi tô hết các hình vuông đó.

> [!solution] Lời giải
> Chỉ có một vị trí đặt lọt hình vuông 3 × 3: chính khối bên trái. Phần bên phải chỉ rộng 2 điểm và cầu nối chỉ cao 1 điểm, nên bị xóa hết.
>
> ```output
> X ∘ vuông 3 x 3:
>    0 0 0 0 0 0 0 0
>    0 1 1 1 0 0 0 0
>    0 1 1 1 0 0 0 0
>    0 1 1 1 0 0 0 0
>    0 0 0 0 0 0 0 0
> ```

**Câu 2.** Cũng ảnh $X$, tính $X \bullet B$.

> [!hint] Gợi ý
> Mở rộng trước. Khe giữa hai phần ở hàng 1 và 2 chỉ rộng 1 điểm. Sau đó xói mòn: mép ngoài trở về chỗ cũ, còn khe thì sao?

> [!solution] Lời giải
> Khe rộng 1 điểm bị lấp, ta được một khối 3 × 6 liền.
>
> ```output
> X • vuông 3 x 3:
>    0 0 0 0 0 0 0 0
>    0 1 1 1 1 1 1 0
>    0 1 1 1 1 1 1 0
>    0 1 1 1 1 1 1 0
>    0 0 0 0 0 0 0 0
> ```

**Câu 3.** Một hàng ảnh xám là $[5, 5, 1, 5, 5, 0, 0, 5, 5, 8, 8, 5, 5]$. Tính closing với cửa sổ phẳng rộng 3, biên lặp lại. Chi tiết nào bị xóa?

> [!hint] Gợi ý
> Lấy lớn nhất trong cửa sổ 3 trước, rồi lấy nhỏ nhất trong cửa sổ 3 của kết quả. Closing chỉ xóa chi tiết tối hẹp hơn 3 điểm.

> [!solution] Lời giải
> ```output
> closing rộng 3: [5, 5, 5, 5, 5, 5, 5, 5, 5, 8, 8, 5, 5]
> ```
>
> Hố 1 rộng 1 điểm và hố 0, 0 rộng 2 điểm đều được lấp lên 5. Đỉnh 8, 8 là chi tiết sáng nên closing giữ nguyên. Nếu làm opening thì ngược lại: đỉnh 8, 8 bị gọt xuống 5, cả đoạn 5, 5 hẹp giữa hai hố cũng bị kéo xuống.
>
> ```output
> opening rộng 3: [5, 5, 1, 1, 1, 0, 0, 5, 5, 5, 5, 5, 5]
> ```

**Câu 4.** Giảng viên hỏi: "Opening một ảnh ba lần liên tiếp với cùng cấu tử thì xóa được nhiều hơn một lần không?"

> [!solution] Gợi ý trả lời
> Không. Theo tính chất ở tr.74, $(A \circ B) \circ B = A \circ B$: sau lần đầu, mọi phần còn lại đều là hợp của các bản dời của $B$ nằm gọn trong vật, nên lần sau không xóa thêm gì. Muốn xóa chi tiết to hơn phải đổi sang cấu tử to hơn.

**Câu 5.** Ảnh vân tay tách ngưỡng có đường vân trắng, nhiều chỗ đường vân bị đứt một hai điểm. Dùng opening hay closing? Có rủi ro gì?

> [!solution] Gợi ý trả lời
> Closing, vì chỗ đứt là chi tiết tối hẹp nằm giữa hai đoạn sáng. Rủi ro: nếu khoảng cách giữa hai đường vân cạnh nhau cũng hẹp hơn cấu tử thì chúng bị dính vào nhau. Chọn cấu tử nhỏ hơn khoảng cách giữa các đường vân.

**Câu 6.** Opening khác xói mòn ở điểm nào, nếu cả hai đều xóa được chấm lẻ?

> [!solution] Gợi ý trả lời
> Xói mòn làm mọi vật co lại một lớp bằng nửa cấu tử. Opening mở rộng trở lại sau đó, nên vật đủ to giữ gần nguyên kích thước và hình dạng; chỉ góc nhọn và chi tiết nhỏ hơn cấu tử bị mất.

> [!sources]
> - Lê Thanh Hà, *Giáo trình Xử lý ảnh*, mục 3.3.3, tr.71-74: công thức (3.18)-(3.21), Hình 3.11-3.14; mục 4.1.4-4.1.5, tr.110-112.
> - Ảnh mẫu từ bộ dữ liệu scikit-image, nguồn và giấy phép ghi trong `public/images/xla/samples/LICENSES.md`.
> - SciPy, tài liệu `scipy.ndimage.binary_opening`, `binary_closing`, `grey_opening`, `grey_closing`; OpenCV, tài liệu `morphologyEx`.
