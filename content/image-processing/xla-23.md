---
id: xla-23
title: Xói mòn và mở rộng
format: lecture
---

Sau khi tách ngưỡng, ta thường được một ảnh nhị phân: vật trắng trên nền đen. Ảnh như vậy hay có lỗi nhỏ: chấm lẻ, mép răng cưa, khe hở một hai điểm. Muốn sửa chúng, ta cần phép làm vật **co lại** một chút hoặc **phình ra** một chút theo một khuôn cho trước. Đó là hai phép hình thái cơ bản nhất: **xói mòn** (erosion) và **mở rộng** (dilation), mục 3.3.1-3.3.2, tr.68-71.

```figure
cols: 3
/images/xla/fig/c3-morph-horse.png | Ảnh nhị phân gốc
/images/xla/fig/c3-morph-ero7.png | Xói mòn, vuông 7 × 7
/images/xla/fig/c3-morph-dil7.png | Mở rộng, vuông 7 × 7
caption: Hình bóng con ngựa từ bộ ảnh mẫu scikit-image, 262 × 320 điểm. Xói mòn làm con ngựa gầy đi, chân mảnh bị cắt rời. Mở rộng làm nó béo ra, khe giữa các chân hẹp lại.
```

## Ảnh nhị phân là một tập điểm

Hình thái học nhìn ảnh nhị phân như một **tập hợp**: tập $A$ gồm tọa độ của mọi điểm bằng 1. Phép biến đổi được mô tả bằng một tập nhỏ thứ hai, **cấu tử** $B$ (structuring element, SE), gồm vài độ lệch quanh một điểm gốc $(0, 0)$. Cấu tử đóng vai trò giống cửa sổ trong bài lọc, chỉ khác là mỗi ô chỉ có hai trạng thái: thuộc $B$ hoặc không.

Giáo trình dùng hai phép trên cấu tử (tr.68):

- **Đối xứng** (3.14): $\hat{B} = \{w \mid w = -b,\ b \in B\}$. Lật mọi độ lệch qua gốc, tức xoay cấu tử 180°.
- **Tịnh tiến** (3.15): $(B)_z = \{c \mid c = b + z,\ b \in B\}$. Dời cả cấu tử sao cho gốc nằm tại $z$.

Trong bài này độ lệch viết theo (hàng, cột) cho khớp với mảng NumPy. Với cấu tử ba điểm: gốc, ô bên phải gốc và ô chéo dưới phải:

```snippet
sets
```

```output
B           = [(0, 0), (0, 1), (1, 1)]
B̂ (3.14)    = [(0, 0), (0, -1), (-1, -1)]
(B)z, z = (2, 3) (3.15) = [(2, 3), (2, 4), (3, 4)]
```

```matrix
[B | shade=1]
0 0 0
0 *1 1
0 0 1
[B̂ (lật qua gốc) | shade=1]
1 0 0
1 *1 0
0 0 0
caption: Ô tô đậm là gốc. Ô trắng thuộc cấu tử. Lật qua gốc thì ô bên phải thành ô bên trái, ô dưới phải thành ô trên trái.
```

Cấu tử vuông 3 × 3 hay chữ thập thì đối xứng sẵn: $\hat{B} = B$. Phần lớn ví dụ trong sách dùng loại này, nên phép lật chỉ thấy rõ tác dụng ở cấu tử lệch như trên.

## Xói mòn: cấu tử phải nằm trọn trong vật

Công thức (3.16), tr.68:

$$
A \ominus B = \{\, z \mid (B)_z \subseteq A \,\}
$$

Đọc thành lời: đặt gốc của $B$ lên điểm $z$. Nếu **mọi** ô của cấu tử đều rơi vào điểm 1 của ảnh thì giữ $z$, chỉ cần một ô rơi ra ngoài vật là bỏ. Sách gọi đây là cách làm "cửa sổ trượt giống như các phép lọc" (tr.69).

Thử với một khối 4 × 5 có một điểm lồi ra bên phải và cấu tử vuông 3 × 3, ngoài ảnh coi là 0:

```snippet
erode_hand
```

```output
A:
   0 0 0 0 0 0 0
   0 1 1 1 1 1 0
   0 1 1 1 1 1 1
   0 1 1 1 1 1 0
   0 1 1 1 1 1 0
   0 0 0 0 0 0 0
A ⊖ vuông 3 x 3:
   0 0 0 0 0 0 0
   0 0 0 0 0 0 0
   0 0 1 1 1 0 0
   0 0 1 1 1 0 0
   0 0 0 0 0 0 0
   0 0 0 0 0 0 0
```

Mỗi phía của khối mất một điểm, khối 4 × 5 còn 2 × 3. Điểm lồi ở hàng 2 biến mất hẳn: không có vị trí nào đặt được cả cửa sổ 3 × 3 lên nó. Đây là điều sách nhấn mạnh ở tr.70: xói mòn **xóa các chi tiết nhỏ hơn cấu tử**.

```matrix
[Gốc tại (2, 2): giữ | shade=1]
1 1 1
1 *1 1
1 1 1
[Gốc tại (2, 5): bỏ | shade=1]
1 1 0
1 *1 1
1 1 0
caption: Hai vị trí của cấu tử 3 × 3 trên khối A. Bên trái cả chín ô đều là 1. Bên phải có hai ô rơi vào nền (ô đen), nên điểm (2, 5) bị xóa dù chính nó và ô bên phải nó đều bằng 1.
```

### Khối co lại bao nhiêu

Hình 3.7 (tr.69) lấy hình vuông cạnh $d$ và cấu tử vuông cạnh $d/4$. Kết quả là hình vuông cạnh $3d/4$: mỗi mép bị cắt $d/8$, đúng **nửa cạnh cấu tử**. Trên lưới điểm, cấu tử $k \times k$ với $k$ lẻ cắt mỗi mép $(k - 1)/2$ điểm, nên khối $n \times n$ còn $n - k + 1$. Mở rộng thì ngược lại, thành $n + k - 1$:

```snippet
sizes
```

```output
cấu tử 3 x 3: xói mòn còn 8 x 8, mở rộng thành 12 x 12
cấu tử 5 x 5: xói mòn còn 6 x 6, mở rộng thành 14 x 14
cấu tử 4 x 4, gốc ở ô (1, 1): còn 7 x 7, từ hàng 4 tới 10
cấu tử 4 x 4, gốc ở ô (2, 2): còn 7 x 7, từ hàng 5 tới 11
```

Hai dòng cuối là cấu tử cạnh chẵn, loại Hình 3.8 và 3.10 dùng. Cửa sổ 4 × 4 không có ô chính giữa, nên phải chọn gốc ở một trong bốn ô gần giữa. Kích thước kết quả không đổi, nhưng **vị trí lệch nửa cửa sổ** tùy cách chọn.

> [!book] Đối chiếu giáo trình
> Hình 3.8 và 3.10 (tr.69-71) dùng "một cửa sổ chứa các giá trị 1 có kích thước 4 × 4" nhưng không nói gốc đặt ở ô nào. Với cấu tử cạnh chẵn, kết quả xói mòn và mở rộng lệch một điểm tùy chỗ đặt gốc. Khi làm bài, nếu đề cho cửa sổ cạnh chẵn mà không nói gốc, hãy ghi rõ giả thiết của mình và hỏi giảng viên cách chấm.

## Mở rộng: cấu tử lật chạm vào vật

Công thức (3.17), tr.70:

$$
A \oplus B = \{\, z \mid (\hat{B})_z \cap A \neq \varnothing \,\}
$$

Lần này dời cấu tử **đã lật** tới $z$. Chỉ cần **một** ô của nó chạm một điểm 1 là giữ $z$. Một cách nhìn tương đương dễ vẽ hơn: tại mỗi điểm của vật, đóng một con dấu hình $B$ (gốc đặt lên điểm đó); kết quả là hợp của tất cả các con dấu.

Thử với hai cột cách nhau một khe rộng 1 điểm và một chấm lẻ, cấu tử chữ thập:

```snippet
dilate_hand
```

```output
P:
   0 0 0 0 0 0 0
   0 1 0 1 0 0 0
   0 1 0 1 0 0 0
   0 1 0 1 0 0 0
   0 1 0 1 0 1 0
   0 0 0 0 0 0 0
P ⊕ chữ thập:
   0 1 0 1 0 0 0
   1 1 1 1 1 0 0
   1 1 1 1 1 0 0
   1 1 1 1 1 1 0
   1 1 1 1 1 1 1
   0 1 0 1 0 1 0
```

Khe giữa hai cột bị lấp: mỗi cột phình sang hai bên một điểm và gặp nhau ở giữa. Chấm lẻ ở góc dưới thành một chữ thập, đúng hình cấu tử. Hình 3.9 (tr.70) cho kết quả liên tục: hình vuông cạnh $d$ mở rộng bằng cấu tử cạnh $d/4$ thành hình vuông cạnh $d + d/4$, mỗi mép thêm $d/8$.

### Vì sao công thức phải lật cấu tử

Với cấu tử lệch, việc lật quyết định vật phình về phía nào. Lấy một điểm duy nhất và cấu tử $R$ gồm gốc với ô bên phải gốc:

```snippet
reflect
```

```output
một điểm ⊕ R, theo (3.17):
   0 0 0 0 0
   0 0 0 0 0
   0 0 1 1 0
   0 0 0 0 0
   0 0 0 0 0
nếu quên lật (dùng R thay cho R̂ trong 3.17):
   0 0 0 0 0
   0 0 0 0 0
   0 1 1 0 0
   0 0 0 0 0
   0 0 0 0 0
```

Theo (3.17), mở rộng một điểm cho **đúng hình $R$** đặt tại điểm đó, phình sang phải. Đây là cách nhìn "đóng dấu" ở trên. Nếu quên lật thì vật phình sang trái. Với cấu tử đối xứng như vuông hay chữ thập, hai cách cho cùng kết quả.

## Xói mòn là lấy nhỏ nhất, mở rộng là lấy lớn nhất

Với ảnh 0 và 1, "mọi ô đều là 1" nghĩa là **giá trị nhỏ nhất** trong cửa sổ bằng 1, còn "có ít nhất một ô là 1" nghĩa là **giá trị lớn nhất** bằng 1. Vậy với cấu tử đối xứng:

```snippet
minmax
```

```output
xói mòn bằng lấy nhỏ nhất trong cửa sổ 3 x 3: True
mở rộng bằng lấy lớn nhất trong cửa sổ 3 x 3: True
```

Cách nhìn này mở rộng ngay sang ảnh xám, như sách gợi ý ở tr.68 khi nói phần tử của ảnh đa cấp xám có thêm chiều thứ ba là giá trị điểm ảnh. Với cấu tử phẳng (mọi ô thuộc cấu tử có trọng số bằng nhau), **xói mòn ảnh xám là lọc nhỏ nhất, mở rộng ảnh xám là lọc lớn nhất**. Bài tập 3.3 (tr.85) hỏi đúng phép này.

```snippet
gray
```

```output
vùng 3 x 3: [[12, 40, 35], [80, 50, 90], [20, 60, 30]]
xói mòn (nhỏ nhất): 12 | mở rộng (lớn nhất): 90
trung bình, gốc: 129.0
trung bình, trung vị 5 x 5: 128.9
trung bình, xói mòn 5 x 5: 110.8
trung bình, mở rộng 5 x 5: 148.0
```

```figure
cols: 3
/images/xla/fig/c3-gray-tripod-orig.png | Ảnh gốc | pixelated
/images/xla/fig/c3-gray-tripod-ero5.png | Xói mòn xám, 5 × 5 | pixelated
/images/xla/fig/c3-gray-tripod-dil5.png | Mở rộng xám, 5 × 5 | pixelated
caption: Phần dưới ảnh camera, phóng to 2 lần; cửa sổ phẳng 5 × 5, biên lặp lại. Chân máy ảnh có sọc sáng xen sọc tối. Xói mòn giữ giá trị tối nhất nên chân máy thành thanh tối to bản; mở rộng giữ giá trị sáng nhất nên thành thanh trắng. Ở cả hai, thảm cỏ thành các mảng vuông, dấu vết của cửa sổ vuông.
```

Hãy so với bài [Lọc trung vị](/#/lesson/xla-27) ở chương 4: cả ba phép đều sắp xếp các giá trị trong cửa sổ rồi chọn một. Trung vị chọn giá trị giữa nên độ sáng chung gần như giữ nguyên (độ sáng trung bình 129,0 thành 128,9 ở trên); xói mòn chọn giá trị nhỏ nhất nên cả ảnh tối đi, mở rộng chọn lớn nhất nên sáng lên.

## Trên một hình bóng thật

```snippet
horse
```

```output
gốc           :  27806 điểm, 1 mảnh
xói mòn 3 x 3 :  25687 điểm, 2 mảnh
xói mòn 7 x 7 :  21642 điểm, 5 mảnh
mở rộng 3 x 3 :  29904 điểm, 1 mảnh
mở rộng 7 x 7 :  33702 điểm, 1 mảnh
```

Xói mòn 3 × 3 chỉ tách được một điểm lẻ ở đầu tai, phần nhọn nhất của hình. Xói mòn 7 × 7 cắt rời bốn đoạn cuối chân, vì chân ở đó mảnh hơn 7 điểm. Hai hình dưới đây tô màu phần thay đổi trên cùng ảnh gốc:

```figure
cols: 2
/images/xla/fig/c3-morph-ero7-diff.png | Xói mòn 7 × 7: phần bị xóa (cam)
/images/xla/fig/c3-morph-dil7-diff.png | Mở rộng 7 × 7: phần được thêm (xanh)
/images/xla/fig/c3-morph-legs.png | Phóng to vùng chân, xói mòn | pixelated
/images/xla/fig/c3-morph-legs-dil.png | Phóng to vùng chân, mở rộng | pixelated
caption: Màu cam là điểm thuộc ảnh gốc nhưng không còn sau xói mòn. Màu xanh là điểm mới có sau mở rộng. Viền thay đổi dày đều khoảng 3 điểm, đúng (7 − 1)/2, trừ chỗ vật mảnh hơn cấu tử thì bị xóa trọn.
```

Thử tự tay với cấu tử khác nhau. Lưới tự vẽ cho thấy ô nào được giữ; chế độ ảnh đồng xu chạy cùng phép trên ảnh thật:

```sim
morph-grid op=erode
```

## Trong thư viện

SciPy và OpenCV đều có sẵn hai phép này. Với cấu tử đối xứng, cả hai cho cùng kết quả như (3.16) và (3.17). Với cấu tử lệch thì khác:

```snippet
library
```

```output
scipy binary_dilation: [0, 0, 1, 1, 0]
cv2.dilate:            [0, 1, 1, 0, 0]
cv2.dilate với cấu tử đã lật: [0, 0, 1, 1, 0]
cv2.erode bằng (3.16): True
```

`scipy.ndimage.binary_dilation` theo đúng (3.17). `cv2.dilate` lấy giá trị lớn nhất trên các ô của cấu tử **không lật**, nên điểm phình sang trái; muốn khớp sách thì truyền cấu tử đã xoay 180°. Xói mòn không có chuyện lật, nên `cv2.erode` khớp (3.16).

> [!deep] Đào sâu: mở rộng là phép cộng tập hợp
> Viết lại (3.17): $z$ thuộc $A \oplus B$ khi có $b \in B$ sao cho $z - b \in A$, tức $z = a + b$ với $a \in A$. Vậy $A \oplus B = \{a + b \mid a \in A,\ b \in B\}$, gọi là tổng Minkowski. Phép cộng có giao hoán nên $A \oplus B = B \oplus A$; đó cũng là lý do mở rộng một điểm cho đúng hình $B$. Xói mòn thì không giao hoán. Cách nhìn này giải thích vì sao (3.17) phải có dấu mũ: phép lật làm hai dấu trừ triệt tiêu.

## Tự kiểm tra

**Câu 1.** Ảnh $E$ 5 × 6 dưới đây, ngoài ảnh coi là 0. Tính $E \ominus C$ với $C$ là chữ thập 5 điểm (gốc và bốn ô kề trên, dưới, trái, phải).

```matrix
[E | shade=1]
0 0 0 0 1 0
0 1 1 1 1 0
0 1 1 1 1 0
0 1 1 1 1 0
0 0 0 0 0 0
```

> [!hint] Gợi ý
> Một điểm được giữ khi chính nó và bốn ô kề đều bằng 1. Ở hàng 1, ô phía trên phần lớn bằng 0. Ở hàng 3, ô phía dưới đều bằng 0.

> [!solution] Lời giải
> Chỉ còn hai điểm ở hàng 2, cột 2 và cột 3. Điểm (1, 4) có ô phía trên bằng 1 nhưng ô bên phải bằng 0 nên vẫn bị xóa.
>
> ```output
> E ⊖ chữ thập:
>    0 0 0 0 0 0
>    0 0 0 0 0 0
>    0 0 1 1 0 0
>    0 0 0 0 0 0
>    0 0 0 0 0 0
> ```

**Câu 2.** Cũng ảnh $E$, tính $E \oplus C$.

> [!hint] Gợi ý
> Chữ thập đối xứng nên không cần lật. Đóng một chữ thập lên mỗi điểm 1 rồi lấy hợp. Chú ý hai góc dưới: ô nào kề một điểm 1?

> [!solution] Lời giải
> ```output
> E ⊕ chữ thập:
>    0 1 1 1 1 1
>    1 1 1 1 1 1
>    1 1 1 1 1 1
>    1 1 1 1 1 1
>    0 1 1 1 1 0
> ```
>
> Hàng 0 có 5 điểm: các điểm ở hàng 1 phình lên, còn điểm lồi ở cột 4 phình thêm sang cột 5. Ba góc còn 0 vì chỉ kề chéo với vật, mà chữ thập không có ô chéo.

**Câu 3.** Theo kiểu bài tập 3.3 (tr.85): áp dụng xói mòn và mở rộng ảnh xám với cửa sổ 3 × 3, tâm ở giữa, cho ma trận $J$. Biên lặp lại như quy ước ở tr.62.

```matrix
[J | shade=9]
5 1 7 2
3 8 6 4
9 2 5 7
4 6 3 8
```

> [!hint] Gợi ý
> Với lấy nhỏ nhất và lớn nhất, các ô chép ra ngoài biên chỉ lặp lại giá trị đã có trong cửa sổ, nên chỉ cần xét các ô nằm trong ảnh. Ở góc, cửa sổ còn 4 ô; ở cạnh, còn 6 ô.

> [!solution] Lời giải
> ```output
> J xói mòn 3 x 3 (biên lặp lại):
>    1 1 1 2
>    1 1 1 2
>    2 2 2 3
>    2 2 2 3
> J mở rộng 3 x 3 (biên lặp lại):
>    8 8 8 7
>    9 9 8 7
>    9 9 8 8
> bỏ qua ô ngoài ảnh cho cùng kết quả: True
> ```
>
> Ví dụ góc trên phải: các ô trong ảnh là 7, 2, 6, 4, nhỏ nhất 2, lớn nhất 7.

**Câu 4.** Giảng viên hỏi: "Xói mòn một khối vuông 20 × 20 bằng cấu tử vuông 5 × 5 thì còn bao nhiêu? Mở rộng thì thành bao nhiêu?" Trả lời và giải thích trong một câu.

> [!solution] Gợi ý trả lời
> Còn 16 × 16 và thành 24 × 24. Cấu tử 5 × 5 có nửa cạnh 2 điểm quanh gốc, nên mỗi mép mất 2 điểm khi xói mòn và thêm 2 điểm khi mở rộng, đúng như Hình 3.7 và 3.9 nói mép thay đổi bằng nửa cạnh cấu tử.

**Câu 5.** Khi nào kết quả mở rộng phụ thuộc vào việc có lật cấu tử hay không? Nêu một hậu quả khi dùng thư viện.

> [!solution] Gợi ý trả lời
> Chỉ khi cấu tử không đối xứng qua gốc. Khi đó `cv2.dilate` (không lật) và (3.17) cho vật phình về hai phía ngược nhau, nên cần xoay cấu tử 180° trước khi đưa cho OpenCV nếu muốn khớp sách.

**Câu 6.** Xói mòn ảnh xám và lọc trung vị giống và khác nhau thế nào?

> [!solution] Gợi ý trả lời
> Giống: cả hai sắp các giá trị trong cửa sổ rồi chọn một, không nhân với trọng số. Khác: trung vị chọn giá trị giữa nên giữ độ sáng chung và hợp để chữa nhiễu muối tiêu; xói mòn chọn nhỏ nhất nên làm vùng tối lan ra và cả ảnh tối đi.

> [!sources]
> - Lê Thanh Hà, *Giáo trình Xử lý ảnh*, mục 3.3-3.3.2, tr.68-71: công thức (3.14)-(3.17), Hình 3.7-3.10; bài tập 3.3, tr.85.
> - Ảnh mẫu từ bộ dữ liệu scikit-image, nguồn và giấy phép ghi trong `public/images/xla/samples/LICENSES.md`.
> - SciPy, tài liệu `scipy.ndimage.binary_erosion`, `binary_dilation`, `grey_erosion`; OpenCV, tài liệu `erode` và `dilate`.
