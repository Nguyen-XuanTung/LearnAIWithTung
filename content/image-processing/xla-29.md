---
id: xla-29
title: Làm đầy lỗ trống và làm mượt biên
format: lecture
---

Tách ngưỡng (bài [Tăng tương phản và tách ngưỡng](/#/lesson/xla-02)) cho ra ảnh nhị phân, nhưng hiếm khi sạch: bên trong vật lỗ chỗ những lỗ nhỏ, mép vật răng cưa, nền lấm tấm chấm sáng. Mục 4.1.4-4.1.5 (tr.110-113) dùng lại opening và closing của bài [Opening và closing](/#/lesson/xla-05) để sửa các lỗi đó, và trả lời hai câu hỏi thực tế: **chọn cấu tử to bao nhiêu**, và **ghép hai phép theo thứ tự nào**.

```figure
cols: 2
/images/xla/fig/c4-hf-zoom-bin.png | Sau tách ngưỡng | pixelated
/images/xla/fig/c4-hf-zoom-B3.png | Closing với B3 | pixelated
caption: Một tuyến tròn trong ảnh mô nhuộm, phóng to 2 lần. Sau tách ngưỡng, trong khung này có 129 lỗ; closing với cấu tử hình thoi 7 × 7 lấp hết, đổi lại mép vật cũng bị kéo căng ra.
```

## Ba cấu tử của sách

Sách dùng ba cấu tử hình thoi, công thức (4.16)-(4.18), tr.110. Ô đậm là gốc.

```matrix
[B1 | shade=1]
0 1 0
1 *1 1
0 1 0
[B2 | shade=1]
0 0 1 0 0
0 1 1 1 0
1 1 *1 1 1
0 1 1 1 0
0 0 1 0 0
[B3 (bài này chọn) | shade=1]
0 0 0 1 0 0 0
0 0 1 1 1 0 0
0 1 1 1 1 1 0
1 1 1 *1 1 1 1
0 1 1 1 1 1 0
0 0 1 1 1 0 0
0 0 0 1 0 0 0
caption: B1 là chữ thập 3 × 3, B2 là hình thoi 5 × 5. B3 ở đây là hình thoi 7 × 7, theo cùng quy luật: mọi điểm cách gốc tổng khoảng cách hàng và cột không quá 3.
```

> [!book] Đối chiếu giáo trình
> Ở tr.110, (4.17) và (4.18) in hai ma trận giống hệt nhau, nên B3 trên giấy chính là B2. Nhưng tr.111 nói Hình 4.19 (phải dưới) dùng B3 và lấp được nhiều lỗ hơn B2, tức B3 phải lớn hơn. Bài này chọn B3 là hình thoi 7 × 7 cho đúng quy luật B1, B2; đây là lựa chọn của bài, không phải số liệu của sách. Nếu lớp dùng một B3 khác, hãy hỏi giảng viên.

```snippet
se
```

```output
B1: 3 x 3, 5 điểm
B2: 5 x 5, 13 điểm
B3: 7 x 7, 25 điểm
```

## Lỗ nào được lấp: làm tay

Nhắc lại công thức (3.19), tr.71: closing là mở rộng rồi xói mòn, $A \bullet B = (A \oplus B) \ominus B$. Có một cách đoán kết quả mà không phải tính hai bước:

> [!note] Quy tắc đặt vừa
> Một điểm nền **vẫn là nền** sau closing khi và chỉ khi có một bản sao của $B$ chứa điểm đó và nằm trọn trong nền. Nói gọn: closing lấp phần nào của lỗ mà cấu tử không lọt vào được.

Quy tắc này là cách nhìn opening (3.20) áp cho nền: với cấu tử đối xứng, phần nền còn lại sau closing chính là opening của nền. Thử với một mảng vật có lỗ vuông 3 × 3 ở giữa:

```matrix
[E | shade=1]
1 1 1 1 1 1 1
1 1 1 1 1 1 1
1 1 0 0 0 1 1
1 1 0 0 0 1 1
1 1 0 0 0 1 1
1 1 1 1 1 1 1
1 1 1 1 1 1 1
caption: Lỗ 3 × 3 có 9 điểm. Chữ thập B1 (3 × 3) đặt lọt vào lỗ được đúng một chỗ, tâm ở giữa lỗ. Hình thoi B2 (5 × 5) không lọt được chỗ nào.
```

Theo quy tắc, chữ thập đặt ở giữa lỗ còn nguyên, nên 5 điểm của nó vẫn là nền; bốn góc lỗ thì không chữ thập nào chứa mà còn lọt trong lỗ, nên được lấp. Với B2 thì cả lỗ được lấp. Chạy để kiểm tra:

```snippet
hand
```

```output
closing với B1:
  1 1 1 1 1 1 1
  1 1 1 1 1 1 1
  1 1 1 0 1 1 1
  1 1 0 0 0 1 1
  1 1 1 0 1 1 1
  1 1 1 1 1 1 1
  1 1 1 1 1 1 1
closing với B2:
  1 1 1 1 1 1 1
  1 1 1 1 1 1 1
  1 1 1 1 1 1 1
  1 1 1 1 1 1 1
  1 1 1 1 1 1 1
  1 1 1 1 1 1 1
  1 1 1 1 1 1 1
```

Vì sao lại ra hình chữ thập, nếu tính theo hai bước: mở rộng với B1 lấp mọi điểm của lỗ có một láng giềng 4 thuộc vật, tức 8 điểm viền lỗ, chỉ còn điểm giữa. Xói mòn sau đó xóa lại mọi điểm có láng giềng 4 là nền, tức 4 điểm sát điểm giữa. Còn lại 5 điểm, đúng bằng chữ thập.

> [!warn] Cần lưu ý
> Biên ảnh ở đây lặp lại điểm gần nhất như quy ước của sách (tr.62), cho từng bước mở rộng và xói mòn. Nếu coi ngoài ảnh là 0 thì bước xói mòn gọt mất vật chạm mép ảnh, như bài [Opening và closing](/#/lesson/xla-05) đã cảnh báo; ảnh E trên chạm mép ở cả bốn phía nên sẽ ra kết quả khác.

## Một ảnh thật: mô nhuộm sau tách ngưỡng

Sách minh họa bằng ảnh những củ khoai tây sau tách ngưỡng (Hình 4.17 phải dưới, tr.108): bên trong mỗi củ có rất nhiều lỗ li ti do ánh sáng không đều và màu sắc trên bề mặt củ. Bài này dùng một ảnh có cùng vấn đề: ảnh nhuộm mô, chuyển sang xám rồi lấy các điểm tối hơn 160 làm vật.

```figure
cols: 2
/images/xla/fig/c4-hf-ihc.png | Ảnh xám, khung cam là tuyến tròn được phóng to ở đầu bài
/images/xla/fig/c4-hf-bin.png | f < 160 thành 1 (trắng)
caption: Ảnh nhuộm hóa mô miễn dịch từ bộ dữ liệu scikit-image, 320 × 320. Các tuyến bắt màu đậm thành vật, nhưng những chấm sáng hơn bên trong tuyến thành vô số lỗ.
```

Để so sánh các cách xử lý, ta đếm ba thứ. **Vùng**: số mảnh vật rời nhau. **Lỗ**: vùng nền bị vật bao kín, không chạm mép ảnh, chia theo cỡ: nhỏ (tới 5 điểm), vừa (6 tới 30), to (trên 30). **Chu vi**: số điểm vật có ít nhất một láng giềng 4 là nền; biên càng răng cưa, chu vi càng lớn.

```snippet
measure
```

```output
ảnh 320 x 320, 53231 điểm 1
ảnh nhị phân: 258 vùng, 780 lỗ (nhỏ 612, vừa 128, to 40), chu vi 10346
```

780 lỗ, phần lớn chỉ vài điểm. Đây là thông tin sách khuyên nên xem trước khi chọn cấu tử (tr.111): lỗ cỡ nào thì cấu tử cỡ đó.

## Closing với ba cấu tử

```snippet
closing
```

```output
closing B1: thêm 3219 điểm, 2671 trong lỗ, 548 ở ngoài lỗ
  closing B1: 186 vùng, 164 lỗ (nhỏ 40, vừa 98, to 26), chu vi 5526
closing B2: thêm 5824 điểm, 4437 trong lỗ, 1387 ở ngoài lỗ
  closing B2: 151 vùng, 48 lỗ (nhỏ 0, vừa 34, to 14), chu vi 3579
closing B3: thêm 7615 điểm, 5256 trong lỗ, 2359 ở ngoài lỗ
  closing B3: 134 vùng, 9 lỗ (nhỏ 0, vừa 5, to 4), chu vi 2720
```

```figure
cols: 2
/images/xla/fig/c4-hf-zoom-B1.png | Closing B1: còn lỗ cỡ vừa | pixelated
/images/xla/fig/c4-hf-zoom-B2.png | Closing B2: còn vài lỗ hình thoi nhỏ | pixelated
caption: Cùng khung tuyến tròn như đầu bài, phóng to 2 lần. Các lỗ còn lại sau B2 có dạng hình thoi nhỏ, đúng như quy tắc đặt vừa: phần lỗ đủ rộng để B2 lọt vào thì giữ nguyên. Lỗ nhỏ nhất còn lại có đúng 13 điểm, chính là hình B2.
```

Đọc bảng số theo từng hàng:

| Cấu tử | Lỗ còn | Thêm ngoài lỗ | Chu vi |
|---|---|---|---|
| Gốc | 780 | 0 | 10346 |
| B1 | 164 | 548 | 5526 |
| B2 | 48 | 1387 | 3579 |
| B3 | 9 | 2359 | 2720 |

Cấu tử càng lớn, càng ít lỗ, và biên càng trơn (chu vi giảm). Nhưng cột "thêm ngoài lỗ" tăng mạnh, từ 548 lên 2359: đó là những điểm closing thêm vào **ngoài lỗ**, ở các khe hẹp giữa hai vật và các vết lõm trên mép. Đó chính là tác dụng phụ sách nói ở tr.111: cấu tử lớn lấp được lỗ lớn nhưng làm biến dạng cạnh biên nhiều hơn. Số vùng giảm từ 258 xuống 134 cũng một phần vì vậy: có những vật rời nhau bị nối lại qua khe hẹp.

> [!note] Chọn cấu tử
> Lấy cấu tử nhỏ nhất mà không lọt vào các lỗ cần lấp. Ở ảnh này phần lớn lỗ chỉ vài điểm, B2 đã lấp hết lỗ nhỏ; B3 chỉ cần khi muốn lấp cả lỗ cỡ vừa và chấp nhận mép bị kéo căng.

## Lấp mọi lỗ bất kể kích thước

Nếu mục tiêu chỉ là "không còn lỗ", có một phép khác: lấy mọi vùng nền không nối được tới mép ảnh và tô thành vật. Thư viện SciPy có sẵn hàm `ndimage.binary_fill_holes`.

```snippet
fill
```

```output
binary_fill_holes: 216 vùng, 0 lỗ (nhỏ 0, vừa 0, to 0), chu vi 3694
lỗ to (trên 30 điểm) trước khi lấp: 40
```

```figure
cols: 2
/images/xla/fig/c4-hf-zoom-B3.png | Closing B3 | pixelated
/images/xla/fig/c4-hf-zoom-fill.png | binary_fill_holes | pixelated
caption: Bên trong tuyến, hai cách cho kết quả gần như nhau. Khác ở mép: closing làm tròn mép, còn binary_fill_holes để nguyên mép và mọi chấm lẻ bên ngoài.
```

Hai phép khác nhau ở ba chỗ:

- `binary_fill_holes` lấp cả 40 lỗ to. Nếu lỗ to là một phần thật của vật, ví dụ lỗ giữa một vòng đệm, thì nó bị lấp mất. Closing chỉ lấp lỗ nhỏ hơn cấu tử nên giữ được lỗ to.
- `binary_fill_holes` không đụng tới mép vật và không nối hai vật: số vùng còn 216, so với 134 của closing B3.
- Một lỗ hở ra mép vật dù chỉ một điểm (một vết nứt nối ra nền ngoài) thì không còn là lỗ, `binary_fill_holes` bỏ qua nó. Closing vẫn lấp được vết nứt nếu nó hẹp hơn cấu tử.

> [!book] Đối chiếu giáo trình
> Mục 4.1.4 của sách chỉ trình bày closing. `binary_fill_holes` không có trong mục này, bài nêu thêm để so sánh.

## Làm mượt biên: thứ tự opening và closing

Mục 4.1.5 (tr.111-113) xét ảnh X quang khớp gối sau tách ngưỡng (Hình 4.20). Ảnh có hai loại khuyết tật: chấm sáng rải trên nền tối và chấm tối trên phần xương sáng, cộng với mép xương bị đứt gãy. Sách dùng B3 và làm **opening trước, closing sau**: opening xóa chấm sáng trên nền, rồi closing nối lại các nét đứt trên mép và lấp chấm tối. Bài [Opening và closing](/#/lesson/xla-05) đã thử cách ghép này trên ảnh con ngựa có nhiễu và ảnh đồng xu.

Thứ tự đó hợp với ảnh khớp gối vì xương ở đó gần như đặc, opening không làm hại nó. Ảnh mô nhuộm thì khác: vật chi chít lỗ. Thử cả hai thứ tự với cùng B3:

```snippet
order
```

```output
opening rồi closing: 15 vùng, 14 lỗ (nhỏ 0, vừa 2, to 12), chu vi 2789
closing rồi opening: 4 vùng, 6 lỗ (nhỏ 0, vừa 2, to 4), chu vi 1590
khung tuyến tròn, ảnh nhị phân: mảnh lớn nhất 5381 điểm, 129 lỗ
khung tuyến tròn, opening rồi closing: mảnh lớn nhất 4481 điểm, 5 lỗ
khung tuyến tròn, closing rồi opening: mảnh lớn nhất 6680 điểm, 0 lỗ
```

```figure
cols: 2
/images/xla/fig/c4-hf-outline-oc.png | Opening rồi closing (như sách), 15 vùng
/images/xla/fig/c4-hf-outline-co.png | Closing rồi opening, 4 vùng
caption: Đường cam là biên của vật sau hai phép, vẽ đè lên ảnh xám. Bên trái, tuyến ở mép trái ảnh vỡ thành nhiều mảnh, tuyến tròn bị khoét những lỗ hình thoi to và mép trên bị gặm vào. Bên phải, các tuyến thành những vùng liền với biên trơn.
```

Opening trước thì xói mòn của nó đặt B3 lên một vật lỗ chỗ: hầu như chỗ nào cũng có một lỗ trong tầm 3 điểm, nên vật bị gặm nát trước khi closing kịp lấp lỗ. Trong khung tuyến tròn, mảnh lớn nhất chỉ còn 4481 điểm, so với 6680 khi làm closing trước. Closing trước thì lỗ được lấp khi vật còn nguyên, opening sau chỉ còn việc gọt chấm lẻ và mép nhọn.

> [!note] Chọn thứ tự
> Xem khuyết tật nào chiếm ưu thế. Nhiễu chủ yếu là chấm sáng trên nền, vật gần như đặc (ảnh khớp gối của sách, con ngựa trong bài Opening và closing): opening trước. Vật chi chít lỗ (khoai tây, mô nhuộm): closing trước. Nhìn ảnh nhị phân và đếm vùng, lỗ như trên trước khi chọn.

Có một lỗi mà cả hai thứ tự đều không sửa được: hai tuyến lớn phía trên đã dính nhau từ lúc tách ngưỡng, và sau cả hai cách chúng vẫn là một vùng. Hình thái học sửa lỗi nhỏ hơn cấu tử, không sửa được một ngưỡng nối liền hai vật.

## Trong thư viện

OpenCV gọi closing là `cv2.morphologyEx` với `cv2.MORPH_CLOSE`. Cách xử lý biên mặc định của OpenCV cho kết quả giống hệt cách lặp mép dùng trong bài.

```snippet
library
```

```output
cv2.morphologyEx(MORPH_CLOSE) khớp với closing lặp mép: True
cấu tử chữ thập của OpenCV là B1: True
```

Hình thoi lớn hơn không có sẵn trong `cv2.getStructuringElement` (chỉ có chữ nhật, chữ thập và elip), nên tự tạo bằng NumPy như hàm `diamond` trong ví dụ, rồi đổi sang `uint8` trước khi truyền cho OpenCV.

## Tự kiểm tra

**Câu 1.** Ảnh $X$ có hai lỗ: một lỗ 2 × 2 và một lỗ 4 × 4. Dùng quy tắc đặt vừa, đoán kết quả closing với B1 và với B2, rồi đếm số điểm nền còn lại trong mỗi trường hợp.

```matrix
[X | shade=1]
1 1 1 1 1 1 1 1
1 0 0 1 1 1 1 1
1 0 0 1 1 1 1 1
1 1 1 0 0 0 0 1
1 1 1 0 0 0 0 1
1 1 1 0 0 0 0 1
1 1 1 0 0 0 0 1
1 1 1 1 1 1 1 1
```

> [!hint] Gợi ý
> Chữ thập 3 × 3 cần một ô có đủ bốn láng giềng 4 cùng là nền. Lỗ 2 × 2 có ô nào như vậy không? Trong lỗ 4 × 4, những ô nào làm tâm được?

> [!solution] Lời giải
> Với B1: lỗ 2 × 2 không chứa nổi chữ thập nào, nên được lấp hết. Trong lỗ 4 × 4, tâm chữ thập đặt được ở 4 ô giữa; hợp của 4 chữ thập là lỗ 4 × 4 bỏ đi 4 góc, còn 12 điểm nền. Với B2 (hình thoi 5 × 5) không lỗ nào chứa nổi, cả hai lỗ được lấp, không còn điểm nền nào.
>
> ```snippet
> exercise
> ```
>
> ```output
> closing X với B1:
>   1 1 1 1 1 1 1 1
>   1 1 1 1 1 1 1 1
>   1 1 1 1 1 1 1 1
>   1 1 1 1 0 0 1 1
>   1 1 1 0 0 0 0 1
>   1 1 1 0 0 0 0 1
>   1 1 1 1 0 0 1 1
>   1 1 1 1 1 1 1 1
> ```

**Câu 2.** Trong bảng closing ở trên, cột "điểm thêm ngoài lỗ" tăng từ 548 lên 2359. Giải thích bằng quy tắc đặt vừa vì sao cấu tử lớn thêm nhiều điểm ở khe giữa hai vật hơn.

> [!solution] Lời giải
> Khe giữa hai vật cũng là nền. Theo quy tắc đặt vừa, một điểm của khe giữ được là nền chỉ khi cấu tử lọt vào khe. Khe rộng 4 điểm chứa được chữ thập 3 × 3 nhưng không chứa được hình thoi 7 × 7, nên với B3 cả khe bị lấp và hai vật dính lại. Cấu tử càng lớn, càng nhiều khe và vết lõm trên mép không chứa nổi nó.

**Câu 3.** Một bạn chụp các viên thuốc tròn trắng trên khay đen. Sau tách ngưỡng, các viên thuốc gần như đặc, nhưng nền khay có nhiều đốm sáng do bụi. Bạn ấy nên ghép opening và closing theo thứ tự nào? Còn ảnh các lát cam cắt ngang, mỗi lát có nhiều lỗ tối do hạt và màng?

> [!solution] Lời giải
> Viên thuốc: vật đặc, khuyết tật chính là đốm sáng trên nền, nên opening trước để xóa đốm, closing sau để làm mượt mép, giống ảnh khớp gối của sách. Lát cam: vật chi chít lỗ, opening trước sẽ gặm nát lát cam như tuyến ở mép trái ảnh mô nhuộm, nên closing trước để lấp lỗ, opening sau.

**Câu 4 (hỏi đáp miệng).** Khi nào nên dùng `binary_fill_holes` thay cho closing, và khi nào không được dùng?

> [!solution] Lời giải
> Dùng khi mọi lỗ kín đều là lỗi, kể cả lỗ to, và muốn giữ nguyên mép vật, ví dụ tô đặc một vật đã có đường bao kín. Không dùng khi vật có lỗ thật (vòng đệm, chữ O, khung cửa sổ), vì nó lấp mất; cũng không giúp gì với lỗ hở ra mép vật hay chấm lẻ trên nền.

> [!sources]
> - Lê Thanh Hà, Giáo trình Xử lý ảnh: mục 4.1.4-4.1.5, tr.110-113; Hình 4.17 tr.108, Hình 4.19 tr.111, Hình 4.20 tr.112; closing (3.19) tr.71.
> - SciPy, `scipy.ndimage.binary_closing`, `binary_fill_holes`, `label`.
> - OpenCV, `cv2.morphologyEx`, `cv2.getStructuringElement`.
> - Ảnh mô nhuộm: bộ dữ liệu mẫu của scikit-image (xem `public/images/xla/samples/LICENSES.md`).
