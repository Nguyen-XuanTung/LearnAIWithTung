---
id: xla-27
title: Lọc trung vị
format: lecture
---

Ảnh dưới bị lấm tấm những chấm trắng tinh và đen kịt, như ai đó rắc muối tiêu lên. Đây là **nhiễu muối tiêu** (*salt and pepper noise*), giáo trình gọi là nhiễu xung (tr.96): phần lớn điểm ảnh còn nguyên, nhưng điểm nào bị dính thì mất hẳn giá trị thật, thành 255 (muối) hoặc 0 (tiêu). Nó hay gặp khi cảm biến hoặc đường truyền bị lỗi trong chốc lát.

```figure
cols: 3
/images/xla/fig/c4-sp-orig.png | Ảnh gốc
/images/xla/fig/c4-sp-noisy.png | 10% điểm ảnh dính muối tiêu
/images/xla/fig/c4-sp-median3.png | Sau lọc trung vị 3 × 3
caption: Nhiễu được rắc ngẫu nhiên với hạt giống cố định. Ảnh cuối là kết quả thật của lọc trung vị, gần như sạch hoàn toàn.
```

Ta đã có một cách làm mịn là lọc trung bình. Thử nó trước, để thấy vì sao cần một cách khác.

## Lọc trung bình thất bại ở đâu

Phóng to vùng máy ảnh và bàn tay người chụp của ba phiên bản:

```figure
cols: 3
pixelated
/images/xla/fig/c4-sp-noisy-zoom.png | Ảnh nhiễu
/images/xla/fig/c4-sp-mean3-zoom.png | Lọc trung bình 3 × 3
/images/xla/fig/c4-sp-median3-zoom.png | Lọc trung vị 3 × 3
caption: Lọc trung bình không xóa được hạt nhiễu, chỉ biến mỗi hạt thành một đốm mờ to 3 × 3. Trung vị xóa sạch mà biên vẫn sắc.
```

Lấy đúng một cửa sổ 3 × 3 của ảnh nhiễu trên, ở vùng áo khoác tối. Tám điểm xung quanh đều quanh mức 20, riêng điểm giữa dính một hạt muối:

```matrix
[Cửa sổ 3 × 3 thật của ảnh nhiễu | shade=255]
21 24 26
21 *255 15
19 19 25
caption: Hàng 44, cột 117 của ảnh (đếm từ 1). Giá trị thật của điểm giữa trước khi bị nhiễu là 20.
```

Trung bình chín số là $425/9 \approx 47{,}22$. Hạt muối không biến mất mà bị chia nhỏ ra: điểm giữa vẫn sáng gấp đôi nền. Tệ hơn, chín cửa sổ có chứa điểm muối ấy (cửa sổ của chính nó và của tám hàng xóm) đều bị kéo lên khoảng $(255 - 20)/9 \approx 26$ mức. Một chấm trắng sắc biến thành một mảng mờ 3 × 3. Lý do gốc rễ: trung bình cộng **rất nhạy với giá trị ngoại lai**. Một số quá lớn đủ kéo cả tổng đi xa.

## Ý tưởng: xếp hàng rồi lấy người đứng giữa

Thay vì cộng, ta **xếp chín giá trị theo thứ tự tăng dần** rồi lấy số đứng giữa, tức số thứ năm:

```matrix
[Xếp tăng dần]
15 19 19 21 *21 24 25 26 !255
caption: Số thứ năm là 21. Hạt muối 255 bị đẩy về cuối hàng và không ảnh hưởng gì tới kết quả.
```

```output
cửa sổ: [[21, 24, 26], [21, 255, 15], [19, 19, 25]]
xếp tăng dần: [15, 19, 19, 21, 21, 24, 25, 26, 255]
trung bình: 47.22
trung vị: 21
giá trị trong ảnh gốc: 20
```

Kết quả 21, gần như đúng giá trị thật 20. Một giá trị cực đoan, dù lớn đến mấy, luôn bị đẩy ra đầu hoặc cuối hàng, nên không bao giờ thành số đứng giữa. Hạt tiêu 0 cũng vậy, chỉ khác là bị đẩy lên đầu hàng.

Đó là **lọc trung vị** (*median filter*). Giáo trình định nghĩa ở mục 4.1.1.3 (tr.96): trung vị của một tập số là giá trị $\varepsilon$ sao cho một nửa tập nhỏ hơn hoặc bằng $\varepsilon$, nửa còn lại lớn hơn hoặc bằng $\varepsilon$. Để lọc tại một điểm: lấy điểm đó và các hàng xóm trong cửa sổ, sắp xếp, gán giá trị đứng giữa cho điểm đó. Với cửa sổ 3 × 3 là giá trị thứ 5 trong 9; với 5 × 5 là thứ 13 trong 25.

Khi có giá trị trùng nhau, cứ giữ nguyên chúng trong hàng. Ví dụ trong sách:

```output
xếp lại: [10, 15, 20, 20, 20, 20, 20, 25, 100] -> trung vị 20
```

Lọc trung vị **không phải** là một cửa sổ nhân rồi cộng như bài [Cửa sổ trượt: nhân rồi cộng](/#/lesson/xla-21). Không có bảng hệ số nào cho ra "số đứng giữa", vì kết quả phụ thuộc vào thứ tự của các giá trị chứ không phải vị trí của chúng. Giáo trình gọi đây là phép lọc **phi tuyến** dựa trên thứ hạng.

## So trên cả ảnh

Cùng một ảnh nhiễu, bốn cách lọc. Con số RMSE là độ lệch trung bình so với ảnh gốc (công thức (7.9), tr.209), càng nhỏ càng tốt:

```figure
cols: 4
/images/xla/fig/c4-sp-mean3.png | Trung bình 3 × 3
/images/xla/fig/c4-sp-gauss.png | Gaussian 5 × 5
/images/xla/fig/c4-sp-median3.png | Trung vị 3 × 3
/images/xla/fig/c4-sp-median5.png | Trung vị 5 × 5
caption: Gaussian dùng đúng cửa sổ (4.4) của giáo trình. Hai bộ lọc tuyến tính để lại các đốm mờ, trung vị thì không.
```

```output
RMSE ảnh nhiễu: 46.22
RMSE trung bình 3 x 3: 19.83
RMSE Gaussian 5 x 5 (4.4): 18.31
RMSE trung vị 3 x 3: 9.01
RMSE trung vị 5 x 5: 14.11
```

Sách làm cùng phép so sánh trên ảnh X-quang bảng mạch, Hình 4.6 (tr.97), và đi tới cùng kết luận.

> [!book] Đối chiếu giáo trình
> Đoạn bình luận ở đầu tr.98 gọi hai ảnh kết quả là "Hình 3.13 (giữa)" và "Hình 3.13 (phải)". Hình 3.13 là ví dụ phép closing ở chương 3; theo nội dung thì đó là Hình 4.6 (b) và (c).

Trung vị 3 × 3 cho sai số chỉ bằng khoảng một nửa hai bộ lọc tuyến tính. Để ý trung vị 5 × 5 lại kém hơn 3 × 3. Nhiễu ở đây thưa, cửa sổ 3 × 3 đã đủ, cửa sổ to hơn chỉ xóa thêm chi tiết thật. Nhìn chân máy ảnh:

```figure
cols: 3
pixelated
/images/xla/fig/c4-sp-thin-orig.png | Ảnh gốc
/images/xla/fig/c4-sp-thin-median3.png | Trung vị 3 × 3
/images/xla/fig/c4-sp-thin-median5.png | Trung vị 5 × 5
caption: Chân máy chỉ rộng 2 đến 3 điểm ảnh. Trong cửa sổ 5 × 5, chúng chiếm chưa tới một nửa nên bị coi như nhiễu và bị xóa.
```

Lọc trung vị không phân biệt được hạt nhiễu với một nét mảnh có thật: cả hai đều là thiểu số trong cửa sổ.

## Vì sao trung vị giữ được biên

Đây là điểm mạnh thứ hai, giáo trình nói lọc trung vị khử nhiễu tốt "với độ mờ ít đáng kể hơn" lọc tuyến tính cùng cỡ (tr.96). Thử trên một bậc thang độ sáng: bên trái là 40, bên phải là 200.

```output
hàng vào:    [40, 40, 40, 40, 200, 200, 200, 200]
trung bình 5 x 5: [40.0, 40.0, 72.0, 104.0, 136.0, 168.0, 200.0, 200.0]
trung vị 5 x 5:   [40, 40, 40, 40, 200, 200, 200, 200]
```

Trung bình biến bậc thang thành một con dốc rộng 4 điểm ảnh: biên bị mờ. Trung vị giữ nguyên bậc, vì ở mỗi vị trí, phần lớn cửa sổ nằm về một phía của biên, và số đứng giữa thuộc về phía đó.

## Khi nào trung vị cũng chịu thua

Trung vị chỉ đúng khi điểm nhiễu chiếm **ít hơn một nửa** cửa sổ. Giáo trình nói theo cách khác (tr.96): các cụm điểm sáng hoặc tối bị cô lập, có kích thước nhỏ hơn $n^2/2$, sẽ bị lọc $n \times n$ xóa đi. Nếu một cửa sổ 3 × 3 chứa từ năm điểm muối trở lên, số đứng giữa chính là 255.

```figure
cols: 3
/images/xla/fig/c4-sp30-noisy.png | 30% điểm ảnh dính nhiễu
/images/xla/fig/c4-sp30-median3.png | Trung vị 3 × 3: còn sót đốm
/images/xla/fig/c4-sp30-median5.png | Trung vị 5 × 5: sạch hơn nhưng mờ hơn
caption: Nhiễu dày thì cửa sổ nhỏ thường gặp quá nửa điểm nhiễu. Cửa sổ to hơn chữa được, đổi lại mất chi tiết.
```

```output
nhiễu 30%, RMSE trung vị 3 x 3: 20.87
nhiễu 30%, RMSE trung vị 5 x 5: 15.39
```

Một giới hạn khác: với nhiễu Gaussian, nơi mọi điểm đều lệch một chút, trung vị không còn hơn hẳn trung bình. Bài [Làm mượt: lọc trung bình và lọc Gaussian](/#/lesson/xla-26) so sánh trường hợp đó. Chương 4 sau này còn có cả một họ bộ lọc theo thứ hạng (cực đại, cực tiểu, điểm giữa, alpha thu gọn) trong bài [Khôi phục ảnh khi chỉ có nhiễu](/#/lesson/xla-07).

## Thử trên ảnh

Đổi mật độ nhiễu và cỡ cửa sổ, so trung bình, Gaussian và trung vị. Bấm vào nút ảnh gốc để so với ảnh chưa nhiễu.

```sim
noise-lab noise=sp filter=median filters=basic
```

Khi dùng thư viện, `cv2.medianBlur(anh, 3)` của OpenCV làm đúng phép này với biên sao chép điểm gần nhất:

```output
cv2.medianBlur(ảnh, 3) giống median_filter với biên sao chép: True
```

## Tự kiểm tra

**Câu 1.** Lọc trung vị 3 × 3 cho vùng $[50, 52, 255;\ 49, 51, 53;\ 0, 50, 48]$. Kết quả bằng bao nhiêu? Lọc trung bình cho bao nhiêu?

> [!hint] Gợi ý
> Viết chín số thành một hàng rồi sắp xếp. Vùng này có cả muối lẫn tiêu.

> [!solution] Lời giải
> Xếp lại: 0, 48, 49, 50, **50**, 51, 52, 53, 255. Số thứ năm là 50. Trung bình là $608/9 \approx 67{,}6$: hạt muối và hạt tiêu không triệt tiêu nhau mà cùng kéo kết quả lệch đi.

**Câu 2.** Vì sao lọc trung vị hợp với nhiễu muối tiêu hơn lọc trung bình? Trả lời trong hai câu, như khi giảng viên hỏi miệng.

> [!solution] Gợi ý trả lời
> Điểm muối tiêu là giá trị cực đoan, chúng kéo lệch trung bình cộng nhưng luôn bị đẩy ra hai đầu khi sắp xếp, nên không thành số đứng giữa. Vì vậy trung vị xóa được hạt nhiễu mà không làm mờ vùng xung quanh và giữ được biên.

**Câu 3.** Một cửa sổ 5 × 5 chứa 12 điểm muối. Lọc trung vị có xóa được không? Nếu là 13 điểm thì sao?

> [!solution] Lời giải
> Trung vị của 25 số là số thứ 13. Với 12 điểm muối (255) xếp ở cuối, số thứ 13 vẫn là một giá trị thật: xóa được. Với 13 điểm muối, số thứ 13 là 255: thất bại. Đúng với quy tắc "ít hơn một nửa cửa sổ" của giáo trình.

**Câu 4.** Lọc trung vị có làm thay đổi một ảnh chỉ gồm một bậc thang độ sáng và không có nhiễu không?

> [!solution] Lời giải
> Không. Ở mỗi vị trí, đa số điểm trong cửa sổ nằm về một phía của biên, nên số đứng giữa thuộc phía đó và bằng đúng giá trị cũ. Đây là lý do trung vị giữ biên tốt hơn lọc trung bình. Biên thẳng thì giữ nguyên, còn góc nhọn của một vùng sáng thì có thể bị bo tròn, vì ở ngay góc, vùng sáng chỉ chiếm khoảng một phần tư cửa sổ.

> [!sources]
> - Lê Thanh Hà, *Giáo trình Xử lý ảnh*, mục 4.1.1.3, tr.96-97; công thức (4.4), tr.95; RMSE theo (7.9), tr.209.
> - OpenCV, tài liệu hàm `medianBlur`.
