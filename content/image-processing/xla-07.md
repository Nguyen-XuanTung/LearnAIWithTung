---
id: xla-07
title: Lọc nhiễu và khôi phục ảnh
format: lecture
---

Ảnh chụp nào cũng có nhiễu. Cảm biến nóng lên, ánh sáng yếu, đường truyền chập chờn, mỗi thứ để lại một kiểu dấu vết khác nhau trên ảnh. Giáo trình mô tả quá trình này bằng một mô hình rất gọn (tr.113, tr.123): ảnh ta nhận được $g$ bằng ảnh gốc $f$ cộng thêm nhiễu $\eta$,

$$
g(x,y) = f(x,y) + \eta(x,y)
$$

Nhiễu là ngẫu nhiên nên không thể đem $g$ trừ đi $\eta$ để lấy lại $f$. Ta chỉ có thể đoán $f$ tại mỗi điểm dựa vào các điểm xung quanh, đúng cơ chế của bài [Cửa sổ trượt](#/lesson/xla-04). Điều làm bài này thú vị: không có bộ lọc nào tốt cho mọi loại nhiễu. Chọn đúng bộ lọc phải bắt đầu từ việc nhận ra nhiễu thuộc loại nào.

## Hai kiểu nhiễu hay gặp

**Nhiễu Gaussian** (tr.115) cộng vào mỗi điểm ảnh một lượng ngẫu nhiên nhỏ, lúc dương lúc âm, phần lớn gần 0, thỉnh thoảng lớn hơn. Ảnh trông lấm tấm hạt đều khắp nơi, như ảnh chụp đêm bằng điện thoại.

**Nhiễu xung** (tr.116-117), hay còn gọi là **nhiễu muối tiêu** (*salt and pepper*), không động tới phần lớn điểm ảnh, nhưng điểm nào bị dính thì bị thay hẳn bằng một giá trị cực đoan: trắng tinh (muối) hoặc đen kịt (tiêu). Giáo trình nêu nguyên nhân là những biến động đột ngột lúc thu nhận ảnh, chẳng hạn chớp điện.

Hai kiểu này khác nhau về bản chất. Nhiễu Gaussian làm sai một chút ở mọi nơi. Nhiễu xung làm sai rất nhiều ở một vài nơi. Vì vậy cách chữa cũng khác.

## Lọc trung bình: chữa được hạt nhỏ, làm lem chấm lớn

Lọc trung bình (tr.90) thay mỗi điểm bằng trung bình của vùng lân cận, đúng như cửa sổ trung bình ở bài Cửa sổ trượt. Với nhiễu Gaussian, các lượng cộng thêm lúc dương lúc âm sẽ bù trừ nhau khi lấy trung bình, ảnh mịn hơn.

Với nhiễu muối, chuyện khác hẳn. Xét một vùng 3 × 3 trên nền xám khoảng 20, chính giữa bị dính một hạt muối 255:

$$
\begin{bmatrix} 20 & 22 & 19\\ 21 & \mathbf{255} & 20\\ 18 & 23 & 21 \end{bmatrix}
$$

Trung bình chín số là $\tfrac{419}{9} \approx 46{,}56$. Hạt muối không biến mất mà bị chia nhỏ ra: điểm giữa vẫn sáng gấp đôi nền, và chín vị trí quanh đó, cửa sổ nào cũng chứa số 255, đều bị kéo lên khoảng $(255 - 20)/9 \approx 26$ đơn vị. Một chấm trắng sắc biến thành một mảng xám mờ 3 × 3. Lấy trung bình chỉ rải sai số ra xung quanh, không loại bỏ được nó.

Cái giá chung của lọc trung bình là làm mờ đường biên (tr.91). Cửa sổ càng lớn, nhiễu càng ít nhưng ảnh càng nhòe. Lọc Gaussian (tr.93) là một biến thể đặt trọng số lớn ở tâm và nhỏ dần ra ngoài, như cửa sổ $w_{a16}$ ở bài Cửa sổ trượt, nên làm mờ dịu hơn một chút.

## Lọc trung vị: để giá trị lạc loài tự rơi ra ngoài

Thay vì cộng, ta xếp chín giá trị theo thứ tự rồi lấy số đứng giữa (tr.96):

$$
18,\ 19,\ 20,\ 20,\ \mathbf{21},\ 21,\ 22,\ 23,\ 255
$$

Số thứ năm là 21. Hạt muối biến mất hoàn toàn, vì một giá trị cực đoan luôn bị đẩy ra đầu hoặc cuối dãy, không bao giờ đứng giữa. Nhiễu tiêu cũng vậy, chỉ khác là nó bị đẩy về đầu dãy. Đó là lý do lọc trung vị là lựa chọn đầu tiên khi gặp nhiễu muối tiêu, và nó cũng ít làm mờ biên hơn lọc trung bình cùng kích thước.

Lọc trung vị có giới hạn rõ ràng: nó chỉ đúng khi nhiễu chiếm ít hơn một nửa cửa sổ. Giáo trình nói theo cách khác (tr.96): những cụm điểm sáng hoặc tối bất thường có kích thước nhỏ hơn một nửa cửa sổ $n \times n$ sẽ bị xóa. Nếu năm trong chín ô đều là muối, số đứng giữa chính là 255.

Lọc trung vị là bộ lọc **phi tuyến**. Không có bảng hệ số nào cho ra trung vị, nên nó không viết được dưới dạng cửa sổ nhân rồi cộng.

## Một họ bộ lọc cho khôi phục ảnh

Mục 4.2.3 của giáo trình (tr.124-129) giới thiệu thêm một loạt bộ lọc. Ký hiệu $S_{xy}$ là tập các điểm trong cửa sổ $m \times n$ quanh điểm $(x,y)$, và $\hat f$ là ảnh được khôi phục. Các bộ lọc chia thành hai nhóm: nhóm lấy trung bình theo các kiểu khác nhau, và nhóm dựa vào thứ hạng sau khi sắp xếp.

### Các kiểu trung bình

| Bộ lọc | Công thức | Trang |
|---|---|---|
| Trung bình số học | $\hat f = \dfrac{1}{mn}\displaystyle\sum_{S_{xy}} g$ | (4.39), tr.124 |
| Trung bình hình học | $\hat f = \Big(\displaystyle\prod_{S_{xy}} g\Big)^{1/mn}$ | (4.40), tr.124 |
| Trung bình điều hòa | $\hat f = \dfrac{mn}{\sum_{S_{xy}} 1/g}$ | (4.41), tr.125 |
| Điều hòa nghịch bậc $Q$ | $\hat f = \dfrac{\sum_{S_{xy}} g^{Q+1}}{\sum_{S_{xy}} g^{Q}}$ | (4.42), tr.125 |

Thử với vùng có hạt muối ở trên: trung bình số học cho 46,56, hình học cho khoảng 27,06, điều hòa cho khoảng 22,71. Trung bình điều hòa cộng các nghịch đảo $1/g$, mà $1/255$ rất nhỏ, nên hạt muối gần như không góp gì. Giáo trình ghi nhận lọc điều hòa xử lý tốt nhiễu muối (tr.125).

Ngược lại, chỉ cần một điểm tiêu bằng 0 là cả hai bộ lọc này sụp đổ: tích có một thừa số 0 thì bằng 0, còn $1/0$ thì vô cùng lớn. Kết quả là 0, chấm đen lan rộng ra thay vì biến mất. Cũng vì vậy, ảnh có vùng rất tối mà nhiễu đẩy một vài điểm xuống 0 sẽ bị lọc hình học làm đen thêm.

**Điều hòa nghịch** có một nút vặn là bậc $Q$. Khi $Q > 0$, lũy thừa làm các giá trị lớn áp đảo, nên bộ lọc nghiêng về phía sáng và xóa được tiêu. Khi $Q < 0$, các giá trị nhỏ áp đảo, bộ lọc xóa được muối. $Q = 0$ cho lại trung bình số học, $Q = -1$ cho lại trung bình điều hòa (tr.125). Với vùng có hạt muối ở trên:

- $Q = -1{,}5$ cho khoảng 20,99, hạt muối biến mất.
- $Q = 1{,}5$ cho khoảng 218,80, tệ hơn cả không lọc.

Chọn sai dấu của $Q$ là làm hỏng ảnh. Vì thế bộ lọc này không thể xử lý cùng lúc cả muối lẫn tiêu, và người dùng phải biết trước nhiễu là sáng hay tối.

### Các bộ lọc theo thứ hạng

Sau khi xếp các giá trị trong cửa sổ theo thứ tự tăng dần:

- **Trung vị** (4.43, tr.127) lấy giá trị ở giữa.
- **Cực đại** (4.44) lấy giá trị lớn nhất, nên xóa được tiêu. **Cực tiểu** (4.45) lấy giá trị nhỏ nhất, xóa được muối (tr.128). Dùng ngược thì nhiễu bị phóng to.
- **Điểm giữa** (4.46) lấy trung bình của lớn nhất và nhỏ nhất. Nó dành cho nhiễu ngẫu nhiên kiểu Gaussian hay phân bố đều (tr.128), tuyệt đối tránh với nhiễu xung: vùng có hạt muối ở trên cho $(255 + 18)/2 = 136{,}5$.
- **Trung bình alpha thu gọn** (4.47, tr.128-129) bỏ $d/2$ giá trị nhỏ nhất và $d/2$ giá trị lớn nhất, rồi lấy trung bình phần còn lại. Với $d = 2$, vùng trên bỏ 18 và 255, còn bảy số có trung bình $\tfrac{146}{7} \approx 20{,}86$. Bộ lọc này đứng giữa trung bình và trung vị, hợp với ảnh bị cả nhiễu xung lẫn nhiễu Gaussian.

> [!book] Đối chiếu giáo trình
> Giáo trình (tr.129) viết rằng với $d = (mn-1)/2$, alpha thu gọn trở thành lọc trung vị. Đếm thử với cửa sổ 3 × 3: $d = 4$ bỏ hai số nhỏ nhất và hai số lớn nhất, còn 20, 20, 21, 21, 22, trung bình là 20,8, khác trung vị 21. Phải đến $d = 8 = mn - 1$ mới còn lại đúng một số ở giữa. Câu ngay trước đó trong giáo trình cũng nói $d$ chạy từ 0 đến $mn - 1$, khớp với cách hiểu này. Bạn nên đối chiếu với giảng viên trước khi dùng trong bài thi.

Nhập chín giá trị của riêng bạn, hoặc chọn một tình huống có sẵn, để xem mỗi bộ lọc trả về bao nhiêu.

```sim
filter-window
```

## So sánh trên ảnh thật

Hình dưới thêm nhiễu vào một ảnh chụp rồi lọc. Con số bên dưới là sai số RMSE so với ảnh gốc, công thức (7.9) ở tr.209: căn bậc hai của trung bình bình phương chênh lệch từng điểm. Số càng nhỏ, ảnh lọc càng gần ảnh gốc. Nhiễu được sinh từ một hạt giống cố định, nên lần nào mở ra cũng thấy cùng một ảnh.

```sim
noise-lab
```

Vài thí nghiệm đáng làm:

1. Nhiễu muối tiêu, so lọc trung bình với lọc trung vị cùng cỡ 3 × 3. Lọc trung bình để lại các đốm xám mờ, lọc trung vị gần như sạch.
2. Vẫn nhiễu đó, tăng cửa sổ trung vị lên 5 × 5. Nhiễu không còn gì để xóa thêm nhưng chi tiết bị mất, sai số tăng lại. Cửa sổ lớn hơn không có nghĩa là tốt hơn.
3. Chỉ nhiễu tiêu, thử điều hòa nghịch với $Q = 1{,}5$ rồi đổi sang $Q = -1{,}5$. Sau đó thử lọc cực đại và lọc cực tiểu.
4. Nhiễu Gaussian, so lọc trung bình, trung vị và điểm giữa. Không bộ lọc nào xóa sạch được, chỉ có thể đổi một phần nhiễu lấy một phần độ nét. Điểm giữa ở đây kém hơn hẳn hai bộ lọc kia, vì nó chỉ dựa vào hai giá trị lớn nhất và nhỏ nhất, đúng là hai giá trị dao động mạnh nhất khi nhiễu có phân bố Gaussian. Nó hợp hơn với nhiễu phân bố đều, khi mọi giá trị nhiễu bị chặn trong một khoảng.

Ở cả ba kiểu nhiễu xung, lọc trung vị thường cho sai số thấp nhất mà không cần biết nhiễu sáng hay tối. Các bộ lọc chuyên biệt như điều hòa nghịch hay cực đại chỉ dùng được khi đã biết chắc loại nhiễu.

## Chọn bộ lọc theo loại nhiễu

| Loại nhiễu | Nên thử | Tránh |
|---|---|---|
| Muối tiêu lẫn lộn | trung vị, alpha thu gọn | hình học, điều hòa, điều hòa nghịch, cực đại, cực tiểu, điểm giữa |
| Chỉ có tiêu (đen) | trung vị, điều hòa nghịch $Q > 0$, cực đại | hình học, điều hòa, $Q < 0$, cực tiểu |
| Chỉ có muối (trắng) | trung vị, điều hòa nghịch $Q < 0$, điều hòa, cực tiểu | $Q > 0$, cực đại |
| Gaussian | trung bình số học, trung vị, alpha thu gọn, Gaussian | cực đại, cực tiểu |

Giáo trình còn trình bày các bộ lọc thích nghi (tr.132-136), thay đổi cách lọc theo thống kê của từng vùng ảnh, và cách xử lý nhiễu tuần hoàn trong miền tần số (tr.137). Bài này chưa đi vào hai phần đó.

## Tự làm trên giấy

Đáp án được kiểm tra bằng NumPy và SciPy, không phải đáp án chính thức của giáo trình. Bài 1 đến bài 3 dùng ảnh trong bài tập 4.1 (tr.148): nền đen, 8 sọc trắng dọc, mỗi sọc rộng 7 điểm ảnh, cao 160 điểm ảnh, hai sọc cách nhau 15 điểm ảnh. Hãy xét một hàng cắt ngang giữa các sọc, xa hai đầu trên dưới, nơi các hàng giống hệt nhau.

**Bài 1.** Ảnh thay đổi thế nào khi lọc trung bình số học cỡ 3 × 3, 7 × 7 và 9 × 9 (BT 4.1)?

> [!solution] Lời giải
> Ở giữa sọc, các hàng giống nhau nên cửa sổ $k \times k$ chỉ còn là trung bình của $k$ cột liền nhau. Một cột cho ra 255 khi và chỉ khi cả $k$ cột trong cửa sổ đều thuộc sọc.
>
> - **3 × 3**: cửa sổ rộng 3, nằm gọn trong sọc rộng 7, nên 5 cột giữa sọc vẫn là 255. Cột sát mép trong của sọc có 2 cột trắng, 1 cột đen: $2 \cdot 255 / 3 = 170$. Cột đen sát sọc có 1 cột trắng: $85$. Sọc nhòe mép, rộng ra thành 9 cột. Trong 15 cột khe hở còn 13 cột đen tuyệt đối.
> - **7 × 7**: cửa sổ rộng đúng bằng sọc, chỉ còn cột chính giữa sọc giữ được 255. Mỗi bên khe mất 3 cột, còn 9 cột đen.
> - **9 × 9**: cửa sổ rộng hơn sọc, không cột nào còn 255. Cột giữa sọc chứa 7 cột trắng trong 9: $7 \cdot 255 / 9 \approx 198{,}33$. Khe còn 7 cột đen.
>
> Ở cả ba trường hợp, các sọc vẫn tách rời nhau vì khe rộng 15 lớn hơn cửa sổ, và hai đầu trên dưới của mỗi sọc cũng bị nhòe theo cùng cách đó.

**Bài 2.** Làm lại với lọc trung bình hình học và trung bình điều hòa cỡ 3 × 3 (BT 4.2).

> [!solution] Lời giải
> Cả hai bộ lọc cho ra 0 khi cửa sổ chứa dù chỉ một điểm 0, và cho ra 255 khi cả chín điểm đều là 255. Cửa sổ đặt ở cột mép sọc luôn chạm một cột đen, nên cột đó thành 0. Mỗi sọc mất một cột ở mỗi bên, **thu hẹp từ 7 còn 5 cột**, mép sọc vẫn sắc. Khe hở vẫn đen hoàn toàn. Hai đầu sọc cũng bị cắt ngắn đi một hàng mỗi đầu.

**Bài 3.** Làm lại với điều hòa nghịch cỡ 3 × 3, $Q = 1$ và $Q = -1$ (BT 4.3).

> [!solution] Lời giải
> Với $Q = 1$, công thức là $\sum g^2 / \sum g$. Nếu cửa sổ có $c \geq 1$ điểm trắng, kết quả là $(c \cdot 255^2) / (c \cdot 255) = 255$, bất kể có bao nhiêu điểm đen. Cửa sổ chỉ cần chạm sọc là ra 255, nên mỗi sọc **nở thêm một cột mỗi bên, thành 9 cột**. Cửa sổ toàn đen cho $0/0$, ta quy ước bằng 0.
>
> Với $Q = -1$, bộ lọc chính là trung bình điều hòa, nên kết quả giống bài 2: sọc thu hẹp còn 5 cột. Hai bài này cho thấy rõ: $Q > 0$ ưu tiên giá trị sáng, $Q < 0$ ưu tiên giá trị tối.

**Bài 4.** Một vùng 3 × 3 bị dính hai hạt tiêu: $[120, 118, 0;\ 121, 119, 122;\ 0, 120, 117]$. Tính kết quả của lọc trung bình số học, trung vị, cực đại và điều hòa nghịch $Q = 1$.

> [!solution] Lời giải
> - Trung bình số học: tổng là 837, chia 9 được **93**. Bảy số còn lại có trung bình khoảng 119,57, nên hai số 0 đã kéo cả vùng tối đi gần 27 đơn vị.
> - Trung vị: xếp lại thành 0, 0, 117, 118, **119**, 120, 120, 121, 122. Kết quả 119.
> - Cực đại: **122**. Tiêu bị xóa, nhưng kết quả lệch lên phía sáng của vùng.
> - Điều hòa nghịch $Q = 1$: tổng bình phương là 100 099, chia cho tổng 837 được khoảng **119,59**. Hai số 0 không đóng góp gì vào cả tử lẫn mẫu, nên kết quả gần như bằng trung bình của bảy số còn lại.

## Điều cần mang theo

- Nhiễu Gaussian sai một chút ở mọi nơi, nhiễu muối tiêu sai rất nhiều ở vài nơi.
- Lọc trung bình bù trừ được nhiễu nhỏ nhưng chỉ rải nhiễu xung ra xung quanh. Lọc trung vị cho giá trị cực đoan tự rơi ra khỏi vị trí giữa.
- Hình học, điều hòa, điều hòa nghịch, cực đại, cực tiểu chỉ đúng với một loại nhiễu nhất định. Dùng sai loại là làm ảnh tệ hơn.
- Cửa sổ lớn hơn xóa nhiều nhiễu hơn nhưng làm mất chi tiết. Luôn so với ảnh gốc, bằng mắt và bằng một con số như RMSE.
