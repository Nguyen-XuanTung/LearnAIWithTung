---
id: xla-09
title: Ước lượng hàm suy giảm và lọc Wiener
format: lecture
---

Các bộ lọc trong bài Lọc nhiễu và khôi phục ảnh làm việc mà không cần biết ảnh bị hỏng vì sao: thấy nhiễu thì lấy trung bình hay trung vị. Khôi phục ảnh theo nghĩa chặt chẽ hơn đi đường khác. Ta **mô hình hóa** quá trình làm hỏng ảnh, rồi tìm cách đi ngược quá trình đó (tr.113). Ảnh nhòe vì rung tay, vì ống kính lệch nét hay vì không khí nóng bốc lên đều có thể gỡ được phần nào, nếu biết nó bị nhòe theo kiểu gì.

## Mô hình suy giảm

Giáo trình dùng mô hình ở Hình 4.21 (tr.113): ảnh gốc $f$ đi qua một hệ làm nhòe $h$, rồi bị cộng thêm nhiễu $\eta$. Nếu hệ đó tuyến tính và như nhau ở mọi vị trí (tr.114), việc làm nhòe chính là một phép tích chập:

$$
g(x, y) = h(x, y) \otimes f(x, y) + \eta(x, y)
$$

Chuyển sang miền tần số, tích chập thành phép nhân (4.62, tr.142):

$$
G(u, v) = H(u, v)\, F(u, v) + N(u, v)
$$

$H$ gọi là **hàm suy giảm** (*degradation function*). Ở mỗi tần số, ảnh gốc bị nhân với $H$, rồi cộng thêm nhiễu. Nhòe là do $H$ nhỏ ở tần số cao: chi tiết bị nhân với số gần 0.

## Ước lượng hàm suy giảm

Muốn đi ngược thì trước hết phải biết $H$. Giáo trình nêu ba cách (tr.142-143). Vì trong thực tế $H$ hiếm khi biết chính xác, khôi phục dựa trên $H$ ước lượng còn được gọi là **giải chập mù** (*blind deconvolution*).

1. **Quan sát chính ảnh đó.** Tìm một mảnh nhỏ có cấu trúc đơn giản và tín hiệu mạnh, ví dụ một cạnh sắc. Đoán xem mảnh đó lúc chưa nhòe trông thế nào, gọi là $\hat{f}_s$, rồi lấy $H_s = G_s / \hat{F}_s$ (4.63)-(4.64). Từ $H_s$ suy ra $H$ cho cả ảnh.
2. **Thực nghiệm.** Nếu có thiết bị giống hệt, chụp một chấm sáng rất nhỏ cường độ $A$. Chấm sáng gần như một xung, có biến đổi Fourier phẳng bằng $A$, nên ảnh thu được chính là $h$ phóng lên: $H = G/A$ (4.65, Hình 4.41).
3. **Mô hình hóa.** Dựa vào vật lý của nguyên nhân gây nhòe. Ví dụ nhiễu động khí quyển (Hufnagel và Stanley, 1964) có dạng (4.66, tr.143)

$$
H(u, v) = e^{-k (u^2 + v^2)^{5/6}}
$$

với $k$ càng lớn thì càng nhòe. Ngoài số mũ 5/6, hàm này rất giống bộ lọc thông thấp Gaussian. Cả bài này dùng mô hình đó với $k = 0{,}0025$ trên ảnh 256 × 256, $(u, v)$ đo từ tâm phổ:

```output
  H tại D = 0, 20, 50, 100: 1, 0.6918, 0.1833, 0.00458
```

Ở khoảng cách 100 từ tâm, mỗi tần số chỉ còn chưa tới 0,5% biên độ ban đầu.

## Lọc ngược và vì sao nó thất bại

Biết $H$ rồi, cách đơn giản nhất là chia (4.67, tr.144):

$$
\hat{F}(u, v) = \frac{G(u, v)}{H(u, v)}
$$

Thay $G = HF + N$ vào (4.68):

$$
\hat{F}(u, v) = F(u, v) + \frac{N(u, v)}{H(u, v)}
$$

Công thức này nói hết vấn đề. Nếu không có nhiễu, ta được đúng ảnh gốc. Nhưng nhiễu thì luôn có, và ở những tần số mà $H$ gần 0, nhiễu bị chia cho một số rất nhỏ nên phình to khổng lồ (tr.145).

**Tính tay ở một tần số.** Giả sử ảnh gốc có $F = 100$ và nhiễu có $N = 2$, rất nhỏ so với tín hiệu. Thay đổi $H$:

```output
  H = 1.0 : lọc ngược cho   102.00 (sai    2.00) | Wiener K = 0.01:  100.99
  H = 0.5 : lọc ngược cho   104.00 (sai    4.00) | Wiener K = 0.01:  100.00
  H = 0.1 : lọc ngược cho   120.00 (sai   20.00) | Wiener K = 0.01:   60.00
  H = 0.01: lọc ngược cho   300.00 (sai  200.00) | Wiener K = 0.01:    2.97
```

Với $H = 0{,}01$, sai số 2 của nhiễu thành sai số 200, gấp đôi chính tín hiệu. Với mô hình nhiễu động ở trên, hơn một nửa số tần số của ảnh có $H$ nhỏ hơn 0,01:

```output
  Tỷ lệ tần số có H < 0,01: 60.28%
```

Thử trên ảnh người quay phim:

```output
  Nhiễu sigma = 0.0: ảnh suy giảm RMSE 14.75
    Lọc ngược: RMSE 0.00
```

```output
  Nhiễu sigma = 2.0: ảnh suy giảm RMSE 14.89
    Lọc ngược: RMSE 169240.17
```

Không nhiễu, lọc ngược khôi phục hoàn hảo. Thêm nhiễu với độ lệch chuẩn chỉ 2 mức xám, mắt gần như không thấy, kết quả thành vô nghĩa: sai số trung bình hơn một trăm nghìn mức xám.

## Lọc Wiener

Wiener đặt bài toán khác: tìm ước lượng $\hat{f}$ sao cho **sai số bình phương trung bình** với ảnh gốc là nhỏ nhất (4.69, tr.145):

$$
e^2 = E\{(f - \hat{f})^2\}
$$

Lời giải trong miền tần số là (4.70):

$$
\hat{F}(u, v) = \left[\frac{1}{H(u, v)} \cdot \frac{\lvert H(u, v) \rvert^2}{\lvert H(u, v) \rvert^2 + S_\eta(u, v)/S_f(u, v)}\right] G(u, v)
$$

trong đó $S_\eta = \lvert N \rvert^2$ là phổ năng lượng của nhiễu, $S_f = \lvert F \rvert^2$ là phổ năng lượng của ảnh gốc. Đọc từng thừa số:

- $1/H$ là lọc ngược.
- Thừa số thứ hai là một "van điều chỉnh" nằm giữa 0 và 1. Ở tần số mà tín hiệu mạnh hơn hẳn nhiễu, $S_\eta/S_f$ nhỏ, van mở gần hết và Wiener gần như lọc ngược. Ở tần số mà $H$ nhỏ hoặc nhiễu lấn át tín hiệu, van đóng lại, tần số đó bị bỏ thay vì bị khuếch đại.
- Không có nhiễu thì $S_\eta = 0$, van mở hoàn toàn, Wiener trở thành lọc ngược (tr.146).

Ta hầu như không bao giờ biết $S_f$, vì đó là phổ của chính ảnh cần tìm. Giáo trình thay tỷ số $S_\eta/S_f$ bằng một hằng số $K$ (4.71, tr.146):

$$
\hat{F}(u, v) = \left[\frac{1}{H(u, v)} \cdot \frac{\lvert H(u, v) \rvert^2}{\lvert H(u, v) \rvert^2 + K}\right] G(u, v)
$$

Với $H$ thực, thừa số trong ngoặc rút gọn thành $H/(H^2 + K)$. So với $1/H$ khi $K = 0{,}01$:

```output
  H = 1.0 : 1/H =    1.0, Wiener =   0.99
  H = 0.5 : 1/H =    2.0, Wiener =   1.92
  H = 0.1 : 1/H =   10.0, Wiener =   5.00
  H = 0.01: 1/H =  100.0, Wiener =   0.99
```

Khi $H$ lớn, hai cách gần như nhau. Khi $H = 0{,}1 = \sqrt{K}$, Wiener nhân 5 thay vì 10. Khi $H$ rất nhỏ, Wiener không khuếch đại nữa mà còn làm yếu đi. Hệ số nhân lớn nhất của Wiener là $1/(2\sqrt{K})$, đạt tại $H = \sqrt{K}$, nên với $K = 0{,}01$ không tần số nào bị nhân quá 5 lần.

### Chọn K

$K$ là nút vặn giữa hai cái hại: $K$ nhỏ thì khôi phục được nhiều chi tiết nhưng để lọt nhiễu, $K$ lớn thì an toàn với nhiễu nhưng ảnh còn nhòe. Không có công thức cho $K$ tốt nhất; người ta thử vài giá trị và nhìn kết quả. Trên ảnh người quay phim:

```output
  Nhiễu sigma = 0.0: ảnh suy giảm RMSE 14.75
    Lọc ngược: RMSE 0.00
    Wiener K = 0.0001: RMSE 5.20
    Wiener K = 0.001: RMSE 6.89
    Wiener K = 0.01: RMSE 9.44
    Wiener K = 0.1: RMSE 18.78
```

```output
  Nhiễu sigma = 2.0: ảnh suy giảm RMSE 14.89
    Lọc ngược: RMSE 169240.17
    Wiener K = 0.0001: RMSE 45.77
    Wiener K = 0.001: RMSE 15.52
    Wiener K = 0.01: RMSE 10.33
    Wiener K = 0.1: RMSE 18.82
```

Không có nhiễu thì $K$ càng nhỏ càng tốt. Có nhiễu thì $K = 0{,}01$ tốt nhất trong bốn giá trị, giảm sai số từ 14,89 xuống 10,33. $K$ quá lớn còn tệ hơn không làm gì, vì nó làm yếu luôn cả những tần số còn tốt.

Thử trong mô phỏng: tăng nhiễu thì $K$ tốt nhất cũng phải tăng theo. Chuyển sang lọc ngược để thấy kết quả sụp đổ ngay khi có một chút nhiễu.

```sim
wiener
```

Giáo trình còn trình bày **lọc bình phương tối thiểu có ràng buộc** (*constrained least squares*, tr.146-147), cần biết trung bình và phương sai của nhiễu thay vì phổ của ảnh gốc. Ý tưởng chung vẫn như Wiener: đi ngược $H$ nhưng không để nhiễu bùng lên.

## Tự làm trên giấy

Các đáp án được kiểm tra bằng file ví dụ của bài.

**Bài 1.** Tại một tần số có $H = 0{,}2$, $F = 50$, $N = 3$. Tính giá trị khôi phục bằng lọc ngược và bằng Wiener với $K = 0{,}04$.

> [!solution] Lời giải
> $G = 0{,}2 \cdot 50 + 3 = 13$.
>
> Lọc ngược: $13/0{,}2 = 65$, sai 15 so với 50.
>
> Wiener: hệ số $0{,}2/(0{,}04 + 0{,}04) = 2{,}5$, nên $\hat{F} = 2{,}5 \cdot 13 = 32{,}5$, sai 17,5. Ở tần số này Wiener sai nhiều hơn: tại $H = \sqrt{K}$, thừa số $H^2/(H^2 + K)$ bằng 0,5, nên Wiener chỉ giữ một nửa so với lọc ngược. Wiener tối ưu theo trung bình trên mọi tần số, không phải ở từng tần số riêng lẻ: ở các tần số có $H$ nhỏ hơn, nó tránh được những sai số lớn hơn nhiều.

**Bài 2.** Chứng minh rằng hệ số nhân của Wiener $W(H) = H/(H^2 + K)$ với $H > 0$ lớn nhất tại $H = \sqrt{K}$ và giá trị lớn nhất là $1/(2\sqrt{K})$.

> [!solution] Lời giải
> Đạo hàm $W'(H) = (K - H^2)/(H^2 + K)^2$, bằng 0 khi $H = \sqrt{K}$, dương trước và âm sau đó. Thay vào: $W = \sqrt{K}/(2K) = 1/(2\sqrt{K})$. Với $K = 0{,}01$ ta được 5, khớp với bảng trong bài.

**Bài 3.** Chụp một chấm sáng cường độ $A = 500$ bằng máy ảnh bị lệch nét. Tại một tần số, phổ của ảnh thu được là $G = 120$. Ước lượng $H$ tại tần số đó.

> [!solution] Lời giải
> Theo (4.65), $H = G/A = 120/500 = 0{,}24$. Chấm sáng đủ nhỏ được coi là một xung có phổ phẳng bằng $A$ ở mọi tần số, nên chia cho $A$ là ra $H$.
