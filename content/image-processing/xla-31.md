---
id: xla-31
title: Lọc thích nghi và nhiễu tuần hoàn
format: lecture
---

Mọi bộ lọc trong bài [Khôi phục ảnh khi chỉ có nhiễu](/#/lesson/xla-07) làm cùng một việc ở mọi điểm ảnh, không quan tâm điểm đó nằm giữa một vùng phẳng hay ngay trên biên. Mục 4.2.3.3 (tr.132-137) giới thiệu hai bộ lọc **thích nghi** (adaptive): chúng đo thống kê của cửa sổ rồi mới quyết định làm gì. Mục 4.2.3.4 (tr.137-140) quay sang nhiễu tuần hoàn, loại nhiễu dễ gỡ nhất nếu nhìn trong miền tần số.

```figure
cols: 2
/images/xla/fig/c4-ad-arith7.png | Trung bình số học 7 × 7
/images/xla/fig/c4-ad-adapt7.png | Thích nghi địa phương 7 × 7
caption: Cùng một ảnh có nhiễu Gaussian, cùng cỡ cửa sổ. Bên trái mờ đều khắp nơi; bên phải làm mượt nền nhưng giữ được chân máy và mép áo.
```

## Bộ lọc giảm nhiễu thích nghi địa phương

Bộ lọc làm việc trên cửa sổ $S_{xy}$ và dựa vào bốn đại lượng (tr.132):

- $g(x, y)$: giá trị ảnh nhiễu tại điểm đang xét.
- $\sigma_\eta^2$: phương sai của nhiễu trên toàn ảnh. Đây là thứ duy nhất phải biết trước.
- $m_L$: trung bình của các điểm trong $S_{xy}$.
- $\sigma_L^2$: phương sai của các điểm trong $S_{xy}$.

Sách muốn bộ lọc có ba tính chất (tr.132-133):

1. Nếu $\sigma_\eta^2 \approx 0$ (không có nhiễu), trả về nguyên $g(x, y)$.
2. Ở vùng có cạnh, trả về giá trị gần $g(x, y)$ để giữ cạnh.
3. Nếu hai phương sai bằng nhau, cửa sổ chỉ có nhiễu: trả về trung bình số học $m_L$.

Một công thức có đủ cả ba, (4.48) tr.133:

$$
\hat f(x, y) = g(x, y) - \frac{\sigma_\eta^2}{\sigma_L^2}\big[g(x, y) - m_L\big]
$$

Tỉ số $\sigma_\eta^2/\sigma_L^2$ là một núm vặn tự động. Ở cạnh, $\sigma_L^2$ lớn hơn nhiều so với $\sigma_\eta^2$, tỉ số gần 0 nên kết quả gần $g$; ở vùng chỉ có nhiễu, tỉ số bằng 1 nên kết quả là $m_L$.

Sách ngầm quy ước $\sigma_\eta^2 \le \sigma_L^2$, và dặn: khi cài đặt, nếu gặp $\sigma_\eta^2 > \sigma_L^2$ thì đặt tỉ số bằng 1; việc này làm bộ lọc thành phi tuyến (tr.133). Chuyện đó hay xảy ra, vì $\sigma_L^2$ chỉ đo trên vài chục điểm. Không kẹp thì tỉ số lớn hơn 1 và kết quả bị đẩy vượt qua $m_L$ sang phía bên kia.

> [!book] Đối chiếu giáo trình
> Tr.133 viết tính chất 2 là "Nếu $\sigma_L^2$ và $\sigma_\eta^2$ đều lớn như nhau thì bộ lọc nên trả về giá trị gần với $g(x, y)$", trong khi tính chất 3 nói hai phương sai bằng nhau thì trả về trung bình. Hai câu này không khớp nhau. Công thức (4.48) cho kết quả gần $g$ khi $\sigma_L^2$ **lớn hơn nhiều** so với $\sigma_\eta^2$, nên bài này hiểu tính chất 2 theo công thức.
>
> Cũng ở tr.133, sách viết nhiễu là "nhiễu cộng và phụ thuộc vị trí" để giải thích quy ước $\sigma_\eta^2 \le \sigma_L^2$. Nhưng bộ lọc dùng một $\sigma_\eta^2$ chung cho cả ảnh, điều chỉ hợp lý khi nhiễu như nhau ở mọi vị trí. Bạn nên hỏi lại giảng viên câu này.

### Làm tay hai cửa sổ

Biết $\sigma_\eta^2 = 100$. Hai cửa sổ 3 × 3, tô theo mức xám:

```matrix
[Vùng phẳng | shade=255]
104 96 110
92 *115 99
101 95 106
[Vắt qua biên | shade=255]
40 45 200
38 *52 205
44 41 198
caption: Ô viền đậm là điểm đang xét. Bên phải, cột cuối là phía sáng của một biên.
```

- Vùng phẳng: $m_L = 918/9 = 102$, $\sigma_L^2 \approx 49{,}78$. Vì $100 > 49{,}78$, tỉ số đặt bằng 1, kết quả là $m_L = 102$: điểm 115 bị kéo hẳn về trung bình.
- Vắt qua biên: $m_L \approx 95{,}89$ nhưng $\sigma_L^2 \approx 5540{,}77$, tỉ số chỉ 0,018. Kết quả $52 - 0{,}018 \cdot (52 - 95{,}89) \approx 52{,}79$: gần như giữ nguyên.

```snippet
local_hand
```

```output
vùng phẳng: g = 115, m_L = 102.00, σ_L² = 49.78, tỉ số = 1.0000, f̂ = 102.00
vắt qua biên: g = 52, m_L = 95.89, σ_L² = 5540.77, tỉ số = 0.0180, f̂ = 52.79
```

Lọc trung bình số học sẽ trả về 95,89 ở cửa sổ thứ hai, tức kéo điểm tối 52 lên gần gấp đôi: đó chính là cách biên bị nhòe.

### Trên ảnh

Ảnh camera đưa về mức 50..230 như ở bài [Khôi phục ảnh khi chỉ có nhiễu](/#/lesson/xla-07), thêm nhiễu Gaussian $\sigma = 20$, so ba bộ lọc 7 × 7 (cùng ý với Hình 4.36, tr.134). Để thấy bộ lọc thích nghi lợi ở đâu, RMSE được tính riêng trên **điểm biên** (độ lệch chuẩn 3 × 3 của ảnh sạch trên 12) và **điểm phẳng** (dưới 3).

```figure
cols: 2
/images/xla/fig/c4-ad-noisy.png | Nhiễu Gaussian σ = 20
/images/xla/fig/c4-ad-arith7.png | Số học 7 × 7
/images/xla/fig/c4-ad-geo7.png | Hình học 7 × 7
/images/xla/fig/c4-ad-adapt7.png | Thích nghi 7 × 7, σ_η² = 400
caption: Các ô đen vuông trong ảnh hình học là chỗ ảnh nhiễu có điểm bị kẹp về 0 (20 điểm, ở vùng áo tối): một số 0 trong cửa sổ làm cả tích bằng 0.
```

```snippet
local
```

```output
điểm biên 7427, điểm phẳng 35747, điểm bằng 0 trong ảnh nhiễu 20
ảnh nhiễu: RMSE 20.01, ở biên 19.80, ở vùng phẳng 20.00
số học 7 x 7: RMSE 12.79, ở biên 32.62, ở vùng phẳng 4.25
hình học 7 x 7: RMSE 15.47, ở biên 34.68, ở vùng phẳng 10.17
thích nghi 7 x 7: RMSE 8.50, ở biên 16.79, ở vùng phẳng 4.90
```

Ở vùng phẳng, số học và thích nghi ngang nhau (4,25 và 4,90). Ở biên, số học làm sai số **tăng** từ 19,80 lên 32,62, tệ hơn cả ảnh chưa lọc, còn thích nghi giảm xuống 16,79. Sách nhận xét đúng như vậy về Hình 4.36 (tr.133-134): giảm nhiễu tương tự các bộ lọc trung bình, nhưng ảnh sắc nét hơn nhiều; đổi lại, tính toán phức tạp hơn, vì mỗi điểm phải tính thêm một phương sai.

### Khi đoán sai phương sai nhiễu

Bộ lọc cần $\sigma_\eta^2$. Trong thực tế ta ước lượng nó từ một vùng phẳng như bài [Mô hình suy giảm và các loại nhiễu](/#/lesson/xla-30), nên có thể lệch. Thử đoán sai từ 4 lần nhỏ hơn tới 4 lần lớn hơn giá trị thật 400:

```snippet
local_var
```

```output
σ_η² = 0.25 x 400: RMSE 16.00
σ_η² = 0.5 x 400: RMSE 12.43
σ_η² = 1 x 400: RMSE 8.50
σ_η² = 2 x 400: RMSE 8.67
σ_η² = 4 x 400: RMSE 10.95
```

Đoán nhỏ quá thì tỉ số nhỏ, bộ lọc gần như không làm gì. Đoán lớn quá thì tỉ số bị kẹp về 1 ở nhiều chỗ hơn, bộ lọc trượt dần về trung bình số học (12,79). Đoán dư một chút ít hại hơn đoán thiếu.

## Bộ lọc trung vị thích nghi

Lọc trung vị thường chỉ ổn khi nhiễu xung thưa, $P_a$ và $P_b$ dưới 0,2 (tr.134). Nhiễu dày hơn thì phải dùng cửa sổ to, và cửa sổ to xóa luôn chi tiết. Bộ lọc trung vị thích nghi giải quyết bằng cách **chỉ nới cửa sổ ở chỗ cần**, và **giữ nguyên điểm ảnh nếu nó không phải xung**.

Ký hiệu (tr.135): $z_{min}$, $z_{med}$, $z_{max}$ là giá trị nhỏ nhất, trung vị, lớn nhất trong $S_{xy}$; $z_{xy}$ là giá trị tại $(x, y)$; $S_{max}$ là cỡ cửa sổ lớn nhất cho phép. Thuật toán có hai trạng thái:

**Trạng thái A**: trung vị có phải là xung không?

1. $A_1 = z_{med} - z_{min}$, $A_2 = z_{med} - z_{max}$.
2. Nếu $A_1 > 0$ và $A_2 < 0$ ($z_{med}$ nằm giữa, không phải xung): sang trạng thái B.
3. Ngược lại, tăng cỡ cửa sổ. Nếu cỡ mới không quá $S_{max}$, lặp lại trạng thái A; nếu quá thì trả về $z_{xy}$.

**Trạng thái B**: điểm đang xét có phải là xung không?

1. $B_1 = z_{xy} - z_{min}$, $B_2 = z_{xy} - z_{max}$.
2. Nếu $B_1 > 0$ và $B_2 < 0$ (không phải xung): trả về $z_{xy}$, giữ nguyên.
3. Ngược lại: trả về $z_{med}$.

> [!book] Đối chiếu giáo trình
> Tr.135 định nghĩa $z_{med}$ là "giá trị trung bình của mức độ xám trong $S_{xy}$". Theo tên gọi và cách dùng trong cả thuật toán, đây là **trung vị** (median), không phải trung bình. Bài này dùng trung vị.

### Lần theo một điểm

Một vùng 7 × 7 bị nhiễu xung rất dày; điểm giữa là một hạt muối 255:

```matrix
[Vùng 7 × 7 | shade=255]
90 0 255 92 0 94 91
255 93 0 255 95 0 92
91 255 0 255 0 96 255
0 94 255 *255 0 93 90
92 0 255 0 255 95 0
93 255 91 0 94 255 92
90 92 0 93 255 91 94
caption: Trong 3 × 3 quanh tâm, 9 điểm đều là 0 hoặc 255.
```

```snippet
amed_trace
```

```output
3 x 3: z_min = 0, z_med = 255, z_max = 255, A1 = 255, A2 = 0
5 x 5: z_min = 0, z_med = 94, z_max = 255, A1 = 94, A2 = -161
  trạng thái B: z_xy = 255, B1 = 255, B2 = 0 -> trả về 94
hàm adaptive_median cho: 94.0
```

Với 3 × 3, trung vị chính là 255, một xung ($A_2 = 0$), nên nới lên 5 × 5. Lúc này trung vị 94 là giá trị thật. Sang trạng thái B, $z_{xy} = 255 = z_{max}$ nên $B_2 = 0$: điểm đang xét là xung, thay bằng 94. Trung vị 3 × 3 thông thường sẽ trả về 255 và để hạt muối nguyên chỗ.

### Trên ảnh

Hình 4.37 (tr.136-137) dùng ảnh vi mạch với nhiễu xung hệ số 0,25. Ở đây lấy $P_a = P_b = 0{,}25$, tức một nửa số điểm ảnh bị hỏng:

```figure
cols: 2
/images/xla/fig/c4-ad-sp.png | Muối tiêu, Pa = Pb = 0,25
/images/xla/fig/c4-ad-med3.png | Trung vị 3 × 3
/images/xla/fig/c4-ad-med7.png | Trung vị 7 × 7
/images/xla/fig/c4-ad-amed.png | Trung vị thích nghi, S_max = 7
caption: Trung vị 3 × 3 không đủ với nhiễu dày như vậy. Trung vị 7 × 7 sạch nhưng nhòe; bản thích nghi giữ được chân máy và các tòa nhà phía xa.
```

```snippet
amed
```

```output
ảnh nhiễu: RMSE 97.70, còn 32753 điểm 0 hoặc 255, RMSE ở biên 95.59
trung vị 3 x 3: RMSE 44.50, còn 6395 điểm 0 hoặc 255, RMSE ở biên 50.48
trung vị 7 x 7: RMSE 13.82, còn 56 điểm 0 hoặc 255, RMSE ở biên 35.51
thích nghi, S_max = 7: RMSE 9.82, còn 28 điểm 0 hoặc 255, RMSE ở biên 25.18
```

Bản thích nghi thắng cả hai: nó chỉ dùng cửa sổ 7 × 7 ở chỗ cửa sổ nhỏ toàn xung, và ở các điểm không bị nhiễu thì trả về chính giá trị gốc. Đó là ba mục đích sách nêu ở tr.135: loại nhiễu xung, làm mượt các nhiễu khác, và giảm méo ở biên vật thể. Sách cũng nhận xét trung vị 7 × 7 làm gãy hoặc méo vài đoạn nối trong ảnh vi mạch (tr.137).

28 điểm còn sót là chỗ tới 7 × 7 vẫn chưa tìm được trung vị không phải xung, nên thuật toán trả về $z_{xy}$; sách nói rõ không có gì bảo đảm giá trị đó không phải xung (tr.136). Chọn $S_{max}$ lớn hơn thì sót ít hơn nhưng chậm hơn; sách để việc chọn $S_{max}$ tùy ứng dụng (tr.137).

## Nhiễu tuần hoàn trong miền tần số

Bài [Mô hình suy giảm và các loại nhiễu](/#/lesson/xla-30) đã cho thấy một sóng sin cộng vào ảnh hiện thành một **cặp điểm sáng** đối xứng qua tâm phổ. Lọc trong miền điểm ảnh không gỡ được kiểu nhiễu này, vì nó trải khắp ảnh; nhưng trong phổ nó chỉ chiếm vài điểm. Ở đây ảnh camera được cộng đúng nhiễu mà mô phỏng cuối bài dùng:

$$
\eta(x, y) = 40 \cos\big(2\pi(36x + 48y)/256\big)
$$

```figure
cols: 2
/images/xla/fig/c4-ad-pn.png | Ảnh có nhiễu tuần hoàn
/images/xla/fig/c4-ad-pn-spec.png | Phổ, hai điểm sáng khoanh cam
/images/xla/fig/c4-ad-br-H.png | Chặn dải Gaussian, D0 = 60, W = 10
/images/xla/fig/c4-ad-br.png | Sau khi lọc
caption: Cùng ý với Hình 4.39 (tr.138). Vòng tối trong H (đen là 0) đi qua đúng hai điểm sáng, vì cả hai cách tâm 60.
```

```snippet
periodic
```

```output
điểm sáng tại (-36, -48), D = 60, |F| = 1308506
điểm sáng tại (36, 48), D = 60, |F| = 1308506
RMSE ảnh nhiễu so với ảnh gốc: 28.28
```

Hai điểm nằm ở $(\pm 36, \pm 48)$, cách tâm $\sqrt{36^2 + 48^2} = 60$. Độ lớn gần bằng $40 \cdot 256 \cdot 256/2 = 1310720$. RMSE 28,28 đúng bằng $40/\sqrt 2$, độ lệch chuẩn của một sóng cos biên độ 40.

### Bộ lọc chặn dải

Bộ lọc chặn dải (bandreject) xóa một vành tròn bán kính $D_0$, độ rộng $W$ quanh tâm phổ (tr.137):

Lý tưởng, (4.48) tr.137, viết gọn điều kiện $D_0 - W/2 \le D \le D_0 + W/2$ thành một trị tuyệt đối:

$$
H = \begin{cases} 0 & \lvert D(u, v) - D_0 \rvert \le W/2 \\ 1 & \text{còn lại} \end{cases}
$$

Butterworth bậc $n$, (4.49):

$$
H = \frac{1}{1 + \Big[\dfrac{D(u, v)\,W}{D^2(u, v) - D_0^2}\Big]^{2n}}
$$

Gaussian, (4.50):

$$
H = 1 - \exp\Big(-\frac{1}{2}\Big[\frac{D^2(u, v) - D_0^2}{D(u, v)\,W}\Big]^2\Big)
$$

với $D(u, v)$ là khoảng cách từ $(u, v)$ tới tâm phổ.

```figure
/images/xla/fig/c4-ad-br-profile.png | Lát cắt của ba bộ lọc theo D, với D0 = 60, W = 10
caption: Cùng ý với Hình 4.38 (tr.138), vẽ theo một chiều thay vì ba chiều.
```

Lý tưởng cắt dựng đứng; Butterworth và Gaussian hạ dần, nên ít gợn hơn, cùng lý do như ở bài [Làm mượt trong miền tần số](/#/lesson/xla-28).

> [!book] Đối chiếu giáo trình
> Công thức chặn dải lý tưởng ở tr.137 được đánh số (4.48), trùng số với công thức bộ lọc thích nghi địa phương ở tr.133. Hai công thức sau là (4.49), (4.50). Khi trích dẫn, ghi kèm trang để khỏi nhầm.

```snippet
bandreject
```

```output
lý tưởng: H tại điểm nhiễu = 0.000, RMSE 6.21
Butterworth n = 2: H tại điểm nhiễu = 0.000, RMSE 5.57
Gaussian: H tại điểm nhiễu = 0.000, RMSE 5.74
```

Cả ba đều xóa được nhiễu, RMSE giảm từ 28,28 xuống khoảng 6. Sách làm việc này trên một ảnh quét cũ chụp phố Hàng Thiếc có các vệt chéo đều đặn (Hình 4.39, tr.138-139): các xung nhiễu nằm quanh một vành, một bộ lọc chặn dải Gaussian bao trọn chúng, và hiệu quả thấy rõ nhất ở những vùng ảnh mượt.

### Bộ lọc dải hẹp

Còn 6 mức sai số đến từ đâu? Vành tròn bán kính 60 không chỉ chứa hai điểm nhiễu mà còn chứa mọi chi tiết của ảnh ở tần số đó. Bộ lọc **dải hẹp** (notch) chỉ xóa quanh đúng cặp điểm $(u_0, v_0)$ và $(-u_0, -v_0)$ (tr.139-140):

Gọi $u' = u - M/2$, $v' = v - N/2$ là tọa độ tính từ tâm phổ của ảnh $M \times N$. Khoảng cách tới hai tâm, (4.52)-(4.53):

$$
D_1 = \sqrt{(u' - u_0)^2 + (v' - v_0)^2}
$$

$$
D_2 = \sqrt{(u' + u_0)^2 + (v' + v_0)^2}
$$

Lý tưởng, (4.51):

$$
H = \begin{cases} 0 & D_1 < D_0 \text{ hoặc } D_2 < D_0 \\ 1 & \text{còn lại} \end{cases}
$$

Butterworth bậc $n$, (4.54):

$$
H = \frac{1}{1 + \big[D_0^2/(D_1 D_2)\big]^{n}}
$$

Gaussian, (4.55):

$$
H = 1 - \exp\Big(-\frac{1}{2} \cdot \frac{D_1 D_2}{D_0^2}\Big)
$$

Hình 4.40 (tr.140) vẽ ba bộ lọc này dạng ba chiều. Hình chỉ có một cặp, nhưng sách nói số cặp có thể đặt tùy ý (tr.139); cách làm thường dùng là nhân các hàm truyền dải hẹp, mỗi cặp một hàm.

```figure
cols: 3
/images/xla/fig/c4-ad-notch-H.png | Dải hẹp lý tưởng, D0 = 4
/images/xla/fig/c4-ad-notch.png | Sau khi lọc
/images/xla/fig/c4-ad-br-lost.png | Chi tiết mà chặn dải xóa thêm, phóng 4 lần
caption: Ảnh thứ ba là hiệu giữa kết quả dải hẹp và kết quả chặn dải, nhân 4 rồi cộng 128: hiện rõ viền đầu và áo, máy ảnh, chân máy. Đó là phần ảnh thật bị chặn dải lấy đi cùng với nhiễu.
```

```snippet
notch
```

```output
lý tưởng, D0 = 4: H tại điểm nhiễu = 0.000, RMSE 0.74
Butterworth n = 2, D0 = 4: H tại điểm nhiễu = 0.000, RMSE 0.12
Gaussian, D0 = 4: H tại điểm nhiễu = 0.000, RMSE 0.12
số hệ số có H < 0,5: chặn dải Gaussian 4464, dải hẹp lý tưởng 90, dải hẹp Gaussian 2
```

Dải hẹp đưa RMSE về 0,12, gần như ảnh gốc: chỉ 2 hệ số bị hạ dưới 0,5, so với 4464 của chặn dải. Dải hẹp lý tưởng kém hơn một chút (0,74) vì nó xóa hẳn hai đĩa bán kính 4, tức 90 hệ số, chứ không chỉ hai điểm nhiễu.

> [!note] Chọn chặn dải hay dải hẹp
> Dùng dải hẹp khi biết chính xác vị trí từng cặp điểm nhiễu: sạch hơn nhiều. Dùng chặn dải khi các điểm nhiễu nằm rải trên một vành, như ảnh Hàng Thiếc ở Hình 4.39, hoặc khi chưa xác định được vị trí từng điểm.

Một trường hợp đặc biệt sách nêu ở tr.140: nếu $u_0 = v_0 = 0$ thì $D_1 = D_2 = D$ và ba bộ lọc dải hẹp thành ba bộ lọc thông cao. Với Gaussian, $1 - e^{-D^2/2D_0^2}$ đúng là bộ lọc thông cao Gaussian:

```snippet
highpass
```

```output
dải hẹp Gaussian với u0 = v0 = 0 trùng thông cao Gaussian: True
```

Thử trong mô phỏng. Ảnh nhiễu là đúng ảnh ở trên, bộ lọc mở sẵn ở chặn dải lý tưởng với $D_0 = 60$, $W = 6$. Kéo $W$ lên 10 rồi đổi ba dạng: RMSE ra đúng 6,21, 5,57 và 5,74 như trên. Kéo $D_0$ lệch sang 40 hay 80 thì vành không còn đi qua hai điểm nhiễu, RMSE quay về khoảng 28. Đưa $W$ về 6: RMSE còn thấp hơn (4,83 với dạng lý tưởng), vì vành hẹp lấy đi ít chi tiết ảnh hơn.

```sim
freq-filter band=bandreject
```

## Tự kiểm tra

**Câu 1.** Cửa sổ 3 × 3 gồm 60, 66, 58, 63, 70, 61, 59, 64, 62, điểm đang xét là 70 (ở giữa). Tính kết quả của bộ lọc thích nghi địa phương với $\sigma_\eta^2 = 9$ và với $\sigma_\eta^2 = 25$.

> [!hint] Gợi ý
> Tính $m_L$ và $\sigma_L^2$ trước (chia cho 9, không phải 8). So $\sigma_\eta^2$ với $\sigma_L^2$ để biết có phải kẹp tỉ số về 1 không.

> [!solution] Lời giải
> $m_L = 563/9 \approx 62{,}56$, $\sigma_L^2 \approx 12{,}47$. Với $\sigma_\eta^2 = 9$: tỉ số $9/12{,}47 \approx 0{,}72$, kết quả $70 - 0{,}72 \cdot (70 - 62{,}56) \approx 64{,}63$. Với $\sigma_\eta^2 = 25 > 12{,}47$: tỉ số kẹp về 1, kết quả là $m_L$, khoảng 62,56.
>
> ```snippet
> exercise
> ```
>
> ```output
> câu 1: m_L = 62.56, σ_L² = 12.47; σ_η² = 9: f̂ = 64.63; σ_η² = 25: f̂ = 62.56
> câu 2: z_min = 0, z_med = 51, z_max = 255, z_xy = 53
> câu 2: trung vị thường trả về 51 | trung vị thích nghi trả về 53
> ```

**Câu 2.** Cửa sổ 3 × 3 gồm 50, 52, 255, 0, 53, 49, 48, 255, 51, điểm đang xét là 53. Lọc trung vị thường và trung vị thích nghi trả về bao nhiêu?

> [!solution] Lời giải
> Xếp lại: 0, 48, 49, 50, **51**, 52, 53, 255, 255. Trung vị thường trả về 51. Trung vị thích nghi: $A_1 = 51 > 0$, $A_2 = 51 - 255 < 0$, sang trạng thái B. $B_1 = 53 > 0$, $B_2 = 53 - 255 < 0$: điểm 53 không phải xung, giữ nguyên 53. Đây là cách bộ lọc thích nghi giữ chi tiết mà trung vị thường làm mất.

**Câu 3.** Phổ (đã dời tâm) của một ảnh 256 × 256 có hai cặp điểm sáng: $(\pm 30, \pm 40)$ và $(\pm 40, \mp 30)$. Nên dùng chặn dải với $D_0$ bằng bao nhiêu? Nếu dùng dải hẹp thì cần mấy bộ lọc, đặt tâm ở đâu?

> [!solution] Lời giải
> Cả bốn điểm cách tâm $\sqrt{30^2 + 40^2} = 50$, nên một chặn dải $D_0 = 50$ xóa hết. Dùng dải hẹp thì cần hai bộ lọc, một cho mỗi cặp: $(u_0, v_0) = (30, 40)$ và $(40, -30)$; mỗi bộ lọc tự xóa luôn điểm đối xứng của nó qua $D_2$. Nhân hai hàm truyền với nhau.

**Câu 4 (hỏi đáp miệng).** Bộ lọc thích nghi địa phương có một tham số phải biết trước. Đó là gì, ước lượng nó thế nào, và nếu đoán lệch thì nên lệch về phía nào?

> [!solution] Lời giải
> Phương sai nhiễu $\sigma_\eta^2$. Ước lượng bằng (4.36) trên một vùng phẳng của ảnh. Phép thử trong bài cho thấy đoán dư (2 lần: RMSE 8,67) ít hại hơn đoán thiếu (một nửa: 12,43), vì đoán thiếu làm bộ lọc gần như không làm gì, còn đoán dư chỉ làm nó trượt dần về trung bình số học.

**Câu 5 (hỏi đáp miệng).** Vì sao lọc trung bình hay trung vị trong miền điểm ảnh không gỡ tốt nhiễu tuần hoàn, trong khi một bộ lọc dải hẹp xóa gần sạch?

> [!solution] Lời giải
> Nhiễu tuần hoàn có mặt ở mọi điểm ảnh với biên độ như nhau, không phải vài điểm lạ, nên không có giá trị "sạch" nào trong cửa sổ để chọn; muốn xóa nó bằng làm mờ thì phải làm mờ cả ảnh. Trong phổ, toàn bộ năng lượng của nó dồn vào một cặp điểm, nên chỉ cần đặt hai hệ số đó về 0.

> [!sources]
> - Lê Thanh Hà, Giáo trình Xử lý ảnh: mục 4.2.3.3-4.2.3.4, tr.132-140; công thức (4.48) ở tr.133, (4.48)-(4.55) ở tr.137-140; Hình 4.36-4.40.
> - NumPy, `numpy.fft`, `numpy.lib.stride_tricks.sliding_window_view`.
> - Ảnh camera: Lav Varshney, CC0 (xem `public/images/xla/samples/LICENSES.md`).
