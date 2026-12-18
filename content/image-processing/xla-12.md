---
id: xla-12
title: Phân vùng ảnh
format: lecture
---

Muốn đếm đồng xu trong ảnh, đo diện tích một khối u hay đọc chữ trên tờ giấy, việc đầu tiên là trả lời cho từng điểm ảnh: **điểm này thuộc vật hay thuộc nền?** Chia ảnh thành những vùng có ý nghĩa như vậy gọi là **phân vùng ảnh** (*image segmentation*, tr.194).

Giáo trình bắt đầu từ trường hợp dễ nhất và cũng hay gặp nhất: vật có độ sáng gần như đồng đều, khác hẳn nền. Khi đó phân vùng chỉ là chọn một ngưỡng $A$: điểm sáng hơn $A$ là vật, còn lại là nền. Phép tách ngưỡng đã gặp ở bài Biến đổi điểm ảnh. Câu hỏi của bài này là **chọn $A$ bằng bao nhiêu**, và chọn tự động thế nào.

## Ngưỡng nằm ở thung lũng

Giáo trình nêu bốn giả thiết để bài toán dễ (tr.194): vật có mức xám đồng nhất, hình dạng đơn giản, biên khác hẳn nền và đường biên mượt. Khi các giả thiết đó đúng, lược đồ xám (*histogram*) có hai đỉnh: một đỉnh của nền, một đỉnh của vật. Ngưỡng tốt nằm ở **thung lũng** giữa hai đỉnh (tr.196).

Ví dụ của bài: một đĩa tròn mức 160, bán kính 70, trên nền mức 90, ảnh 256 × 256. Không có nhiễu thì lược đồ chỉ có hai vạch ở 90 và 160, mọi $A$ từ 90 đến 159 đều tách đúng tuyệt đối. Thêm nhiễu, mỗi vạch nở thành một quả đồi. Nhiễu càng lớn, hai quả đồi càng tràn vào nhau và thung lũng càng nông. Đến lúc thung lũng biến mất thì không còn chỗ nào để đặt ngưỡng cho đẹp.

Nhìn lược đồ để chọn ngưỡng thì được với một ảnh, không được với một nghìn ảnh. Ta cần một tiêu chí tính được.

## Tiêu chí: hai nhóm càng gọn càng tốt

Ý tưởng của giáo trình (tr.197) là: một ngưỡng tốt chia mức xám thành hai nhóm mà **mỗi nhóm đều gọn**, tức là các điểm trong cùng một nhóm có mức xám gần nhau. Độ "gọn" đo bằng phương sai. Phương pháp này thường được gọi theo tên tác giả là phương pháp Otsu (1979).

Với ngưỡng $A$, nhóm tối gồm các mức $0, \dots, A$, nhóm sáng gồm $A+1, \dots, 255$. Gọi $P(i) = H(i)/N$ là tỷ lệ điểm ảnh có mức $i$ (6.37). Mỗi nhóm có ba con số:

- **tỷ trọng**: phần ảnh thuộc nhóm (6.35)-(6.36),
$$
P_o(A) = \sum_{i=0}^{A} P(i), \qquad P_b(A) = \sum_{i=A+1}^{255} P(i)
$$
- **trung bình** của nhóm (6.38), (6.40), ví dụ $\mu_o(A) = \sum_{i=0}^{A} i\,P(i) / P_o(A)$;
- **phương sai** của nhóm (6.39), (6.41), ví dụ $\sigma_o^2(A) = \sum_{i=0}^{A} (i - \mu_o)^2 P(i) / P_o(A)$.

**Độ lệch nội nhóm** (*within-group variance*) là trung bình của hai phương sai, mỗi nhóm nặng theo tỷ trọng của nó (6.42):

$$
\sigma_w^2(A) = \sigma_o^2(A)\,P_o(A) + \sigma_b^2(A)\,P_b(A)
$$

Thử mọi $A$ từ 0 đến 254 và lấy $A$ cho $\sigma_w^2$ nhỏ nhất. Với 256 mức xám, máy tính làm việc này trong nháy mắt.

> [!book] Đối chiếu giáo trình
> Ba chỗ ở tr.196-197 cần đọc cẩn thận. (1) Công thức (6.39) in tổng từ $A+1$ đến 255, nhưng phương sai của nhóm tối phải lấy tổng từ 0 đến $A$, giống (6.35) và (6.38). Bài này dùng tổng từ 0 đến $A$. (2) Giáo trình gọi nhóm $0, \dots, A$ là "đối tượng", trong khi ở ảnh thử đối tượng là hình tròn **sáng hơn** nền. Tên gọi không ảnh hưởng tới $\sigma_w^2$ vì công thức đối xứng giữa hai nhóm. (3) Đoạn trước nói đối tượng là các điểm trong $[A, 255]$, tức gồm cả mức $A$, còn (6.35) xếp mức $A$ vào nhóm kia. Bài này theo (6.35): nhóm sáng là các điểm lớn hơn $A$.

## Tính tay trên lược đồ 8 mức

Một ảnh 6 × 6 với 8 mức xám có lược đồ:

```output
H(i): [3, 7, 5, 1, 2, 6, 8, 4]  N = 36
```

Nhìn qua đã thấy hai đỉnh (mức 1 và mức 6) và thung lũng ở mức 3. Tính $\sigma_w^2$ tại $A = 3$:

**Nhóm tối** (mức 0 đến 3) có $3 + 7 + 5 + 1 = 16$ điểm, $P_o = 16/36 \approx 0{,}4444$.
Trung bình $\mu_o = (0 \cdot 3 + 1 \cdot 7 + 2 \cdot 5 + 3 \cdot 1)/16 = 20/16 = 1{,}25$.
Phương sai $\sigma_o^2 = (3 \cdot 1{,}5625 + 7 \cdot 0{,}0625 + 5 \cdot 0{,}5625 + 1 \cdot 3{,}0625)/16 = 11/16 = 0{,}6875$.

**Nhóm sáng** (mức 4 đến 7) có $2 + 6 + 8 + 4 = 20$ điểm, $P_b \approx 0{,}5556$.
Trung bình $\mu_b = (8 + 30 + 48 + 28)/20 = 5{,}7$.
Phương sai $\sigma_b^2 = (2 \cdot 2{,}89 + 6 \cdot 0{,}49 + 8 \cdot 0{,}09 + 4 \cdot 1{,}69)/20 = 16{,}2/20 = 0{,}81$.

Ghép lại: $\sigma_w^2(3) = 0{,}6875 \cdot 0{,}4444 + 0{,}81 \cdot 0{,}5556 \approx 0{,}3056 + 0{,}45 = 0{,}7556$.

Làm như vậy cho mọi $A$:

```output
A = 0: P_o = 0.0833  sigma_w^2 = 4.3855  sigma_B^2 = 1.2595  tổng = 5.6451
A = 1: P_o = 0.2778  sigma_w^2 = 2.1321  sigma_B^2 = 3.5130  tổng = 5.6451
A = 2: P_o = 0.4167  sigma_w^2 = 0.8577  sigma_B^2 = 4.7874  tổng = 5.6451
A = 3: P_o = 0.4444  sigma_w^2 = 0.7556  sigma_B^2 = 4.8895  tổng = 5.6451
A = 4: P_o = 0.5000  sigma_w^2 = 0.9506  sigma_B^2 = 4.6944  tổng = 5.6451
A = 5: P_o = 0.6667  sigma_w^2 = 2.2361  sigma_B^2 = 3.4090  tổng = 5.6451
A = 6: P_o = 0.8889  sigma_w^2 = 4.3021  sigma_B^2 = 1.3430  tổng = 5.6451
```

$\sigma_w^2$ nhỏ nhất ở $A = 3$, đúng chỗ thung lũng mà mắt đã thấy. Đặt ngưỡng lệch sang bên nào thì một nhóm phải nhận thêm những điểm của đỉnh bên kia, và nhóm đó "phình" ra.

### Một mẹo tính nhanh

Cột $\sigma_B^2$ trong bảng là **độ lệch giữa hai nhóm** (*between-group variance*):

$$
\sigma_B^2(A) = P_o(A)\,P_b(A)\,\bigl(\mu_b(A) - \mu_o(A)\bigr)^2
$$

Cột cuối cho thấy $\sigma_w^2 + \sigma_B^2$ luôn bằng 5,6451, chính là phương sai của cả ảnh, không phụ thuộc $A$. Đây là một đẳng thức của thống kê: phương sai toàn phần bằng phần trong nhóm cộng phần giữa các nhóm. Vì tổng không đổi, làm nhỏ $\sigma_w^2$ cũng là làm lớn $\sigma_B^2$. Công thức $\sigma_B^2$ chỉ cần tỷ trọng và trung bình, không cần tính lại phương sai, nên các chương trình thường dùng nó. Hai cách cho cùng một $A$.

```snippet
hand
```

## Nhiễu làm hỏng phân vùng

Quay lại đĩa 160 trên nền 90. Tìm $A$ bằng độ lệch nội nhóm rồi đếm số điểm bị xếp sai so với hình đĩa thật:

```output
nhiễu sigma = 10: A tốt nhất = 124, phân sai 0.03% điểm ảnh
nhiễu sigma = 25: A tốt nhất = 118, phân sai 11.17% điểm ảnh
nhiễu sigma = 40: A tốt nhất = 112, phân sai 25.06% điểm ảnh
```

Với nhiễu nhỏ, $A = 124$ nằm gần giữa 90 và 160, gần như không sai điểm nào. Khi nhiễu lớn, hai quả đồi trên lược đồ chồng lên nhau. Không có ngưỡng nào tách được chúng, vì một điểm nền bị nhiễu đẩy lên 140 và một điểm vật bị kéo xuống 140 có cùng mức xám. Tiêu chí vẫn trả về một $A$, nhưng $A$ đó trượt về phía nền và một phần tư ảnh bị xếp sai. Giáo trình cũng cho thấy điều này ở Hình 6.15, tr.198: cùng một ngưỡng, ảnh nhiều nhiễu cho vùng lốm đốm.

### Làm mượt trước khi tách

Một ngưỡng chỉ nhìn từng điểm riêng lẻ. Nhưng điểm của vật nằm cạnh những điểm của vật. Lấy trung bình 5 × 5 trước (bài Cửa sổ trượt) là cho mỗi điểm hỏi ý kiến 24 láng giềng:

```output
  làm mượt trung bình 5 x 5 rồi mới tách: A tốt nhất = 124, phân sai 0.14% điểm ảnh
  làm mượt trung bình 5 x 5 rồi mới tách: A tốt nhất = 124, phân sai 0.24% điểm ảnh
```

(Dòng trên ứng với $\sigma = 25$, dòng dưới với $\sigma = 40$.) Tỷ lệ sai giảm từ 25,06% xuống 0,24%. Lý do nằm ở một con số: trung bình của 25 giá trị nhiễu độc lập có độ lệch chuẩn nhỏ đi $\sqrt{25} = 5$ lần. Với $\sigma = 40$, nhiễu còn khoảng 8, trong khi hai đỉnh cách nhau 70. Hai quả đồi tách hẳn ra, thung lũng xuất hiện trở lại. Phần sai còn lại nằm sát biên đĩa, nơi cửa sổ trung bình trộn cả vật lẫn nền.

```snippet
disk
```

## Ảnh thật: đồng xu

Ảnh đồng xu 320 × 252 có 24 đồng xu sáng trên nền tối:

```output
A tốt nhất = 106  sigma_w^2 = 667.07  điểm sáng hơn A: 39.55%
A = 80: 194 vùng sáng liên thông 4 phía
A = 106: 103 vùng sáng liên thông 4 phía
A = 140: 243 vùng sáng liên thông 4 phía
```

Ngưỡng 106 tách đồng xu khỏi nền khá tốt bằng mắt, nhưng đếm vùng sáng ra 103 chứ không phải 24. Phần thừa gồm một dải nền sáng ở mép trên của ảnh, những đốm sáng lẻ và những mảnh vỡ của các đồng xu có hoa văn tối ở hàng dưới. Hạ ngưỡng xuống 80 thì phần nền sáng phía trên tràn vào nối liền với hàng xu đầu tiên, nâng lên 140 thì đồng xu nào cũng vỡ vụn. Phân vùng bằng ngưỡng chỉ là bước đầu: muốn đếm cho đúng, phải dọn ảnh nhị phân bằng các phép mở và đóng trong bài Hình thái học, nơi chính ảnh này còn lại 25 vùng.

```snippet
coins
```

## Thử chọn ngưỡng

Kéo $A$ và nhìn hai biểu đồ bên phải: lược đồ xám ở trên, độ lệch nội nhóm ở dưới. Vài thứ nên thử:

- Đĩa thử với $\sigma = 10$: lược đồ có hai đỉnh tách rời, đường $\sigma_w^2$ có một đáy rộng và phẳng giữa hai đỉnh. Kéo $A$ trong khoảng đó, kết quả gần như không đổi.
- $\sigma = 40$: thung lũng biến mất. Bấm nút chọn $A$ rồi bật làm mượt và bấm lại.
- Đồng xu: tìm một $A$ cho ít vùng sáng nhất, rồi so với ngưỡng mà tiêu chí chọn. Sau đó bật làm mượt, bấm chọn $A$ và đếm lại: các mảnh vụn bớt đi nhiều, nhưng dải nền sáng ở mép trên vẫn còn.

```sim
threshold-seg image=disk
```

## Tự làm trên giấy

Các đáp án được kiểm tra bằng file ví dụ của bài.

**Bài 1.** Một ảnh 8 mức có lược đồ $H = [4, 6, 2, 0, 1, 3, 6, 2]$. Tính $\sigma_w^2$ tại $A = 2$ và $A = 3$. Ngưỡng nào tốt nhất?

> [!solution] Lời giải
> $N = 24$. Tại $A = 2$: nhóm tối có 12 điểm, $P_o = 0{,}5$, $\mu_o = (6 + 4)/12 \approx 0{,}8333$, $\sigma_o^2 = 5{,}6667/12 \approx 0{,}4722$. Nhóm sáng có 12 điểm, $\mu_b = (4 + 15 + 36 + 14)/12 = 5{,}75$, $\sigma_b^2 = 8{,}25/12 = 0{,}6875$. Vậy $\sigma_w^2 = 0{,}5 \cdot 0{,}4722 + 0{,}5 \cdot 0{,}6875 \approx 0{,}5799$.
>
> Tại $A = 3$: mức 3 không có điểm nào ($H(3) = 0$), nên hai nhóm giống hệt như tại $A = 2$ và $\sigma_w^2$ cũng bằng $0{,}5799$. Tính tiếp các $A$ khác:
>
> | $A$ | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
> |---|---|---|---|---|---|---|---|
> | $\sigma_w^2$ | 4,4562 | 1,4482 | 0,5799 | 0,5799 | 0,8263 | 2,2474 | 5,3731 |
>
> Hai ngưỡng 2 và 3 hòa nhau và cho cùng một ảnh nhị phân. Chương trình lấy giá trị đầu tiên, $A = 2$.

**Bài 2.** Vì sao không thử $A = 255$ (với ảnh 8 bit)?

> [!solution] Lời giải
> Khi $A = 255$, nhóm sáng $A+1, \dots, 255$ rỗng, $P_b = 0$ và $\mu_b$ là phép chia cho 0. Về ý nghĩa, mọi điểm đều thành nền, không còn gì để phân vùng. Tương tự, nếu ảnh không có điểm nào ở các mức $0, \dots, A$ thì nhóm tối rỗng, $A$ đó cũng bỏ qua.

**Bài 3.** Đĩa thử có nhiễu $\sigma = 40$. Sau khi lấy trung bình 5 × 5, độ lệch chuẩn của nhiễu ở vùng nền còn bao nhiêu? Vì sao điều đó giúp tách ngưỡng?

> [!solution] Lời giải
> Trung bình của 25 số ngẫu nhiên độc lập cùng độ lệch chuẩn $\sigma$ có độ lệch chuẩn $\sigma/\sqrt{25} = \sigma/5$, tức khoảng 8. Đo trên ảnh: trước 40,08, sau 8,03. Hai đỉnh 90 và 160 cách nhau 70, gần chín lần độ lệch chuẩn mới, nên hai quả đồi trên lược đồ gần như không còn chồng lên nhau và ngưỡng ở giữa tách đúng hầu hết các điểm.

```snippet
check
```

## Điều cần mang theo

- Phân vùng bằng ngưỡng hợp với ảnh có vật đồng đều trên nền khác hẳn; lược đồ khi đó có hai đỉnh và ngưỡng nằm ở thung lũng.
- Độ lệch nội nhóm $\sigma_w^2 = \sigma_o^2 P_o + \sigma_b^2 P_b$ đo độ gọn của hai nhóm. Thử mọi $A$, lấy $A$ cho giá trị nhỏ nhất.
- $\sigma_w^2 + \sigma_B^2$ bằng phương sai của cả ảnh, nên cực tiểu $\sigma_w^2$ cũng là cực đại $\sigma_B^2 = P_o P_b (\mu_b - \mu_o)^2$.
- Nhiễu làm hai đỉnh chồng lên nhau; làm mượt trước khi tách giảm nhiễu đi nhiều lần.
- Ảnh nhị phân sau tách ngưỡng thường cần thêm hình thái học trước khi đếm hay đo.
