---
id: xla-12
title: Phân vùng ảnh
format: lecture
---

Muốn đếm đồng xu trong ảnh, đo diện tích một khối u hay đọc chữ trên tờ giấy, việc đầu tiên là trả lời cho từng điểm ảnh: **điểm này thuộc vật hay thuộc nền?** Chia ảnh thành những vùng, mỗi vùng mang một ý nghĩa, gọi là **phân vùng ảnh** (*image segmentation*, tr.194). Ảnh viễn thám chẳng hạn được chia thành vùng rừng, núi, đất nông nghiệp, đất đô thị.

```figure
cols: 2
/images/xla/fig/c6-sg-coins.png | Ảnh đồng xu
/images/xla/fig/c6-sg-coins-106.png | Tách ngưỡng tại A = 106
caption: Mỗi điểm sáng hơn ngưỡng thành trắng (vật), còn lại thành đen (nền). Ngưỡng 106 do máy chọn theo tiêu chí ở mục "Tiêu chí: hai nhóm càng gọn càng tốt".
```

Có trường hợp dễ: tách một lá cờ đỏ chỉ cần tách ngưỡng màu như trong bài [Xử lý ảnh màu: bù màu, tách ngưỡng, làm mịn](/#/lesson/xla-36). Có trường hợp rất khó: tách mạng lưới đường từ ảnh xám chụp từ trên cao, vì mặt đường có thể cùng độ sáng với mái nhà hay các khối bê tông (tr.194). Bài này đi theo giáo trình: trường hợp dễ nhất, vật đồng đều trên nền khác hẳn, nơi phân vùng chỉ là **chọn một ngưỡng $A$**. Phép tách ngưỡng đã gặp trong bài [Tăng tương phản và tách ngưỡng](/#/lesson/xla-02). Câu hỏi ở đây là chọn $A$ bằng bao nhiêu, và chọn tự động thế nào.

## Bốn giả thiết và lược đồ hai đỉnh

Để bài toán đơn giản, giáo trình giả sử vật cần tách (tr.194):

- có mức xám, màu hoặc kết cấu đồng nhất;
- có hình dạng đơn giản;
- có các điểm biên khác hẳn độ sáng của nền;
- có đường biên mượt, không răng cưa.

Khi đó [lược đồ xám](/#/lesson/xla-24) (*histogram*) có hai đỉnh, một của nền và một của vật, và ngưỡng tốt nằm ở **thung lũng** giữa hai đỉnh (tr.196).

Ảnh thử của bài: một đĩa tròn mức 160, bán kính 70, trên nền mức 90, cỡ 256 × 256, đĩa chiếm 23,46% ảnh. Không có nhiễu thì lược đồ chỉ có hai vạch ở 90 và 160, và mọi $A$ từ 90 đến 159 đều tách đúng tuyệt đối. Ta thêm nhiễu Gaussian với độ lệch chuẩn $\sigma = 10$, 25 và 40.

```figure
cols: 3
/images/xla/fig/c6-sg-disk-10.png | σ = 10
/images/xla/fig/c6-sg-disk-25.png | σ = 25
/images/xla/fig/c6-sg-disk-40.png | σ = 40
caption: Cùng một đĩa 160 trên nền 90, ba mức nhiễu.
```

```figure
/images/xla/fig/c6-sg-hists.png | Lược đồ xám của ba ảnh, chia cho số điểm ảnh
caption: Mỗi vạch nở thành một quả đồi. Với σ = 10 thung lũng ở khoảng 125 sâu tới 0; với σ = 25 đỉnh của đĩa chỉ còn là một bậc thấp bên phải đỉnh nền; với σ = 40 thung lũng biến mất. Hai vạch nhọn ở 0 và 255 của σ = 40 là các điểm bị cắt khi nhiễu đẩy ra ngoài khoảng 0 đến 255.
```

## Thử ba ngưỡng

Lấy ảnh $\sigma = 25$ và thử ba ngưỡng. Điểm sáng hơn $A$ là đĩa. Có hai loại sai: điểm đĩa bị xếp vào nền (sót) và điểm nền bị xếp vào đĩa (thừa).

```output
sót: điểm đĩa bị xếp vào nền
thừa: điểm nền bị xếp vào đĩa
A = 100: sót 135, thừa 17034
A = 118: sót 774, thừa 6547
A = 135: sót 2592, thừa 1813
nền: 0 đến 195
đĩa: 66 đến 255
```

```figure
cols: 2
/images/xla/fig/c6-sg-disk-25.png | Ảnh vào, σ = 25
/images/xla/fig/c6-sg-thr-100.png | A = 100
/images/xla/fig/c6-sg-thr-118.png | A = 118
/images/xla/fig/c6-sg-thr-135.png | A = 135
caption: Ngưỡng thấp thì nền lấm tấm trắng, ngưỡng cao thì đĩa lỗ chỗ đen. Không ngưỡng nào sạch hoàn toàn, vì mức xám của nền và của đĩa chồng lên nhau từ 66 đến 195.
```

Hạ ngưỡng thì bớt sót nhưng thêm thừa, nâng ngưỡng thì ngược lại. Giáo trình làm thí nghiệm tương tự với ba ngưỡng 150, 175 và 200 (Hình 6.13, tr.196-197) và thấy ngưỡng giữa tốt hơn hai ngưỡng kia, dù vẫn còn điểm xếp nhầm. Nhìn ảnh để chọn ngưỡng thì được với một ảnh, không được với một nghìn ảnh. Ta cần một tiêu chí tính được (tr.197).

## Tiêu chí: hai nhóm càng gọn càng tốt

Ý tưởng của giáo trình (tr.197): một ngưỡng tốt chia mức xám thành hai nhóm mà **mỗi nhóm đều gọn**, tức các điểm trong cùng một nhóm có mức xám gần nhau. Độ gọn đo bằng phương sai. Phương pháp này thường được gọi theo tên tác giả là phương pháp Otsu (1979).

Với ngưỡng $A$, nhóm tối gồm các mức $0, \dots, A$, nhóm sáng gồm $A+1, \dots, 255$. Gọi $P(i) = H(i)/N$ là tỷ lệ điểm ảnh có mức $i$ (6.37), với $H$ là lược đồ xám và $N$ là số điểm ảnh. Mỗi nhóm có ba con số:

- **tỷ trọng**, phần ảnh thuộc nhóm (6.35), (6.36):

$$
P_o(A) = \sum_{i=0}^{A} P(i)
$$

$$
P_b(A) = \sum_{i=A+1}^{255} P(i)
$$

- **trung bình** của nhóm (6.38), (6.40), ví dụ $\mu_o(A) = \sum_{i=0}^{A} i\,P(i) / P_o(A)$;
- **phương sai** của nhóm (6.39), (6.41), ví dụ $\sigma_o^2(A) = \sum_{i=0}^{A} (i - \mu_o)^2 P(i) / P_o(A)$.

**Độ lệch nội nhóm** (*within-group variance*) là trung bình của hai phương sai, mỗi nhóm nặng theo tỷ trọng của nó (6.42):

$$
\sigma_w^2(A) = \sigma_o^2(A)\,P_o(A) + \sigma_b^2(A)\,P_b(A)
$$

Thử mọi $A$ và lấy $A$ cho $\sigma_w^2$ nhỏ nhất. Với 256 mức xám chỉ cần so 256 giá trị (tr.197-198).

## Tính tay trên lược đồ 8 mức

Một ảnh 6 × 6 với 8 mức xám có lược đồ:

```output
H(i): [3, 7, 5, 1, 2, 6, 8, 4]  N = 36
```

```figure
/images/xla/fig/c6-sg-hand.png | Lược đồ 8 mức, chia tại A = 3
caption: Hai đỉnh ở mức 1 và mức 6, thung lũng ở mức 3. Cột xanh là nhóm tối, cột cam là nhóm sáng.
```

Tính $\sigma_w^2$ tại $A = 3$:

**Nhóm tối** (mức 0 đến 3) có $3 + 7 + 5 + 1 = 16$ điểm, $P_o = 16/36 \approx 0{,}4444$.
Trung bình $\mu_o = (0 \cdot 3 + 1 \cdot 7 + 2 \cdot 5 + 3 \cdot 1)/16 = 20/16 = 1{,}25$.
Phương sai $\sigma_o^2 = (3 \cdot 1{,}5625 + 7 \cdot 0{,}0625 + 5 \cdot 0{,}5625 + 1 \cdot 3{,}0625)/16 = 11/16 = 0{,}6875$.

**Nhóm sáng** (mức 4 đến 7) có $2 + 6 + 8 + 4 = 20$ điểm, $P_b \approx 0{,}5556$.
Trung bình $\mu_b = (8 + 30 + 48 + 28)/20 = 5{,}7$.
Phương sai $\sigma_b^2 = (2 \cdot 2{,}89 + 6 \cdot 0{,}49 + 8 \cdot 0{,}09 + 4 \cdot 1{,}69)/20 = 16{,}2/20 = 0{,}81$.

Ghép lại: $\sigma_w^2(3) = 0{,}6875 \cdot 0{,}4444 + 0{,}81 \cdot 0{,}5556 \approx 0{,}3056 + 0{,}45 = 0{,}7556$.

Làm như vậy cho mọi $A$ (cột w):

```output
w = sigma_w^2, B = sigma_B^2
A  P_o     w       B       w + B
0  0.0833  4.3855  1.2595  5.6451
1  0.2778  2.1321  3.5130  5.6451
2  0.4167  0.8577  4.7874  5.6451
3  0.4444  0.7556  4.8895  5.6451
4  0.5000  0.9506  4.6944  5.6451
5  0.6667  2.2361  3.4090  5.6451
6  0.8889  4.3021  1.3430  5.6451
```

$\sigma_w^2$ nhỏ nhất ở $A = 3$, đúng chỗ thung lũng mà mắt đã thấy. Đặt ngưỡng lệch sang bên nào thì một nhóm phải nhận thêm những điểm của đỉnh bên kia, và nhóm đó phình ra.

> [!deep] Đào sâu: một mẹo tính nhanh
> Cột B trong bảng là **độ lệch giữa hai nhóm** (*between-group variance*):
>
> $$
> \sigma_B^2(A) = P_o P_b\,(\mu_b - \mu_o)^2
> $$
>
> Cột cuối cho thấy $\sigma_w^2 + \sigma_B^2$ luôn bằng 5,6451, chính là phương sai của cả ảnh, không phụ thuộc $A$. Đây là một đẳng thức của thống kê: phương sai toàn phần bằng phần trong nhóm cộng phần giữa các nhóm. Vì tổng không đổi, làm nhỏ $\sigma_w^2$ cũng là làm lớn $\sigma_B^2$. Công thức $\sigma_B^2$ chỉ cần tỷ trọng và trung bình, không phải tính lại phương sai, nên các chương trình thường dùng nó. Hai cách cho cùng một $A$.

```snippet
hand
```

> [!book] Đối chiếu giáo trình
> Vài chỗ ở tr.194-197 cần đọc cẩn thận.
>
> 1. Công thức (6.39) in tổng từ $A+1$ đến 255 và chia cho $P_b(A)$, nhưng phương sai của nhóm tối phải lấy tổng từ 0 đến $A$ và chia cho $P_o(A)$, giống (6.35) và (6.38). Bài này dùng cách sau.
> 2. Tr.197 gọi nhóm $0, \dots, A$ là "đối tượng", trong khi ở ảnh thử đối tượng là hình tròn **sáng hơn** nền. Tên gọi không ảnh hưởng tới $\sigma_w^2$ vì công thức đối xứng giữa hai nhóm.
> 3. Tr.196 nói đối tượng là các điểm trong $[A, B]$ với $B = 255$, tức gồm cả mức $A$, còn (6.35) xếp mức $A$ vào nhóm kia. Bài này theo (6.35): nhóm sáng là các điểm lớn hơn $A$.
> 4. Tr.196 dẫn "phần 4.2.3" cho phép tách ngưỡng độ sáng, nhưng mục 4.2.3 là khôi phục ảnh nhiễu; tách ngưỡng nằm ở mục 4.1.3, tr.109. Tương tự, tr.194 dẫn "phần 5.4.3" cho tách ngưỡng màu, mục này không có; tách ngưỡng màu ở tr.167.
> 5. Hình 6.12 ghi nhiễu "σ = 0,003" và "σ = 0,01", tr.196 gọi là độ lệch. Nếu là độ lệch chuẩn trên thang 0 đến 1 thì chưa tới 1 mức xám trên 255, trong khi lược đồ trong hình nở rộng hàng chục mức. Nếu là phương sai thì độ lệch chuẩn khoảng 14 và 26 mức, hợp với hình hơn. Sách không nói rõ; hãy hỏi giảng viên.

## Tiêu chí chọn gì trên ảnh đĩa

Áp tiêu chí lên ba ảnh đĩa, và để so sánh, tìm thêm ngưỡng $A^*$ cho ít điểm sai nhất. Tìm được $A^*$ chỉ vì ta biết trước hình đĩa thật; với ảnh thật thì không biết.

```output
A: theo sigma_w^2; A*: ít sai nhất
sigma  A       sai  A*      sai
10     124   0.03%  126   0.02%
25     118  11.17%  135   6.72%
40     112  25.06%  154  14.68%
```

```figure
cols: 2
/images/xla/fig/c6-sg-w.png | Độ lệch nội nhóm theo A, ảnh σ = 25
/images/xla/fig/c6-sg-err.png | Phần trăm điểm xếp sai theo A, cùng ảnh
caption: Đáy của đường độ lệch nội nhóm ở A = 118 (nét đứt), còn đáy của đường sai số ở A = 135 (nét chấm).
```

Với nhiễu nhỏ, tiêu chí cho $A = 124$, gần giữa 90 và 160, gần như không sai điểm nào. Với nhiễu lớn hơn, tiêu chí chọn một ngưỡng **lệch về phía nền**: 118 rồi 112, trong khi ngưỡng ít sai nhất lại lệch về phía đĩa.

Lý do: tiêu chí không đếm điểm sai, nó chỉ đo độ gọn. Tách hai số hạng của (6.42) tại hai ngưỡng:

```output
hai số hạng của sigma_w^2:
  A = 118: tối 285.5, sáng 194.3
  A = 135: tối 439.7, sáng 91.0
```

Hạ ngưỡng từ 135 xuống 118 chuyển phần đuôi sáng của nền sang nhóm sáng. Nhóm tối gọn hẳn đi (439,7 xuống 285,5), vì nhóm này là nền, chiếm phần lớn ảnh. Nhóm sáng phình ra (91,0 lên 194,3), nhưng ít hơn. Tổng nhỏ đi, nên tiêu chí thích 118 hơn, dù 118 xếp sai nhiều điểm hơn.

Giáo trình cũng cho một ví dụ như vậy: với ảnh ít nhiễu, đáy của độ đo nội nhóm ở khoảng 160 (Hình 6.14, tr.198), lệch từ điểm giữa 175 của hai mức 150 và 200 về phía nền 150.

```snippet
three
```

## Nhiễu làm hỏng phân vùng, làm mượt cứu lại

Khi nhiễu lớn, hai quả đồi trên lược đồ chồng lên nhau và không ngưỡng nào tách được chúng: một điểm nền bị nhiễu đẩy lên 140 và một điểm đĩa bị kéo xuống 140 có cùng mức xám. Giáo trình cho thấy điều này ở Hình 6.15, tr.198: cùng ngưỡng 160, ảnh nhiều nhiễu cho vùng lốm đốm hơn hẳn.

Một ngưỡng chỉ nhìn từng điểm riêng lẻ. Nhưng điểm của đĩa nằm cạnh những điểm của đĩa. Lấy trung bình 5 × 5 trước khi tách, như trong bài [Làm mượt: lọc trung bình và lọc Gaussian](/#/lesson/xla-26), là cho mỗi điểm hỏi ý kiến 24 láng giềng:

```output
làm mượt 5 x 5 rồi mới tách:
sigma  A       sai
10     124   0.05%
25     124   0.14%
40     124   0.24%
```

```figure
cols: 3
/images/xla/fig/c6-sg-raw-40.png | Tách thẳng, σ = 40
/images/xla/fig/c6-sg-smooth-40.png | Sau trung bình 5 × 5
/images/xla/fig/c6-sg-smooth-thr-40.png | Tách ảnh đã làm mượt
caption: Với σ = 40, tách thẳng sai 25,06% số điểm; làm mượt trước rồi mới tách chỉ còn sai 0,24%, nằm sát biên đĩa.
```

Lý do nằm ở một con số: trung bình của 25 giá trị nhiễu độc lập có độ lệch chuẩn nhỏ đi $\sqrt{25} = 5$ lần. Với $\sigma = 40$, nhiễu còn khoảng 8, trong khi hai đỉnh cách nhau 70. Hai quả đồi tách hẳn ra, thung lũng xuất hiện trở lại, và tiêu chí lại chọn 124. Phần sai còn lại nằm sát biên đĩa, nơi cửa sổ trung bình trộn cả đĩa lẫn nền.

```snippet
disk
```

## Ảnh thật: đồng xu

Ảnh đồng xu 320 × 252 có 24 đồng xu sáng trên nền tối:

```output
A tốt nhất = 106
sigma_w^2 = 667.07
điểm sáng hơn A: 39.55%
số vùng sáng liên thông 4 phía:
  A = 80: 194 vùng
  A = 106: 103 vùng
  A = 140: 243 vùng
```

```figure
cols: 3
/images/xla/fig/c6-sg-coins-80.png | A = 80
/images/xla/fig/c6-sg-coins-106.png | A = 106
/images/xla/fig/c6-sg-coins-140.png | A = 140
caption: Ngưỡng thấp để nền sáng ở mép trên tràn vào hàng xu đầu; ngưỡng cao làm đồng xu nào cũng vỡ vụn.
```

Ngưỡng 106 tách đồng xu khỏi nền khá tốt bằng mắt, nhưng đếm vùng sáng ra 103 chứ không phải 24. Phần thừa gồm một dải nền sáng ở mép trên của ảnh, những đốm sáng lẻ và những mảnh vỡ của các đồng xu có hoa văn tối ở hàng dưới. Hạ ngưỡng xuống 80 thì phần nền sáng phía trên tràn vào nối liền với hàng xu đầu tiên, nâng lên 140 thì đồng xu nào cũng vỡ vụn.

Ảnh này không thỏa giả thiết thứ nhất của sách: nền ở mép trên sáng hơn phần còn lại, và mặt đồng xu có hoa văn tối. Phân vùng bằng ngưỡng chỉ là bước đầu; muốn đếm cho đúng, phải dọn ảnh nhị phân bằng các phép mở và đóng trong bài [Opening và closing](/#/lesson/xla-05), nơi chính ảnh này còn lại 25 vùng.

```snippet
coins
```

## Thử chọn ngưỡng

Kéo $A$ và nhìn hai biểu đồ: lược đồ xám ở trên, độ lệch nội nhóm ở dưới. Vài thứ nên thử:

- Đĩa thử với $\sigma = 10$: lược đồ có hai đỉnh tách rời, đường $\sigma_w^2$ có một đáy rộng và phẳng giữa hai đỉnh. Kéo $A$ trong khoảng đó, kết quả gần như không đổi.
- $\sigma = 40$: thung lũng biến mất. Bấm nút chọn $A$ rồi bật làm mượt và bấm lại.
- Đồng xu: tìm một $A$ cho ít vùng sáng nhất, rồi so với ngưỡng mà tiêu chí chọn. Sau đó bật làm mượt, bấm chọn $A$ và đếm lại: các mảnh vụn bớt đi nhiều, nhưng dải nền sáng ở mép trên vẫn còn.

```sim
threshold-seg image=disk
```

## Tự kiểm tra

Các đáp án được kiểm tra bằng file ví dụ của bài (snippet `check`).

**Câu 1.** Một ảnh 8 mức có lược đồ $H = [4, 6, 2, 0, 1, 3, 6, 2]$. Tính $\sigma_w^2$ tại $A = 2$ và $A = 3$. Ngưỡng nào tốt nhất?

> [!hint] Gợi ý
> $N = 24$. Tại $A = 2$, nhóm tối là các mức 0, 1, 2. Để ý mức 3 không có điểm nào.

> [!solution] Lời giải
> Tại $A = 2$: nhóm tối có 12 điểm, $P_o = 0{,}5$, $\mu_o = (6 + 4)/12 \approx 0{,}8333$, $\sigma_o^2 = 5{,}6667/12 \approx 0{,}4722$. Nhóm sáng có 12 điểm, $\mu_b = (4 + 15 + 36 + 14)/12 = 5{,}75$, $\sigma_b^2 = 8{,}25/12 = 0{,}6875$. Vậy $\sigma_w^2 = 0{,}5 \cdot 0{,}4722 + 0{,}5 \cdot 0{,}6875 \approx 0{,}5799$.
>
> Tại $A = 3$: mức 3 không có điểm nào, nên hai nhóm giống hệt như tại $A = 2$ và $\sigma_w^2$ cũng bằng 0,5799. Các $A$ từ 0 đến 6:
>
> ```output
> Bài 1: sigma_w^2 theo A
>   4.4562 1.4482 0.5799 0.5799
>   0.8263 2.2474 5.3731
> Bài 1: A tốt nhất = 2
> ```
>
> Hai ngưỡng 2 và 3 hòa nhau và cho cùng một ảnh nhị phân. Chương trình lấy giá trị đầu tiên, $A = 2$.

**Câu 2.** Vì sao không thử $A = 255$ với ảnh 8 bit?

> [!hint] Gợi ý
> Nhóm sáng gồm các mức từ $A + 1$ đến 255.

> [!solution] Lời giải
> Khi $A = 255$, nhóm sáng rỗng, $P_b = 0$ và $\mu_b$ là phép chia cho 0. Về ý nghĩa, mọi điểm đều thành nền, không còn gì để phân vùng. Tương tự, nếu ảnh không có điểm nào ở các mức $0, \dots, A$ thì nhóm tối rỗng, $A$ đó cũng bỏ qua.

**Câu 3.** Đĩa thử có nhiễu $\sigma = 40$. Sau khi lấy trung bình 5 × 5, độ lệch chuẩn của nhiễu ở vùng nền còn bao nhiêu? Vì sao điều đó giúp tách ngưỡng?

> [!hint] Gợi ý
> Trung bình của $n$ số ngẫu nhiên độc lập cùng độ lệch chuẩn $\sigma$ có độ lệch chuẩn $\sigma/\sqrt{n}$.

> [!solution] Lời giải
> $\sigma/\sqrt{25} = 40/5 = 8$. Đo trên ảnh:
>
> ```output
> Bài 3: độ lệch chuẩn nhiễu trên nền
>   trước: 40.08
>   sau trung bình 5 x 5: 8.03
> ```
>
> Hai đỉnh 90 và 160 cách nhau 70, gần chín lần độ lệch chuẩn mới, nên hai quả đồi trên lược đồ gần như không còn chồng lên nhau và ngưỡng ở giữa tách đúng hầu hết các điểm.

```snippet
check
```

**Câu 4** (hỏi miệng). Trên ảnh đĩa $\sigma = 25$, tiêu chí độ lệch nội nhóm chọn 118, nhưng ngưỡng 135 ít sai hơn. Vậy tiêu chí có sai không?

> [!solution] Lời giải
> Không sai, nó tối ưu một thứ khác. Tiêu chí làm hai nhóm gọn nhất, không đếm điểm sai; nó cũng không cần biết đâu là đĩa thật, nên dùng được cho ảnh thật. Trong ví dụ này hai nhóm chồng lên nhau và nền lớn hơn đĩa nhiều, nên cắt bớt đuôi của nền làm tổng (6.42) giảm nhiều hơn, và ngưỡng bị kéo về phía nền. Muốn ít điểm sai hơn thì giảm chồng lấn trước, chẳng hạn bằng làm mượt.

**Câu 5** (hỏi miệng). Ảnh đồng xu không thỏa giả thiết nào trong bốn giả thiết ở tr.194, và hậu quả là gì?

> [!solution] Lời giải
> Vật không đồng nhất: mặt đồng xu có hoa văn tối, nên tách ngưỡng làm đồng xu vỡ thành nhiều mảnh. Nền cũng không đồng nhất: mép trên sáng hơn, nên với ngưỡng thấp nền dính vào hàng xu đầu. Kết quả là đếm ra 103 vùng thay vì 24.

> [!sources]
> - Lê Thanh Hà, Giáo trình Xử lý ảnh: mục 6.2, tr.194-198; công thức (6.35)-(6.42); Hình 6.12-6.15.
> - N. Otsu (1979), A threshold selection method from gray-level histograms, IEEE Transactions on Systems, Man, and Cybernetics 9(1).
> - SciPy, `scipy.ndimage.label`, `scipy.ndimage.correlate`.
> - Ảnh đồng xu từ bộ dữ liệu scikit-image, nguồn và giấy phép ghi trong `public/images/xla/samples/LICENSES.md`. Ảnh đĩa do chúng tôi tạo bằng mã.
