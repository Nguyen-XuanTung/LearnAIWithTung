---
id: fnd-07
title: "Chuyên sâu: Tối ưu hóa và Gradient Descent"
format: lecture
---

Tìm đáy của $L(w) = (w - 3)^2 + 1$, xuất phát từ $w = 8$, bằng cách lặp lại một quy tắc: bước ngược đạo hàm, nhân với tốc độ học (learning rate) $\eta$.

$$
w \leftarrow w - \eta\, L'(w)
$$

Với $\eta = 0{,}02$, sau 5 bước $w$ mới tới 7,08. Với $\eta = 0{,}5$, một bước là tới đáy. Với $\eta = 1{,}1$, $w$ nhảy qua lại ngày càng xa: sau 5 bước là $-9{,}44$.

```figure
/images/fig/ds/opt-lr.png | Giá trị w qua 5 bước gradient descent với bốn tốc độ học, cùng xuất phát từ w = 8. Đường ngang là đáy w = 3.
```

Bài này giải thích vì sao cùng một quy tắc lại cho bốn kết cục, và vì sao trong nhiều chiều, hướng dốc nhất quyết định tốc độ học được phép.

## Một hệ số giải thích tất cả

Đạo hàm là $L'(w) = 2(w - 3)$. Gọi $e = w - 3$ là khoảng cách tới đáy, mỗi bước biến $e$ thành:

$$
e \leftarrow (1 - 2\eta)\, e
$$

- $\eta = 0{,}2$: hệ số 0,6. $e$ đi 5; 3; 1,8; 1,08, tức $w$ đi 8; 6; 4,8; 4,08.
- $\eta = 0{,}02$: hệ số 0,96, mỗi bước chỉ bớt 4%.
- $\eta = 0{,}5$: hệ số 0, tới đáy ngay.
- $\eta = 1{,}1$: hệ số $-1{,}2$. Đổi dấu là nhảy qua đáy, trị tuyệt đối lớn hơn 1 là xa dần.

Hội tụ khi $\lvert 1 - 2\eta \rvert < 1$, tức $0 < \eta < 1$. Số 2 ở đây là độ cong (đạo hàm bậc hai) của $L$. Tổng quát với hàm bậc hai độ cong $\lambda$: cần $\eta < 2/\lambda$.

Thử kéo tốc độ học để thấy ranh giới giữa hội tụ, dao động và phân kỳ. Hình dưới dùng hàm $(x - 2)^2 + 1$, cùng độ cong 2, nên ranh giới vẫn là $\eta = 1$:

```playground
gradient-descent-1d2d
```

## Nhiều chiều: hướng dốc nhất ra luật

Xét $L(w) = \tfrac{1}{2}(w_1^2 + 9 w_2^2)$, xuất phát từ $(4;\ 2)$. Theo $w_1$ độ cong là 1, theo $w_2$ là 9. Mỗi tọa độ có hệ số riêng: $1 - \eta$ và $1 - 9\eta$.

```figure
/images/fig/ds/opt-zigzag.png | Đường đồng mức và 15 bước với hai tốc độ học. Ngôi sao là cực tiểu (0; 0).
```

Với $\eta = 0{,}1$: hệ số 0,9 và 0,1. $w_2$ gần như về 0 sau một bước, còn $w_1$ bò chậm: sau 15 bước vẫn ở 0,82.

Với $\eta = 0{,}2$: hệ số 0,8 và $-0{,}8$. $w_2$ đổi dấu mỗi bước, đường đi zig-zag, nhưng $w_1$ nhanh hơn: sau 15 bước mất mát là 0,032 so với 0,339.

Hướng dốc nhất (độ cong 9) đặt giới hạn $\eta < 2/9 \approx 0{,}22$; hướng thoải nhất (độ cong 1) vì thế đi chậm. Tỉ số hai độ cong, $\kappa = 9$, gọi là số điều kiện: càng lớn, gradient descent càng chậm.

Các độ cong ấy là trị riêng của **ma trận Hessian** (đạo hàm bậc hai). Tại điểm gradient bằng 0: mọi trị riêng dương là cực tiểu; có trị riêng âm và dương là **điểm yên ngựa** (saddle point), gradient bằng 0 mà không phải đáy.

## Khi nào dùng

- Hàm mất mát khả vi, quá nhiều tham số để giải trực tiếp: gradient descent.
- Mất mát tăng hoặc nhảy qua lại: giảm tốc độ học. Giảm đều nhưng quá chậm: tăng, hoặc chuẩn hóa đặc trưng để các hướng có độ cong gần nhau.
- Gradient bằng 0 chưa chắc là đáy: kiểm tra Hessian, hoặc xem mất mát quanh điểm đó.

## Tự kiểm tra

**1.** Với $L(w) = (w - 3)^2 + 1$, $w = 8$, $\eta = 0{,}25$, tính hai bước đầu.

> [!solution] Lời giải
> Hệ số $1 - 2 \cdot 0{,}25 = 0{,}5$. $e$ đi 5; 2,5; 1,25, nên $w$ đi 8; 5,5; 4,25. Mỗi bước bớt một nửa khoảng cách tới đáy.

**2.** Với $L(w) = \tfrac{1}{2}(w_1^2 + 9 w_2^2)$, chọn $\eta = 0{,}25$ thì sao?

> [!solution] Lời giải
> Hệ số theo $w_2$ là $1 - 9 \cdot 0{,}25 = -1{,}25$, trị tuyệt đối lớn hơn 1: $w_2$ dao động ngày càng xa, mất mát tăng vô hạn. Theo $w_1$ hệ số 0,75 vẫn ổn, nhưng một hướng phân kỳ là đủ hỏng. Phải chọn $\eta < 2/9$.

**3.** Tại một điểm gradient bằng 0, Hessian có trị riêng $-2$ và 2. Đó có phải cực tiểu không?

> [!solution] Lời giải
> Không. Theo một hướng hàm cong lên, theo hướng kia cong xuống: điểm yên ngựa. Nhích một chút theo hướng có trị riêng âm, mất mát giảm tiếp.

## Thực hành với code

Gradient descent một biến, in vài bước đầu rồi so bốn tốc độ học:

```snippet
gd_1d
```

```output
Bước 0: w = 8.0000, L(w) = 26.0000, L'(w) = 10.0000
Bước 1: w = 6.0000, L(w) = 10.0000, L'(w) = 6.0000
lr = 0.02: w_1 = 7.8000, L(w_1) = 24.0400, sau 5 bước -> w = 7.0769, L = 17.6208
lr = 1.1 : w_1 = -3.0000, L(w_1) = 37.0000, sau 5 bước -> w = -9.4416, L = 155.7934
```

Bản nhiều chiều:

```snippet
gd_nd
```

```output
Sau 15 bước (lr=0.1): w = [0.823565, 0.0], L(w) = 0.339129
Quỹ đạo zig-zag với lr=0.2 (4 bước): [[4.0, 2.0], [3.2, -1.6], [2.56, 1.28], [2.048, -1.024], [1.6384, 0.8192]]
```

Phân loại điểm dừng bằng trị riêng Hessian:

```snippet
hessian_check
```

```output
H_saddle: eigvals = [-2.0, 2.0] -> Điểm yên ngựa (saddle point)
```

File còn dùng gradient descent cho hồi quy tuyến tính trên 40 điểm sinh từ $y = 2{,}5x - 1$ cộng nhiễu:

```output
Loss ban đầu: 8.4235 -> Loss sau 80 bước: 0.0196
Tham số học được [w, b]: [2.4706, -0.9934]
```

> [!deep] Đào sâu: momentum và Adam
> Momentum cộng dồn gradient các bước trước: $v \leftarrow \beta v + \nabla L$, rồi $w \leftarrow w - \eta v$. Theo hướng zig-zag các gradient đổi dấu nên triệt tiêu nhau; theo hướng thoải chúng cùng dấu nên cộng dồn. Đi nhanh hơn trên hàm có số điều kiện lớn.
>
> Adam còn chia mỗi tọa độ cho độ lớn trung bình gần đây của gradient tọa độ đó, nên mỗi tham số có bước riêng. Bài [Optimizer, Learning Rate, Batch Size và Epoch](/#/lesson/dl-10) dùng chúng trong huấn luyện mạng.

> [!deep] Đào sâu: lồi và không lồi
> Hàm lồi có hình cái bát: mọi cực tiểu địa phương cũng là cực tiểu toàn cục, và gradient descent với tốc độ học vừa phải tới được đó. Mất mát của hồi quy tuyến tính là hàm lồi.
>
> Mất mát của mạng nơ-ron không lồi. Có nhiều điểm dừng, và trong không gian nhiều chiều, điểm yên ngựa phổ biến hơn cực tiểu địa phương: chỉ cần một trong rất nhiều trị riêng của Hessian âm.

> [!sources]
> - Deisenroth, Faisal, Ong, [Mathematics for Machine Learning](https://mml-book.github.io/), 2020, chương 7 (tối ưu liên tục).
> - Zhang, Lipton, Li, Smola, [Dive into Deep Learning](https://d2l.ai/), chương Optimization Algorithms (gradient descent, momentum, Adam).
