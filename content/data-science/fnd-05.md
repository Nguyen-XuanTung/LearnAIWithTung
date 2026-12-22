---
id: fnd-05
title: "Chuyên sâu: Đạo hàm, Gradient và Chain Rule"
format: lecture
---

Mô hình dự đoán $\hat y = w x + b$ với $w = 1{,}5$, $b = 1$. Mẫu $x = 2$, $y = 5$: dự đoán 4, mất mát $L = (\hat y - y)^2/2 = 0{,}5$.

Nên tăng hay giảm $w$, và tăng bao nhiêu? Đạo hàm trả lời: $\partial L / \partial w = -2$. Âm nghĩa là tăng $w$ thì mất mát giảm. Đi một bước 0,1 ngược dấu đạo hàm: $w = 1{,}5 + 0{,}1 \cdot 2 = 1{,}7$, dự đoán 4,4, mất mát còn 0,18.

```figure
/images/fig/ds/cal-slope.png | Mất mát của mẫu đó theo w, giữ b = 1. Nét đứt là tiếp tuyến tại w = 1,5, độ dốc −2. Ô vuông là sau một bước; đáy ở w = 2, độ dốc 0.
```

Huấn luyện mô hình là lặp lại câu hỏi đó cho mọi tham số. Bài này gồm ba ý: đạo hàm là độ dốc cục bộ, quy tắc dây chuyền (chain rule) để tính nó qua nhiều bước, và gradient khi có nhiều tham số.

## Đạo hàm là độ dốc cục bộ

Đạo hàm cho biết hàm đổi bao nhiêu khi đầu vào nhích một chút. Có thể xấp xỉ nó bằng **sai phân trung tâm**:

$$
f'(x) \approx \frac{f(x + h) - f(x - h)}{2h}
$$

Với $f(x) = x^2 - 4x + 5$ tại $x = 3$, $h = 0{,}1$: $f(3{,}1) = 2{,}21$, $f(2{,}9) = 1{,}81$, nên $f'(3) \approx 0{,}4/0{,}2 = 2$. Công thức $f'(x) = 2x - 4$ cũng cho 2. Tại $x = 2$, đạo hàm bằng 0: đó là đáy.

## Quy tắc dây chuyền

Mất mát không phụ thuộc trực tiếp vào $w$ mà qua các bước trung gian:

```pipeline
w, b, x | 1,5; 1; 2
ŷ = wx + b | 4
e = ŷ − y | −1
*L = e²/2 | 0,5
caption: Lượt xuôi (forward pass): tính và lưu từng giá trị trung gian.
```

Lượt ngược (backward pass) nhân các đạo hàm cục bộ từ cuối về đầu:

$$
\frac{\partial L}{\partial w} = \frac{\partial L}{\partial e} \cdot \frac{\partial e}{\partial \hat y} \cdot \frac{\partial \hat y}{\partial w}
$$

Ba thừa số là $e$, $1$ và $x$, nên $\partial L / \partial w = (-1)(1)(2) = -2$. Tương tự $\partial L / \partial b = e \cdot 1 \cdot 1 = -1$. Mạng nơ-ron hàng triệu tham số cũng làm đúng như vậy, chỉ là đồ thị dài hơn; đó là lan truyền ngược (backpropagation).

## Gradient: nhiều tham số cùng lúc

Với nhiều tham số, gom các đạo hàm riêng thành một vector, gọi là **gradient** $\nabla L$. Nó chỉ hướng mất mát tăng nhanh nhất; đi ngược nó thì giảm nhanh nhất, ít nhất là trong một vùng nhỏ.

Lấy hai mẫu $x = (1;\ 2)$, $y = 5$ và $x = (2;\ 0)$, $y = 3$, mất mát là trung bình bình phương sai số chia đôi. Tại $w = (1;\ 1)$: dự đoán $(3;\ 2)$, sai số $e = (-2;\ -1)$, mất mát 1,25.

$$
\nabla_w L = \frac{1}{n} X^\top e
$$

Thành phần đầu: $\big(1 \cdot (-2) + 2 \cdot (-1)\big)/2 = -2$. Thành phần hai: $\big(2 \cdot (-2) + 0 \cdot (-1)\big)/2 = -2$. Vậy $\nabla_w L = (-2;\ -2)$.

```figure
/images/fig/ds/cal-grad.png | Đường đồng mức của mất mát theo hai trọng số. Mũi tên là hướng ngược gradient tại (1; 1), vuông góc với đường đồng mức; cực tiểu ở (1,5; 1,75).
```

Mũi tên không chĩa thẳng vào cực tiểu. Gradient chỉ biết độ dốc tại chỗ đang đứng, nên cần nhiều bước nhỏ; bài [Chuyên sâu: Tối ưu hóa và Gradient Descent](/#/lesson/fnd-07) đi tiếp từ đây.

**Kiểm tra gradient bằng số.** Gradient viết tay dễ sai. Tính lại từng tọa độ bằng sai phân trung tâm rồi so: trong ví dụ hai cách khớp nhau tới sai số tương đối cỡ $10^{-12}$. Nếu quên chia cho $n$, gradient tay thành $(-4;\ -4)$ và sai số tương đối nhảy lên 1/3.

## Khi nào dùng

- Hỏi "tăng tham số này thì mất mát đổi ra sao": đạo hàm riêng.
- Hàm ghép nhiều bước: lượt xuôi lưu giá trị, lượt ngược nhân đạo hàm cục bộ.
- Tự viết hàm mất mát hay lớp mới: kiểm tra gradient bằng sai phân trung tâm, dùng `float64`.

## Tự kiểm tra

**1.** Với $f(x) = x^3$ tại $x = 2$, tính sai phân trung tâm với $h = 0{,}1$ và so với đạo hàm đúng.

> [!solution] Lời giải
> $(2{,}1^3 - 1{,}9^3)/0{,}2 = (9{,}261 - 6{,}859)/0{,}2 = 12{,}01$. Đạo hàm đúng $3x^2 = 12$. Sai 0,01, tức đúng bằng $h^2$.

**2.** Mẫu $x = 3$, $y = 4$, mô hình $w = 1$, $b = 0$, mất mát $(\hat y - y)^2/2$. Tính $\partial L/\partial w$ và $\partial L/\partial b$.

> [!solution] Lời giải
> $\hat y = 3$, $e = -1$, $L = 0{,}5$. $\partial L/\partial w = e \cdot x = -3$, $\partial L/\partial b = e = -1$. Cả hai âm: tăng $w$ và $b$ đều làm mất mát giảm, $w$ mạnh hơn vì $x = 3$.

**3.** Ở hình đường đồng mức, vì sao một bước ngược gradient từ (1; 1) không tới thẳng cực tiểu (1,5; 1,75)?

> [!solution] Lời giải
> Ngược gradient là hướng dốc xuống nhanh nhất ngay tại điểm đó, vuông góc với đường đồng mức qua điểm đó. Đường đồng mức là elip dẹt và xiên, nên hướng dốc nhất không trùng hướng tới tâm. Đi một bước nhỏ, tính lại gradient, lặp lại.

## Thực hành với code

Sai phân trung tâm cho hàm một biến:

```snippet
finite_diff
```

```output
Tại x = 3.0: đạo hàm giải tích = 2.000000, sai phân = 2.000000
Tại cực tiểu x = 2.0: sai phân = 0.000000
```

Lượt xuôi và lượt ngược cho một mẫu:

```snippet
chain_rule_single
```

```output
y_hat = 4.00, pred_error = -1.00, loss = 0.50
grad_w = -2.00, grad_b = -1.00
```

Gradient theo lô và kiểm tra bằng số:

```snippet
batch_grad_check
```

```output
Loss = 1.2500
grad_w giải tích: [-2.0, -2.0]
grad_w bằng số  : [-2.0, -2.0]
grad_b giải tích: -1.5000
```

File còn đi một bước ngược gradient trên 20 mẫu ngẫu nhiên:

```output
Loss trước khi bước theo -grad: 4.0860
Loss sau 1 bước (eta = 0.1): 3.1970
```

> [!deep] Đào sâu: vì sao sai phân trung tâm
> Sai phân một phía $(f(x + h) - f(x))/h$ sai cỡ $h$: với $f$ ở trên tại $x = 3$, $h = 0{,}1$, nó cho $(2{,}21 - 2)/0{,}1 = 2{,}1$. Sai phân trung tâm sai cỡ $h^2$, và đúng tuyệt đối với hàm bậc hai.
>
> Đừng chọn $h$ quá nhỏ: hai giá trị $f$ gần bằng nhau, trừ nhau mất chữ số có nghĩa. Với `float64`, $h$ cỡ $10^{-5}$ thường là cân bằng tốt; với `float32` sai số làm tròn lớn hơn nhiều.

> [!deep] Đào sâu: từ đạo hàm tới Jacobian
> Hàm nhận $d$ số và trả $m$ số có $m \times d$ đạo hàm riêng, xếp thành ma trận Jacobian. Quy tắc dây chuyền cho hàm vector là nhân các Jacobian.
>
> Lan truyền ngược không lập các ma trận ấy ra. Vì mất mát là một số, nó chỉ nhân một vector hàng với từng Jacobian từ cuối về đầu, rẻ hơn nhiều.

> [!sources]
> - Deisenroth, Faisal, Ong, [Mathematics for Machine Learning](https://mml-book.github.io/), 2020, chương 5 (giải tích vector, gradient, lan truyền ngược).
> - Zhang, Lipton, Li, Smola, [Dive into Deep Learning](https://d2l.ai/), mục Calculus và Automatic Differentiation trong chương Preliminaries.
