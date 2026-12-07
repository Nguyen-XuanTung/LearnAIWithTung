---
id: fnd-05
slug: derivatives-and-gradients
course: data-science
order: 6
title: Chuyên sâu: Đạo hàm, Gradient và Chain Rule
englishTitle: Optional Deep Dive: Derivatives & Gradients
difficulty: intermediate
estimatedMinutes: 13
prerequisites: [fnd-02]
tags: [calculus, gradient, chain-rule]
sources: [mml, d2l]
libraries: [numpy]
objectives:
  - Hiểu vector gradient chỉ hướng tăng nhanh nhất và cơ sở của quy tắc dây chuyền.
  - Kiểm chứng đạo hàm giải tích bằng sai phân hữu hạn khi cần debug custom loss.
playground: null
isSupplementary: true
---

<!-- tier:quick -->

## Hiểu nhanh

**Đây là gì?** Đạo hàm (cho hàm 1 biến) và gradient (vector gồm toàn bộ đạo hàm riêng bậc một của hàm nhiều biến) đo độ nhạy của hàm mất mát `L` khi tham số thay đổi.

**Dùng để làm gì?** Mô hình học máy thường khởi tạo ngẫu nhiên với rất nhiều trọng số nên không thể dò mò thủ công. Gradient chỉ ra cần tăng hay giảm từng trọng số bao nhiêu để sai số dự đoán giảm nhanh nhất.

**Bản chất hoạt động:** Vector gradient $\nabla_\theta L$ chỉ hướng làm `L` tăng nhanh nhất, nên bước ngược theo $-\nabla_\theta L$ sẽ kéo mất mát xuống. Với biểu thức lồng nhau, **quy tắc dây chuyền** tách đồ thị thành **lượt xuôi** (tính từ đầu vào tới `L`, lưu giá trị trung gian) rồi đi **lượt ngược** (nhân dần đạo hàm cục bộ về từng tham số).

![Sơ đồ minh họa đạo hàm, quy tắc dây chuyền và hướng gradient](/diagrams/fnd-05.svg)

**Quan sát hình:** Khối 1 vẽ parabol có độ dốc `0` tại đáy `x = 2` và độ dốc `f'(3) = 2`; khối 2 tách đồ thị 1 mẫu thành lượt xuôi xanh (`w, b -> y_hat -> L`) và lượt ngược đỏ nhân đạo hàm cục bộ (`grad_w = -2.0, grad_b = -1.0`); khối 3 đối chiếu `+grad L` hướng ra ngoài tăng loss với `-grad L` hướng thẳng vào cực tiểu.

**Công thức quan trọng nhất:** Trên batch `n` mẫu $X \in \mathbb{R}^{n \times d}$ với $\hat{y} = Xw + b\mathbf{1}_n$ và mất mát $L = \frac{1}{2n}\lVert \hat{y} - y \rVert_2^2$, gradient theo $w$ là:

$$
\nabla_w L = \frac{1}{n} X^\top (\hat{y} - y) \in \mathbb{R}^d
$$

Ở đây $\hat{y} - y$ là sai số dự đoán của từng mẫu, phép nhân $X^\top$ gom đóng góp sai số về đúng từng chiều trọng số $w$, và chia `n` khớp với trung bình toàn batch.

**Khi nào nên sử dụng?** Dù PyTorch hay JAX có vi phân tự động, bạn vẫn cần gradient giải tích khi viết thuật toán bằng NumPy hoặc tầng tùy biến; riêng sai phân trung tâm chỉ dùng để kiểm tra độ đúng khi lập trình, không dùng huấn luyện vì tốn `2d` lượt tính mỗi bước.

**Ví dụ đơn giản nhất:** Với một mẫu `x = 2.0, y = 5.0` và `w = 1.5, b = 1.0`, lượt xuôi cho `y_hat = 4.0`, sai số `y_hat - y = -1.0`, mất mát `L = 0.5`. Lượt ngược nhân sai số với `x` cho `grad_w = -2.0` và `grad_b = -1.0`, báo hiệu cần tăng `w` và `b` để giảm sai số.

## Tổng kết nhanh

- Gradient $\nabla_\theta L$ cùng kích thước với $\theta$ và chỉ hướng tăng nhanh nhất; bước theo $-\nabla_\theta L$ làm giảm mất mát.
- Quy tắc dây chuyền nhân đạo hàm cục bộ từ cuối đồ thị tính toán về từng tham số; với batch MSE, $\nabla_w L = \frac{1}{n}X^\top (\hat{y} - y)$.
- Sai phân trung tâm đạt độ chính xác bậc $O(h^2)$ dùng để kiểm chứng gradient giải tích trên kiểu `float64` khi debug custom loss.

<!-- tier:practice -->

## Cơ chế hoạt động

Quy trình tính và kiểm chứng gradient cho một mô hình bất kỳ trong NumPy diễn ra qua bốn bước nhất quán:

1. **Lượt xuôi (forward pass)**: Tính tuần tự các nút trung gian từ đầu vào đến hàm mất mát vô hướng `L`, lưu lại dự đoán `y_hat` và sai số dự đoán `e = y_hat - y`.
2. **Lượt ngược (backward pass)**: Áp dụng quy tắc dây chuyền từ cuối đồ thị về đầu, nhân đạo hàm truyền về từ nút sau với đạo hàm cục bộ tại nút hiện tại.
3. **Khớp chiều vector**: Đảm bảo mọi gradient có hình dạng khớp hoàn toàn với tham số tương ứng (`grad_w.shape == w.shape`).
4. **Kiểm tra gradient bằng số (gradient check)**: Đối chiếu công thức giải tích với xấp xỉ sai phân trung tâm trên tập nhỏ dùng kiểu `float64`; chỉ tin tưởng khi sai số tương đối dưới `1e-7`.

## Công thức cần nhớ

Để kiểm thử đạo hàm của hàm khả vi $f: \mathbb{R} \to \mathbb{R}$ tại `x` bằng số học, ta dùng **sai phân trung tâm** với bước nhiễu nhỏ $h \in [10^{-5}, 10^{-4}]$:

$$
f'(x) \approx \frac{f(x + h) - f(x - h)}{2h}
$$

Công thức giả định `f` trơn trong lân cận `[x - h, x + h]` và tính độ dốc tức thời đạt độ chính xác bậc $O(h^2)$.

Với hàm mất mát nhiều biến $L: \mathbb{R}^d \to \mathbb{R}$ nhận vector tham số $\theta \in \mathbb{R}^d$, **vector gradient** gom toàn bộ `d` đạo hàm riêng bậc một thành vector cùng kích thước với $\theta$:

$$
\nabla_\theta L(\theta) = \begin{bmatrix} \dfrac{\partial L}{\partial \theta_1} \\ \vdots \\ \dfrac{\partial L}{\partial \theta_d} \end{bmatrix} \in \mathbb{R}^d
$$

Nhờ cùng kích thước với $\theta$, ta thực hiện được phép cập nhật $\theta - \eta \nabla_\theta L(\theta)$ với tốc độ học $\eta > 0$. Trường hợp tầng tính toán trả về vector $f: \mathbb{R}^d \to \mathbb{R}^m$, tập đạo hàm riêng bậc một tạo thành **ma trận Jacobian** $J \in \mathbb{R}^{m \times d}$ với phần tử $J_{ij} = \frac{\partial f_i}{\partial x_j}$.

Trên một mẫu đơn lẻ `(x, y)` với dự đoán $\hat{y} = wx + b$ và mất mát $L = \frac{1}{2}(\hat{y} - y)^2$, quy tắc dây chuyền cho đạo hàm theo trọng số `w` và hệ số chặn `b` là:

$$
\frac{\partial L}{\partial w} = (\hat{y} - y) \cdot x, \qquad \frac{\partial L}{\partial b} = \hat{y} - y
$$

Hệ số `1/2` giúp triệt tiêu số `2` khi đạo hàm bình phương; cần phân biệt đại lượng `sai số dự đoán` $e = \hat{y} - y$ ngược dấu với `phần dư` thống kê $y - \hat{y}$. Mở rộng lên cả batch gồm `n >= 1` mẫu $X \in \mathbb{R}^{n \times d}$, mục tiêu $y \in \mathbb{R}^n$, dự đoán $\hat{y} = Xw + b\mathbf{1}_n$ và mất mát $L = \frac{1}{2n} \lVert \hat{y} - y \rVert_2^2$, gradient giải tích theo ma trận là:

$$
\nabla_w L = \frac{1}{n} X^\top (\hat{y} - y) \in \mathbb{R}^d, \qquad \frac{\partial L}{\partial b} = \frac{1}{n} \sum_{i=1}^{n} (\hat{y}_i - y_i) \in \mathbb{R}
$$

Phép nhân $X^\top e$ chuyển đổi ma trận `(d, n)` nhân vector `(n,)` về đúng chiều `(d,)` của `w`, và phép chia cho `n` đồng bộ với hệ số trung bình trong hàm mất mát.

## Ví dụ cụ thể

1. **Sai phân trung tâm**: Cho $f(x) = x^2 - 4x + 5$ tại `x = 3`. Đạo hàm giải tích là `f'(3) = 2(3) - 4 = 2.0`. Với `h = 1e-4`, ta có `(f(3.0001) - f(2.9999)) / 0.0002 = (2.00020001 - 1.99980001) / 0.0002 = 2.0`.
2. **Quy tắc dây chuyền 1 mẫu**: Với `x = 2.0, y = 5.0, w = 1.5, b = 1.0`, lượt xuôi cho `y_hat = 4.0`, `e = -1.0`, `L = 0.5`; lượt ngược cho `grad_w = -1.0 * 2.0 = -2.0` và `grad_b = -1.0`.
3. **Gradient theo batch**: Cho `X = [[1, 2], [2, 0]]`, `y = [5, 3]`, `w = [1, 1]`, `b = 0.0`. Dự đoán `y_hat = [3, 2]`, sai số dự đoán `e = [-2, -1]`, mất mát `L = (4 + 1) / 4 = 1.25`. Khi đó `grad_w = (1/2) * X.T @ e = [-2.0, -2.0]` và `grad_b = (-2 - 1)/2 = -1.5`.

## Code minh họa

Đoạn trích từ `examples/data-science/fnd-05.py` cài đặt gradient giải tích theo batch và hàm sai phân trung tâm 1 biến:

```python
def central_difference_scalar(fn, x: float, h: float = 1e-4) -> float:
    if h <= 0.0:
        raise ValueError("Bước sai phân h phải dương.")
    return (fn(x + h) - fn(x - h)) / (2.0 * h)

def mse_loss_and_grad(
    X: np.ndarray, y: np.ndarray, w: np.ndarray, b: float
) -> tuple[float, np.ndarray, float]:
    if X.ndim != 2 or X.shape[0] == 0 or y.shape != (X.shape[0],) or w.shape != (X.shape[1],):
        raise ValueError("Kích thước X, y hoặc w không hợp lệ.")
    n_samples = X.shape[0]
    pred_error = (X @ w + b) - y
    loss = float(0.5 * np.mean(pred_error ** 2))
    grad_w = (X.T @ pred_error) / n_samples
    grad_b = float(np.mean(pred_error))
    return loss, grad_w, grad_b
```

## Giải thích code mẫu theo khối

Code đầy đủ trong `examples/data-science/fnd-05.py` tổ chức thành ba khối chính:

1. **Khối `finite_diff` (`central_difference_scalar`):** Xấp xỉ đạo hàm hàm vô hướng bằng sai phân đối xứng hai phía `x + h` và `x - h`.
2. **Khối `chain_rule_single` (`single_sample_backward`):** Tách rõ pha forward (`y_hat`, `pred_error`, `loss`) và pha backward (`dloss_dy_hat`, `dloss_dw`, `dloss_db`) trên một mẫu.
3. **Khối `batch_grad_check` (`mse_loss_and_grad`, `numerical_gradient_vector`):** Tính gradient giải tích theo batch bằng `X.T @ pred_error / n_samples` rồi kiểm chứng từng tọa độ trên vector `theta` kiểu `float64`.

## Đọc kết quả thực tế

Khi chạy `examples/data-science/fnd-05.py` với `SEED = 42`, output thực tế thu được như sau:

1. **Đạo hàm vô hướng:** Tại `x = 3.0`, đạo hàm giải tích là `2.000000` và sai phân trung tâm là `2.000000`; tại cực tiểu `x = 2.0`, sai phân đạt `0.000000`.
2. **Quy tắc dây chuyền 1 mẫu:** Với `x = 2.0, y = 5.0, w = 1.5, b = 1.0`, lượt xuôi cho `y_hat = 4.00`, `pred_error = -1.00`, `loss = 0.50`; lượt ngược cho `grad_w = -2.00`, `grad_b = -1.00`.
3. **Gradient batch và kiểm chứng số:** Trên batch 2 mẫu, `Loss = 1.2500`, `grad_w` giải tích và số đều bằng `[-2.0, -2.0]`, `grad_b = -1.5000`, sai số tương đối chỉ `3.28e-12` (nhỏ hơn rất nhiều ngưỡng `1e-7`).
4. **Kiểm chứng hướng giảm mất mát:** Trên 20 mẫu ngẫu nhiên với `eta = 0.1`, một bước theo `-grad` kéo `Loss` từ `4.0860` xuống `3.1970`.

## Khi nào nên dùng và sai lầm thường gặp

Dù PyTorch hay JAX cung cấp vi phân tự động (autograd), nắm vững gradient giải tích và gradient check vẫn bắt buộc khi bạn viết tầng tùy biến, tối ưu mô hình nhẹ bằng NumPy hoặc gỡ lỗi mất mát không giảm. Lưu ý sai phân hữu hạn chỉ dùng để **kiểm tra** lúc phát triển chứ không dùng để **huấn luyện**, vì với `d` tham số nó cần đánh giá hàm `2d` lần cho mỗi bước.

- **Quên chia cho `n` trong gradient**: Hàm loss có `np.mean` nhưng thiếu `/ n_samples` ở `grad_w` sẽ phóng đại bước nhảy gấp `n` lần.
- **Nhầm `X @ pred_error` thay vì `X.T @ pred_error`**: Lỗi chiều kinh điển gây sai toán học hoàn toàn nếu `n == d`.
- **Chọn `h` quá nhỏ hoặc dùng `float32`**: Đặt `h = 1e-12` gây triệt tiêu chữ số có nghĩa; luôn dùng `float64` với `h` quanh `1e-5`.
- **Kiểm tra tại điểm gãy không khả vi**: Tại `x = 0` của `ReLU` hoặc `abs(x)`, sai phân trung tâm hai phía có thể lệch với đạo hàm một phía.

## AI Coding Practice

```text
Tôi muốn kiểm tra hàm tính loss và gradient giải tích cho custom loss Huber hoặc MSE trong NumPy.
Hãy viết hàm Python:
1. Nhận hàm vô hướng fn(theta) và vector theta (kiểu float64, khác rỗng).
2. Tính gradient số bằng sai phân trung tâm với bước h=1e-5, không làm biến đổi mảng theta gốc.
3. Tính sai số tương đối giữa grad_analytic và grad_numeric, trả về True nếu rel_error < 1e-7.
4. Thêm test minh họa cho thấy dùng float32 với h=1e-5 làm sai số tăng vọt so với float64.
```

**Checklist kiểm chứng code AI tạo ra trước khi tin tưởng:**
- [ ] AI có ép kiểu về `np.float64` và gọi `.copy()` khi nhiễu từng tọa độ không?
- [ ] AI có dùng sai phân trung tâm `(f(x+h) - f(x-h)) / (2*h)` thay vì sai phân tiến không?
- [ ] Công thức sai số tương đối có bảo vệ mẫu số bằng `max(..., 1e-12)` để tránh chia cho 0 khi gradient bằng 0 không?

<!-- tier:deep -->

## Kiến thức chuyên sâu (Tùy chọn): Chứng minh bậc sai số $O(h^2)$ và công thức kiểm tra gradient

Để thấy vì sao sai phân trung tâm chính xác vượt trội so với sai phân tiến, ta viết khai triển Taylor quanh điểm `x` cho hàm khả vi liên tục ba lần:

$$
f(x + h) = f(x) + h f'(x) + \frac{h^2}{2} f''(x) + \frac{h^3}{6} f'''(\xi_1), \qquad f(x - h) = f(x) - h f'(x) + \frac{h^2}{2} f''(x) - \frac{h^3}{6} f'''(\xi_2)
$$

Khi lấy $f(x + h) - f(x - h)$, các số hạng bậc chẵn gồm $f(x)$ và $\frac{h^2}{2}f''(x)$ triệt tiêu hoàn toàn, còn lại $2h f'(x) + O(h^3)$. Chia cả hai vế cho $2h$, ta thu được sai số cắt cụt chỉ còn bậc $O(h^2)$, nhỏ hơn nhiều so với $O(h)$ của sai phân tiến $\frac{f(x + h) - f(x)}{h}$.

Trong thực hành số học máy tính với `float64` (độ chính xác máy khoảng `2.2e-16`), bước `h` quá lớn làm sai số cắt cụt $O(h^2)$ tăng, còn `h` quá nhỏ (như `1e-12`) làm phép trừ `f(x + h) - f(x - h)` mất hết chữ số có nghĩa do sai số làm tròn chia cho `2h`. Chọn $h \in [10^{-5}, 10^{-4}]$ là điểm cân bằng tối ưu. Khi đối chiếu gradient giải tích $g_{\text{analytic}}$ và gradient số $g_{\text{num}}$ qua sai số tương đối:

$$
\text{rel\_error} = \frac{\lVert g_{\text{analytic}} - g_{\text{num}} \rVert_2}{\max(\lVert g_{\text{analytic}} \rVert_2 + \lVert g_{\text{num}} \rVert_2, 10^{-12})}
$$

trên hàm trơn với `float64`, giá trị dưới `1e-8` xác nhận công thức đạo hàm giải tích hoàn toàn chính xác.

## Tài liệu chính thức và tham khảo

- Marc Peter Deisenroth, A. Aldo Faisal, Cheng Soon Ong (`mml`), *Mathematics for Machine Learning*, Chương 5: Vector Calculus.
- Aston Zhang, Zachary C. Lipton, Mu Li, Alexander J. Smola (`d2l`), *Dive into Deep Learning*, Chương 2, Mục 2.4: Calculus và Mục 2.5: Automatic Differentiation.
- NumPy Developers (`numpy-docs`), *NumPy Reference*: Broadcasting, `np.linalg.norm`, phép nhân ma trận `@`.
