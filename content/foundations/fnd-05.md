---
id: fnd-05
slug: derivatives-and-gradients
course: foundations
order: 5
title: Đạo hàm và gradient
englishTitle: Derivatives and Gradients
difficulty: beginner
estimatedMinutes: 30
prerequisites: [fnd-04]
tags: [calculus, gradient, chain-rule]
sources: [mml, d2l]
---

## Mục tiêu bài học

Sau bài học này, bạn sẽ nắm được nền tảng giải tích vector cần thiết để hiểu cơ chế học của các mô hình Machine Learning và mạng neural:

1. Diễn giải đúng ý nghĩa hình học của đạo hàm vô hướng, đạo hàm riêng, vector gradient và ma trận Jacobian.
2. Áp dụng quy tắc dây chuyền trên đồ thị tính toán để tính gradient của hàm mất mát theo trọng số và hệ số chặn.
3. Viết biểu thức gradient dạng ma trận cho cả một batch dữ liệu thay vì lặp từng mẫu.
4. Cài đặt kiểm tra gradient bằng sai phân trung tâm để xác minh tính đúng đắn của công thức đạo hàm giải tích.

## Kiến thức cần biết

Bài học này kế thừa kiến thức đại số tuyến tính từ bài trước (`fnd-04`), bao gồm phép nhân ma trận, chuyển vị `.T`, chuẩn Euclidean $L_2$ và quy ước ma trận dữ liệu $X \in \mathbb{R}^{n \times d}$. Bạn cũng cần nhớ quy tắc lấy đạo hàm cơ bản của hàm lũy thừa và hàm hợp ở bậc trung học.

## Bài toán cần giải quyết

Trong phần lớn các mô hình học có giám sát, ta có một hàm mất mát $L(\theta)$ đo mức độ sai lệch giữa dự đoán của mô hình và nhãn thật trên tập huấn luyện. Khi mô hình mới khởi tạo, vector tham số $\theta$ chỉ mang giá trị ngẫu nhiên nên mất mát rất cao.

Với một mô hình nhỏ có vài trọng số hoặc một mạng neural có hàng triệu trọng số, câu hỏi trung tâm là: ta nên tăng hay giảm từng tham số thêm bao nhiêu để giá trị mất mát giảm nhanh nhất? Nếu thử mò ngẫu nhiên trong không gian hàng triệu chiều, thuật toán sẽ không bao giờ hội tụ. Giải tích vi phân, cụ thể là gradient và quy tắc dây chuyền, trả lời chính xác câu hỏi này chỉ trong một lượt tính xuôi và một lượt lan truyền ngược.

## Ý tưởng cốt lõi

Đạo hàm là thước đo độ nhạy: nếu đầu vào nhích lên một lượng cực nhỏ, đầu ra thay đổi nhanh cỡ nào và theo chiều tăng hay giảm. Với hàm một biến $f(x)$, đạo hàm tại một điểm chính là độ dốc tiếp tuyến của đồ thị tại điểm đó. Nếu độ dốc dương, tăng $x$ sẽ làm $f(x)$ tăng; nếu độ dốc âm, tăng $x$ sẽ làm $f(x)$ giảm; còn khi độ dốc bằng $0$, ta đang đứng ở điểm cực trị hoặc điểm yên ngựa.

Khi mở rộng từ một biến lên hàm mất mát nhiều biến $L(\theta)$ nhận vector tham số $\theta \in \mathbb{R}^d$, ta tính đạo hàm riêng theo từng tọa độ trong khi giữ cố định tất cả các tọa độ còn lại. Gom toàn bộ $d$ đạo hàm riêng này thành một vector cùng kích thước với $\theta$, ta thu được **gradient**, ký hiệu là $\nabla_\theta L(\theta)$. Một tính chất hình học then chốt của gradient là vector này luôn chỉ về **hướng tăng nhanh nhất** của hàm $L$. Do đó, muốn giảm mất mát, ta chỉ cần dịch chuyển tham số theo hướng ngược lại là $-\nabla_\theta L(\theta)$.

Trong mạng neural hoặc mô hình tuyến tính nhiều bước, đầu ra của hàm mất mát là kết quả của một chuỗi phép toán lồng nhau. **Quy tắc dây chuyền**, tiếng Anh là chain rule, cho phép tách đạo hàm phức tạp của cả chuỗi thành tích các đạo hàm cục bộ đơn giản tại từng nút trên đồ thị tính toán. Nhờ cơ chế này, mọi thư viện như PyTorch đều có thể tự động tính gradient cho kiến trúc bất kỳ thông qua lan truyền ngược.

## Công thức toán học

### 1. Đạo hàm vô hướng và sai phân hữu hạn

Cho hàm số thực khả vi $f: \mathbb{R} \to \mathbb{R}$. Đạo hàm bậc một tại điểm $x \in \mathbb{R}$ được định nghĩa bằng giới hạn:

$$
f'(x) = \frac{df}{dx} = \lim_{h \to 0} \frac{f(x + h) - f(x)}{h}
$$

Trong lập trình kiểm thử, ta không thể cho $h$ tiến hẳn về $0$ vì sai số dấu phẩy động, nên thường xấp xỉ đạo hàm bằng **sai phân trung tâm**:

$$
f'(x) \approx \frac{f(x + h) - f(x - h)}{2h}
$$

Trong đó:
- $x \in \mathbb{R}$ là điểm cần tính độ dốc.
- $h > 0$ là bước nhiễu nhỏ (thường chọn $h \in [10^{-5}, 10^{-4}]$ cho kiểu `float64`).
- Đầu ra $f'(x) \in \mathbb{R}$ là độ dốc tức thời của $f$ tại $x$. Sai phân trung tâm đánh giá đối xứng hai phía nên triệt tiêu được sai số bậc một trong khai triển Taylor, đạt độ chính xác bậc $O(h^2)$ thay vì $O(h)$ như sai phân tiến. Công thức giả định $f$ trơn và khả vi trong lân cận $[x - h, x + h]$.

### 2. Đạo hàm riêng, gradient và ma trận Jacobian

Cho hàm vô hướng nhiều biến $L: \mathbb{R}^d \to \mathbb{R}$ nhận vector tham số $\theta = [\theta_1, \theta_2, \dots, \theta_d]^\top \in \mathbb{R}^d$. Đạo hàm riêng theo thành phần $\theta_j$ giữ cố định mọi $\theta_k$ với $k \ne j$, và **vector gradient** được định nghĩa là:

$$
\nabla_\theta L(\theta) = \begin{bmatrix} \dfrac{\partial L}{\partial \theta_1} \\ \dfrac{\partial L}{\partial \theta_2} \\ \vdots \\ \dfrac{\partial L}{\partial \theta_d} \end{bmatrix} \in \mathbb{R}^d
$$

Trong đó:
- $\theta \in \mathbb{R}^d$ là vector đầu vào gồm $d \ge 1$ tham số.
- $\frac{\partial L}{\partial \theta_j} \in \mathbb{R}$ đo mức độ thay đổi của hàm mục tiêu khi chỉ mình tham số thứ $j$ thay đổi.
- Đầu ra $\nabla_\theta L(\theta)$ luôn có **cùng kích thước** với $\theta$, nhờ vậy ta mới thực hiện được phép trừ cập nhật $\theta - \eta \nabla_\theta L(\theta)$ với tốc độ học $\eta > 0$.

Trường hợp tổng quát hơn, nếu một tầng tính toán ánh xạ vector đầu vào sang vector đầu ra $f: \mathbb{R}^d \to \mathbb{R}^m$, tập hợp tất cả đạo hàm riêng bậc một tạo thành **ma trận Jacobian** $J \in \mathbb{R}^{m \times d}$ với phần tử tại hàng $i$, cột $j$ là $J_{ij} = \frac{\partial f_i}{\partial x_j}$.

### 3. Quy tắc dây chuyền và đồ thị tính toán

Xét hàm hợp một biến khả vi $L = g(u)$ với $u = h(x)$, quy tắc dây chuyền cho đạo hàm theo $x$ là $\frac{dL}{dx} = \frac{dL}{du} \cdot \frac{du}{dx}$. Áp dụng vào một mô hình tuyến tính trên một mẫu đơn lẻ $(x, y) \in \mathbb{R} \times \mathbb{R}$ với dự đoán $\hat{y} = wx + b$, sai số dự đoán $e = \hat{y} - y$ và hàm mất mát bình phương $L(w, b) = \frac{1}{2} e^2$:

$$
\frac{\partial L}{\partial w} = \frac{\partial L}{\partial \hat{y}} \cdot \frac{\partial \hat{y}}{\partial w} = (\hat{y} - y) \cdot x, \qquad \frac{\partial L}{\partial b} = \frac{\partial L}{\partial \hat{y}} \cdot \frac{\partial \hat{y}}{\partial b} = \hat{y} - y
$$

Trong đó:
- Hệ số $\frac{1}{2}$ trong $L$ là quy ước phổ biến giúp triệt tiêu số $2$ khi lấy đạo hàm bình phương, giữ cho biểu thức sai số dự đoán $\frac{\partial L}{\partial \hat{y}} = \hat{y} - y$ gọn nhất. Lưu ý phân biệt tên gọi: đại lượng $e = \hat{y} - y$ là **sai số dự đoán** (prediction error), ngược dấu với **phần dư thống kê** (residual) vốn được định nghĩa là $y - \hat{y}$.
- $w \in \mathbb{R}$ và $b \in \mathbb{R}$ là trọng số và hệ số chặn cần tối ưu.
- $\frac{\partial L}{\partial w}$ và $\frac{\partial L}{\partial b}$ là các đạo hàm riêng tại mẫu đang xét.

### 4. Gradient theo batch cho hồi quy tuyến tính

Với một batch gồm $n$ mẫu dữ liệu $X \in \mathbb{R}^{n \times d}$, vector mục tiêu $y \in \mathbb{R}^n$, vector trọng số $w \in \mathbb{R}^d$ và hệ số chặn $b \in \mathbb{R}$, dự đoán cả batch là $\hat{y} = Xw + b\mathbf{1}_n \in \mathbb{R}^n$. Hàm mất mát trung bình bình phương sai số có hệ số $\frac{1}{2}$ là:

$$
L(w, b) = \frac{1}{2n} \lVert \hat{y} - y \rVert_2^2 = \frac{1}{2n} \sum_{i=1}^{n} (\hat{y}_i - y_i)^2
$$

Áp dụng quy tắc dây chuyền dạng ma trận, gradient giải tích theo $w$ và $b$ lần lượt là:

$$
\nabla_w L = \frac{1}{n} X^\top (\hat{y} - y) \in \mathbb{R}^d, \qquad \frac{\partial L}{\partial b} = \frac{1}{n} \sum_{i=1}^{n} (\hat{y}_i - y_i) \in \mathbb{R}
$$

Trong đó:
- $\mathbf{1}_n \in \mathbb{R}^n$ là vector cột gồm toàn số $1$ (tương ứng phép cộng broadcasting `b` vào từng mẫu trong NumPy).
- $X^\top \in \mathbb{R}^{d \times n}$ nhân với vector sai số dự đoán $e = \hat{y} - y \in \mathbb{R}^n$ cho kết quả đúng kích thước $\mathbb{R}^d$, khớp với $w$.
- Phép chia cho $n$ phản ánh việc lấy trung bình trên cả batch, giả định $n \ge 1$.
- Để kiểm tra công thức giải tích không bị sai dấu hoặc thiếu hệ số, ta đối chiếu với gradient số $g_{\text{num}}$ tính theo từng tọa độ $j$ bằng $\frac{L(\theta + h e_j) - L(\theta - h e_j)}{2h}$ (với $e_j$ là vector đơn vị chuẩn bằng $1$ ở tọa độ $j$ và $0$ ở các tọa độ khác) thông qua sai số tương đối:

$$
\text{rel\_error} = \frac{\lVert g_{\text{analytic}} - g_{\text{num}} \rVert_2}{\max(\lVert g_{\text{analytic}} \rVert_2 + \lVert g_{\text{num}} \rVert_2, 10^{-12})}
$$

Nếu công thức cài đặt đúng trên hàm trơn, sai số tương đối thường nhỏ hơn $10^{-8}$ với kiểu `float64`.

## Ví dụ tính bằng tay

Ta tính trực tiếp ba tình huống với số nhỏ để đối chiếu hoàn toàn với kết quả từ Python.

**Ví dụ 1: Đạo hàm hàm bậc hai và sai phân trung tâm**

Xét $f(x) = x^2 - 4x + 5$ tại $x = 3$:
1. Đạo hàm giải tích: $f'(x) = 2x - 4$, suy ra $f'(3) = 2(3) - 4 = 2.0$. Tại $x = 2$, $f'(2) = 0.0$ tương ứng với đáy parabol.
2. Kiểm chứng sai phân trung tâm với $h = 10^{-4}$:
   - $f(3.0001) = 3.0001^2 - 4(3.0001) + 5 = 2.00020001$.
   - $f(2.9999) = 2.9999^2 - 4(2.9999) + 5 = 1.99980001$.
   - Tỉ số sai phân: $\frac{2.00020001 - 1.99980001}{2 \times 10^{-4}} = \frac{0.0004}{0.0002} = 2.0$.

**Ví dụ 2: Quy tắc dây chuyền trên một mẫu**

Cho $x = 2.0$, $y = 5.0$, $w = 1.5$, $b = 1.0$:
1. Lượt xuôi:
   - Dự đoán: $\hat{y} = 1.5 \times 2.0 + 1.0 = 4.0$.
   - Sai số dự đoán: $e = \hat{y} - y = 4.0 - 5.0 = -1.0$.
   - Mất mát: $L = \frac{1}{2}(-1.0)^2 = 0.5$.
2. Lượt ngược:
   - $\frac{\partial L}{\partial \hat{y}} = e = -1.0$.
   - $\frac{\partial L}{\partial w} = (-1.0) \times 2.0 = -2.0$.
   - $\frac{\partial L}{\partial b} = (-1.0) \times 1.0 = -1.0$.

Cả hai thành phần gradient đều âm, cho biết khi tăng nhẹ $w$ và $b$ (tức bước theo hướng ngược dấu $-\nabla L$), dự đoán $\hat{y} = 4.0$ sẽ tiến gần về $5.0$ và mất mát giảm xuống.

**Ví dụ 3: Gradient giải tích theo batch $2$ mẫu**

Cho $X = \begin{bmatrix} 1 & 2 \\ 2 & 0 \end{bmatrix} \in \mathbb{R}^{2 \times 2}$, $y = \begin{bmatrix} 5 \\ 3 \end{bmatrix}$, $w = \begin{bmatrix} 1 \\ 1 \end{bmatrix}$, $b = 0.0$:
1. Dự đoán $\hat{y} = Xw + b = \begin{bmatrix} 1(1) + 2(1) \\ 2(1) + 0(1) \end{bmatrix} = \begin{bmatrix} 3 \\ 2 \end{bmatrix}$.
2. Sai số dự đoán $e = \hat{y} - y = \begin{bmatrix} 3 - 5 \\ 2 - 3 \end{bmatrix} = \begin{bmatrix} -2 \\ -1 \end{bmatrix}$.
3. Mất mát $L = \frac{1}{2 \times 2}((-2)^2 + (-1)^2) = \frac{5}{4} = 1.25$.
4. Gradient theo $w$: $\nabla_w L = \frac{1}{2} X^\top e = \frac{1}{2} \begin{bmatrix} 1 & 2 \\ 2 & 0 \end{bmatrix} \begin{bmatrix} -2 \\ -1 \end{bmatrix} = \frac{1}{2} \begin{bmatrix} -4 \\ -4 \end{bmatrix} = \begin{bmatrix} -2.0 \\ -2.0 \end{bmatrix}$.
5. Gradient theo $b$: $\frac{\partial L}{\partial b} = \frac{1}{2}(-2 - 1) = -1.5$.

## Các bước hoạt động

Khi tự viết công thức gradient cho một mô hình mới bằng NumPy, bạn thực hiện theo bốn bước sau:

1. **Chạy lượt xuôi và lưu biến trung gian**: Tính lần lượt từng nút trong biểu thức từ đầu vào đến hàm mất mát $L$, giữ lại các đại lượng như $\hat{y}$ và sai số dự đoán $e = \hat{y} - y$.
2. **Viết lượt ngược từ nút cuối về đầu**: Tính đạo hàm của $L$ theo nút ngay trước nó, rồi nhân dần với đạo hàm cục bộ tại mỗi phép toán theo quy tắc dây chuyền.
3. **Kiểm tra khớp chiều**: Đảm bảo shape của $\nabla_\theta L$ khớp hoàn toàn với shape của $\theta$ (ví dụ `grad_w.shape == w.shape`).
4. **Kiểm tra gradient bằng sai phân trung tâm**: Chạy gradient check trên một batch nhỏ ngẫu nhiên với kiểu `float64`; chỉ tin tưởng công thức giải tích khi sai số tương đối nhỏ hơn $10^{-7}$.

## Đọc hiểu code mẫu

Trong file `examples/foundations/fnd-05.py`, các khái niệm trên được cài đặt qua bốn phần liên kết chặt chẽ:

- **Hàm `central_difference_scalar`**: Nhận một hàm vô hướng `fn`, điểm `x` và bước `h`, kiểm tra `h <= 0.0` rồi trả về `(fn(x + h) - fn(x - h)) / (2.0 * h)`. Với $f(x) = x^2 - 4x + 5$ tại $x = 3.0$, kết quả sai phân đạt chính xác `2.000000` trùng khớp với đạo hàm giải tích.
- **Hàm `single_sample_backward`**: Minh họa đồ thị tính toán trên một mẫu dữ liệu duy nhất với `x=2.0, y=5.0, w=1.5, b=1.0`. Biến `pred_error` được tính một lần ở lượt xuôi và tái sử dụng ngay ở lượt ngược để tính `grad_w = -2.00` và `grad_b = -1.00`.
- **Hàm `mse_loss_and_grad` và `numerical_gradient_vector`**: Cài đặt công thức vector hóa `(X.T @ pred_error) / n_samples` và kiểm chứng với sai phân trung tâm trên từng tọa độ. Kết quả trên batch ví dụ cho `Loss = 1.2500`, `grad_w = [-2.0, -2.0]`, `grad_b = -1.5000` và sai số tương đối giữa hai cách tính chỉ ở mức `3.28e-12`.
- **Kiểm chứng hướng giảm trên batch ngẫu nhiên**: Trong `main()`, với dữ liệu sinh theo `SEED = 42`, chỉ sau một bước cập nhật nhẹ `w_init - eta * gw` và `b_init - eta * gb` (`eta = 0.1`), mất mát giảm từ `4.0860` xuống `3.1970`. Điều này xác nhận trực tiếp hướng $-\nabla L$ làm giảm hàm mục tiêu.

## Khi nào nên sử dụng?

Trong thực hành AI, bạn hiếm khi phải tự tính đạo hàm bằng tay cho toàn bộ mạng sâu nhiều lớp vì PyTorch hay JAX cung cấp cơ chế vi phân tự động (autograd). Tuy nhiên, hiểu rõ gradient giải tích, quy tắc dây chuyền và kỹ thuật kiểm tra bằng sai phân hữu hạn vẫn là kỹ năng bắt buộc trong ba tình huống:

- Khi bạn tự thiết kế một hàm mất mát hoặc tầng tùy biến bằng NumPy hoặc C++/CUDA và cần viết hàm `backward` tương ứng.
- Khi gỡ lỗi mô hình huấn luyện không giảm loss (kiểm tra xem gradient có bị triệt tiêu, bùng nổ hoặc sai dấu ở một tầng nào đó hay không).
- Khi tối ưu các mô hình cổ điển gọn nhẹ như hồi quy tuyến tính, hồi quy logistic hoặc phân rã ma trận bằng NumPy thuần.

Lưu ý rằng phương pháp sai phân hữu hạn chỉ dùng để **kiểm tra** lúc phát triển chứ không dùng để **huấn luyện** mô hình lớn, vì với $d$ tham số, sai phân trung tâm cần đánh giá lại toàn bộ hàm mất mát tới $2d$ lần cho mỗi bước cập nhật, chậm hơn gấp nhiều lần so với một lượt lan truyền ngược.

## Lỗi thường gặp

- **Quên chia cho kích thước batch $n$ trong gradient**: Nếu hàm mất mát dùng `np.mean(...)` có hệ số $\frac{1}{n}$ nhưng công thức gradient viết thiếu `/ n_samples`, độ lớn gradient sẽ phóng đại gấp $n$ lần và khiến thuật toán tối ưu bị văng khỏi điểm cực tiểu.
- **Nhầm lẫn chiều trong phép nhân $X^\top e$**: Với $X \in \mathbb{R}^{n \times d}$ và sai số dự đoán $e = \hat{y} - y \in \mathbb{R}^n$, ta phải viết `X.T @ pred_error` để ra vector $\mathbb{R}^d$, không phải `X @ pred_error` (vốn chỉ hợp lệ nếu $n = d$ và sẽ cho ra sai hoàn toàn về mặt toán học).
- **Chọn bước `h` quá nhỏ hoặc dùng `float32` khi gradient check**: Nếu đặt `h = 1e-12` hoặc dùng `float32`, hiệu `fn(theta + step) - fn(theta - step)` sẽ bị mất chữ số có nghĩa do triệt tiêu số học. Luôn dùng `float64` và `h` quanh mức `1e-5` đến `1e-4`.
- **Kiểm tra gradient trên hàm không khả vi tại điểm gãy**: Các hàm như `ReLU` tại `0` hoặc `abs(x)` tại `0` không trơn, nên sai phân trung tâm qua điểm gãy có thể lệch với đạo hàm một phía được chọn trong code.

## Bài tập

Hoàn thành bốn câu hỏi trắc nghiệm và bài tập lập trình `numerical_gradient` ở phần thực hành bên dưới để kiểm tra khả năng tính đạo hàm theo quy tắc dây chuyền và cài đặt gradient check bằng NumPy.

## Tóm tắt

- Đạo hàm vô hướng đo tốc độ thay đổi tức thời của hàm tại một điểm; sai phân trung tâm đạt độ chính xác bậc $O(h^2)$ và là công cụ chuẩn để kiểm tra gradient.
- Gradient $\nabla_\theta L$ gom toàn bộ đạo hàm riêng thành vector cùng chiều với $\theta$, chỉ hướng tăng nhanh nhất của hàm mất mát; bước theo $-\nabla_\theta L$ sẽ làm giảm mất mát.
- Quy tắc dây chuyền truyền đạo hàm từ cuối đồ thị tính toán về từng tham số bằng cách nhân các đạo hàm cục bộ tại mỗi nút.
- Với mất mát bình phương trên batch $n$ mẫu, gradient giải tích là $\nabla_w L = \frac{1}{n} X^\top (\hat{y} - y)$ và $\frac{\partial L}{\partial b} = \frac{1}{n} \sum_{i=1}^{n} (\hat{y}_i - y_i)$.

## Tài liệu tham khảo

- Marc Peter Deisenroth, A. Aldo Faisal, Cheng Soon Ong (nguồn `mml`), *Mathematics for Machine Learning*, Chương 5: Vector Calculus.
- Aston Zhang, Zachary C. Lipton, Mu Li, Alexander J. Smola (nguồn `d2l`), *Dive into Deep Learning*, Chương 2, Mục 2.4: Calculus và Mục 2.5: Automatic Differentiation.
