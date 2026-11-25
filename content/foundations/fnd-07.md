---
id: fnd-07
slug: optimization-basics
course: foundations
order: 7
title: Tối ưu hóa cơ bản
englishTitle: Optimization
difficulty: beginner
estimatedMinutes: 25
prerequisites: [fnd-05]
tags: [optimization, gradient-descent, convexity]
sources: [mml, d2l]
---

## Mục tiêu bài học

Sau bài học này, bạn sẽ nắm vững nền tảng toán học và kỹ thuật cài đặt của tối ưu hóa liên tục trong Machine Learning và Deep Learning:

1. Phát biểu bài toán cực tiểu hóa hàm mất mát và phân biệt cực tiểu toàn cục, cực tiểu địa phương cùng điểm yên ngựa.
2. Hiểu định nghĩa hàm lồi và lý do tính lồi đảm bảo mọi cực tiểu địa phương đều là cực tiểu toàn cục.
3. Giải thích và cài đặt thuật toán Gradient Descent cho hàm một biến và vector tham số nhiều chiều bằng NumPy.
4. Phân tích ảnh hưởng của tốc độ học và độ cong bề mặt mất mát thông qua trị riêng của ma trận Hessian.

## Kiến thức cần biết

Bài học này kế thừa trực tiếp bài trước về đạo hàm và gradient (`fnd-05`), cùng các phép toán vector và trị riêng từ bài đại số tuyến tính (`fnd-04`). Bạn cần nắm ý nghĩa đạo hàm riêng bậc một, vector gradient $\nabla_\theta L(\theta)$ và cách sử dụng mảng NumPy cơ bản; từ đó bài học này mở rộng sang ma trận đạo hàm bậc hai (Hessian) để phân tích độ cong bề mặt mất mát.

## Bài toán cần giải quyết

Giả sử bạn xây dựng một mô hình dự đoán giá nhà dựa trên diện tích và số phòng ngủ. Mô hình có tập tham số $\theta$ gồm các trọng số $w$ và hệ số chặn $b$. Với mỗi bộ giá trị $\theta$, ta đo mức độ sai lệch giữa dự đoán $\hat{y}$ và giá trị thật $y$ bằng hàm mất mát $L(\theta)$, chẳng hạn trung bình bình phương sai số MSE.

Mục tiêu huấn luyện là tìm $\theta^*$ làm $L(\theta)$ nhỏ nhất có thể. Với hồi quy tuyến tính nhỏ, ta có thể giải trực tiếp phương trình $\nabla_\theta L(\theta) = 0$ bằng đại số tuyến tính. Tuy nhiên, với các mô hình phi tuyến như hồi quy Logistic hay mạng neural có hàng triệu tham số, phương trình $\nabla_\theta L(\theta) = 0$ không có nghiệm đóng. Ta buộc phải dùng một thuật toán lặp xuất phát từ điểm đoán ban đầu và nhích dần từng bước xuống đáy thung lũng của hàm mất mát.

## Ý tưởng cốt lõi

Hãy hình dung bạn đang đứng trên một sườn đồi phủ sương mù và muốn đi xuống thung lũng thấp nhất. Vì không nhìn thấy toàn cảnh bản đồ, cách tự nhiên nhất là kiểm tra độ dốc ngay dưới chân mình và bước một bước ngắn theo hướng dốc xuống mạnh nhất.

Trong toán học, vector gradient $\nabla_\theta L(\theta_t)$ luôn chỉ theo hướng hàm $L$ tăng nhanh nhất. Do đó, hướng ngược lại $-\nabla_\theta L(\theta_t)$ chính là hướng giảm nhanh nhất tại lân cận điểm $\theta_t$. Thuật toán hạ gradient, tiếng Anh là Gradient Descent, lặp đi lặp lại thao tác tính độ dốc rồi bước đi một quãng tỷ lệ với tốc độ học $\eta$.

Để hiểu thuật toán này hoạt động tin cậy đến đâu, ta cần xét hình dạng của bề mặt mất mát:

- **Hàm lồi (Convex function)**: Có hình dạng giống một cái bát tròn hoặc bát elip chỉ có một đáy duy nhất. Dù bạn bắt đầu từ đâu trên thành bát, đi xuống theo độ dốc sẽ luôn dẫn tới cùng một cực tiểu toàn cục.
- **Hàm không lồi (Non-convex function)**: Bề mặt có nhiều thung lũng nông sâu khác nhau (cực tiểu địa phương) và các điểm yên ngựa, nơi độ dốc bằng $0$ nhưng một chiều đi lên giống chữ U còn chiều khác đi xuống giống chữ U ngược. Trong không gian nhiều chiều của mạng neural, điểm yên ngựa xuất hiện phổ biến hơn nhiều so với cực tiểu địa phương.
- **Tốc độ học và độ cong**: Bước đi quá ngắn làm thuật toán bò rất chậm về đáy; bước đi quá dài khiến bạn nhảy vọt qua bên kia thung lũng, dao động qua lại hoặc thậm chí leo cao dần và phân kỳ ra vô cực.

## Công thức toán học

### 1. Bài toán tối ưu không ràng buộc và điều kiện điểm dừng

Xét bài toán tìm vector tham số tối ưu $\theta^* \in \mathbb{R}^d$ cho hàm mục tiêu khả vi $L : \mathbb{R}^d \to \mathbb{R}$:

$$
\theta^* = \arg\min_{\theta \in \mathbb{R}^d} L(\theta)
$$

Trong đó:
- $\theta \in \mathbb{R}^d$ là vector cột chứa $d$ tham số cần học ($d \ge 1$).
- $L(\theta) \in \mathbb{R}$ là giá trị vô hướng đầu ra của hàm mất mát.
- Đầu ra $\theta^* \in \mathbb{R}^d$ là điểm đạt giá trị nhỏ nhất (hoặc xấp xỉ đủ gần) trên toàn miền xét.

Một điểm $\theta_c \in \mathbb{R}^d$ được gọi là điểm dừng (critical point) nếu vector gradient tại đó bằng vector không:

$$
\nabla_\theta L(\theta_c) = \mathbf{0}_d
$$

Điều kiện trên chỉ là điều kiện cần để $\theta_c$ là cực tiểu địa phương. Để phân loại điểm dừng khi $L$ khả vi liên tục cấp hai, ta xét ma trận Hessian $H(\theta_c) = \nabla^2_\theta L(\theta_c) \in \mathbb{R}^{d \times d}$ đối xứng, với phần tử $(i, j)$ là $\frac{\partial^2 L}{\partial \theta_i \partial \theta_j}$:
- Nếu mọi trị riêng $\lambda_i$ của $H(\theta_c)$ đều dương ($\lambda_i > 0$), tức là $H(\theta_c)$ xác định dương, thì $\theta_c$ là cực tiểu địa phương chặt.
- Nếu mọi trị riêng đều âm ($\lambda_i < 0$), thì $\theta_c$ là cực đại địa phương chặt.
- Nếu có cả trị riêng dương và trị riêng âm, thì $\theta_c$ là điểm yên ngựa.
- Nếu có trị riêng bằng $0$ và các trị riêng còn lại cùng dấu (hoặc đều bằng $0$), phép thử bậc hai chưa đủ cơ sở kết luận.

### 2. Tính lồi và điều kiện bậc hai

Hàm $L : \mathcal{C} \to \mathbb{R}$ xác định trên tập lồi $\mathcal{C} \subseteq \mathbb{R}^d$ được gọi là hàm lồi nếu với mọi $\theta_1, \theta_2 \in \mathcal{C}$ và mọi hệ số $\alpha \in [0, 1]$:

$$
L(\alpha \theta_1 + (1 - \alpha)\theta_2) \le \alpha L(\theta_1) + (1 - \alpha) L(\theta_2)
$$

Về mặt trực quan, bất đẳng thức này phát biểu rằng đoạn thẳng nối hai điểm bất kỳ trên đồ thị hàm $L$ luôn nằm phía trên hoặc trùng với đồ thị. Với hàm khả vi hai lần, điều kiện tương đương là ma trận Hessian nửa xác định dương trên toàn miền:

$$
\nabla^2_\theta L(\theta) \succeq 0, \qquad \forall \theta \in \mathcal{C}
$$

Trong trường hợp $1$ chiều ($d = 1$), điều kiện này rút gọn thành $L''(w) \ge 0$. Hệ quả quan trọng nhất của tính lồi là mọi cực tiểu địa phương đều đồng thời là cực tiểu toàn cục. Nếu hàm lồi chặt (chẳng hạn $\nabla^2_\theta L(\theta) \succ 0$ trên toàn miền), cực tiểu toàn cục nếu tồn tại là duy nhất; đặc biệt với hàm lồi mạnh ($\nabla^2_\theta L(\theta) \succeq \mu I$ với $\mu > 0$), cực tiểu toàn cục luôn tồn tại và duy nhất.

### 3. Quy tắc cập nhật Gradient Descent và điều kiện hội tụ

Từ tham số ở bước thứ $t$, thuật toán Gradient Descent cập nhật tham số sang bước $t + 1$ theo công thức:

$$
\theta_{t+1} = \theta_t - \eta \nabla_\theta L(\theta_t)
$$

Trong đó:
- $\theta_t \in \mathbb{R}^d$ là vector tham số ở bước lặp $t$ ($t = 0, 1, 2, \dots$).
- $\nabla_\theta L(\theta_t) \in \mathbb{R}^d$ là vector gradient đánh giá tại $\theta_t$, có cùng kích thước với $\theta_t$.
- $\eta > 0$ là tốc độ học (learning rate), một siêu tham số vô hướng do người dùng chọn trước khi chạy thuật toán.
- Giả định cần có là hàm $L$ khả vi tại các điểm trên quỹ đạo lặp và $\eta$ được chọn đủ nhỏ so với độ cong cực đại của bề mặt mất mát.

Cụ thể, với hàm bậc hai lồi chặt $L(\theta) = \frac{1}{2} \theta^\top H \theta - b^\top \theta$ (trong đó $b \in \mathbb{R}^d$ và $H \in \mathbb{R}^{d \times d}$ đối xứng xác định dương với trị riêng nhỏ nhất $\lambda_{\min} > 0$ và lớn nhất $\lambda_{\max} > 0$), điều kiện cần và đủ để Gradient Descent hội tụ về nghiệm duy nhất $\theta^*$ từ mọi điểm khởi tạo là:

$$
0 < \eta < \frac{2}{\lambda_{\max}}
$$

Tỷ số $\kappa = \frac{\lambda_{\max}}{\lambda_{\min}} \ge 1$ được gọi là hệ số điều kiện (condition number). Khi $\kappa$ lớn, các đường đồng mức bị kéo dẹt thành hình elip hẹp, khiến $\eta$ bị kìm chặt bởi chiều cong gắt $\lambda_{\max}$ trong khi chiều phẳng $\lambda_{\min}$ tiến rất chậm.

## Ví dụ tính bằng tay

Ta thực hiện tính tay ba tình huống nhỏ để kiểm chứng từng bước với đầu ra của chương trình Python.

**Ví dụ 1: Gradient Descent 1 chiều trên hàm lồi**

Xét hàm $L(w) = (w - 3)^2 + 1$. Ta có đạo hàm bậc một $L'(w) = 2(w - 3)$ và đạo hàm bậc hai $L''(w) = 2 > 0$. Đây là hàm lồi chặt có cực tiểu toàn cục duy nhất tại $w^* = 3$ với $L(3) = 1.0$. Ngưỡng ổn định của tốc độ học là $\eta < \frac{2}{L''(w)} = \frac{2}{2} = 1.0$.

Khởi tạo $w_0 = 8.0$ và chọn $\eta = 0.2$:
- Bước 0: $w_0 = 8.0$, $L(8.0) = (8 - 3)^2 + 1 = 26.0$, $L'(8.0) = 2(8 - 3) = 10.0$.
  Cập nhật: $w_1 = 8.0 - 0.2 \times 10.0 = 6.0$.
- Bước 1: $w_1 = 6.0$, $L(6.0) = (6 - 3)^2 + 1 = 10.0$, $L'(6.0) = 2(6 - 3) = 6.0$.
  Cập nhật: $w_2 = 6.0 - 0.2 \times 6.0 = 4.8$.
- Bước 2: $w_2 = 4.8$, $L(4.8) = (1.8)^2 + 1 = 4.24$, $L'(4.8) = 2(1.8) = 3.6$.
  Cập nhật: $w_3 = 4.8 - 0.2 \times 3.6 = 4.08$.
- Bước 3: $w_3 = 4.08$, $L(4.08) = (1.08)^2 + 1 = 2.1664$, $L'(4.08) = 2.16$.

Nếu chọn $\eta = 0.5 = \frac{1}{L''(w)}$, ngay sau bước đầu tiên ta đạt $w_1 = 8.0 - 0.5 \times 10.0 = 3.0 = w^*$ với $L(3.0) = 1.0$. Ngược lại, nếu chọn $\eta = 1.1 > 1.0$, ta có $w_1 = 8.0 - 1.1 \times 10.0 = -3.0$ và $L(-3.0) = (-6)^2 + 1 = 37.0 > 26.0$, tức hàm mất mát tăng vọt và phân kỳ.

**Ví dụ 2: Đường đồng mức 2 chiều dị hướng**

Xét hàm $L(w_1, w_2) = \frac{1}{2}(w_1^2 + 9 w_2^2)$ với gradient $\nabla L(w) = [w_1, 9 w_2]^\top$ và ma trận Hessian $H = \begin{bmatrix} 1 & 0 \\ 0 & 9 \end{bmatrix}$. Hai trị riêng của $H$ là $\lambda_{\min} = 1$ và $\lambda_{\max} = 9$, suy ra hệ số điều kiện $\kappa = 9.0$ và tốc độ học ổn định tối đa là $\eta < \frac{2}{9} \approx 0.2222$.

Xuất phát từ $w^{(0)} = [4.0, 2.0]^\top$ với $\eta = 0.1$:
- Bước 0: $L(w^{(0)}) = 0.5(16 + 9 \times 4) = 26.0$, $\nabla L(w^{(0)}) = [4.0, 18.0]^\top$.
  $w^{(1)} = [4.0, 2.0]^\top - 0.1 [4.0, 18.0]^\top = [3.6, 0.2]^\top$.
- Bước 1: $L(w^{(1)}) = 0.5(12.96 + 9 \times 0.04) = 6.66$, $\nabla L(w^{(1)}) = [3.6, 1.8]^\top$.
  $w^{(2)} = [3.6, 0.2]^\top - 0.1 [3.6, 1.8]^\top = [3.24, 0.02]^\top$, lúc này $L(w^{(2)}) = 5.2506$.

Nếu tăng lên $\eta = 0.2$ (sát ngưỡng $0.2222$), thành phần $w_2$ bị nhân với $(1 - 9 \times 0.2) = -0.8$ ở mỗi bước nên đổi dấu liên tục: $2.0 \to -1.6 \to 1.28 \to -1.024$, tạo ra quỹ đạo dao động zig-zag dọc theo thung lũng.

## Các bước hoạt động

Khi cài đặt một vòng lặp tối ưu hóa bằng Gradient Descent trong thực tế, bạn tuân theo quy trình năm bước sau:

1. **Xác định hàm mục tiêu và gradient**: Viết rõ hàm tính loss trả về số vô hướng và hàm tính gradient trả về vector cùng kích thước với tham số.
2. **Khởi tạo tham số và siêu tham số**: Chọn vector khởi tạo $\theta_0$, tốc độ học $\eta > 0$, số bước tối đa và ngưỡng dừng sớm `tol`.
3. **Kiểm tra điều kiện dừng trước khi cập nhật**: Tại mỗi bước, tính chuẩn $L_2$ của gradient. Nếu $\lVert \nabla L(\theta_t) \rVert_2 < \text{tol}$, thuật toán đã tiến sát điểm dừng và nên kết thúc sớm.
4. **Cập nhật tham số và kiểm tra ổn định số học**: Thực hiện $\theta_{t+1} = \theta_t - \eta \nabla L(\theta_t)$ rồi kiểm tra giá trị hữu hạn (`np.isfinite`) để phát hiện sớm hiện tượng phân kỳ hoặc tràn số.
5. **Theo dõi đường cong mất mát**: Lưu lại giá trị $L(\theta_t)$ qua từng bước để kiểm tra hàm mất mát có giảm đều hay đang dao động mạnh để điều chỉnh lại $\eta$.

## Đọc hiểu code mẫu

Trong file `examples/foundations/fnd-07.py`, các khối code được thiết kế tách biệt giữa hàm tối ưu tổng quát và bài toán cụ thể:

- **Khối `gradient_descent_1d`**: Nhận vào hai hàm `loss_fn` và `grad_fn` cùng `w0`, `lr`, `n_steps`. Điểm đáng chú ý là bước kiểm tra `if not np.isfinite(w_next) or abs(w_next) > 1e12:` ngay sau mỗi lần cập nhật. Khi thử nghiệm với tốc độ học lớn, bước kiểm tra này giúp ngắt vòng lặp trước khi Python sinh ra lỗi tràn dấu phẩy động `OverflowError` hoặc giá trị `nan`.
- **Khối `gradient_descent_nd`**: Tổng quát hóa sang không gian $d$ chiều bằng mảng NumPy. Dòng `w = np.asarray(w0, dtype=np.float64).copy()` rất quan trọng để tạo bản sao độc lập, tránh làm biến đổi vector khởi tạo ban đầu của người gọi hàm. Tiêu chí dừng sớm dựa trên `np.linalg.norm(grad, ord=2) < tol` đảm bảo mọi thành phần của vector gradient đều đủ gần $0$.
- **Khối `classify_critical_point`**: Sử dụng `np.linalg.eigvalsh(H)` (phiên bản chỉ trả về trị riêng thực cho ma trận đối xứng) để phân loại ma trận Hessian. Dựa vào dấu của trị riêng nhỏ nhất và lớn nhất, hàm tự động tính hệ số điều kiện `kappa` và ngưỡng tốc độ học ổn định tối đa `2.0 / max_ev`.
- **Phần `main()`**: Lần lượt tái hiện Ví dụ 1, Ví dụ 2, kiểm tra điểm yên ngựa $H = \text{diag}(2, -2)$ và khép lại bằng một bài toán hồi quy tuyến tính $40$ mẫu sinh ngẫu nhiên theo `SEED = 42`. Chỉ với Gradient Descent cơ bản trong $80$ bước, mô hình tìm được $[w, b] = [2.4706, -0.9934]$, rất sát tham số thật $[2.5, -1.0]$.

## Khi nào nên sử dụng?

Gradient Descent chuẩn (dùng toàn bộ tập dữ liệu để tính gradient ở mỗi bước, còn gọi là Batch Gradient Descent) phù hợp khi tập dữ liệu có kích thước vừa phải và bạn muốn một hướng đi ổn định, ít nhiễu để hiểu hành vi hội tụ của bài toán. Nó cũng là nền tảng bắt buộc trước khi bạn học Stochastic Gradient Descent (SGD), Mini-batch Gradient Descent và các bộ tối ưu thích nghi như Adam trong bài `ml-04` và `dl-10`.

Tuy nhiên, trong hai tình huống sau bạn không nên dùng Gradient Descent chuẩn một cách máy móc:
- Nếu bài toán là hồi quy tuyến tính với số đặc trưng $d$ nhỏ (vài trăm đến vài nghìn), giải hệ chuẩn tắc bằng `np.linalg.lstsq` hoặc `np.linalg.solve` nhanh và chính xác hơn nhiều so với lặp hàng trăm bước.
- Nếu tập dữ liệu có hàng trăm nghìn đến hàng triệu mẫu, việc duyệt toàn bộ dữ liệu chỉ để cập nhật một bước sẽ quá chậm; khi đó cần chuyển sang Mini-batch Gradient Descent.

## Lỗi thường gặp

- **Đặt tốc độ học quá lớn dẫn đến phân kỳ**: Thấy loss tăng vọt hoặc biến thành `inf`, `nan` chỉ sau vài bước. Hãy giảm $\eta$ xuống $5$ đến $10$ lần và kiểm tra lại biểu thức đạo hàm.
- **Không kiểm tra dấu gradient bằng tay trên ví dụ nhỏ**: Viết nhầm dấu cộng thành `w = w + lr * grad` khiến thuật toán thực hiện leo đồi (Gradient Ascent) thay vì hạ đồi, làm loss tăng đều từ bước đầu tiên.
- **Đặc trưng có thang đo chênh lệch lớn mà không chuẩn hóa**: Nếu một đặc trưng đo bằng mét vuông ($10$ đến $200$) và đặc trưng khác đo bằng số phòng ($1$ đến $5$), đường đồng mức của MSE sẽ bị kéo dẹt với hệ số điều kiện $\kappa$ cực lớn, gây hiện tượng zig-zag và hội tụ rất chậm. Chuẩn hóa đặc trưng về cùng thang đo giúp đường đồng mức tròn hơn và giảm $\kappa$.
- **Nhầm điểm dừng là cực tiểu toàn cục trên hàm không lồi**: Thấy $\lVert \nabla L \rVert_2$ nhỏ và dừng thuật toán sớm, nhưng thực chất mô hình đang đi qua một vùng phẳng gần điểm yên ngựa.

## Bài tập

Hoàn thành bốn câu hỏi trắc nghiệm và bài tập lập trình `optimize_quadratic` trong phần thực hành bên dưới để luyện kỹ năng cài đặt Gradient Descent cho hàm bậc hai tổng quát có dừng sớm theo chuẩn gradient.

## Tóm tắt

- Tối ưu hóa trong AI tìm bộ tham số $\theta^*$ làm cực tiểu hóa hàm mất mát $L(\theta)$ bằng quy tắc lặp $\theta_{t+1} = \theta_t - \eta \nabla_\theta L(\theta_t)$.
- Với hàm lồi ($\nabla^2 L(\theta) \succeq 0$), mọi cực tiểu địa phương đều là cực tiểu toàn cục; với hàm không lồi, điểm dừng có thể là cực tiểu địa phương hoặc điểm yên ngựa.
- Ma trận Hessian quyết định độ cong bề mặt: để thuật toán hội tụ trên hàm bậc hai lồi chặt, cần $0 < \eta < \frac{2}{\lambda_{\max}}$, và hệ số điều kiện $\kappa = \frac{\lambda_{\max}}{\lambda_{\min}}$ lớn sẽ gây dao động zig-zag.

## Tài liệu tham khảo

- Marc Peter Deisenroth, A. Aldo Faisal, Cheng Soon Ong (2020), *Mathematics for Machine Learning* (nguồn `mml`), Chương 7: Continuous Optimization, Mục 7.1 và 7.3.
- Aston Zhang, Zachary C. Lipton, Mu Li, Alexander J. Smola, *Dive into Deep Learning* (nguồn `d2l`), Chương 11: Optimization Algorithms, Mục 11.1 (Optimization and Deep Learning), Mục 11.2 (Convexity) và Mục 11.3 (Gradient Descent).
