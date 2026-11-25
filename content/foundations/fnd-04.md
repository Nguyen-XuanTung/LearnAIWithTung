---
id: fnd-04
slug: linear-algebra-for-ai
course: foundations
order: 4
title: Đại số tuyến tính
englishTitle: Linear Algebra
difficulty: beginner
estimatedMinutes: 30
prerequisites: [fnd-02]
tags: [linear-algebra, vectors, matrices]
sources: [mml, d2l]
---

## Mục tiêu bài học

Sau bài học này, bạn sẽ nắm được các công cụ đại số tuyến tính cốt lõi để đọc hiểu và cài đặt mô hình Machine Learning cũng như mạng neural:

1. Biểu diễn dữ liệu dạng vector, ma trận và tensor kèm quy ước kích thước chuẩn.
2. Tính toán và giải thích ý nghĩa hình học của chuẩn vector, tích vô hướng và độ tương đồng cosine.
3. Thực hiện phép nhân ma trận cho một batch dữ liệu qua lớp tuyến tính và kiểm tra điều kiện khớp chiều.
4. Hiểu bản chất biến đổi không gian qua định thức, ma trận nghịch đảo, trị riêng và biết cách giải hệ tuyến tính ổn định bằng NumPy.

## Kiến thức cần biết

Bài học này giả định bạn đã học bài trước về NumPy (`fnd-02`), biết cách khởi tạo mảng `ndarray`, truy xuất `shape`, thực hiện chuyển vị `.T`, sử dụng toán tử `@` và cơ chế broadcasting.

## Bài toán cần giải quyết

Trong hệ thống gợi ý tài liệu hoặc tìm kiếm ngữ nghĩa, mỗi văn bản được mã hóa thành một vector số thực nhiều chiều. Làm thế nào để đo hai văn bản có gần nghĩa nhau hay không mà không bị ảnh hưởng bởi độ dài văn bản?

Tương tự, khi huấn luyện một mạng neural, ta không đưa từng mẫu dữ liệu vào vòng lặp Python để xử lý tuần tự. Thay vào đó, ta gom cả một batch gồm $n$ mẫu có $d$ đặc trưng thành một ma trận và biến đổi đồng thời toàn bộ batch sang không gian đầu ra $m$ chiều chỉ bằng một phép toán duy nhất. Đại số tuyến tính cung cấp ngôn ngữ toán học chính xác cho cả hai bài toán này.

## Ý tưởng cốt lõi

Đại số tuyến tính trong AI xoay quanh ba góc nhìn gắn chặt với nhau: lưu trữ dữ liệu, đo lường sự tương đồng và biến đổi không gian.

Đầu tiên, một **vector** là một danh sách có thứ tự gồm $d$ số thực đại diện cho một điểm trong không gian $d$ chiều, ví dụ đặc trưng của một ngôi nhà hoặc embedding của một từ. Độ dài hình học của vector được đo bằng **chuẩn**, còn góc lệch hướng giữa hai vector được đo bằng **tích vô hướng** và **độ tương đồng cosine**.

Thứ hai, một **ma trận** có hai vai trò song song trong lập trình AI. Một mặt, ma trận $X \in \mathbb{R}^{n \times d}$ là bảng dữ liệu chứa $n$ mẫu, mỗi hàng là một vector đặc trưng $d$ chiều. Mặt khác, ma trận trọng số $W$ đóng vai trò như một **hàm biến đổi tuyến tính** nhận vector đầu vào từ không gian $\mathbb{R}^d$ và ánh xạ sang không gian mới $\mathbb{R}^m$ bằng cách kéo giãn, xoay hoặc chiếu các trục tọa độ. Khi dữ liệu có thêm chiều không gian hoặc thời gian (như ảnh và văn bản), ta mở rộng ma trận 2D lên **tensor** nhiều chiều: chẳng hạn batch ảnh 4D có shape `(N, C, H, W)` (số ảnh, số kênh màu, chiều cao, chiều rộng) trong thị giác máy tính, và batch chuỗi 3D có shape `(N, T, d_model)` (kích thước batch, độ dài chuỗi, chiều ẩn) trong xử lý ngôn ngữ tự nhiên.

Thứ ba, khi biến đổi một không gian bằng ma trận vuông $A$, ta cần biết phép biến đổi đó có làm sập không gian xuống số chiều thấp hơn hay không. Giá trị tuyệt đối của **định thức** ($\lvert\det(A)\rvert$) đo tỉ lệ thay đổi diện tích hoặc thể tích, còn dấu của định thức cho biết phép biến đổi có giữ nguyên hay đảo ngược hướng không gian; trong khi đó **trị riêng** và **vector riêng** chỉ ra những hướng đặc biệt mà ma trận chỉ phóng đại hoặc thu nhỏ độ dài chứ không làm xoay hướng.

## Công thức toán học

### 1. Chuẩn vector (Vector norms)

Cho vector cột $u = [u_1, u_2, \dots, u_d]^\top \in \mathbb{R}^d$. Hai chuẩn phổ biến nhất trong Machine Learning là chuẩn $L_1$ và chuẩn Euclidean $L_2$:

$$
\lVert u \rVert_1 = \sum_{i=1}^{d} \lvert u_i \rvert, \qquad \lVert u \rVert_2 = \sqrt{\sum_{i=1}^{d} u_i^2} = \sqrt{u^\top u}
$$

Trong đó:
- $d \ge 1$ là số chiều của vector đầu vào.
- $u_i \in \mathbb{R}$ là thành phần thứ $i$ của vector $u$.
- Đầu ra $\lVert u \rVert_1 \ge 0$ và $\lVert u \rVert_2 \ge 0$ là các số vô hướng không âm, chỉ bằng $0$ khi mọi $u_i = 0$. Chuẩn $L_1$ hay dùng trong điều chuẩn Lasso để tạo nghiệm thưa, còn chuẩn $L_2$ đo khoảng cách đường chim bay và dùng trong điều chuẩn Ridge.

### 2. Tích vô hướng và độ tương đồng cosine

Cho hai vector cùng chiều $u, v \in \mathbb{R}^d$. Tích vô hướng, tiếng Anh là dot product, được định nghĩa đại số và hình học như sau:

$$
u^\top v = \sum_{i=1}^{d} u_i v_i = \lVert u \rVert_2 \, \lVert v \rVert_2 \cos(\theta)
$$

Từ đây suy ra độ tương đồng cosine giữa hai vector khác không ($\lVert u \rVert_2 > 0$ và $\lVert v \rVert_2 > 0$):

$$
\text{cosine}(u, v) = \frac{u^\top v}{\lVert u \rVert_2 \, \lVert v \rVert_2} = \cos(\theta) \in [-1, 1]
$$

Trong đó:
- $\theta \in [0, \pi]$ là góc giữa hai vector $u$ và $v$.
- Đầu ra $\text{cosine}(u, v)$ bằng $1$ khi hai vector cùng hướng, bằng $-1$ khi ngược hướng, và bằng $0$ khi chúng trực giao (vuông góc, $u^\top v = 0$). Công thức này giả định cả hai vector đều khác vector không để tránh phép chia cho $0$.

### 3. Nhân ma trận tổng quát và lớp tuyến tính theo batch

Với hai ma trận tổng quát $A \in \mathbb{R}^{n \times p}$ và $B \in \mathbb{R}^{p \times m}$, phép nhân ma trận `A @ B` chỉ xác định khi số cột của $A$ bằng số hàng của $B$ (cùng bằng $p$), tạo ra ma trận $C = A B \in \mathbb{R}^{n \times m}$ có phần tử $C_{i,j} = \sum_{k=1}^{p} A_{i,k} B_{k,j}$.

Áp dụng cho một lớp tuyến tính: cho ma trận dữ liệu đầu vào $X \in \mathbb{R}^{n \times d}$ gồm $n$ mẫu và $d$ đặc trưng. Một lớp tuyến tính với $m$ neuron đầu ra dùng ma trận trọng số $W \in \mathbb{R}^{m \times d}$ và vector hệ số chặn $b \in \mathbb{R}^m$. Theo quy ước hàng giống `nn.Linear(in_features=d, out_features=m)`, phép tính xuôi trên cả batch là:

$$
Z = X W^\top + \mathbf{1}_n b^\top
$$

Trong đó:
- $X \in \mathbb{R}^{n \times d}$ là ma trận đầu vào, mỗi hàng $i$ là mẫu $x^{(i)\top}$.
- $W \in \mathbb{R}^{m \times d}$ là ma trận trọng số, mỗi hàng là vector trọng số của một neuron đầu ra, nên $W^\top$ có kích thước $d \times m$.
- $\mathbf{1}_n \in \mathbb{R}^{n}$ là vector toàn số $1$, giúp lặp lại hàng $b^\top \in \mathbb{R}^{1 \times m}$ cho cả $n$ mẫu (tương ứng với cơ chế broadcasting `X @ W.T + b` trong NumPy).
- Đầu ra $Z \in \mathbb{R}^{n \times m}$ chứa các giá trị tuyến tính thô cho $n$ mẫu và $m$ chiều đầu ra. Điều kiện bắt buộc là số cột của $X$ phải bằng số cột của $W$ (cùng bằng $d$).

### 4. Độc lập tuyến tính, hạng ma trận, định thức và trị riêng

Một tập các vector cột $\{a_1, a_2, \dots, a_k\}$ được gọi là **độc lập tuyến tính** nếu không có vector nào viết được thành tổ hợp tuyến tính của các vector còn lại (tức $\sum_{j=1}^k c_j a_j = 0 \implies c_1 = \dots = c_k = 0$). **Hạng của ma trận** (`rank(A)`) là số cột (cũng bằng số hàng) độc lập tuyến tính tối đa của ma trận $A$, có thể tính bằng `np.linalg.matrix_rank(A)`. Ví dụ, ma trận $B = \begin{bmatrix} 1 & 2 \\ 2 & 4 \end{bmatrix}$ có cột thứ hai gấp đôi cột thứ nhất nên $\text{rank}(B) = 1 < 2$ và $\det(B) = 0$ (ma trận suy biến).

Với một ma trận vuông $A \in \mathbb{R}^{d \times d}$:
- Nếu $\text{rank}(A) = d$ (tương đương $\det(A) \ne 0$ về mặt lý thuyết), các cột của $A$ độc lập tuyến tính hoàn toàn, tồn tại duy nhất ma trận nghịch đảo $A^{-1} \in \mathbb{R}^{d \times d}$ thỏa $A A^{-1} = A^{-1} A = I_d$, và hệ phương trình $Ax = y$ có nghiệm duy nhất $x = A^{-1}y$. Trong tính toán số học, kiểm tra `np.linalg.matrix_rank(A) < d` thường ổn định hơn so với kiểm tra trực tiếp $\det(A) \approx 0$ vì định thức dễ tràn số hoặc tiến gần $0$ trên ma trận kích thước lớn dù ma trận vẫn khả nghịch.
- Vector khác không $v \in \mathbb{C}^d$ (hoặc $\mathbb{R}^d$) được gọi là vector riêng ứng với trị riêng $\lambda \in \mathbb{C}$ nếu:

$$
Av = \lambda v
$$

Trong phương trình này, đầu vào là ma trận vuông $A \in \mathbb{R}^{d \times d}$ và vector riêng $v \ne 0$; đầu ra là vô hướng $\lambda$ cho biết tỉ lệ co giãn dọc theo hướng $v$. Lưu ý rằng với ma trận vuông tổng quát, trị riêng có thể là số phức (chẳng hạn ma trận xoay trong mặt phẳng); khi $A$ là ma trận thực đối xứng ($A = A^\top$), mọi trị riêng đều đảm bảo là số thực ($\lambda \in \mathbb{R}$) và có thể chọn hệ vector riêng trực giao nhau. Khái niệm này là nền tảng cho thuật toán giảm chiều PCA và phân tích độ cong của hàm mất mát qua ma trận Hessian.

## Ví dụ tính bằng tay

Ta kiểm chứng ba phép toán chính bằng những con số nhỏ để khớp hoàn toàn với kết quả Python.

**Ví dụ 1: Chuẩn vector, tích vô hướng và Cosine**

Cho $u = [3, 4]^\top$, $v = [4, 3]^\top$ và $q = [-4, 3]^\top$ trong $\mathbb{R}^2$:
1. Chuẩn của $u$: $\lVert u \rVert_1 = \lvert 3 \rvert + \lvert 4 \rvert = 7.0$, và $\lVert u \rVert_2 = \sqrt{3^2 + 4^2} = \sqrt{25} = 5.0$. Tương tự $\lVert v \rVert_2 = 5.0$ và $\lVert q \rVert_2 = 5.0$.
2. Tích vô hướng và cosine giữa $u$ và $v$: $u^\top v = 3 \times 4 + 4 \times 3 = 24.0$, suy ra $\text{cosine}(u, v) = \frac{24}{5 \times 5} = 0.96$. Hai vector này lệch nhau một góc rất nhỏ.
3. Tích vô hướng giữa $u$ và $q$: $u^\top q = 3 \times (-4) + 4 \times 3 = -12 + 12 = 0.0$, suy ra $\text{cosine}(u, q) = 0.0$. Hai vector trực giao với nhau.

**Ví dụ 2: Lớp tuyến tính trên batch $2$ mẫu**

Cho $X \in \mathbb{R}^{2 \times 3}$, $W \in \mathbb{R}^{2 \times 3}$ và $b \in \mathbb{R}^2$:

$$
X = \begin{bmatrix} 1 & 2 & 0 \\ 3 & 1 & 2 \end{bmatrix}, \qquad W = \begin{bmatrix} 2 & -1 & 3 \\ 0 & 4 & 1 \end{bmatrix}, \qquad b = \begin{bmatrix} 1 \\ -2 \end{bmatrix}
$$

1. Chuyển vị $W$ thành $W^\top = \begin{bmatrix} 2 & 0 \\ -1 & 4 \\ 3 & 1 \end{bmatrix} \in \mathbb{R}^{3 \times 2}$.
2. Nhân $X W^\top \in \mathbb{R}^{2 \times 2}$:
   - Phần tử $(1, 1)$: $1(2) + 2(-1) + 0(3) = 0$.
   - Phần tử $(1, 2)$: $1(0) + 2(4) + 0(1) = 8$.
   - Phần tử $(2, 1)$: $3(2) + 1(-1) + 2(3) = 11$.
   - Phần tử $(2, 2)$: $3(0) + 1(4) + 2(1) = 6$.
3. Cộng thêm $b^\top = [1, -2]$ vào từng hàng:
   - Hàng 1: $[0 + 1, 8 - 2] = [1, 6]$.
   - Hàng 2: $[11 + 1, 6 - 2] = [12, 4]$.
   Kết quả cuối cùng là $Z = \begin{bmatrix} 1 & 6 \\ 12 & 4 \end{bmatrix}$.

**Ví dụ 3: Định thức, trị riêng và giải hệ $Ax = y$**

Cho ma trận đối xứng $A = \begin{bmatrix} 2 & 1 \\ 1 & 2 \end{bmatrix}$ và vector nghiệm thật $x_{\text{true}} = \begin{bmatrix} 2 \\ 1 \end{bmatrix}$:
1. Định thức: $\det(A) = 2 \times 2 - 1 \times 1 = 3 \ne 0$, nên $A$ có hạng đầy đủ (`rank(A) = 2`), khả nghịch và phóng đại diện tích gấp $\lvert \det(A) \rvert = 3$ lần.
2. Trị riêng và vector riêng: Giải $\det(A - \lambda I) = (2 - \lambda)^2 - 1 = \lambda^2 - 4\lambda + 3 = 0$ cho hai nghiệm $\lambda_1 = 1.0$ và $\lambda_2 = 3.0$.
   - Với $\lambda_1 = 1$: giải $(A - I)v_1 = \begin{bmatrix} 1 & 1 \\ 1 & 1 \end{bmatrix} v_1 = 0$ thu được vector riêng đơn vị $v_1 = \frac{1}{\sqrt{2}}[-1, 1]^\top$.
   - Với $\lambda_2 = 3$: giải $(A - 3I)v_2 = \begin{bmatrix} -1 & 1 \\ 1 & -1 \end{bmatrix} v_2 = 0$ thu được vector riêng đơn vị $v_2 = \frac{1}{\sqrt{2}}[1, 1]^\top$.
3. Nhân $y = A x_{\text{true}} = \begin{bmatrix} 2(2) + 1(1) \\ 1(2) + 2(1) \end{bmatrix} = \begin{bmatrix} 5 \\ 4 \end{bmatrix}$. Khi giải ngược hệ $Ax = y$, ta thu lại đúng $x = [2, 1]^\top$.

## Các bước hoạt động

Khi đưa bài toán dữ liệu thực tế vào biểu diễn đại số tuyến tính trong Python, bạn làm theo quy trình bốn bước sau:

1. **Chuẩn hóa quy ước shape**: Đặt mỗi mẫu là một hàng trong ma trận `X` có kích thước `(n, d)` và kiểm tra `ndim`, `shape` ngay đầu hàm.
2. **Chọn phép toán phù hợp mục tiêu**: Dùng chuẩn và tích vô hướng khi cần đo khoảng cách hoặc độ tương đồng; dùng phép nhân ma trận `X @ W.T + b` khi cần chiếu đặc trưng sang không gian mới.
3. **Kiểm tra điều kiện khả thi trước khi chia hoặc giải hệ**: Chặn vector có chuẩn bằng `0` trước khi chia trong cosine similarity, và kiểm tra định thức hoặc điều kiện hạng trước khi giải hệ tuyến tính.
4. **Dùng hàm chuyên dụng ổn định số học**: Dùng `np.linalg.solve` thay cho `np.linalg.inv`, dùng `np.linalg.eigh` cho ma trận đối xứng thay cho `eig` tổng quát.

## Đọc hiểu code mẫu

Trong file `examples/foundations/fnd-04.py`, các khái niệm trên được tách thành ba hàm độc lập để dễ tái sử dụng:

- **Khối `cosine_similarity`**: Tính chuẩn $L_2$ của từng vector bằng `np.linalg.norm(u, ord=2)`. Dòng kiểm tra `if norm_u == 0.0 or norm_v == 0.0` cực kỳ quan trọng trong thực tế vì nếu một câu văn bản rỗng tạo ra vector toàn số $0$, phép chia cho `0` sẽ sinh giá trị `NaN` làm hỏng cả pipeline tìm kiếm.
- **Khối `linear_forward`**: Cài đặt phép toán `X @ W.T + b`. Việc kiểm tra `X.shape[1] != W.shape[1]` và `b.shape != (W.shape[0],)` giúp phát hiện lỗi sai chiều ngay lập tức với thông báo rõ ràng thay vì để NumPy báo lỗi broadcasting khó đọc.
- **Khối `analyze_square_matrix`**: Kiểm tra hạng ma trận bằng `np.linalg.matrix_rank(A) < A.shape[0]` để phát hiện ma trận suy biến một cách ổn định, sau đó dùng `np.linalg.eigh(A)` cho ma trận đối xứng để bảo đảm trị riêng trả về luôn là số thực được sắp xếp tăng dần `[1.0, 3.0]`, tránh phần ảo nhỏ do sai số dấu phẩy động khi dùng `np.linalg.eig`. Hàm dùng `np.linalg.solve(A, y)` để giải trực tiếp hệ $Ax = y$ và khôi phục chính xác `[2.0, 1.0]`.

Phần `main()` cũng tạo thêm một batch ngẫu nhiên `X_rand` kích thước `(5, 3)` với `SEED = 42` để kiểm chứng hàm `linear_forward` hoạt động trơn tru trên kích thước batch bất kỳ, đồng thời kiểm tra `np.linalg.matrix_rank` trên một ma trận suy biến `[[1, 2], [2, 4]]` có hạng bằng `1`.

## Khi nào nên sử dụng?

Đại số tuyến tính và các phép toán ma trận vector hóa là lựa chọn bắt buộc khi bạn xử lý dữ liệu dạng bảng, embedding văn bản, ma trận ảnh hoặc bất kỳ lớp mạng neural nào cần chạy song song trên CPU/GPU.

Tuy nhiên, bạn cần chú ý giới hạn về bộ nhớ khi làm việc với ma trận lớn. Nếu ma trận đầu vào có hàng triệu hàng và hàng trăm nghìn cột nhưng phần lớn phần tử bằng `0` (như ma trận đếm từ Bag-of-Words hoặc dữ liệu gợi ý), việc lưu thành mảng NumPy dày đặc sẽ gây tràn RAM. Trong trường hợp đó, bạn nên dùng cấu trúc ma trận thưa (`scipy.sparse`) thay cho mảng dày đặc thông thường. Ngoài ra, với ma trận rất lớn hàng chục nghìn chiều, việc gọi `np.linalg.solve` hoặc `eigh` trực tiếp (độ phức tạp $O(d^3)$) sẽ quá chậm và cần thay bằng các phương pháp lặp gần đúng như Gradient Descent.

## Lỗi thường gặp

- **Nhầm lẫn chiều trong phép nhân ma trận**: Viết `X @ W` thay vì `X @ W.T` khi `W` lưu theo quy ước `(out_features, in_features)` của PyTorch. Nếu `d == m` (tức `in_features == out_features`, ma trận trọng số `W` vuông), lỗi này sẽ không báo ngoại lệ mà lặng lẽ cho kết quả sai toán học.
- **Dùng `np.linalg.inv(A) @ y` để giải hệ phương trình**: Việc tính ma trận nghịch đảo tường minh vừa chậm hơn, vừa khuếch đại sai số làm tròn khi ma trận có số điều kiện lớn. Luôn ưu tiên `np.linalg.solve(A, y)` hoặc `np.linalg.lstsq(A, y, rcond=None)` cho hệ không vuông.
- **Quên `keepdims=True` khi chuẩn hóa theo hàng**: Khi tính `norms = np.linalg.norm(X, axis=1)` cho ma trận `(n, d)`, kết quả mặc định có shape `(n,)`. Nếu viết thẳng `X / norms`, NumPy sẽ báo lỗi `ValueError` về broadcasting hoặc chia sai chiều nếu `n == d`. Luôn dùng `keepdims=True` để `norms` có shape `(n, 1)`.
- **Không xử lý vector không khi tính Cosine**: Chia cho chuẩn bằng `0` tạo ra `NaN` và lan truyền sang toàn bộ ma trận tương đồng.

## Bài tập

Hoàn thành bốn câu hỏi trắc nghiệm và bài tập lập trình `pairwise_cosine_similarity` ở phần thực hành bên dưới để kiểm tra khả năng vector hóa phép chuẩn hóa hàng và nhân ma trận.

## Tóm tắt

- Vector lưu một mẫu dữ liệu; chuẩn $L_1$ và $L_2$ đo độ lớn, còn tích vô hướng và độ tương đồng cosine đo sự tương đồng theo hướng.
- Phép tính `Z = X @ W.T + b` biến đổi đồng thời cả batch $n$ mẫu từ $\mathbb{R}^d$ sang $\mathbb{R}^m$ theo đúng quy ước `nn.Linear`.
- Định thức khác $0$ bảo đảm ma trận vuông khả nghịch; trị riêng và vector riêng cho biết các hướng bất biến và hệ số co giãn của phép biến đổi.
- Luôn kiểm tra shape tường minh, giữ `keepdims=True` khi chuẩn hóa theo trục và ưu tiên `np.linalg.solve` thay cho `inv`.

## Tài liệu tham khảo

- Marc Peter Deisenroth, A. Aldo Faisal, Cheng Soon Ong (nguồn `mml`), *Mathematics for Machine Learning*, Chương 2 (Linear Algebra), Chương 3 (Analytic Geometry) và Chương 4 (Matrix Decompositions).
- Aston Zhang, Zachary C. Lipton, Mu Li, Alexander J. Smola (nguồn `d2l`), *Dive into Deep Learning*, Chương 2, Mục 2.3: Linear Algebra.
