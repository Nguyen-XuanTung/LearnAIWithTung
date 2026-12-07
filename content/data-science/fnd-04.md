---
id: fnd-04
slug: linear-algebra-for-ai
course: data-science
order: 5
title: Chuyên sâu: Đại số tuyến tính cho AI
englishTitle: Optional Deep Dive: Linear Algebra
difficulty: intermediate
estimatedMinutes: 13
prerequisites: [fnd-02]
tags: [linear-algebra, vectors, matrices, svd]
sources: [mml, d2l]
libraries: [numpy]
objectives:
  - Hiểu bản chất hình học của tích vô hướng, chuẩn vector L1/L2 và phép biến đổi ma trận.
  - Hiểu vai trò phân rã SVD và trị riêng trong giải thuật PCA và OLS.
playground: vector-dot-product
isSupplementary: true
extraPlaygrounds: [matrix-transformation]
---

<!-- tier:quick -->

## Hiểu nhanh

**Đây là gì?** Đại số tuyến tính là ngôn ngữ toán học biểu diễn dữ liệu nhiều chiều bằng vector, ma trận và tensor, đồng thời mô tả các phép đo góc, độ dài và biến đổi không gian.

**Dùng để làm gì?** Trong tìm kiếm ngữ nghĩa hay hệ gợi ý, ta cần đo độ tương đồng theo hướng giữa hai vector văn bản bất chấp độ dài. Còn trong mạng neural, ta gom cả batch `n` mẫu thành một ma trận để biến đổi đồng thời qua một phép nhân ma trận thay vì lặp từng mẫu.

**Bản chất hoạt động:** Mỗi mẫu `d` đặc trưng là một vector trong không gian `d` chiều, còn tập `n` mẫu xếp thành ma trận `X` shape `(n, d)`. Lớp tuyến tính `Z = X @ W.T + b` chiếu cả batch sang không gian `m` chiều, trong khi ma trận vuông `A` biến đổi không gian nhưng giữ nguyên phương của các vector riêng. Phân rã giá trị kỳ dị (SVD) $\tilde{X} = U \Sigma V^\top$ còn là động cơ số học phía sau PCA và nghiệm OLS ổn định trong `scikit-learn`.

![Sơ đồ trực quan Đại số tuyến tính trong AI](/diagrams/fnd-04.svg)

**Quan sát hình:** Hình gồm ba trụ cột: khối 1 so hai vector gần hướng `u, v` (`cos(u, v) = 0.96`) và cặp vuông góc `u, q` (`u . q = 0`); khối 2 vẽ phép chiếu batch `Z = X @ W.T + b` từ `(2, 3)` qua `(3, 2)` thành `(2, 2)`; khối 3 minh họa ma trận `A` tăng diện tích gấp `det(A) = 3` lần và kéo dãn vector riêng `[1, 1]` đúng `3` lần.

**Công thức quan trọng nhất:** Độ tương đồng cosine đo góc giữa hai vector khác không $u, v \in \mathbb{R}^d$:

$$
\text{cosine}(u, v) = \frac{u^\top v}{\lVert u \rVert_2 \, \lVert v \rVert_2} \in [-1, 1]
$$

Tử số là tích vô hướng cộng dồn tích từng cặp tọa độ, mẫu số chia cho tích độ dài $L_2$ để chuẩn hóa về đơn vị: kết quả bằng `1` khi cùng hướng, `0` khi trực giao và `-1` khi ngược hướng.

**Khi nào nên sử dụng?** Dùng phép toán ma trận dày đặc của NumPy cho embedding, dữ liệu bảng và mạng neural; dùng `scipy.sparse` khi ma trận chủ yếu là số `0` (như Bag-of-Words), và luôn gọi `np.linalg.solve` hoặc `lstsq` (dựa trên SVD) thay cho nghịch đảo `inv` khi giải hệ phương trình.

**Ví dụ đơn giản nhất:** Xét `u = [3, 4]`, `v = [4, 3]` và `q = [-4, 3]` đều có chuẩn $L_2$ bằng `5.0`. Ta có `u . v = 24.0` nên `cosine(u, v) = 24 / (5 * 5) = 0.96` (gần hướng nhau), còn `u . q = -12 + 12 = 0.0` chứng tỏ hai vector trực giao.

## Tổng kết nhanh

- Chuẩn $L_1, L_2$ đo độ lớn vector, còn tích vô hướng và cosine similarity đo độ tương đồng theo hướng.
- Lớp tuyến tính xử lý trọn batch theo `Z = X @ W.T + b`, khớp quy ước `(out_features, in_features)` của `nn.Linear`.
- Kiểm tra `rank`, trị riêng đối xứng bằng `eigh`, phân rã SVD cho PCA/OLS và giải hệ tuyến tính bằng `solve` để bảo đảm ổn định số học.

<!-- tier:practice -->

## Cơ chế hoạt động

Đại số tuyến tính trong AI xoay quanh ba nhóm phép toán gắn kết trực tiếp với code NumPy và PyTorch:

- **Chuẩn vector và độ tương đồng**: Chuẩn `L1` cộng trị tuyệt đối (tạo nghiệm thưa trong Lasso), chuẩn `L2` đo độ dài Euclidean (dùng trong Ridge và chuẩn hóa), còn tích vô hướng kết hợp chuẩn `L2` đo góc lệch giữa hai vector.
- **Lớp tuyến tính theo batch**: Ma trận trọng số `W` shape `(m, d)` lưu theo quy ước hàng của `nn.Linear(in_features=d, out_features=m)` ánh xạ toàn bộ batch `X` shape `(n, d)` sang không gian `m` chiều bằng `X @ W.T + b`.
- **Biến đổi không gian, SVD và hệ phương trình**: Với ma trận vuông `A` kích thước `(d, d)`, hạng đầy đủ (`rank(A) = d`, tương đương `det(A) != 0`) đảm bảo phép biến đổi không làm sập chiều không gian và tồn tại nghịch đảo `A^{-1}`; trị riêng `lambda` và vector riêng `v` chỉ ra các hướng bất biến chỉ bị co giãn chứ không xoay hướng, làm nền tảng cho PCA, phân rã SVD và phân tích độ cong Hessian.

## Công thức cần nhớ

Với vector cột $u \in \mathbb{R}^d$ (`d >= 1`), chuẩn $L_1$ và chuẩn Euclidean $L_2$ lần lượt là:

$$
\lVert u \rVert_1 = \sum_{i=1}^{d} \lvert u_i \rvert, \qquad \lVert u \rVert_2 = \sqrt{\sum_{i=1}^{d} u_i^2} = \sqrt{u^\top u}
$$

Cả hai chuẩn luôn cho giá trị vô hướng không âm và chỉ bằng `0` khi mọi thành phần bằng `0`. Để đo mức độ cùng hướng giữa hai vector khác không $u, v \in \mathbb{R}^d$ tạo góc $\theta \in [0, \pi]$, ta dùng tích vô hướng và độ tương đồng cosine:

$$
\text{cosine}(u, v) = \frac{u^\top v}{\lVert u \rVert_2 \, \lVert v \rVert_2} = \cos(\theta) \in [-1, 1]
$$

Đầu ra bằng `1` khi cùng hướng, `-1` khi ngược hướng và `0` khi trực giao ($u^\top v = 0$). Công thức bắt buộc $\lVert u \rVert_2 > 0$ và $\lVert v \rVert_2 > 0$ để tránh chia cho `0` sinh `NaN`.

Trên một batch `n` mẫu $X \in \mathbb{R}^{n \times d}$, lớp tuyến tính với `m` neuron đầu ra có trọng số $W \in \mathbb{R}^{m \times d}$ và hệ số chặn $b \in \mathbb{R}^m$ tính đầu ra $Z \in \mathbb{R}^{n \times m}$ theo:

$$
Z = X W^\top + \mathbf{1}_n b^\top
$$

Ở đây $\mathbf{1}_n \in \mathbb{R}^n$ là vector toàn số `1` biểu diễn phép cộng `b` theo hàng qua Broadcasting (`X @ W.T + b`). Điều kiện bắt buộc là số cột của `X` phải khớp số cột của `W` (cùng bằng `d`).

Với ma trận vuông $A \in \mathbb{R}^{d \times d}$, vector khác không `v` là vector riêng ứng với trị riêng `lambda` khi thỏa phương trình:

$$
Av = \lambda v
$$

Đầu vào `A` đóng vai trò phép biến đổi tuyến tính, đầu ra $\lambda$ cho biết hệ số phóng đại dọc theo phương `v`. Nếu $A$ thực đối xứng ($A = A^\top$), mọi trị riêng đều là số thực và tồn tại hệ vector riêng trực giao nhau.

## Ví dụ cụ thể

1. **Chuẩn và Cosine**: Với `u = [3, 4]`, `v = [4, 3]`, `q = [-4, 3]`, ta có $\lVert u \rVert_1 = 7.0$, $\lVert u \rVert_2 = \lVert v \rVert_2 = \lVert q \rVert_2 = 5.0$. Tích vô hướng `u . v = 24.0` cho `cosine(u, v) = 24 / 25 = 0.96`; còn `u . q = -12 + 12 = 0.0` nên `u` và `q` trực giao.
2. **Lớp tuyến tính theo batch**: Với `X = [[1, 2, 0], [3, 1, 2]]` shape `(2, 3)`, `W = [[2, -1, 3], [0, 4, 1]]` shape `(2, 3)` và `b = [1, -2]`, nhân `X @ W.T` được `[[0, 8], [11, 6]]`, cộng `b` từng hàng ra `Z = [[1, 6], [12, 4]]`.
3. **Định thức, trị riêng và giải hệ**: Cho ma trận đối xứng `A = [[2, 1], [1, 2]]` và `x_true = [2, 1]`. Ta có $\det(A) = 4 - 1 = 3 \ne 0$ (`rank = 2`, phóng đại diện tích 3 lần), hai trị riêng giải từ $(2 - \lambda)^2 - 1 = 0$ là $\lambda_1 = 1.0$ (hướng `[-1, 1]`) và $\lambda_2 = 3.0$ (hướng `[1, 1]`). Với `y = A @ x_true = [5, 4]`, giải `Ax = y` khôi phục đúng `[2.0, 1.0]`.

## Code minh họa

Đoạn trích từ `examples/data-science/fnd-04.py` cài đặt hàm tính cosine an toàn và lớp tuyến tính theo batch:

```python
def cosine_similarity(u: np.ndarray, v: np.ndarray) -> float:
    if u.ndim != 1 or v.ndim != 1 or u.shape != v.shape:
        raise ValueError("u và v phải là hai vector 1 chiều có cùng kích thước.")
    norm_u = float(np.linalg.norm(u, ord=2))
    norm_v = float(np.linalg.norm(v, ord=2))
    if norm_u == 0.0 or norm_v == 0.0:
        raise ValueError("Vector đầu vào phải có chuẩn L2 khác 0.")
    return float(np.dot(u, v) / (norm_u * norm_v))

def linear_forward(X: np.ndarray, W: np.ndarray, b: np.ndarray) -> np.ndarray:
    if X.ndim != 2 or W.ndim != 2 or X.shape[1] != W.shape[1]:
        raise ValueError("Kích thước X và W không khớp để nhân ma trận.")
    if b.shape != (W.shape[0],):
        raise ValueError(f"Vector bias phải có shape ({W.shape[0]},).")
    return X @ W.T + b
```

## Giải thích code mẫu theo khối

Code đầy đủ trong `examples/data-science/fnd-04.py` gồm ba khối hàm chính:

1. **Khối `dot_and_cosine` (`cosine_similarity`):** Kiểm tra 1D cùng shape và chặn `norm_u == 0.0` hoặc `norm_v == 0.0` trước khi chia để tránh `NaN` khi gặp vector rỗng trong tìm kiếm ngữ nghĩa.
2. **Khối `linear_layer` (`linear_forward`):** Khớp quy ước trọng số `W` shape `(out_features, in_features)` của `nn.Linear`, kiểm tra `X.shape[1] == W.shape[1]` và `b.shape == (W.shape[0],)` trước khi tính `X @ W.T + b`.
3. **Khối `eigen_and_solve` (`analyze_square_matrix`):** Kiểm tra đối xứng bằng `np.allclose(A, A.T)` và kiểm tra hạng đầy đủ bằng `np.linalg.matrix_rank(A)` rồi dùng `np.linalg.eigh` và `np.linalg.solve` thay cho `inv(A) @ y`.

## Đọc kết quả thực tế

Khi chạy `examples/data-science/fnd-04.py` với `SEED = 42`, output thực tế thu được như sau:

1. **Vector và chuẩn:** `u = [3.0, 4.0]` cho `||u||_1 = 7.0`, `||u||_2 = 5.0`; `u . v = 24.0` với `cosine(u, v) = 0.9600`, còn `u . q = 0.0` với `cosine(u, q) = 0.0000` xác nhận trực giao.
2. **Batch tuyến tính:** `X` `(2, 3)`, `W` `(2, 3)`, `b` `(2,)` cho `Z` `(2, 2)` bằng `[[1.0, 6.0], [12.0, 4.0]]`, khớp 100% phép tính tay.
3. **Phân tích ma trận đối xứng và ma trận suy biến:** Ma trận `A` cho `det(A) = 3.0000`, `rank(A) = 2`, trị riêng `[1.0, 3.0]`, và `linalg.solve(A, y)` khôi phục đúng nghiệm `[2.0, 1.0]`. Ngược lại, ma trận `B = [[1, 2], [2, 4]]` có `rank(B) = 1` và `det(B) = 0.0000`.
4. **Kiểm chứng batch ngẫu nhiên:** `X_rand` `(5, 3)` qua `linear_forward` tạo `Z_rand` `(5, 2)` với chuẩn L2 của mẫu đầu bằng `7.2993`.

## Khi nào nên dùng và sai lầm thường gặp

Phép toán ma trận dày đặc của NumPy là lựa chọn chuẩn cho embedding, dữ liệu bảng và các tầng mạng neural. Tuy nhiên, với ma trận cực thưa chứa chủ yếu số `0` (như Bag-of-Words hàng trăm nghìn từ), hãy dùng `scipy.sparse` để tránh tràn RAM; với ma trận hàng chục nghìn chiều, giải trực tiếp $O(d^3)$ quá chậm nên cần chuyển sang thuật toán lặp như Gradient Descent.

- **Quên chuyển vị `W.T` khi `W` vuông**: Nếu `d == m`, viết nhầm `X @ W` sẽ không báo lỗi mà lặng lẽ tính sai toán học.
- **Dùng `np.linalg.inv(A) @ y` giải hệ phương trình**: Vừa chậm vừa khuếch đại sai số làm tròn; luôn dùng `np.linalg.solve(A, y)` hoặc `np.linalg.lstsq`.
- **Quên `keepdims=True` khi chuẩn hóa hàng**: Gọi `norms = np.linalg.norm(X, axis=1)` trả về shape `(n,)`; phải thêm `keepdims=True` ra `(n, 1)` trước khi chia `X / norms`.

## AI Coding Practice

```text
Tôi có ma trận embedding X dạng NumPy shape (n, d) (kiểu float64).
Hãy viết hàm Python dùng NumPy:
1. Kiểm tra X là mảng 2D khác rỗng và không có vector hàng nào có chuẩn L2 bằng 0 (nếu có, ném ValueError).
2. Chuẩn hóa từng hàng về độ dài L2 = 1 bằng np.linalg.norm(..., axis=1, keepdims=True).
3. Tính ma trận cosine similarity (n, n) bằng phép nhân ma trận chuẩn hóa, kèm phân rã SVD top-k bằng np.linalg.svd để giảm chiều khi cần.
4. Viết unit test kiểm tra trường hợp vector trực giao và trường hợp vector 0.
```

**Checklist kiểm chứng code AI tạo ra trước khi tin tưởng:**
- [ ] AI có thêm `keepdims=True` khi chia `X / norms` theo hàng không?
- [ ] AI có chặn trường hợp `norm == 0` để tránh phát sinh `NaN` không?
- [ ] Khi giải hệ phương trình tuyến tính hoặc hồi quy, AI có dùng `np.linalg.solve` / `np.linalg.lstsq` thay vì `np.linalg.inv` không?

<!-- tier:deep -->

## Kiến thức chuyên sâu (Tùy chọn): Hạng ma trận, tính đối xứng và SVD

Một tập vector cột $\{a_1, \dots, a_k\}$ độc lập tuyến tính khi $\sum_{j=1}^k c_j a_j = 0 \implies c_1 = \dots = c_k = 0$. Hạng ma trận `rank(A)` là số cột (cũng bằng số hàng) độc lập tuyến tính tối đa. Về lý thuyết, ma trận vuông $A \in \mathbb{R}^{d \times d}$ khả nghịch khi và chỉ khi $\det(A) \ne 0$, tương đương `rank(A) = d`. Tuy nhiên trên máy tính dấu phẩy động, định thức của ma trận nhiều chiều rất dễ tràn số (overflow) hoặc tụt về `0` (underflow) dù ma trận vẫn khả nghịch hoàn toàn (chẳng hạn ma trận đường chéo $0.1 I_{500}$ có định thức $10^{-500}$ làm tròn thành `0`). Vì vậy trong code, kiểm tra `np.linalg.matrix_rank(A) < d` an toàn hơn hẳn kiểm tra `det(A) == 0`.

Đối với ma trận vuông tổng quát, trị riêng có thể là số phức (như ma trận xoay góc trên mặt phẳng). Ngược lại, định lý phổ đảm bảo mọi ma trận thực đối xứng ($A = A^\top$, như ma trận hiệp phương sai trong PCA hay ma trận Hessian trong tối ưu hóa) luôn chỉ có trị riêng thực và tồn tại cơ sở vector riêng trực giao nhau. Khi làm việc với ma trận đối xứng, dùng `np.linalg.eigh` thay cho `np.linalg.eig` giúp tránh phần ảo nhiễu cỡ `1e-16` và trả về trị riêng đã sắp xếp tăng dần.

Cuối cùng, mọi ma trận chữ nhật $X \in \mathbb{R}^{n \times d}$ đều có phân rã giá trị kỳ dị (SVD) $X = U \Sigma V^\top$, trong đó $V$ chứa các hướng trực giao chính (nền tảng của PCA trong `scikit-learn`) và phép giải `lstsq` sử dụng $\Sigma^+$ giúp tránh bình phương số điều kiện $\kappa(X)^2$ như khi nghịch đảo $(X^\top X)^{-1}$ trong OLS. Tương tự, `np.linalg.solve(A, y)` dùng phân rã LU trực tiếp nên kiểm soát sai số làm tròn tốt hơn nhiều so với `np.linalg.inv(A) @ y`.

## Tài liệu chính thức và tham khảo

- Marc Peter Deisenroth, A. Aldo Faisal, Cheng Soon Ong (`mml`), *Mathematics for Machine Learning*, Chương 2 (Linear Algebra), Chương 3 (Analytic Geometry) và Chương 4 (Matrix Decompositions).
- Aston Zhang, Zachary C. Lipton, Mu Li, Alexander J. Smola (`d2l`), *Dive into Deep Learning*, Chương 2, Mục 2.3: Linear Algebra.
- NumPy Developers (`numpy-docs`), *Linear algebra (`numpy.linalg`)*: `norm`, `eigh`, `solve`, `svd`, `matrix_rank`.
