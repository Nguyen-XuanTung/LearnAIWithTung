---
id: fnd-02
slug: numpy-fundamentals
course: foundations
order: 2
title: NumPy và tính toán vector hóa
englishTitle: NumPy
difficulty: beginner
estimatedMinutes: 25
prerequisites: [fnd-01]
tags: [numpy, ndarray, broadcasting]
sources: [numpy-docs, d2l]
---

## Mục tiêu bài học

Sau bài học này, bạn sẽ nắm vững nền tảng tính toán mảng đa chiều bằng NumPy để chuẩn bị dữ liệu và cài đặt phép toán ma trận cho các mô hình học máy:

1. Hiểu cấu trúc mảng `ndarray` và các thuộc tính cốt lõi như `shape`, `ndim`, `dtype` và `size`.
2. Thay thế vòng lặp Python chậm chạp bằng phép toán vector hóa và tổng hợp theo trục `axis=0`, `axis=1`.
3. Nắm chắc quy tắc Broadcasting để tính toán giữa các mảng khác kích thước mà không cần nhân bản dữ liệu trong bộ nhớ.
4. Phân biệt phép nhân ma trận `@` với phép nhân từng phần tử `*`, đồng thời tránh lỗi sửa nhầm dữ liệu gốc giữa `view` và `copy`.

## Kiến thức cần biết

Bài học này tiếp nối trực tiếp từ bài `fnd-01` (Python dành cho Machine Learning). Bạn cần biết cách sử dụng `list`, `tuple`, hàm `def` và nắm khái niệm trung bình mẫu. Khi thấy ký hiệu kích thước `(5, 2)`, bạn có thể hiểu ngay đó là một bảng dữ liệu gồm 5 hàng và 2 cột.

## Bài toán cần giải quyết

Trong học máy, một bảng dữ liệu thực tế thường có hàng chục nghìn mẫu và hàng trăm cột đặc trưng, chẳng hạn như số giờ học, điểm bài tập hay chỉ số giao dịch. Nếu lưu bảng đó bằng `list` lồng nhau trong Python thuần và viết vòng lặp `for` lồng nhau để chuẩn hóa từng cột hoặc nhân trọng số, chương trình sẽ vừa dài vừa chạy rất chậm. Hơn nữa, các cột đặc trưng thường có thang đo lệch nhau rất nhiều, ví dụ giờ học nằm quanh `5` còn thu nhập lên tới hàng chục triệu, khiến thuật toán tối ưu hội tụ kém nếu không được chuẩn hóa về cùng thang đo.

## Ý tưởng cốt lõi

Sức mạnh của NumPy nằm ở cấu trúc `ndarray`, viết tắt của N-dimensional array. Khác với `list` của Python vốn là danh sách các con trỏ trỏ tới từng đối tượng có kiểu dữ liệu động nằm rải rác trong bộ nhớ, một `ndarray` lưu trữ toàn bộ phần tử cùng một kiểu dữ liệu cố định (`dtype`, chẳng hạn `float64` hoặc `int64`) trên một vùng nhớ liên tiếp. Nhờ thiết kế này, các phép toán trên toàn bộ mảng được thực thi trực tiếp bằng mã C biên dịch sẵn và tập lệnh song song của CPU, gọi là tính toán vector hóa (Vectorization).

Bên cạnh vector hóa, cơ chế **Broadcasting** cho phép NumPy tự động mở rộng kích thước ảo của mảng nhỏ hơn cho khớp với mảng lớn hơn trong các phép toán từng phần tử. Ví dụ, khi trừ một ma trận kích thước `(5, 2)` cho vector trung bình kích thước `(2,)`, NumPy không tạo ra 5 bản sao của vector trung bình trong RAM mà lặp chỉ số đọc một cách thông minh trong vòng lặp tầng C.

## Công thức toán học

Trong tiền xử lý dữ liệu học máy, chuẩn hóa Z-score đưa mỗi đặc trưng về trung bình bằng `0` và độ lệch chuẩn bằng `1`. Cho ma trận dữ liệu $X \in \mathbb{R}^{n \times d}$ gồm $n$ mẫu và $d$ đặc trưng, giá trị trung bình và độ lệch chuẩn theo từng cột đặc trưng $j \in \{1, 2, \dots, d\}$ là:

$$
\mu_j = \frac{1}{n} \sum_{i=1}^{n} X_{i,j}, \qquad \sigma_j = \sqrt{\frac{1}{n} \sum_{i=1}^{n} (X_{i,j} - \mu_j)^2}
$$

Khi ghép tất cả $d$ cột thành hai vector $\mu \in \mathbb{R}^d$ và $\sigma \in \mathbb{R}^d$ (tương ứng hai mảng 1 chiều shape `(d,)` trong NumPy), phép chuẩn hóa toàn bộ ma trận bằng Broadcasting và bước suy luận tuyến tính theo batch được viết gọn thành:

$$
(X_{\text{norm}})_{i,j} = \frac{X_{i,j} - \mu_j}{\sigma_j}, \qquad X_{\text{norm}} = \frac{X - \mu}{\sigma}, \qquad \hat{y} = X_{\text{norm}} w + b
$$

Trong đó:
- $X \in \mathbb{R}^{n \times d}$ là ma trận đầu vào, mỗi hàng $i$ ứng với một mẫu dữ liệu và mỗi cột $j$ ứng với một đặc trưng.
- $\mu \in \mathbb{R}^d$ và $\sigma \in \mathbb{R}^d$ là vector trung bình và độ lệch chuẩn theo từng cột, tương ứng với `axis=0` trong NumPy (`ddof=0`). Tham số `ddof=0` chia tổng bình phương độ lệch cho $n$ (mặc định của NumPy, phù hợp khi chuẩn hóa toàn bộ tập dữ liệu đang xét), trong khi `ddof=1` chia cho $n - 1$ để ước lượng phương sai mẫu không chệch trong thống kê.
- Phép trừ $X - \mu$ và phép chia theo từng phần tử thực hiện Broadcasting giữa ma trận `(n, d)` và vector `(d,)` (tức mở rộng theo từng hàng thành $\mathbf{1}_n \mu^\top$ và $\mathbf{1}_n \sigma^\top$).
- $w \in \mathbb{R}^d$ là vector trọng số (vector cột) và $b \in \mathbb{R}$ là hệ số chặn vô hướng, được cộng vào mọi phần tử của $X_{\text{norm}} w$ qua Broadcasting (tức $+ b\mathbf{1}_n$).
- $\hat{y} \in \mathbb{R}^n$ là vector giá trị dự đoán cho cả $n$ mẫu cùng lúc.

Đối với phép nhân hai ma trận tổng quát $A \in \mathbb{R}^{m \times k}$ và $B \in \mathbb{R}^{k \times p}$ bằng toán tử `A @ B`, hai chiều nằm cạnh nhau ở giữa phải bằng nhau (cùng bằng $k$) và kết quả thu được có kích thước `(m, p)`:

$$
C = A B \in \mathbb{R}^{m \times p}, \qquad C_{i,j} = \sum_{r=1}^{k} A_{i,r} B_{r,j}
$$

Ví dụ, nếu `A` có shape `(3, 4)` và `B` có shape `(4, 2)` thì `A @ B` hợp lệ và trả về ma trận shape `(3, 2)`; ngược lại phép nhân từng phần tử `A * B` sẽ báo lỗi vì cặp shape `(3, 4)` và `(4, 2)` không tương thích theo quy tắc Broadcasting.

Giả định quan trọng khi áp dụng công thức chuẩn hóa là $n \ge 1$ và các cột đặc trưng có phương sai khác `0` ($\sigma_j > 0$). Nếu một cột chứa toàn giá trị giống hệt nhau thì $\sigma_j = 0$, ta cần thay mẫu số ở cột đó bằng `1.0` trước khi chia để tránh kết quả `NaN`.

## Ví dụ tính bằng tay

Xét dữ liệu của $n = 5$ sinh viên với $d = 2$ đặc trưng: cột 0 là số giờ tự học trong tuần và cột 1 là điểm thực hành trên thang 20. Ma trận đầu vào $X \in \mathbb{R}^{5 \times 2}$ là:

$$
X = \begin{bmatrix}
2 & 5 \\
4 & 7 \\
5 & 9 \\
6 & 13 \\
8 & 16
\end{bmatrix}
$$

1. Tính trung bình theo cột (`axis=0`):
   Cột 0 có $\mu_0 = \frac{2 + 4 + 5 + 6 + 8}{5} = \frac{25}{5} = 5.0$.
   Cột 1 có $\mu_1 = \frac{5 + 7 + 9 + 13 + 16}{5} = \frac{50}{5} = 10.0$.
   Suy ra vector $\mu = [5.0, 10.0]$ có shape `(2,)`.

2. Tính độ lệch chuẩn theo cột (`axis=0`, `ddof=0`):
   Độ lệch của cột 0 so với $\mu_0 = 5.0$ là $[-3, -1, 0, 1, 3]$. Bình phương tổng là $9 + 1 + 0 + 1 + 9 = 20$, suy ra $\sigma_0 = \sqrt{20 / 5} = 2.0$.
   Độ lệch của cột 1 so với $\mu_1 = 10.0$ là $[-5, -3, -1, 3, 6]$. Bình phương tổng là $25 + 9 + 1 + 9 + 36 = 80$, suy ra $\sigma_1 = \sqrt{80 / 5} = 4.0$.
   Suy ra vector $\sigma = [2.0, 4.0]$ có shape `(2,)`.

3. Chuẩn hóa bằng Broadcasting $(X - \mu) / \sigma$:
   Hàng đầu tiên $[2, 5]$ trở thành $[(2 - 5)/2, (5 - 10)/4] = [-1.5, -1.25]$. Làm tương tự cho 4 hàng còn lại, ta thu được:

$$
X_{\text{norm}} = \begin{bmatrix}
-1.5 & -1.25 \\
-0.5 & -0.75 \\
0.0 & -0.25 \\
0.5 & 0.75 \\
1.5 & 1.5
\end{bmatrix}
$$

4. Dự đoán với trọng số $w = [1.2, 0.8]^\top$ và $b = 6.5$:
   Hàng 0: $(-1.5)(1.2) + (-1.25)(0.8) + 6.5 = -1.8 - 1.0 + 6.5 = 3.7$.
   Hàng 1: $(-0.5)(1.2) + (-0.75)(0.8) + 6.5 = -0.6 - 0.6 + 6.5 = 5.3$.
   Hàng 2: $(0.0)(1.2) + (-0.25)(0.8) + 6.5 = 0.0 - 0.2 + 6.5 = 6.3$.
   Hàng 3: $(0.5)(1.2) + (0.75)(0.8) + 6.5 = 0.6 + 0.6 + 6.5 = 7.7$.
   Hàng 4: $(1.5)(1.2) + (1.5)(0.8) + 6.5 = 1.8 + 1.2 + 6.5 = 9.5$.
   Vector dự đoán thu được là $\hat{y} = [3.7, 5.3, 6.3, 7.7, 9.5]$ với shape `(5,)`.

## Các bước hoạt động

Quy trình xử lý dữ liệu chuẩn bằng NumPy thường đi qua bốn bước nhất quán:

1. **Chuyển dữ liệu sang `ndarray`**: Đảm bảo kiểu dữ liệu số đồng nhất như `np.float64` hoặc `np.float32` và kiểm tra số chiều bằng `.ndim`, `.shape`.
2. **Tổng hợp thống kê theo trục**: Dùng `axis=0` khi muốn gom theo các hàng để lấy thống kê của từng cột đặc trưng, hoặc `axis=1` khi muốn gom theo các cột cho từng mẫu.
3. **Biến đổi bằng Broadcasting**: Khi hai mảng được kết hợp trong phép cộng, trừ, nhân, chia từng phần tử, NumPy so khớp `shape` từ phải sang trái. Hai chiều tương thích nếu bằng nhau hoặc một trong hai bằng `1`; nếu thiếu chiều ở bên trái thì NumPy tự hiểu ngầm kích thước `1`.
4. **Nhân ma trận và kiểm soát bộ nhớ**: Dùng toán tử `@` cho tích ma trận `(m, k) @ (k, p) -> (m, p)`, dùng `.copy()` khi muốn tách vùng nhớ độc lập trước khi chỉnh sửa lát cắt của mảng.

## Đọc hiểu code mẫu

Trong file `examples/foundations/fnd-02.py`, mã nguồn được tổ chức thành ba khối chính khớp với phần tính bằng tay ở trên:

- **Khối 1 (`standardize_features`)**: Tính `mean = X.mean(axis=0)` và `std = X.std(axis=0, ddof=0)` cho đầu vào shape `(5, 2)`, thu được hai vector shape `(2,)`. Hàm dùng `np.where(std == 0.0, 1.0, std)` để thay độ lệch chuẩn bằng `1.0` tại cột hằng số nhằm tránh chia cho `0`, sau đó thực hiện `(X - mean) / safe_std`. Kết quả chạy thực tế in ra `[[-1.5, -1.25], [-0.5, -0.75], [0.0, -0.25], [0.5, 0.75], [1.5, 1.5]]`, khớp hoàn toàn với phép tính tay.
- **Khối 2 (`linear_predict`)**: Kiểm tra tính hợp lệ của số chiều trước khi tính `X @ weights + bias`. Kết quả dự đoán cho $X_{\text{norm}}$ là `[3.7, 5.3, 6.3, 7.7, 9.5]`. Nếu đổi nhầm `@` thành `*` hoặc truyền `weights` sai số chiều, hàm sẽ chặn sớm bằng thông báo rõ ràng.
- **Khối 3 (`demonstrate_view_vs_copy` và `benchmark_vectorization`)**: Minh họa việc sửa một lát cắt `view_slice = base[1:3]` làm thay đổi phần tử thứ hai của mảng `base` thành `99`, trong khi sửa `safe_copy` không ảnh hưởng tới `base`. Phần benchmark trên `100,000` phần tử ngẫu nhiên dùng `np.random.default_rng(42)` cho thấy tính tổng bình phương bằng NumPy nhanh hơn vòng lặp Python thuần khoảng một bậc độ lớn.

## Khi nào nên sử dụng?

Bạn nên sử dụng NumPy `ndarray` cho mọi phép tính đại số tuyến tính, tiền xử lý ma trận đặc trưng, tính toán thống kê trên dữ liệu số có cấu trúc lưới đều nhau và các bài toán cài đặt thuật toán từ đầu.

Ngược lại, nếu dữ liệu có nhiều cột khác kiểu lẫn chuỗi văn bản, ngày tháng và giá trị thiếu phức tạp, thư viện `pandas` sẽ thuận tiện hơn cho bước khám phá bảng dữ liệu. Khi bài toán chuyển sang huấn luyện mạng neural sâu trên GPU và cần tính đạo hàm tự động, bạn sẽ chuyển sang `PyTorch` tensor vốn kế thừa gần như nguyên vẹn cú pháp shape, broadcasting và indexing của NumPy.

## Lỗi thường gặp

- **Nhầm lẫn chiều của `axis`**: Nhiều bạn mới tưởng `axis=0` là tính theo hàng ngang. Thực tế, `axis=0` nghĩa là thu gọn trục số 0 (trục hàng), nên kết quả cho ra giá trị của từng cột; ngược lại `axis=1` thu gọn trục cột để trả về giá trị cho từng hàng.
- **Broadcasting sai do quên `keepdims=True` khi trừ theo hàng**: Giả sử bạn muốn trừ từng hàng của ma trận `(5, 2)` cho trung bình theo hàng `X.mean(axis=1)` vốn có shape `(5,)`. Phép trừ `X - X.mean(axis=1)` sẽ báo lỗi vì chiều cuối `2` và `5` không khớp. Giải pháp là viết `X.mean(axis=1, keepdims=True)` để giữ shape `(5, 1)`.
- **Sửa nhầm dữ liệu gốc qua `view`**: Cắt lát `sub = X[:, :2]` không tạo bản sao mới. Nếu bạn chuẩn hóa trực tiếp trên `sub` bằng phép gán tại chỗ như `sub -= 1.0`, ma trận `X` ban đầu cũng bị thay đổi theo. Hãy dùng `.copy()` bất cứ khi nào cần tách dữ liệu.
- **Nhầm `*` với `@`**: Trong NumPy, `A * B` luôn là nhân từng phần tử theo broadcasting, chỉ dùng `@` hoặc `np.matmul(A, B)` cho phép nhân ma trận chuẩn đại số tuyến tính.

## Bài tập

Hoàn thành bốn câu hỏi trắc nghiệm và bài tập viết hàm `min_max_scale_columns(X)` bằng kỹ thuật broadcasting bên dưới. Lưu ý không dùng vòng lặp `for` của Python và xử lý an toàn trường hợp cột có mọi phần tử bằng nhau.

## Tóm tắt

- `ndarray` lưu trữ dữ liệu đồng nhất kiểu `dtype` trên vùng nhớ liên tiếp, giúp phép toán vector hóa chạy ở tầng C nhanh hơn nhiều so với vòng lặp Python.
- `axis=0` tổng hợp qua các hàng (ra thống kê từng cột), còn `axis=1` tổng hợp qua các cột (ra thống kê từng hàng).
- Broadcasting so khớp kích thước từ chiều cuối về đầu; hai chiều tương thích khi bằng nhau hoặc một trong hai bằng `1`.
- Dùng `@` cho nhân ma trận, `*` cho nhân từng phần tử, và gọi `.copy()` khi cần sửa lát cắt mảng mà không làm biến dạng dữ liệu gốc.

## Tài liệu tham khảo

- Tài liệu chính thức NumPy (nguồn `numpy-docs`): *NumPy fundamentals*, *Broadcasting* và *Copies and views* tại https://numpy.org/doc/stable/.
- Giáo trình *Dive into Deep Learning* (nguồn `d2l`), Chương 2, Mục 2.1 và 2.3: *Data Manipulation* và *Linear Algebra* tại https://d2l.ai/.
