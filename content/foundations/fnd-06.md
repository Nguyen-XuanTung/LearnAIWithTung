---
id: fnd-06
slug: probability-and-statistics
course: foundations
order: 6
title: Xác suất và thống kê
englishTitle: Probability and Statistics
difficulty: beginner
estimatedMinutes: 30
prerequisites: [fnd-02]
tags: [probability, bayes, statistics]
sources: [mml, d2l]
---

## Mục tiêu bài học

Sau bài học này, bạn sẽ nắm vững các khái niệm xác suất và thống kê thiết yếu để mô hình hóa dữ liệu không chắc chắn trong Machine Learning:

1. Phân biệt xác suất biên, xác suất đồng thời, xác suất có điều kiện và vận dụng quy tắc cộng, quy tắc nhân để tính xác suất hậu nghiệm theo định lý Bayes.
2. Tính được kỳ vọng, phương sai, độ lệch chuẩn cho biến ngẫu nhiên rời rạc cũng như hiệp phương sai và hệ số tương quan Pearson cho hai vector mẫu.
3. Hiểu hàm mật độ xác suất của phân phối chuẩn Gaussian và cách ước lượng thống kê hội tụ về giá trị lý thuyết theo Luật số lớn khi tăng kích thước mẫu.
4. Tránh được sai lầm bỏ qua tỷ lệ nền khi suy luận Bayes và nhầm lẫn bậc tự do `ddof=0` với `ddof=1` trong NumPy.

## Kiến thức cần biết

Bài học này yêu cầu nền tảng từ bài `fnd-02` (NumPy và tính toán vector hóa). Bạn cần thao tác thành thạo với mảng 1D `ndarray`, phép toán từng phần tử, tính tổng `np.sum` và hàm toán học cơ bản như hàm mũ `np.exp` hay căn bậc hai.

## Bài toán cần giải quyết

Dữ liệu thực tế luôn chứa nhiễu đo lường và các yếu tố ngẫu nhiên. Khi xây dựng bộ lọc thư rác, mô hình không thể khẳng định chắc chắn tuyệt đối một email chứa từ `"khuyến mãi"` là thư rác, bởi email quảng cáo hợp lệ từ cửa hàng bạn đã đăng ký cũng có thể chứa từ này. Tương tự, khi theo dõi thời gian phản hồi của một API theo kích thước gói tin, các lần đo lặp lại cùng kích thước vẫn cho kết quả dao động quanh một xu hướng chung. Nếu không có ngôn ngữ xác suất để định lượng mức độ bất định và các chỉ số thống kê để tóm tắt phân bố dữ liệu, chúng ta không thể xây dựng hàm mất mát hay đưa ra quyết định có kiểm soát rủi ro.

## Ý tưởng cốt lõi

Trong học máy, xác suất là công cụ biểu diễn mức độ tin cậy trước dữ liệu chưa đầy đủ, còn thống kê giúp ước lượng quy luật của tổng thể từ một tập mẫu hữu hạn quan sát được.

Hai trụ cột bạn sẽ gặp xuyên suốt mọi khóa học tiếp theo gồm:

- **Suy luận Bayes để cập nhật niềm tin**: Trước khi đọc nội dung email, ta có mức độ tin cậy ban đầu gọi là xác suất tiên nghiệm $P(Y)$. Khi quan sát thấy đặc trưng mới $X$ (ví dụ sự xuất hiện của một từ khóa), ta kết hợp với khả năng xảy ra đặc trưng đó trong từng lớp $P(X \mid Y)$ để cập nhật thành xác suất hậu nghiệm $P(Y \mid X)$. Quá trình này cân bằng giữa bằng chứng mới và tỷ lệ nền thực tế của dữ liệu.
- **Các mô-men thống kê và phân phối chuẩn**: Kỳ vọng cho biết vị trí trung tâm của phân phối, phương sai đo mức độ phân tán quanh tâm, còn hiệp phương sai đo xu hướng cùng tăng hoặc ngược chiều giữa hai đặc trưng. Khi nhiều yếu tố nhiễu nhỏ độc lập cộng dồn lại, tổng hợp của chúng thường tiến gần phân phối chuẩn Gaussian với dạng đường cong hình chuông đối xứng.

## Công thức toán học

### Quy tắc cộng, quy tắc nhân và định lý Bayes

Xét hai biến ngẫu nhiên rời rạc: nhãn lớp $Y \in \{0, 1\}$ và đặc trưng quan sát $X \in \{0, 1\}$. Ba quy tắc nền tảng liên kết phân phối đồng thời $P(X, Y)$, phân phối biên $P(X)$ và phân phối có điều kiện $P(Y \mid X)$ là:

$$
P(X = x) = \sum_{y \in \{0, 1\}} P(X = x, Y = y), \qquad P(X = x, Y = y) = P(X = x \mid Y = y) P(Y = y)
$$

Từ tính đối xứng $P(X, Y) = P(Y, X)$, ta suy ra định lý Bayes cho một giả thuyết $Y = 1$:

$$
P(Y = 1 \mid X = 1) = \frac{P(X = 1 \mid Y = 1) P(Y = 1)}{P(X = 1)} = \frac{P(X = 1 \mid Y = 1) P(Y = 1)}{P(X = 1 \mid Y = 1) P(Y = 1) + P(X = 1 \mid Y = 0) P(Y = 0)}
$$

Trong đó:
- $P(Y = 1) \in [0, 1]$ là xác suất tiên nghiệm (prior), phản ánh tỷ lệ nền của lớp dương trước khi quan sát $X$, với $P(Y = 0) = 1 - P(Y = 1)$.
- $P(X = 1 \mid Y = y) \in [0, 1]$ là hàm hợp lý (likelihood), đo xác suất quan sát được đặc trưng $X = 1$ khi biết trước nhãn thật là $y$.
- $P(X = 1) \in (0, 1]$ là xác suất biên hay bằng chứng (evidence), đóng vai trò hằng số chuẩn hóa để tổng $P(Y = 1 \mid X = 1) + P(Y = 0 \mid X = 1) = 1$.
- $P(Y = 1 \mid X = 1) \in [0, 1]$ là xác suất hậu nghiệm (posterior), là đầu ra phân loại xác suất ta cần tính.

Giả định bắt buộc là $P(X = 1) > 0$ để mẫu số khác `0` và các giá trị đầu vào là xác suất hợp lệ thuộc đoạn `[0, 1]`.

### Kỳ vọng, phương sai và hiệp phương sai

Cho biến ngẫu nhiên rời rạc $Z$ nhận tập giá trị hữu hạn $\mathcal{Z} \subset \mathbb{R}$ với hàm khối xác suất $P(Z = z)$. Kỳ vọng $\mathbb{E}[Z]$ và phương sai $\text{Var}(Z)$ được định nghĩa là:

$$
\mathbb{E}[Z] = \sum_{z \in \mathcal{Z}} z \, P(Z = z), \qquad \text{Var}(Z) = \mathbb{E}\big[(Z - \mathbb{E}[Z])^2\big] = \mathbb{E}[Z^2] - (\mathbb{E}[Z])^2
$$

Trong đó $\mathbb{E}[Z] \in \mathbb{R}$ có cùng đơn vị với $Z$, $\text{Var}(Z) \ge 0$ có đơn vị bình phương của $Z$, và độ lệch chuẩn $\sigma_Z = \sqrt{\text{Var}(Z)}$ đưa đơn vị trở về thang đo ban đầu.

Với hai hằng số thực $a, b \in \mathbb{R}$, phép biến đổi tuyến tính $W = aZ + b$ tuân theo hai tính chất quan trọng:
$$
\mathbb{E}[aZ + b] = a\mathbb{E}[Z] + b, \qquad \text{Var}(aZ + b) = a^2\text{Var}(Z)
$$
Tức là cộng thêm hằng số $b$ làm dịch chuyển kỳ vọng nhưng không làm thay đổi phương sai, còn nhân với hệ số $a$ làm phương sai nhân lên $a^2$ lần.

Khi làm việc trên một tập mẫu hữu hạn gồm $n \ge 2$ cặp quan sát $(x_i, y_i)$ biểu diễn bằng hai vector $x \in \mathbb{R}^n$ và $y \in \mathbb{R}^n$ với trung bình mẫu $\bar{x}, \bar{y}$, hiệp phương sai mẫu hiệu chỉnh và hệ số tương quan Pearson là:

$$
\text{Cov}(x, y) = \frac{1}{n - 1} \sum_{i=1}^{n} (x_i - \bar{x})(y_i - \bar{y}), \qquad r(x, y) = \frac{\text{Cov}(x, y)}{\sqrt{\text{Var}(x) \text{Var}(y)}}
$$

Trong đó:
- $x, y \in \mathbb{R}^n$ là hai vector đặc trưng 1D cùng độ dài $n \ge 2$.
- Mẫu số $n - 1$ tương ứng với hiệu chỉnh Bessel (`ddof=1` trong NumPy), giúp ước lượng phương sai và hiệp phương sai từ mẫu nhỏ không bị chệch thấp hơn giá trị thật của tổng thể.
- Hệ số tương quan $r(x, y) \in [-1, 1]$ chuẩn hóa hiệp phương sai về dạng không thứ nguyên (trong đó $\text{Var}(x)$ và $\text{Var}(y)$ cũng dùng mẫu số hiệu chỉnh $n - 1$ để khớp với $\text{Cov}(x, y)$), với giả định $\text{Var}(x) > 0$ và $\text{Var}(y) > 0$.

### Phân phối chuẩn Gaussian

Với biến ngẫu nhiên liên tục $X \in \mathbb{R}$ tuân theo phân phối chuẩn $\mathcal{N}(\mu, \sigma^2)$, hàm mật độ xác suất (PDF) tại điểm $x \in \mathbb{R}$ là:

$$
f(x \mid \mu, \sigma^2) = \frac{1}{\sqrt{2\pi \sigma^2}} \exp\left(-\frac{(x - \mu)^2}{2\sigma^2}\right)
$$

Trong đó:
- $\mu \in \mathbb{R}$ là tham số tâm (kỳ vọng lý thuyết).
- $\sigma > 0$ là độ lệch chuẩn lý thuyết ($\sigma^2 > 0$ là phương sai).
- Đầu ra $f(x \mid \mu, \sigma^2) > 0$ là mật độ xác suất (có thể lớn hơn `1` nếu $\sigma$ rất nhỏ, nhưng tích phân trên toàn trục thực luôn bằng `1`).

Một tính chất hữu ích của phân phối chuẩn là quy tắc `68-95-99.7`: khoảng `68.27%` xác suất nằm trong $[\mu - \sigma, \mu + \sigma]$, `95.45%` nằm trong $[\mu - 2\sigma, \mu + 2\sigma]$, và `99.73%` nằm trong $[\mu - 3\sigma, \mu + 3\sigma]$.

## Ví dụ tính bằng tay

### Ví dụ 1: Cập nhật xác suất thư rác bằng định lý Bayes

Giả sử trong hộp thư đến của công ty, tỷ lệ thư rác nền là $P(Y = 1) = 0.20$, nên tỷ lệ thư bình thường là $P(Y = 0) = 0.80$. Gọi sự kiện $X = 1$ là email có chứa từ `"khuyến mãi"`. Từ dữ liệu lịch sử, ta đo được $P(X = 1 \mid Y = 1) = 0.75$ và $P(X = 1 \mid Y = 0) = 0.10$.

1. Tính xác suất biên $P(X = 1)$ bằng quy tắc xác suất toàn phần:
   $$P(X = 1) = 0.75 \times 0.20 + 0.10 \times 0.80 = 0.15 + 0.08 = 0.23$$
2. Tính xác suất hậu nghiệm là thư rác khi email chứa từ khóa:
   $P(Y = 1 \mid X = 1) = \frac{0.15}{0.23} \approx 0.652174$ (tức $65.22\%$).
3. Tính xác suất hậu nghiệm là thư bình thường:
   $P(Y = 0 \mid X = 1) = \frac{0.08}{0.23} \approx 0.347826$ (tức $34.78\%$).

Dù $75\%$ thư rác chứa từ khóa, vẫn có tới $34.78\%$ khả năng một email chứa từ `"khuyến mãi"` thực chất là thư bình thường vì số lượng thư bình thường ban đầu chiếm đa số ($80\%$). Nếu tỷ lệ thư rác nền giảm xuống chỉ còn $P(Y = 1) = 0.02$, xác suất hậu nghiệm chỉ còn $P(Y = 1 \mid X = 1) = \frac{0.75 \times 0.02}{0.75 \times 0.02 + 0.10 \times 0.98} = \frac{0.015}{0.113} \approx 0.132743$.

### Ví dụ 2: Kỳ vọng, phương sai rời rạc và hiệp phương sai mẫu

Xét số cảnh báo máy chủ mỗi ngày $Z \in \{0, 1, 2\}$ với phân phối $P(Z = 0) = 0.5$, $P(Z = 1) = 0.3$ và $P(Z = 2) = 0.2$.
1. Kỳ vọng: $\mathbb{E}[Z] = 0(0.5) + 1(0.3) + 2(0.2) = 0.7$.
2. Mô-men bậc hai: $\mathbb{E}[Z^2] = 0^2(0.5) + 1^2(0.3) + 2^2(0.2) = 0.3 + 0.8 = 1.1$.
3. Phương sai: $\text{Var}(Z) = 1.1 - 0.7^2 = 1.1 - 0.49 = 0.61$, suy ra độ lệch chuẩn $\sigma_Z = \sqrt{0.61} \approx 0.781025$.

Tiếp theo, xét $n = 4$ yêu cầu API có kích thước gói tin $x = [1, 2, 3, 4]$ (MB) và thời gian xử lý $y = [2, 4, 5, 9]$ (ms).
1. Trung bình mẫu: $\bar{x} = 2.5$ và $\bar{y} = 5.0$.
2. Độ lệch so với trung bình: $x - \bar{x} = [-1.5, -0.5, 0.5, 1.5]$ và $y - \bar{y} = [-3.0, -1.0, 0.0, 4.0]$.
3. Phương sai mẫu hiệu chỉnh (`ddof=1`, chia cho $n - 1 = 3$):
   $$\text{Var}(x) = \frac{2.25 + 0.25 + 0.25 + 2.25}{3} = \frac{5.0}{3} \approx 1.666667, \quad \text{Var}(y) = \frac{9 + 1 + 0 + 16}{3} = \frac{26}{3} \approx 8.666667$$
4. Hiệp phương sai mẫu và tương quan Pearson:
   $$\text{Cov}(x, y) = \frac{(-1.5)(-3.0) + (-0.5)(-1.0) + (0.5)(0.0) + (1.5)(4.0)}{3} = \frac{4.5 + 0.5 + 0 + 6.0}{3} = \frac{11}{3} \approx 3.666667$$
   $$r(x, y) = \frac{11/3}{\sqrt{(5/3)(26/3)}} = \frac{11}{\sqrt{130}} \approx 0.964764$$

## Các bước hoạt động

Quy trình áp dụng xác suất và thống kê vào một bài toán dữ liệu thường gồm bốn bước:

1. **Xác định không gian biến ngẫu nhiên**: Phân biệt biến rời rạc (nhãn lớp, số lượt đếm) và biến liên tục (thời gian, tọa độ, giá trị pixel).
2. **Định rõ xác suất tiên nghiệm và hàm hợp lý**: Khi làm suy luận Bayes, luôn tính mẫu số xác suất biên $P(X)$ bằng cách cộng qua toàn bộ các lớp thay vì chỉ lấy tử số.
3. **Tính toán thống kê mô tả đúng bậc tự do**: Dùng `ddof=1` khi ước lượng phương sai hoặc hiệp phương sai từ một mẫu dữ liệu nhỏ để đại diện cho tổng thể, và kiểm tra mẫu số khác `0` trước khi tính tương quan.
4. **Kiểm chứng bằng mô phỏng cố định seed**: Khởi tạo `np.random.default_rng(42)` để mô phỏng lấy mẫu lặp lại và xác minh kết quả lý thuyết khớp với thực nghiệm.

## Đọc hiểu code mẫu

File `examples/foundations/fnd-06.py` cài đặt ba khối hàm tương ứng trực tiếp với các phần lý thuyết vừa học:

- **Khối 1 (`bayes_posterior`)**: Kiểm tra các xác suất đầu vào nằm trong `[0, 1]`, tính `evidence` theo quy tắc xác suất toàn phần rồi chuẩn hóa hai hậu nghiệm `posterior_pos` và `posterior_neg`. Kết quả thực tế in ra `P(X=1) = 0.2300`, `P(Spam | X=1) = 0.652174` và minh họa thêm trường hợp `prior=0.02` khiến hậu nghiệm tụt xuống `0.132743`.
- **Khối 2 (`discrete_moments` và `sample_covariance_and_corr`)**: Hàm `discrete_moments` kiểm tra phân phối xác suất hợp lệ (không âm và có tổng bằng `1`), sau đó trả về `E[Z] = 0.7000`, `Var(Z) = 0.6100` và `std(Z) = 0.781025`. Hàm `sample_covariance_and_corr` tự tính phương sai hiệu chỉnh, hiệp phương sai và tương quan Pearson cho hai vector `x, y`, đồng thời dùng `np.isclose` đối chiếu với `np.cov(x, y, ddof=1)` và `np.corrcoef(x, y)`. Kết quả `Cov(x, y) = 3.666667` và `Pearson r = 0.964764` khớp hoàn toàn với phần tính bằng tay.
- **Khối 3 (`gaussian_pdf` và `simulate_lln`)**: Tính mật độ của phân phối chuẩn chuẩn hóa $\mathcal{N}(0, 1)$ tại `[-1, 0, 1, 2]` cho ra `[0.241971, 0.398942, 0.241971, 0.053991]`. Sau đó, hàm `simulate_lln` lấy mẫu ngẫu nhiên từ $\mathcal{N}(\mu=10.0, \sigma^2=4.0)$ với `SEED = 42`. Khi cỡ mẫu tăng từ `50` lên `500` và `10000`, cặp ước lượng `(mean_hat, var_hat)` tiến dần từ `(10.1824, 2.3610)` qua `(9.9461, 3.9060)` tới `(9.9768, 4.0550)`, sát với giá trị lý thuyết `(10.0, 4.0)`.

## Khi nào nên sử dụng?

Bạn nên dùng suy luận Bayes khi cần kết hợp tri thức nền (tỷ lệ lớp trong thực tế) với bằng chứng quan sát mới, đặc biệt trong bài toán phân loại văn bản Naive Bayes, chẩn đoán y tế, phát hiện bất thường hoặc khi dữ liệu có sự mất cân bằng lớp nghiêm trọng.

Các chỉ số thống kê như kỳ vọng, phương sai, hiệp phương sai và mô hình phân phối chuẩn phù hợp cho bước khám phá phân bố đặc trưng, chuẩn hóa dữ liệu đầu vào, phát hiện đa cộng tuyến giữa các cột đặc trưng và xây dựng hàm mất mát dạng hợp lý cực đại trong khóa Học máy (Machine Learning). Ngược lại, nếu dữ liệu có dạng phân phối lệch mạnh nhiều đỉnh hoặc chứa nhiều giá trị ngoại lai cực đoan, trung vị (median) và khoảng tứ phân vị (IQR) sẽ ổn định hơn trung bình và độ lệch chuẩn.

## Lỗi thường gặp

- **Đánh đồng $P(Y \mid X)$ với $P(X \mid Y)$ và bỏ qua xác suất tiên nghiệm**: Sai lầm này gọi là ngụy biện tỷ lệ nền (base-rate fallacy). Nếu một hệ thống báo động có độ nhạy $99\%$ và tỷ lệ báo nhầm trên trường hợp bình thường là $5\%$ (ví dụ $P(X = 1 \mid Y = 0) = 0.05$), nhưng tỷ lệ sự cố thật chỉ là $0.1\%$, phần lớn cảnh báo phát ra vẫn là báo động giả nếu ta quên nhân với $P(Y)$.
- **Nhầm lẫn `ddof=0` và `ddof=1` trong NumPy**: Mặc định `np.var(x)` và `np.std(x)` dùng `ddof=0` (chia cho $n$), trong khi `np.cov(x, y)` mặc định dùng `ddof=1` (chia cho $n - 1$). Nếu tự tính hệ số tương quan bằng cách lấy `np.cov` chia cho tích của `np.std(..., ddof=0)`, kết quả sẽ bị lệch đi một hệ số $\frac{n}{n - 1}$ trên mẫu nhỏ.
- **Suy diễn độc lập từ tương quan bằng `0`**: Hai biến có $\text{Cov}(X, Y) = 0$ chỉ nghĩa là không có quan hệ *tuyến tính*, chứ không đảm bảo chúng độc lập về mặt thống kê. Ví dụ, nếu $X$ đối xứng quanh `0` và $Y = X^2$, hai biến phụ thuộc hoàn toàn nhưng $\text{Cov}(X, Y) = 0$.
- **Quên cố định seed khi mô phỏng ngẫu nhiên**: Không truyền `SEED` vào `np.random.default_rng(SEED)` khiến kết quả thực nghiệm thay đổi sau mỗi lần chạy, làm khó kiểm lỗi và không thể tái lập.

## Bài tập

Hoàn thành bốn câu hỏi trắc nghiệm và bài tập lập trình viết hàm `bayes_multi_class_posterior(priors, likelihoods)` để tính phân phối hậu nghiệm cho bài toán nhiều hơn 2 lớp ngay bên dưới.

## Tóm tắt

- Định lý Bayes $P(Y \mid X) = \frac{P(X \mid Y) P(Y)}{P(X)}$ cho phép cập nhật xác suất từ tiên nghiệm sang hậu nghiệm khi có bằng chứng mới, trong đó mẫu số $P(X)$ là tổng qua mọi lớp.
- Kỳ vọng $\mathbb{E}[Z]$ đo vị trí trung tâm, phương sai $\text{Var}(Z)$ đo độ phân tán, còn hiệp phương sai $\text{Cov}(x, y)$ và tương quan Pearson $r \in [-1, 1]$ đo mức độ liên hệ tuyến tính giữa hai biến.
- Khi ước lượng phương sai và hiệp phương sai từ tập mẫu nhỏ, hiệu chỉnh Bessel (`ddof=1`) giúp tránh ước lượng thấp hơn giá trị tổng thể.
- Theo Luật số lớn, trung bình và phương sai thực nghiệm của các mẫu độc lập tiến dần về giá trị lý thuyết của phân phối gốc khi kích thước mẫu tăng lên.

## Tài liệu tham khảo

- Giáo trình *Mathematics for Machine Learning* (nguồn `mml`), Chương 6: *Probability and Distributions* tại https://mml-book.github.io/.
- Giáo trình *Dive into Deep Learning* (nguồn `d2l`), Chương 2, Mục 2.6: *Probability and Statistics* tại https://d2l.ai/.
