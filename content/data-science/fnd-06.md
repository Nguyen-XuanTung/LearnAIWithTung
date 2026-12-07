---
id: fnd-06
slug: probability-and-statistics
course: data-science
order: 7
title: Chuyên sâu: Xác suất, Bayes và phân phối
englishTitle: Optional Deep Dive: Probability & Bayes
difficulty: intermediate
estimatedMinutes: 13
prerequisites: [fnd-02]
tags: [probability, bayes, distributions]
sources: [mml, d2l]
libraries: [numpy, scipy]
objectives:
  - Hiểu xác suất có điều kiện, định lý Bayes và ý nghĩa phân phối chuẩn/Bernoulli.
  - Liên hệ hàm hợp lý cực đại (MLE) với hàm mất mát MSE và Cross-Entropy.
playground: probability-sampling
isSupplementary: true
---

<!-- tier:quick -->

## Hiểu nhanh

**Đây là gì?** Xác suất định lượng mức độ bất định khi dữ liệu có nhiễu, còn thống kê ước lượng quy luật của tổng thể từ một tập mẫu hữu hạn.

**Dùng để làm gì?** Trong lọc thư rác hay chẩn đoán y tế, một dấu hiệu nhạy cảm không khẳng định chắc chắn `100%` kết luận. Xác suất thống kê giúp cập nhật niềm tin trước bằng chứng mới, đồng thời liên kết trực tiếp hàm mất mát MSE và Cross-Entropy với nguyên lý Hợp lý cực đại (MLE).

**Bản chất hoạt động:** Suy luận Bayes nhân mức độ hợp lý của bằng chứng với tỷ lệ nền (tiên nghiệm) rồi chia cho xác suất biên để tổng hậu nghiệm bằng `1`. Song song đó, kỳ vọng đo tâm phân phối, phương sai đo độ trải quanh tâm, phân phối chuẩn Gaussian và Bernoulli làm nền tảng cho MLE, còn Luật số lớn bảo đảm trung bình mẫu hội tụ về giá trị thật khi cỡ mẫu `N` tăng.

![Sơ đồ cập nhật xác suất Bayes và phân phối chuẩn Gaussian](/diagrams/fnd-06.svg)

**Quan sát hình:** Bên trái, định lý Bayes kết hợp tiên nghiệm `P(Spam) = 0.20` và hợp lý `P(X=1|Spam) = 0.75` qua mẫu số `P(X=1) = 0.23` ra hậu nghiệm `0.652`; bên phải, đường cong chuẩn Gaussian quanh `mu` chứa `68.3%` xác suất trong `[mu - s, mu + s]`, kèm Luật số lớn khi `N` tăng.

**Công thức quan trọng nhất:** Khi biết tiên nghiệm $P(Y = 1)$ và hợp lý $P(X = 1 \mid Y = 1)$, **định lý Bayes** cập nhật xác suất hậu nghiệm:

$$
P(Y = 1 \mid X = 1) = \frac{P(X = 1 \mid Y = 1) P(Y = 1)}{P(X = 1)}
$$

Tử số cân bằng độ phù hợp của bằng chứng với tỷ lệ nền của lớp $Y = 1$, còn mẫu số $P(X = 1)$ gộp xác suất gặp bằng chứng ở cả hai lớp để chuẩn hóa kết quả về đoạn `[0, 1]`.

**Khi nào nên sử dụng?** Dùng suy luận Bayes khi dữ liệu mất cân bằng lớp hoặc cần kết hợp tỷ lệ nền (Naive Bayes, phát hiện gian lận); dùng kỳ vọng và độ lệch chuẩn cho phân phối gần đối xứng, còn khi dữ liệu lệch nặng hay có ngoại lai hãy dùng trung vị và khoảng tứ phân vị.

**Ví dụ đơn giản nhất:** Nếu tỷ lệ thư rác là `20%`, `75%` thư rác chứa từ `"khuyến mãi"` và `10%` thư thường cũng chứa từ đó, thì `P(X=1) = 0.75*0.20 + 0.10*0.80 = 0.23`. Khi gặp từ khóa này, xác suất email là thư rác chỉ đạt `0.15 / 0.23 = 65.22%` chứ không phải `75%`.

## Tổng kết nhanh

- Định lý Bayes cân bằng giữa tiên nghiệm `P(Y)` và hợp lý `P(X | Y)` thông qua mẫu số chuẩn hóa `P(X)`, giúp tránh ngụy biện tỷ lệ nền.
- Kỳ vọng đo tâm phân phối, phương sai đo độ phân tán (`Var(aZ + b) = a^2 Var(Z)`), còn hiệp phương sai và Pearson `r` đo liên hệ tuyến tính.
- Cực tiểu hóa MSE tương ứng với MLE dưới giả định nhiễu Gaussian; cực tiểu hóa Cross-Entropy tương ứng với MLE dưới phân phối Bernoulli.
- Đồng bộ `ddof=1` khi ước lượng từ mẫu nhỏ và kiểm tra Luật số lớn bằng mô phỏng có `SEED` cố định.

<!-- tier:practice -->

## Cơ chế hoạt động

Mọi quy trình suy luận và tóm tắt dữ liệu ngẫu nhiên trong học máy vận hành dựa trên ba nguyên tắc:

1. **Quy tắc cộng và quy tắc nhân**: Xác suất đồng thời tách thành `P(X, Y) = P(X | Y) P(Y)`, còn xác suất biên `P(X)` thu được bằng cách cộng xác suất đồng thời qua mọi lớp `Y` có thể.
2. **Các mô-men và biến đổi tuyến tính**: Kỳ vọng `E[Z]` là tâm phân phối (cùng đơn vị với `Z`), phương sai `Var(Z)` đo độ phân tán quanh tâm, còn độ lệch chuẩn đưa đơn vị về thang đo ban đầu. Với biến đổi `W = aZ + b`, ta luôn có `E[aZ + b] = a E[Z] + b` và `Var(aZ + b) = a^2 Var(Z)` (cộng hằng số không đổi phương sai).
3. **Luật số lớn (LLN) và mô phỏng tái lập**: Khi số lượng mẫu độc lập tăng lên (`50 -> 500 -> 10,000`), trung bình và phương sai thực nghiệm tiến sát giá trị lý thuyết; luôn cố định `np.random.default_rng(SEED)` để kết quả chạy lại giống hệt nhau.

## Công thức cần nhớ

Xét nhãn $Y \in \{0, 1\}$ và đặc trưng $X \in \{0, 1\}$ với tiên nghiệm $P(Y = 1) \in [0, 1]$, hàm hợp lý $P(X = 1 \mid Y = y) \in [0, 1]$ và xác suất biên $P(X = 1) > 0$. **Định lý Bayes** cập nhật xác suất hậu nghiệm:

$$
P(Y = 1 \mid X = 1) = \frac{P(X = 1 \mid Y = 1) P(Y = 1)}{P(X = 1 \mid Y = 1) P(Y = 1) + P(X = 1 \mid Y = 0) P(Y = 0)}
$$

Mẫu số $P(X = 1)$ chuẩn hóa để tổng hậu nghiệm các lớp bằng `1`; nếu tiên nghiệm $P(Y = 1)$ rất nhỏ, hậu nghiệm sẽ bị kéo giảm mạnh dù hợp lý rất cao.

Với biến ngẫu nhiên rời rạc `Z` nhận giá trị trong $\mathcal{Z} \subset \mathbb{R}$ có hàm khối xác suất $P(Z = z)$ (không âm, tổng bằng `1`), kỳ vọng và phương sai được tính bởi:

$$
\mathbb{E}[Z] = \sum_{z \in \mathcal{Z}} z \, P(Z = z), \qquad \text{Var}(Z) = \mathbb{E}\big[(Z - \mathbb{E}[Z])^2\big] = \mathbb{E}[Z^2] - (\mathbb{E}[Z])^2
$$

Trên mẫu hữu hạn gồm `n >= 2` cặp quan sát $x, y \in \mathbb{R}^n$, **hiệp phương sai mẫu hiệu chỉnh** (`ddof=1`) và **hệ số tương quan Pearson** $r(x, y) \in [-1, 1]$ (giả định $\text{Var}(x), \text{Var}(y) > 0$) là:

$$
\text{Cov}(x, y) = \frac{1}{n - 1} \sum_{i=1}^{n} (x_i - \bar{x})(y_i - \bar{y}), \qquad r(x, y) = \frac{\text{Cov}(x, y)}{\sqrt{\text{Var}(x) \text{Var}(y)}}
$$

Cả $\text{Cov}(x, y)$ lẫn $\text{Var}(x), \text{Var}(y)$ đều phải chia cùng mẫu số `n - 1` để triệt tiêu hệ số lệch kích thước mẫu.

Với biến liên tục tuân theo **phân phối chuẩn Gaussian** $\mathcal{N}(\mu, \sigma^2)$ ($\mu \in \mathbb{R}$, $\sigma > 0$), hàm mật độ xác suất (PDF) tại `x` là:

$$
f(x \mid \mu, \sigma^2) = \frac{1}{\sqrt{2\pi \sigma^2}} \exp\left(-\frac{(x - \mu)^2}{2\sigma^2}\right)
$$

Mật độ luôn dương (có thể lớn hơn `1` nếu $\sigma$ rất nhỏ, nhưng tích phân toàn trục thực bằng `1`) và tuân theo quy tắc `68-95-99.7`: khoảng `68.27%`, `95.45%` và `99.73%` xác suất nằm trong phạm vi 1, 2 và 3 độ lệch chuẩn quanh tâm $\mu$. Với nhãn nhị phân $y \in \{0, 1\}$ theo **phân phối Bernoulli($p$)** có $P(Y = y \mid p) = p^y (1 - p)^{1 - y}$, lấy âm logarit hợp lý trên mẫu thu được trực tiếp hàm mất mát Binary Cross-Entropy: $-\big[y \log p + (1 - y)\log(1 - p)\big]$.

## Ví dụ cụ thể

1. **Bayes cho bộ lọc thư rác**: Với `P(Y=1) = 0.20`, `P(X=1|Y=1) = 0.75`, `P(X=1|Y=0) = 0.10`, ta có `P(X=1) = 0.75*0.20 + 0.10*0.80 = 0.23`, suy ra `P(Y=1|X=1) = 0.15 / 0.23 ≈ 0.6522`. Nếu tỷ lệ thư rác nền giảm xuống `0.02`, hậu nghiệm tụt chỉ còn `0.015 / 0.113 ≈ 0.1327`.
2. **Kỳ vọng và phương sai rời rạc**: Số cảnh báo `Z` nhận `{0, 1, 2}` với xác suất `{0.5, 0.3, 0.2}` cho `E[Z] = 0.7`, `E[Z^2] = 1.1` và `Var(Z) = 1.1 - 0.49 = 0.61` ($\sigma_Z \approx 0.7810$).
3. **Hiệp phương sai và Pearson (`ddof=1`)**: Với `x = [1, 2, 3, 4]` ($\bar{x} = 2.5$) và `y = [2, 4, 5, 9]` ($\bar{y} = 5.0$), chia tổng tích độ lệch `11.0` cho `n - 1 = 3` được `Cov(x, y) = 3.6667`, `Var(x) = 5/3`, `Var(y) = 26/3`, suy ra `r = 11 / sqrt(130) ≈ 0.9648`.

## Code minh họa

Đoạn trích từ `examples/data-science/fnd-06.py` cài đặt cập nhật hậu nghiệm Bayes và tính hiệp phương sai mẫu hiệu chỉnh:

```python
def bayes_posterior(prior: float, likelihood_pos: float, likelihood_neg: float) -> tuple[float, float, float]:
    evidence = likelihood_pos * prior + likelihood_neg * (1.0 - prior)
    if evidence <= 0.0:
        raise ValueError("Xác suất biên P(X=1) bằng 0, không thể chuẩn hóa hậu nghiệm.")
    return (likelihood_pos * prior) / evidence, (likelihood_neg * (1.0 - prior)) / evidence, evidence

def sample_covariance_and_corr(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float, float]:
    n = x.shape[0]
    xc, yc = x - x.mean(), y - y.mean()
    var_x = float(np.sum(xc ** 2) / (n - 1))
    var_y = float(np.sum(yc ** 2) / (n - 1))
    cov_xy = float(np.sum(xc * yc) / (n - 1))
    corr_xy = cov_xy / math.sqrt(var_x * var_y)
    return var_x, var_y, cov_xy, corr_xy
```

## Giải thích code mẫu theo khối

Code đầy đủ trong `examples/data-science/fnd-06.py` gồm ba khối:

1. **Khối `bayes_theorem` (`bayes_posterior`):** Kiểm tra miền xác suất `[0, 1]`, tính xác suất biên `evidence` theo quy tắc xác suất toàn phần rồi chuẩn hóa thành hai xác suất hậu nghiệm.
2. **Khối `moments_cov` (`discrete_moments`, `sample_covariance_and_corr`):** Tính kỳ vọng, phương sai rời rạc và phương sai/hiệp phương sai hiệu chỉnh `n - 1` (`ddof=1`), tự đối chiếu với `np.cov` và `np.corrcoef`.
3. **Khối `gaussian_sampling` (`gaussian_pdf`, `simulate_lln`):** Tính PDF của $\mathcal{N}(\mu, \sigma^2)$ và mô phỏng Luật số lớn trên $\mathcal{N}(10, 2^2)$ qua ba cỡ mẫu `50`, `500`, `10,000` với `np.random.default_rng(42)`.

## Đọc kết quả thực tế

Khi chạy `examples/data-science/fnd-06.py` với `SEED = 42`, output thực tế thu được như sau:

1. **Cập nhật Bayes và ngụy biện tỷ lệ nền:** Khi `prior = 0.20`, `P(X=1) = 0.2300` và `P(Spam | X=1) = 0.652174` (`65.22%`). Khi tỷ lệ thư rác giảm xuống `prior = 0.02`, `P(X=1) = 0.1130` và `P(Spam | X=1)` tụt mạnh xuống `0.132743` (`13.27%`).
2. **Mô-men biến rời rạc `Z`:** `E[Z] = 0.7000`, `Var(Z) = 0.6100`, `std(Z) = 0.781025`.
3. **Hiệp phương sai và Pearson (`ddof=1`):** `Var(x) = 1.666667`, `Var(y) = 8.666667`, `Cov(x, y) = 3.666667`, `Pearson r = 0.964764` (khớp tuyệt đối `np.cov` và `np.corrcoef`).
4. **Mật độ chuẩn và Luật số lớn:** Mật độ chuẩn $\mathcal{N}(0, 1)$ tại `[-1, 0, 1, 2]` là `[0.241971, 0.398942, 0.241971, 0.053991]`. Khi mô phỏng $\mathcal{N}(10, 4)$, `mean_hat` và `var_hat` tiến dần về `(10.0, 4.0)`: từ `(10.1824, 2.3610)` ở `N=50` đến `(9.9461, 3.9060)` ở `N=500` và `(9.9768, 4.0550)` ở `N=10,000`.

## Khi nào nên dùng và sai lầm thường gặp

Dùng suy luận Bayes khi cần kết hợp tỷ lệ nền thực tế với bằng chứng quan sát (như Naive Bayes, chẩn đoán y tế hoặc dữ liệu mất cân bằng), và dùng thống kê Gaussian cho bước chuẩn hóa hay hàm mất mát hợp lý cực đại. Nếu dữ liệu lệch nặng hoặc chứa nhiều điểm ngoại lai, hãy dùng trung vị và khoảng tứ phân vị thay cho trung bình và độ lệch chuẩn.

- **Ngụy biện tỷ lệ nền (base-rate fallacy)**: Đánh đồng `P(Y | X)` với `P(X | Y)` mà quên nhân tiên nghiệm `P(Y)`, dễ tạo hàng loạt báo động giả khi sự cố hiếm.
- **Lệch `ddof=0` và `ddof=1` trong NumPy**: `np.var` mặc định chia cho `n`, còn `np.cov` mặc định chia cho `n - 1`; trộn lẫn hai hàm này khi tự tính tương quan sẽ sai hệ số `n / (n - 1)`.
- **Kết luận độc lập khi `Cov = 0`**: Tương quan bằng `0` chỉ nói không có quan hệ *tuyến tính*, không đảm bảo độc lập thống kê.
- **Quên đặt `SEED`**: Không dùng `np.random.default_rng(SEED)` khiến kết quả mô phỏng thay đổi mỗi lần chạy.

## AI Coding Practice

```text
Tôi có bài toán phát hiện giao dịch gian lận với tỷ lệ nền (base rate) rất thấp (1%).
Hãy viết script Python dùng NumPy và scipy.stats:
1. Xây dựng hàm tính xác suất hậu nghiệm Bayes nhiều lớp nhận mảng priors (tổng = 1) và likelihoods, kiểm tra biên bằng ValueError.
2. Tính mật độ chuẩn PDF và xác suất tích lũy CDF bằng scipy.stats.norm để đối chiếu quy tắc 68-95-99.7.
3. Mô phỏng Monte Carlo N = 10,000 mẫu với np.random.default_rng(42) kiểm chứng Luật số lớn.
```

**Checklist kiểm chứng code AI tạo ra trước khi tin tưởng:**
- [ ] AI có kiểm tra `evidence > 0` và `sum(priors) == 1.0` trước khi tính hậu nghiệm Bayes không?
- [ ] AI có đồng bộ `ddof=1` khi so sánh phương sai mẫu giữa NumPy và `scipy.stats` không?
- [ ] AI có dùng `np.random.default_rng(SEED)` cố định hạt giống để tái lập kết quả mô phỏng không?

<!-- tier:deep -->

## Kiến thức chuyên sâu (Tùy chọn): Hiệu chỉnh Bessel (`ddof=1`), MLE và phản ví dụ tương quan bằng 0

Vì sao khi ước lượng phương sai từ mẫu hữu hạn $x_1, \dots, x_n$ lấy từ tổng thể có trung bình $\mu$ và phương sai $\sigma^2$, ta lại chia cho `n - 1` thay vì `n`? Bởi trung bình mẫu $\bar{x}$ luôn nằm chính giữa đám mây điểm quan sát hơn so với trung bình thật $\mu$, nên tổng bình phương độ lệch quanh $\bar{x}$ bị co nhỏ hơn một chút so với tổng bình phương quanh $\mu$:

$$
\mathbb{E}\left[\sum_{i=1}^{n} (x_i - \bar{x})^2\right] = (n - 1)\sigma^2
$$

Chia cho `n - 1` (hiệu chỉnh Bessel) giúp $\mathbb{E}[s^2] = \sigma^2$, tạo ra bộ ước lượng không chệch. Trong phân loại nhiều đặc trưng $(X_1, \dots, X_d)$, mô hình Naive Bayes đặt giả định các đặc trưng độc lập có điều kiện khi biết nhãn lớp: $P(X_1, \dots, X_d \mid Y) = \prod_{j=1}^d P(X_j \mid Y)$, giúp giảm số tham số cần ước lượng từ cấp số nhân xuống tuyến tính theo `d`.

Về mối liên hệ giữa **Hợp lý cực đại (MLE)** và hàm mất mát học máy: giả sử $y^{(i)} = \hat{y}^{(i)} + \varepsilon^{(i)}$ với nhiễu $\varepsilon^{(i)} \sim \mathcal{N}(0, \sigma^2)$ độc lập đồng phân phối. Cực đại hóa log-likelihood $\sum_{i=1}^n \log f(y^{(i)} \mid \hat{y}^{(i)}, \sigma^2)$ dẫn tới tối thiểu hóa $\sum_{i=1}^n (y^{(i)} - \hat{y}^{(i)})^2$, chính là hàm mất mát **MSE**. Tương tự, với phân phối Bernoulli($\hat{p}^{(i)}$), cực đại hóa log-likelihood cho trực tiếp bài toán tối thiểu hóa **Cross-Entropy**.

Cuối cùng, $\text{Cov}(X, Y) = 0$ không hề kéo theo $X$ và $Y$ độc lập. Xét $X$ lấy ba giá trị `{-1, 0, 1}` với xác suất đều `1/3` và $Y = X^2$. Ta có $\mathbb{E}[X] = 0$, $\mathbb{E}[XY] = \mathbb{E}[X^3] = 0$, nên $\text{Cov}(X, Y) = \mathbb{E}[XY] - \mathbb{E}[X]\mathbb{E}[Y] = 0$ dù `Y` được xác định hoàn toàn bởi `X`.

## Tài liệu chính thức và tham khảo

- Marc Peter Deisenroth, A. Aldo Faisal, Cheng Soon Ong (`mml`), *Mathematics for Machine Learning*, Chương 6: *Probability and Distributions*.
- Aston Zhang, Zachary C. Lipton, Mu Li, Alexander J. Smola (`d2l`), *Dive into Deep Learning*, Chương 2, Mục 2.6: *Probability and Statistics*.
- SciPy Developers (`scipy-docs`), *Statistical functions (`scipy.stats`)*: `norm`, `bernoulli`, `pearsonr`.
