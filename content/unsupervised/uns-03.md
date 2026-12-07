---
id: uns-03
slug: gmm-cluster-evaluation
course: unsupervised
order: 3
title: Gaussian Mixture Model và đánh giá phân cụm không nhãn
englishTitle: GMM & Unsupervised Evaluation
difficulty: intermediate
estimatedMinutes: 13
prerequisites: [ml-22, ml-23]
tags: [gmm, bic, aic, silhouette]
sources: [sklearn, islp]
libraries: [scikit-learn, matplotlib]
objectives:
  - Phân biệt gán cụm cứng (K-Means) và xác suất thuộc cụm mềm cho cụm hình elip bằng GaussianMixture.
  - Dùng BIC, AIC, Silhouette và Davies-Bouldin khi không có nhãn thật để đánh giá.
  - Kiểm tra tính ổn định cụm qua các hạt giống và phân vùng dữ liệu khác nhau.
playground: null
isSupplementary: false
---

<!-- tier:quick -->

## Bài toán thực tế

Khi phân khúc `500` khách hàng trên `datasets/customer_rfm.csv`, nhiều khách hàng nằm đúng vùng giao thoa giữa nhóm "Phổ thông năng động" và nhóm "Ngủ đông" (ví dụ mới mua vừa phải nhưng tần suất giảm dần). Nếu dùng `KMeans`, thuật toán ép cứng mỗi khách hàng vào đúng 1 cụm duy nhất với ranh giới hình cầu thẳng, khiến bộ phận marketing không biết độ chắc chắn của phân khúc và dễ bỏ lỡ các cụm có hình elip nghiêng theo mối tương quan giữa tần suất và chi tiêu. **Gaussian Mixture Model (`GaussianMixture`)** giải quyết vấn đề này bằng **phân cụm mềm (`predict_proba`)** và ma trận hiệp phương sai hình elip, kết hợp các tiêu chí **BIC, AIC, Silhouette và Davies-Bouldin** để đánh giá khách quan khi hoàn toàn không có nhãn thật.

## Lý thuyết đủ dùng

**Gaussian Mixture Model (GMM)** giả định dữ liệu sinh ra từ tổ hợp $K$ phân phối chuẩn nhiều chiều, mỗi thành phần $k$ có trọng số tiên nghiệm $\pi_k$, vector trung bình $\mu_k$ và ma trận hiệp phương sai $\Sigma_k$:

$$
p(x) = \sum_{k=1}^{K} \pi_k \, \mathcal{N}(x \mid \mu_k, \Sigma_k), \qquad \gamma_{ik} = P(z_i = k \mid x_i) = \frac{\pi_k \, \mathcal{N}(x_i \mid \mu_k, \Sigma_k)}{\sum_{m=1}^{K} \pi_m \, \mathcal{N}(x_i \mid \mu_m, \Sigma_m)}
$$

Thuật toán **EM (Expectation-Maximization)** lặp luân phiên hai bước: pha **E** tính xác suất hậu nghiệm mềm $\gamma_{ik}$ (`predict_proba`) để biết mỗi khách hàng thuộc cụm $k$ bao nhiêu phần trăm; pha **M** cập nhật lại $(\pi_k, \mu_k, \Sigma_k)$ theo trọng số $\gamma_{ik}$.

![Sơ đồ Gaussian Mixture Model, chọn số cụm bằng BIC và AIC, và đánh giá không nhãn bằng Silhouette và Davies-Bouldin](/diagrams/uns-03.svg)

**Quan sát hình:** Khối 1 đối chiếu phân cụm cứng mặt cầu của K-Means với phân cụm mềm hình elip của GMM, cho phép phát hiện các điểm vùng ranh giới như `P(z=0|x)=0.58, P(z=1|x)=0.42`. Khối 2 vẽ đường cong **BIC** và **AIC** theo số thành phần $K$ để chọn điểm cực tiểu cân bằng giữa độ khớp xác suất ($\ln \hat{L}$) và độ phức tạp mô hình ($p$ tham số). Khối 3 tổng hợp bộ công cụ đánh giá khi không có nhãn thật: **Silhouette** (càng cao càng tốt), **Davies-Bouldin** (càng thấp càng tốt) và kiểm tra ổn định cụm qua nhiều hạt giống ngẫu nhiên.

**Đầu vào và đầu ra:** Đầu vào là ma trận đặc trưng số đã chuẩn hóa `StandardScaler` kích thước `(n_samples, n_features)`; đầu ra gồm nhãn cụm cứng `predict(X)`, ma trận xác suất mềm `predict_proba(X)` kích thước `(n_samples, K)`, cùng điểm `bic(X)` và `aic(X)`.

**Bốn kiểu `covariance_type` trong `GaussianMixture`:**
- **`spherical`:** Mỗi cụm có 1 phương sai chung cho mọi chiều (tạo mặt cầu giống K-Means nhưng vẫn có xác suất mềm).
- **`diag`:** Cụm hình elip nhưng các trục song song với trục tọa độ (bỏ qua tương quan chéo giữa các biến).
- **`tied`:** Mọi cụm dùng chung một ma trận hiệp phương sai $\Sigma$ (các elip cùng hướng và cùng kích thước).
- **`full`:** Mỗi cụm có ma trận $\Sigma_k$ riêng biệt linh hoạt nhất, bắt chuẩn các cụm kéo dài lệch góc và khác độ rộng, nhưng nhiều tham số nên cần `reg_covar` chống suy biến và dễ quá khớp nếu $K$ quá lớn trên tập nhỏ.

**Khi nào nên dùng và không nên dùng:**
- **Nên dùng:** Khi các cụm có dạng elip kéo nghiêng do các cột tương quan (như `frequency` và `monetary_million`), cần xác suất thuộc cụm (`predict_proba`) để xử lý ca giao thoa, hoặc cần tiêu chí thống kê (`BIC`, `AIC`) chọn $K$.
- **Không nên dùng:** Khi cụm cong phi tuyến (hình trăng khuyết) hoặc số chiều quá cao vượt quá số mẫu ($d \gg n$) làm ước lượng ma trận hiệp phương sai `full` bị suy biến.

## Thư viện sử dụng

| Thư viện | Công dụng trong bài toán | API chính | Input / Output | Tham số & lỗi phổ biến | Thay thế khi cần |
| --- | --- | --- | --- | --- | --- |
| `scikit-learn` ([tài liệu](https://scikit-learn.org/stable/modules/mixture.html)) | Huấn luyện GMM với 4 kiểu hiệp phương sai, chọn BIC/AIC và đo Silhouette/Davies-Bouldin | `GaussianMixture`, `.predict_proba`, `.bic`, `.aic`, `silhouette_score`, `davies_bouldin_score`, `calinski_harabasz_score` | `X_scaled` `(n, d)` -> xác suất `(n, K)` & chỉ số đánh giá | Đặt `n_init=1` dễ kẹt cực tiểu; quên `reg_covar=1e-5` khi dùng `full` trên cụm nhỏ dễ báo lỗi ma trận không xác định dương; lưu ý BIC thấp hơn là tốt hơn (ngược với Silhouette) | `BayesianGaussianMixture` tự co bớt thành phần thừa |
| `matplotlib` ([tài liệu](https://matplotlib.org/stable/)) | Vẽ đường cong `BIC`/`AIC` theo $K$ và `covariance_type` | `plt.subplots`, `ax.plot` | Bảng kết quả `BIC` -> biểu đồ chữ U | Nhầm lẫn chiều tối ưu của BIC (min) với Silhouette (max) trên cùng trục | `seaborn.lineplot` |

## Workflow thực tế

Quy trình dùng GMM và đánh giá phân cụm khi không có nhãn thật gồm 6 bước:

1. **Chuẩn hóa dữ liệu bằng `StandardScaler`:** Đưa các biến RFM về trung bình `0`, phương sai `1` để tránh sai lệch độ rộng elip và giúp bước khởi tạo `kmeans` bên trong EM ổn định.
2. **Quét ma trận `(covariance_type, K)` theo `BIC` và `AIC`:** Thử 4 kiểu hiệp phương sai `["spherical", "diag", "tied", "full"]` qua $K = 2 \dots 7$ với `n_init=5` và `reg_covar=1e-5`. Quan sát nơi `BIC` đạt đáy hoặc chững lại (vì `AIC` phạt nhẹ hơn nên thường tiếp tục chọn $K$ lớn hơn `BIC`).
3. **Đánh giá chéo khi thiếu nhãn bằng đa chỉ số:** Không bao giờ chỉ nhìn một chỉ số. Kết hợp `silhouette_score` (cao hơn tốt hơn), `davies_bouldin_score` (thấp hơn tốt hơn, đo tỷ số độ tán nội cụm trên khoảng cách giữa các tâm) và `calinski_harabasz_score`. Nhớ rằng Silhouette có xu hướng ưu ái cụm cầu như `KMeans` hơn cụm elip `GMM (full)`.
4. **Kiểm tra độ ổn định cụm (Cluster Stability):** Chạy lại `GaussianMixture` qua ít nhất `5` `random_state` khác nhau (hoặc trên các mẫu con 80% bootstrap) và đo `adjusted_rand_score` (`ARI`) giữa các lần chạy. Nếu `ARI` thấp (`< 0.70`), cấu trúc $K$ cụm chưa ổn định.
5. **Khai thác xác suất mềm `predict_proba`:** Lọc những khách hàng có `max(predict_proba) < 0.80` làm nhóm ranh giới giao thoa để gửi thông điệp thử nghiệm A/B thay vì gán nhãn cứng nhắc.
6. **Đối chiếu ý nghĩa nghiệp vụ:** Kiểm tra giá trị gốc của các tâm cụm như ở `ml-22` để xác nhận giá trị thực tiễn.

## Tổng kết nhanh

- **Khi nào dùng:** Khi cụm mang hình elip kéo dài, các biến đầu vào tương quan, hoặc bài toán cần **xác suất mềm `predict_proba`** thay vì nhãn cứng `0/1`.
- **Chọn mô hình không nhãn bằng BIC/AIC:** `BIC = -2 ln(L) + p ln(n)` phạt độ phức tạp $p$ mạnh hơn `AIC = -2 ln(L) + 2p`, giúp chọn $K$ gọn gàng tránh quá khớp; giá trị càng nhỏ càng tốt.
- **Đa chỉ số đánh giá hình học:** Kết hợp `silhouette_score` (cao hơn là tốt), `davies_bouldin_score` (thấp hơn là tốt) và kiểm tra ổn định `ARI` qua nhiều seed.
- **Hiểu thiên vị của chỉ số:** Silhouette ưu tiên các cụm hình cầu tách rời theo Euclid; nếu `GMM (full)` có `BIC` thấp vượt trội trên cụm elip nhưng `Silhouette` hơi thấp hơn `KMeans`, đừng vội kết luận `GMM` kém hơn.
- **Cài đặt an toàn:** Luôn đặt `n_init >= 5` và `reg_covar=1e-5` khi dùng `covariance_type="full"`.

<!-- tier:practice -->

## Giải thích code mẫu theo khối

Script mẫu đầy đủ tại [uns-03.py](file:///C:/Users/LaptopK1/Downloads/GitHub_BengBeng/LearnAIWithTung/examples/unsupervised/uns-03.py) chạy trên cả bài toán cụm elip bất đẳng hướng và dữ liệu thực tế `datasets/customer_rfm.csv`:

1. **Khối cụm elip và xác suất mềm (`compare_kmeans_vs_gmm_elliptical`):** Tạo 3 cụm Gaussian phân bố thành 3 dải elip song song nghiêng chéo nhau, sau đó so sánh `ARI` của `KMeans` vs `GaussianMixture(covariance_type="full")` và tìm điểm giao thoa có `max(predict_proba)` thấp nhất.
2. **Khối chọn mô hình theo BIC & AIC (`select_gmm_by_bic_aic`):** Trên `customer_rfm.csv` đã chuẩn hóa, duyệt 4 loại `covariance_type` và `K = 2..7`, lưu lại `bic`, `aic`, `silhouette` và `davies_bouldin` vào `DataFrame` đối chiếu.
3. **Khối đánh giá không nhãn (`compare_unsupervised_evaluators`):** So sánh trực tiếp 4 mô hình (`KMeans`, `Agglomerative ward`, `GMM tied`, `GMM full`) tại `K=4` trên cả ba thước đo không giám sát: `Silhouette`, `Davies-Bouldin` và `Calinski-Harabasz`.
4. **Khối kiểm tra ổn định và ca ranh giới (`check_gmm_stability`):** Chạy lại `GMM (full, K=4)` qua 5 hạt giống `[42, 101, 202, 303, 404]` để đo `Mean ARI` và liệt kê các khách hàng thực tế có xác suất chắc chắn dưới `80%`.

## Đọc kết quả thực tế

Khi chạy `examples/unsupervised/uns-03.py`, từng khối thí nghiệm trả về các kết quả rất rõ ràng:

1. **Thất bại của K-Means trên cụm elip chéo nhau:**
   - Khi 3 cụm kéo dài chéo nhau, `KMeans` dùng khoảng cách Euclid đẳng hướng cắt ngang các dải elip nên sụp đổ xuống `ARI = 0.0554`.
   - `GaussianMixture (covariance_type="full")` khớp chuẩn góc nghiêng của ma trận hiệp phương sai, đạt `ARI = 0.9474`, đồng thời phát hiện `23` điểm nằm ở vùng giao thoa (`max_prob < 0.80`), trong đó điểm ranh giới nhất có vector xác suất `[0.483, 0.517, 0.0]`.
2. **Chọn mô hình trên `datasets/customer_rfm.csv` theo BIC và AIC:**
   - Với `covariance_type="full"`, `BIC` giảm dần từ `2786.53` (`K=2`) xuống `1625.23` (`K=4`), chạm đáy toàn cục ở `K=6` (`BIC = 1042.76`) rồi tăng ngược lên `1093.85` ở `K=7`.
   - Trong khi đó, `AIC` tiếp tục giảm tới `K=7` (`AIC = 655.53` so với `667.66` ở `K=6`) do án phạt độ phức tạp yếu hơn `BIC`. Điều này minh họa trực tiếp lý do ưu tiên `BIC` khi muốn tránh chia vụn quá nhiều cụm.
3. **Mâu thuẫn thú vị giữa chỉ số hình học và xác suất tại `K=4`:**
   - `KMeans (k=4)`: `Silhouette = 0.4410`, `Davies-Bouldin = 0.8266`, `Calinski-Harabasz = 526.52`.
   - `Agglomerative (ward, k=4)`: `Silhouette = 0.4428`, `Davies-Bouldin = 0.8283`, `Calinski-Harabasz = 503.48`.
   - `GMM (tied, k=4)`: đạt **`Davies-Bouldin = 0.8078` (thấp nhất, tốt nhất toàn bảng)** cùng `Silhouette = 0.4427`.
   - `GMM (full, k=4)`: `Silhouette = 0.3916` và `Davies-Bouldin = 0.9058` trông thấp hơn một chút so với K-Means vì các cụm elip kéo dài có khoảng cách Euclid tới mép cụm khác gần hơn, dù xác suất log-likelihood khớp dữ liệu cao hơn nhiều.
4. **Độ ổn định và khách hàng giao thoa trên RFM (`K=4, full`):**
   - Chạy qua 5 seed khác nhau đạt `Mean ARI = 0.9824` (`min = 0.9387`), chứng tỏ phân hoạch 4 cụm rất bền vững.
   - Chỉ có `12/500` khách hàng (`2.4%`) rơi vào vùng giao thoa `P_max < 0.80`, tiêu biểu như `KH1075` (`recency=70, freq=4, monetary=8.83tr`) chỉ đạt `max_prob = 0.5121` (nằm đúng ranh giới giữa hai phân khúc).

## AI Coding Practice

Prompt giao việc chuẩn cho AI coding assistant thực hiện chọn mô hình GMM và đánh giá không nhãn:

```text
Tôi có dữ liệu khách hàng datasets/customer_rfm.csv với 4 cột số [recency_days, frequency, monetary_million, avg_basket].
Hãy viết script Python dùng scikit-learn và matplotlib:
1. Chuẩn hóa 4 cột bằng StandardScaler().
2. Duyệt GaussianMixture với covariance_type trong ["spherical", "diag", "tied", "full"] và n_components từ 2 đến 7 (n_init=5, reg_covar=1e-5, random_state=42), tính BIC, AIC, silhouette_score và davies_bouldin_score.
3. Vẽ biểu đồ BIC theo K cho 4 covariance_type và chọn cấu hình tối ưu theo BIC.
4. Tại K=4, so sánh KMeans, AgglomerativeClustering(ward), GMM(tied) và GMM(full) theo Silhouette, Davies-Bouldin và Calinski-Harabasz; sau đó lọc các khách hàng có max(predict_proba) < 0.80 và kiểm tra ARI qua 5 random_state.
```

**Checklist kiểm chứng code AI tạo ra trước khi tin tưởng:**
- [ ] Có chạy `StandardScaler` trước `GaussianMixture` và không đưa `customer_id` vào dữ liệu fit không?
- [ ] Có đặt `n_init >= 5` và `reg_covar >= 1e-6` (hoặc `1e-5`) để tránh hội tụ xấu hoặc lỗi ma trận hiệp phương sai suy biến không?
- [ ] Code có chọn cực tiểu (`idxmin()`) cho `BIC`, `AIC` và `davies_bouldin_score` (thay vì nhầm sang `idxmax()`) và chọn cực đại cho `silhouette_score` không?
- [ ] Khi đánh giá khi thiếu nhãn thật, tác giả có kiểm tra thêm độ ổn định cụm qua nhiều hạt giống hoặc phân mẫu thay vì chỉ nhìn một con số Silhouette đơn lẻ không?

<!-- tier:deep -->

## Kiến thức chuyên sâu (Tùy chọn)

Thuật toán **EM cho Gaussian Mixture Model** tối đa hóa hàm log-likelihood biên $\ln p(X \mid \pi, \mu, \Sigma) = \sum_{i=1}^n \ln \sum_{k=1}^K \pi_k \mathcal{N}(x_i \mid \mu_k, \Sigma_k)$ thông qua cực tiểu hóa cận dưới ELBO (Evidence Lower Bound). Ở mỗi bước lặp, cập nhật pha **M** tính ra tham số giải tích đóng từ tổng trách nhiệm mềm $N_k = \sum_{i=1}^n \gamma_{ik}$:

$$
\mu_k^{\text{new}} = \frac{1}{N_k}\sum_{i=1}^{n} \gamma_{ik} x_i, \qquad \Sigma_k^{\text{new}} = \frac{1}{N_k}\sum_{i=1}^{n} \gamma_{ik} (x_i - \mu_k^{\text{new}})(x_i - \mu_k^{\text{new}})^\top + \epsilon_{\text{reg}} I, \qquad \pi_k^{\text{new}} = \frac{N_k}{n}
$$

Trong `scikit-learn`, `GaussianMixture.bic(X)` và `aic(X)` được định nghĩa với $p$ là tổng số tham số tự do (phụ thuộc mạnh vào `covariance_type`, với `full` là $K\frac{d(d+1)}{2} + Kd + (K-1)$):

$$
\text{AIC} = -2\ln\hat{L} + 2p, \qquad \text{BIC} = -2\ln\hat{L} + p\ln(n)
$$

Ngoài BIC/AIC, **Davies-Bouldin Index** đánh giá hình học nội cụm mà không cần nhãn bằng trung bình độ chồng lấn tệ nhất giữa từng cụm $i$ và cụm giống nó nhất $j \neq i$:

$$
\text{DB} = \frac{1}{K}\sum_{i=1}^{K}\max_{j \neq i}\frac{s_i + s_j}{d(\mu_i, \mu_j)}
$$

Trong đó $s_i$ là khoảng cách trung bình các điểm cụm $i$ tới tâm $\mu_i$, nên $\text{DB}$ càng gần `0` cho thấy các cụm càng gọn và tâm cụm càng tách xa nhau.

## Tài liệu chính thức và tham khảo

- scikit-learn Developers (`sklearn`), *2.1 Gaussian mixture models (`GaussianMixture`)* và *2.3.11 Clustering performance evaluation (`silhouette_score`, `davies_bouldin_score`, `calinski_harabasz_score`)*.
- Gareth James et al. (`islp`), *An Introduction to Statistical Learning: with Applications in Python*, Chương 12 (Unsupervised Learning).
- Christopher M. Bishop (2006), *Pattern Recognition and Machine Learning*, Chương 9: Mixture Models and EM.
