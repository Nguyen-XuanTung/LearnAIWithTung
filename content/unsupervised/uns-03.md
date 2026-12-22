---
id: uns-03
title: Gaussian Mixture Model và đánh giá phân cụm không nhãn
format: lecture
---

Ba nhóm điểm dài và nghiêng, nằm sát cạnh nhau như ba hạt gạo. K-Means chia sai gần hết: chỉ số ARI so với nhóm thật chỉ 0,06. Mô hình hỗn hợp Gauss đạt 0,95, và còn cho biết điểm nào nó chưa chắc.

```figure
cols: 2
phone: 1
/images/fig/ml/gmm-km.png | K-Means: cắt ngang qua cả ba nhóm dài.
/images/fig/ml/gmm-gmm.png | GMM: mỗi nhóm một elip nghiêng, 23 điểm chưa chắc được khoanh.
caption: 450 điểm từ ba phân phối chuẩn có cùng độ nghiêng, đã chuẩn hóa. Elip bao khoảng hai độ lệch chuẩn của mỗi thành phần. Điểm khoanh tròn có xác suất thuộc cụm của nó dưới 0,8.
```

K-Means gán điểm cho tâm gần nhất theo khoảng cách thẳng, nên mỗi cụm thực chất là một vùng tròn quanh tâm. Ba nhóm dài và nghiêng không phải vùng tròn.

**Mô hình hỗn hợp Gauss** (*Gaussian mixture model*, GMM) coi mỗi cụm là một phân phối chuẩn có trung bình, **hiệp phương sai** (hình dạng và độ nghiêng) và trọng số riêng. Thay vì gán cứng, nó cho mỗi điểm một xác suất thuộc từng cụm.

## Tính tay: xác suất thuộc cụm

```figure
/images/fig/ml/gmm-hand.png
caption: Hai thành phần chuẩn, độ lệch chuẩn 1, trọng số bằng nhau. Tại x = 1,5, độ cao của đường xanh là 0,13 và của đường cam là 0,018.
```

Hai thành phần có trung bình 0 và 4, mỗi thành phần trọng số 0,5. Điểm $x = 1{,}5$:

- Độ cao đường xanh: $\varphi(1{,}5) \approx 0{,}13$. Đường cam: $\varphi(1{,}5 - 4) \approx 0{,}018$.
- Xác suất thuộc thành phần 1: $0{,}5 \cdot 0{,}13 / (0{,}5 \cdot 0{,}13 + 0{,}5 \cdot 0{,}018) \approx 0{,}88$.

Điểm $x = 2$ nằm giữa, hai độ cao bằng nhau nên xác suất là 0,5 và 0,5. Đó là điểm "chưa chắc", như các điểm được khoanh ở hình đầu.

## Công thức

$$
\gamma_k(x) = \frac{\pi_k \, \mathcal{N}(x \mid \mu_k, \Sigma_k)}{\sum_{j=1}^{K} \pi_j \, \mathcal{N}(x \mid \mu_j, \Sigma_j)}
$$

$\pi_k$ là trọng số, $\mu_k$ là trung bình, $\Sigma_k$ là ma trận hiệp phương sai của thành phần $k$. Thuật toán **EM** lặp hai bước giống K-Means, nhưng mềm: tính $\gamma_k$ cho mọi điểm, rồi ước lượng lại $\pi_k, \mu_k, \Sigma_k$ theo các xác suất đó.

## Chọn số thành phần bằng BIC

GMM cho ra một **likelihood** (*hợp lý*): dữ liệu "khớp" mô hình tới đâu. Thêm thành phần luôn khớp tốt hơn, nên ta phạt theo số tham số $p$:

$$
\begin{aligned}
\text{BIC} &= -2 \ln L + p \ln n \\[6pt]
\text{AIC} &= -2 \ln L + 2p
\end{aligned}
$$

```figure
/images/fig/ml/gmm-bic.png
caption: BIC và AIC của GMM hiệp phương sai đầy đủ trên 500 khách hàng đã chuẩn hóa, K từ 2 đến 7. Vòng tròn: BIC nhỏ nhất ở K = 6. Ô vuông: AIC nhỏ nhất ở K = 7.
```

Chọn mô hình có BIC nhỏ nhất. Với $n = 500$, $\ln n \approx 6{,}2$ lớn hơn 2 nhiều, nên BIC phạt nặng hơn AIC và thường chọn ít thành phần hơn.

Kiểm tra bằng tay: với 4 cột, mỗi thành phần có 4 số trung bình và 10 số hiệp phương sai, cộng $K - 1$ trọng số, nên $p = 15K - 1$. Ở $K = 6$, $p = 89$ và

$$
\begin{aligned}
\text{BIC} - \text{AIC} &= p(\ln n - 2) \\
&= 89 \times 4{,}215 \approx 375{,}1
\end{aligned}
$$

đúng bằng $1042{,}76 - 667{,}66$ trong bảng kết quả.

## Đánh giá khi không có nhãn

Không có nhãn thật, ta chỉ còn các chỉ số nội tại: **silhouette** (cao tốt), **Davies-Bouldin** (thấp tốt), **Calinski-Harabasz** (cao tốt). Cả ba dựa trên khoảng cách thẳng hoặc độ trải quanh tâm, đúng thứ K-Means tối ưu.

Với ba nhóm ở hình đầu, silhouette của cách chia K-Means là 0,37, còn của chính các nhóm thật chỉ 0,14. Chỉ số không nhãn có thiên kiến riêng; điểm cao chưa có nghĩa là chia đúng.

Thêm hai phép thử: chạy lại với nhiều seed xem nhãn có giữ nguyên không, và đọc ý nghĩa từng cụm có dùng được không.

## Khi nào dùng

- Cụm hình elip, nghiêng hoặc kích thước khác nhau; cần xác suất thay vì nhãn cứng, ví dụ để đánh dấu khách ở vùng giáp ranh.
- Chọn số thành phần bằng BIC, rồi kiểm lại bằng ý nghĩa nghiệp vụ.
- Cụm hình cong hay có nhiều điểm lạc: GMM vẫn giả định mỗi cụm là một khối chuẩn, xem [DBSCAN, HDBSCAN và Hierarchical Clustering](/#/lesson/ml-23).

## Tự kiểm tra

**1.** Cùng hai thành phần trung bình 0 và 4, độ lệch chuẩn 1, nhưng trọng số 0,8 và 0,2. Điểm $x = 2$ thuộc thành phần 1 với xác suất bao nhiêu?

> [!solution] Lời giải
> Tại $x = 2$ hai độ cao bằng nhau, gọi là $h$. Xác suất là $0{,}8h / (0{,}8h + 0{,}2h) = 0{,}8$. Trọng số lớn hơn kéo điểm giữa về phía thành phần 1.

**2.** Với GMM đầy đủ $K = 4$ trên 500 khách và 4 cột, BIC lớn hơn AIC bao nhiêu?

> [!solution] Lời giải
> $p = 15 \times 4 - 1 = 59$, nên chênh lệch là $59 \times (\ln 500 - 2) \approx 59 \times 4{,}215 \approx 248{,}7$. Bảng cho $1625{,}23 - 1376{,}57 = 248{,}66$.

**3.** Ở $K = 4$, silhouette của K-Means là 0,44, của GMM đầy đủ là 0,39. Có thể kết luận K-Means chia tốt hơn không?

> [!solution] Lời giải
> Chưa. Silhouette đo bằng khoảng cách thẳng nên ưu ái cụm tròn, đúng thứ K-Means tối ưu. Trên ba nhóm elip ở hình đầu, cách chia sai của K-Means có silhouette 0,37, cao hơn hẳn các nhóm thật (0,14). Cần thêm độ ổn định qua nhiều seed và ý nghĩa của từng cụm.

## Thực hành với code

```snippet
soft_vs_hard
```

```output
{'kmeans_ari': 0.0554, 'gmm_full_ari': 0.9474, 'ambiguous_lt_0_80': 23, 'most_ambiguous_probs': [0.483, 0.517, 0.0]}
```

Điểm chưa chắc nhất có xác suất 0,483 và 0,517 cho hai cụm: `predict` vẫn trả một nhãn, nhưng thực chất mô hình đang đoán.

```snippet
bic_aic_selection
```

```output
covariance_type  K     bic     aic  silhouette  davies_bouldin
           full  2 2786.53 2664.30      0.3971          1.0060
           full  3 2242.15 2056.71      0.4079          1.0031
           full  4 1625.23 1376.57      0.3916          0.9058
           full  5 1455.82 1143.94      0.3384          1.1682
           full  6 1042.76  667.66      0.3118          1.4656
           full  7 1093.85  655.53      0.2623          1.3943
```

BIC giảm tới $K = 6$ trong khi silhouette giảm từ $K = 3$: hai tiêu chí đo hai điều khác nhau.

> [!deep] Đào sâu: ba chỉ số không nhãn và độ ổn định
> ```output
>                     model  silhouette_up  davies_bouldin_down  calinski_harabasz_up
>              KMeans (k=4)         0.4410               0.8266                526.52
> Agglomerative (ward, k=4)         0.4428               0.8283                503.48
>           GMM (tied, k=4)         0.4427               0.8078                496.35
>           GMM (full, k=4)         0.3916               0.9058                449.23
> Mean ARI qua seeds: 0.9824 (min=0.9387) | Số khách vùng giao thoa: 12/500 (2.4%)
> ```
>
> Davies-Bouldin lấy trung bình, với mỗi cụm, tỉ số giữa độ trải của hai cụm và khoảng cách hai tâm, ở cặp tệ nhất. Calinski-Harabasz là tỉ số giữa độ phân tán giữa các cụm và trong cụm. GMM với `covariance_type="tied"` (mọi thành phần chung một hiệp phương sai) cho Davies-Bouldin tốt nhất. GMM đầy đủ chạy lại với 5 seed cho nhãn gần như trùng (ARI trung bình 0,98), và chỉ 12 trên 500 khách có xác suất lớn nhất dưới 0,8.

> [!deep] Đào sâu: bốn kiểu hiệp phương sai
> `spherical`: mỗi thành phần là hình tròn, một phương sai. `diag`: elip thẳng theo trục. `tied`: mọi thành phần chung một elip. `full`: mỗi thành phần một elip tùy ý, nhiều tham số nhất. File code quét cả bốn kiểu với $K$ từ 2 đến 7; BIC nhỏ nhất thuộc `full` với $K = 6$. `reg_covar` cộng một số nhỏ vào đường chéo để ma trận không suy biến khi một thành phần quá ít điểm.

> [!sources]
> - scikit-learn, [Gaussian mixture models](https://scikit-learn.org/stable/modules/mixture.html) và [Clustering performance evaluation](https://scikit-learn.org/stable/modules/clustering.html#clustering-performance-evaluation), bản 1.8.
> - James, Witten, Hastie, Tibshirani, Taylor, [An Introduction to Statistical Learning](https://www.statlearning.com/), bản Python 2023, chương 12 (Unsupervised Learning).
