---
id: mla-02
title: "Ensemble Learning: Bagging, Boosting, Blending và Stacking"
format: lecture
---

Ba mô hình dự đoán khách rời mạng: hồi quy logistic, rừng ngẫu nhiên và LightGBM. Trên 160 khách của tập test, mỗi mô hình đoán đúng 128 hoặc 129 khách. Gộp ba ý kiến lại, bạn chờ một bước nhảy lớn.

Kết quả thật: bỏ phiếu đa số đúng 130 khách, hơn mô hình tốt nhất đúng một khách. Không cách nào trong bốn cách kết hợp phổ biến vượt rõ LightGBM một mình.

```figure
/images/fig/ml/ens-compare.png | ROC-AUC trên tập test của ba mô hình đơn và bốn cách kết hợp. Tốt nhất là bỏ phiếu mềm 1:1:2 với 0,878, ngang LightGBM một mình.
```

## Vì sao gộp lại gần như không hơn

Kết hợp chỉ sửa được lỗi khi các mô hình sai ở những khách khác nhau. Ở đây chúng sai cùng chỗ.

Hình dưới đặt xác suất rời mạng của hai mô hình khác họ nhất cạnh nhau, mỗi điểm một khách. Các điểm bám dọc đường chéo: tương quan 0,87, và đây đã là cặp ít giống nhau nhất. Rừng ngẫu nhiên tương quan 0,90 với LightGBM và 0,95 với hồi quy logistic.

```figure
/images/fig/ml/ens-agree.png | Mỗi điểm là một khách của tập test. Khách nào hồi quy logistic cho là dễ rời đi thì LightGBM cũng vậy.
```

## Đếm tay trên 160 khách

Lấy ngưỡng 0,5 và đếm, với mỗi khách, có bao nhiêu trong ba mô hình đoán sai.

| Số mô hình đoán sai | 0 | 1 | 2 | 3 |
| --- | --- | --- | --- | --- |
| Số khách | 120 | 10 | 6 | 24 |

Bỏ phiếu đa số đúng khi nhiều nhất một mô hình sai: 120 + 10 = 130 khách, tức 130/160 = 0,8125.

So với LightGBM một mình, phiếu bầu sửa được 5 khách mà chỉ LightGBM nhầm, nhưng làm sai 4 khách mà LightGBM đúng còn hai mô hình kia cùng nhầm. Lời đúng một khách. Còn 24 khách cả ba cùng sai thì không cách gộp nào cứu được.

Giả sử ba mô hình, mỗi mô hình đúng khoảng 80% như ở đây, nhưng sai **độc lập** với nhau. Khi đó đa số đúng khi cả ba đúng hoặc đúng hai trong ba, với xác suất

$$
\begin{aligned}
&p^3 + 3p^2(1-p) \\
&= 0{,}512 + 0{,}384 = 0{,}896
\end{aligned}
$$

Gần 90% thay vì 81%. Khoảng cách đó là cái giá của việc sai cùng chỗ.

## Bốn cách kết hợp

- **Bỏ phiếu cứng (hard voting):** mỗi mô hình bỏ một phiếu 0 hoặc 1, lấy đa số.
- **Bỏ phiếu mềm (soft voting):** lấy trung bình xác suất, có thể đặt trọng số $w_j$ cho từng mô hình.
- **Stacking:** một mô hình tầng hai (meta-learner) học cách trộn xác suất của các mô hình nền. Nó học trên dự đoán ngoài fold (out-of-fold, OOF): mỗi khách được chấm bởi mô hình chưa từng thấy khách đó.
- **Blending:** như stacking, nhưng tầng hai học trên một phần dữ liệu giữ riêng.

$$
\begin{aligned}
\hat p_{\text{soft}}(x) &= \frac{\sum_j w_j\, p_j(x)}{\sum_j w_j} \\[6pt]
\hat p_{\text{stack}}(x) &= \sigma\Big(\beta_0 + \sum_j \beta_j\, p_j(x)\Big)
\end{aligned}
$$

Bỏ phiếu mềm giữ lại độ chắc chắn mà bỏ phiếu cứng vứt đi. Một khách có ba xác suất 0,45; 0,48 và 0,90. Bỏ phiếu cứng: hai phiếu "ở lại" thắng. Bỏ phiếu mềm: (0,45 + 0,48 + 0,90)/3 = 0,61, vượt 0,5, nên dự đoán là rời đi. Một mô hình rất chắc thắng được hai mô hình lưỡng lự.

Blending xếp cuối trong hình đầu bài (0,858). Với 640 khách, nó chỉ cho các mô hình nền học trên 480 khách, và tầng hai học trên 160 khách còn lại. Mất một phần tư dữ liệu tốn nhiều hơn phần lợi của tầng hai.

Bagging và boosting cũng là kết hợp nhiều mô hình, nhưng là nhiều cây cùng loại: xem [Random Forest, Bagging và Extra Trees](/#/lesson/ml-11) và [Gradient Boosting cơ bản](/#/lesson/ml-13).

## Khi nào dùng

- Khi các mô hình khác nhau thật: khác loại, khác đặc trưng hoặc khác dữ liệu. Đo tương quan dự đoán và đếm lỗi chung như trên trước khi xây.
- Khi một chút điểm cũng đáng giá, như trong cuộc thi, và chạy nhiều mô hình không tốn kém.
- Không nên khi cần dự đoán nhanh hoặc cần giải thích. Ở bài này, ba lần chi phí và ba lần bảo trì đổi lấy 0,0004 ROC-AUC, quá nhỏ để coi là khác biệt trên 160 khách.

## Tự kiểm tra

**1.** Năm mô hình, mỗi mô hình đúng 70%, sai độc lập với nhau. Bỏ phiếu đa số đúng bao nhiêu phần trăm? Nếu cả năm luôn sai cùng những khách thì sao?

> [!solution] Lời giải
> Cần ít nhất ba mô hình đúng:
>
> $\binom{5}{3}0{,}7^3 0{,}3^2 + \binom{5}{4}0{,}7^4 0{,}3 + 0{,}7^5$
>
> $= 0{,}3087 + 0{,}36015 + 0{,}16807 \approx 0{,}837$
>
> Khoảng 84%, hơn mỗi mô hình 14 điểm phần trăm. Nếu cả năm sai cùng chỗ, đa số sai đúng khi từng mô hình sai: vẫn 70%.

**2.** Ba mô hình cho một khách xác suất rời mạng 0,30; 0,40 và 0,70, ngưỡng 0,5. Bỏ phiếu mềm đều và bỏ phiếu mềm trọng số 1:1:2 (mô hình thứ ba nặng gấp đôi) kết luận gì?

> [!solution] Lời giải
> Đều: (0,30 + 0,40 + 0,70)/3 = 1,40/3 ≈ 0,467, dưới 0,5, nên khách ở lại.
>
> Trọng số 1:1:2: (0,30 + 0,40 + 2 × 0,70)/4 = 2,10/4 = 0,525, vượt 0,5, nên khách rời đi.
>
> Trọng số đủ để lật kết luận ở những khách nằm sát ngưỡng. Vì vậy trọng số phải chọn trên dữ liệu kiểm định, không chọn trên tập test.

**3.** Một bạn huấn luyện meta-learner trên xác suất mà các mô hình nền dự đoán lại chính tập học, không dùng dự đoán ngoài fold. Meta-learner sẽ tin mô hình nào nhất, và vì sao đó là vấn đề?

> [!solution] Lời giải
> Nó tin mô hình thuộc bài nhất. Trên tập học, LightGBM có ROC-AUC 0,99, rừng ngẫu nhiên 0,94, hồi quy logistic 0,85. Meta-learner cho LightGBM trọng số 4,1, gấp khoảng hai lần rưỡi rừng (1,6) và gấp mười hồi quy (0,4).
>
> Trọng số đó đo độ thuộc bài, không đo độ tốt trên khách mới. Ở dữ liệu này điểm test vẫn ổn (0,879) vì LightGBM tình cờ cũng là mô hình tốt nhất trên test. Nếu mô hình thuộc bài nhất lại kém nhất trên khách mới, stacking sẽ dồn trọng số sai chỗ. Dự đoán ngoài fold cho tầng hai thấy đúng điều mà khách mới sẽ thấy.

## Thực hành với code

Ba mô hình nền là ba `Pipeline` riêng, mỗi cái tự xử lý giá trị thiếu và mã hóa cột phân loại. Bỏ phiếu cứng, bỏ phiếu mềm đều và bỏ phiếu mềm trọng số 1:1:2:

```snippet
voting
```

Stacking với dự đoán ngoài fold 5 phần, tầng hai là hồi quy logistic có điều chuẩn mạnh (`C=0.2`):

```snippet
stacking
```

Blending: tách 25% tập phát triển cho tầng hai.

```snippet
blending
```

Tương quan xác suất của ba mô hình trên tập test, và trọng số mà tầng hai học được:

```output
Tương quan xác suất dự đoán giữa 3 họ mô hình:
        logreg      rf    lgbm
logreg  1.0000  0.9468  0.8719
rf      0.9468  1.0000  0.9019
lgbm    0.8719  0.9019  1.0000
```

```output
Hard Voting -> F1 = 0.5588, Accuracy = 0.8125
Trọng số meta-learner Stacking (OOF): {'logreg': 1.9508, 'rf': 1.1133, 'lgbm': 0.9269}
Trọng số meta-learner Blending (Holdout): {'logreg': 1.0936, 'rf': 0.7365, 'lgbm': 1.0597}
```

> [!deep] Đào sâu: trung bình xác suất không tệ hơn trung bình các mô hình
> Log loss là hàm lồi theo xác suất dự đoán. Theo bất đẳng thức Jensen, với trọng số $w_j \ge 0$ có tổng bằng 1:
>
> $$
> \ell\Big(y, \sum_j w_j p_j\Big) \le \sum_j w_j\, \ell(y, p_j)
> $$
>
> Trên tập test, log loss của trung bình đều là 0,3908. Trung bình log loss của ba mô hình là (0,4170 + 0,4098 + 0,3881)/3 ≈ 0,4050, đúng như bất đẳng thức hứa.
>
> Nhưng nó chỉ hứa hơn mức **trung bình**, không hứa hơn mô hình **tốt nhất**: LightGBM một mình có log loss 0,3881, vẫn tốt hơn 0,3908. Khoảng cách giữa hai vế lớn khi các mô hình bất đồng nhiều, và gần bằng 0 khi chúng gần như trùng nhau như ở đây.

> [!deep] Đào sâu: đọc trọng số của tầng hai
> Stacking cho hồi quy logistic trọng số lớn nhất (1,95), dù mô hình này có ROC-AUC thấp nhất. Khi ba cột đầu vào tương quan 0,87 đến 0,95, nhiều bộ trọng số khác nhau cho dự đoán gần như nhau, nên độ lớn hệ số không đọc được như độ quan trọng. Điều chuẩn mạnh (`C=0.2`) giữ các hệ số không phình ra khi đầu vào gần trùng nhau.
>
> Ba thang xác suất cũng khác nhau: trên tập test, xác suất cao nhất của rừng ngẫu nhiên là 0,76, của LightGBM 0,90, của hồi quy logistic 0,95. Cùng một hệ số vì thế tác động khác nhau lên từng mô hình.

> [!deep] Đào sâu: ROC-AUC tốt mà F1 tệ ở blending
> Blending có ROC-AUC 0,86 nhưng F1 ở ngưỡng 0,5 chỉ 0,30. Xác suất của nó dồn về giữa, cao nhất chỉ 0,66: 12 trong 160 khách vượt 0,5, trong khi 42 khách thật sự rời đi và LightGBM đánh dấu 33.
>
> Nguyên nhân là điều chuẩn. Tầng hai chỉ học trên 160 khách, và với cùng `C=0.2`, ít dữ liệu nghĩa là phần phạt kéo hệ số về 0 mạnh hơn. Nới thành `C=1`, số khách vượt 0,5 tăng lên 27.
>
> Thứ tự xếp hạng vẫn tốt, chỗ hỏng là ngưỡng. Chọn lại ngưỡng trên dữ liệu kiểm định, hoặc hiệu chỉnh xác suất như trong [Giải thích mô hình: Feature Importance, SHAP và Calibration](/#/lesson/mla-04).

> [!deep] Đào sâu: StackingClassifier làm gì bên dưới
> Với `cv` 5 phần, mỗi lượt nó học ba mô hình nền trên 4/5 tập phát triển và chấm 1/5 còn lại. Năm lượt cho một bảng 640 dòng, 3 cột xác suất ngoài fold, và tầng hai học trên bảng đó. Sau cùng, ba mô hình nền được học lại trên cả 640 khách để chấm tập test.
>
> Với bài toán hai lớp và `stack_method="predict_proba"`, scikit-learn chỉ giữ cột xác suất của lớp 1 từ mỗi mô hình, nên tầng hai có đúng ba hệ số như trong khối kết quả trên.

> [!sources]
> - scikit-learn, [Ensembles: Voting and Stacking](https://scikit-learn.org/stable/modules/ensemble.html), bản 1.8.
> - James, Witten, Hastie, Tibshirani, Taylor, [An Introduction to Statistical Learning](https://www.statlearning.com/), bản Python 2023, chương 8.
