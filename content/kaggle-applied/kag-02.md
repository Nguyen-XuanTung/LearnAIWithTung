---
id: kag-02
title: Feature Engineering, Ensemble, Experiment Tracking và Tối ưu Notebook
format: lecture
---

Một cột toàn mã ngẫu nhiên, không liên quan gì tới việc khách rời mạng. Thay mỗi mã bằng tỉ lệ rời mạng của chính nó, tính trên cả bảng, rồi chấm bằng cross-validation: AUC lên tới 0,89. Tính tỉ lệ đó trong từng fold thì AUC về 0,51, đúng mức đoán mò.

```figure
/images/fig/kag/kag-te-leak.png
caption: 640 khách, một cột mã ngẫu nhiên, mã hóa bằng tỉ lệ rời mạng của mỗi mã, AUC trung bình 20 lần gieo mã. Mã càng hiếm, bảng mã học trên cả bảng càng "đoán" giỏi; bảng mã học trong fold luôn quanh 0,5.
```

Cách mã hóa này gọi là target encoding. Nó hữu ích với cột phân loại có nhiều giá trị, nhưng chỉ khi nhãn của một dòng không bao giờ lọt vào giá trị mã hóa của chính dòng đó.

## Tính tay: vì sao mã hiếm làm lộ nhãn

Ví dụ trong file code làm mượt (smoothing) tỉ lệ của mỗi nhóm về tỉ lệ chung $\bar{y}$, với nhóm $c$ có $n_c$ dòng, $s_c$ khách rời mạng và hệ số $m$:

$$
\mathrm{TE}(c) = \frac{s_c + m\,\bar{y}}{n_c + m}
$$

Với $m = 15$ và $\bar{y} = 0{,}2656$, phần $m\,\bar{y} \approx 3{,}984$. Lấy một mã chỉ có 2 dòng:

- Không ai rời mạng: 3,984/17 ≈ 0,234.
- Một người rời mạng: 4,984/17 ≈ 0,293.
- Cả hai rời mạng: 5,984/17 ≈ 0,352.

Khách rời mạng không bao giờ nhận dưới 0,293, khách ở lại không bao giờ nhận trên 0,293: chính nhãn của dòng đẩy giá trị của nó lên hay xuống. Ở tập test, nhãn không có trong bảng mã, quy luật đó biến mất.

Nhóm càng lớn, nhãn của một dòng càng ít xê dịch giá trị, nhưng rò rỉ vẫn còn: AUC 0,575 ở 64 dòng mỗi mã. Phần làm mượt thì kéo nhóm nhỏ về tỉ lệ chung: cặp hợp đồng một năm và trả tiền mặt có 19 khách, 2 người rời mạng, được (2 + 3,984)/(19 + 15) ≈ 0,176 thay cho tỉ lệ thô 2/19 ≈ 0,105.

## Sổ thí nghiệm: mỗi lần đổi một thứ

Ví dụ thêm năm đặc trưng: phí trên mỗi GB, số phiếu hỗ trợ mỗi tháng, cờ hợp đồng theo tháng dưới một năm, và hai mã hóa của cặp hợp đồng với cách trả tiền, tính trong fold. Rồi chạy lại trên cùng 5 fold:

- LogisticRegression: OOF AUC 0,8394 lên 0,8404, LogLoss lại xấu đi từ 0,4261 thành 0,4294.
- LightGBM: OOF AUC 0,8037 lên 0,8249, LogLoss từ 0,4640 xuống 0,4417.

Cùng một thay đổi, cây hưởng lợi rõ, mô hình tuyến tính gần như không. Chỉ thấy được điều đó khi mỗi thí nghiệm đo trên cùng các fold và được ghi lại.

Ví dụ còn đổi kèm tham số: C = 0,5 cho LogisticRegression, lấy mẫu con cho LightGBM. Vì vậy chưa tách được phần nào do đặc trưng; một sổ thí nghiệm chặt hơn sẽ ghi hai dòng, mỗi dòng đổi một thứ.

## Trộn mô hình bằng dự đoán OOF

Hai mô hình sai ở những chỗ khác nhau, nên trung bình có trọng số của chúng có thể tốt hơn cả hai. Trọng số được chọn trên dự đoán out-of-fold (OOF) của $M$ mô hình:

$$
\hat{p} = \sum_{j=1}^{M} w_j\,\hat{p}^{(j)}, \quad w_j \ge 0,\ \sum_j w_j = 1
$$

```figure
/images/fig/kag/kag-blend.png
caption: LogLoss trên 640 dự đoán OOF khi trộn w phần LogReg_FE với 1 − w phần LGBM_FE. Trộn khoảng 0,71 phần LogReg cho LogLoss thấp hơn cả hai mô hình được trộn.
```

Bộ tối ưu của ví dụ cho XGBoost trọng số 0, và chọn khoảng 0,71 cho LogisticRegression, 0,29 cho LightGBM. Với một khách mà hai mô hình đoán 0,60 và 0,30, xác suất trộn là 0,71 × 0,60 + 0,29 × 0,30 ≈ 0,513.

Bản trộn đạt OOF AUC 0,841, cao hơn mọi mô hình đơn, và LogLoss 0,4267, thấp hơn hai mô hình được trộn nhưng vẫn cao hơn LogisticRegression thô (0,4261). Trên 160 dòng test, bản trộn được AUC khoảng 0,838, thấp hơn LogisticRegression thô. Mức chênh cỡ này nằm trong độ nhiễu của một tập 160 dòng, nên vẫn quyết định theo OOF.

> [!note] Bộ nhớ notebook
> Một cột `float64` 800 dòng tốn 800 × 8 = 6.400 byte, sang `float32` còn 3.200. Cột chuỗi `contract_type` tốn 15.248 byte, sang `category` chỉ còn 855: mỗi dòng một mã 1 byte cộng ba tên nhóm. Cả bảng giảm từ 65,69 KB xuống 11,19 KB.

## Tự kiểm tra

**1.** Một mã chỉ có đúng 1 dòng. Với $m = 15$ và $\bar{y} = 0{,}2656$, giá trị target encoding tính trên cả bảng là bao nhiêu nếu khách đó rời mạng, và nếu ở lại? Còn khi tính trong fold?

> [!solution] Lời giải
> Rời mạng: (1 + 3,984)/16 ≈ 0,312. Ở lại: 3,984/16 ≈ 0,249. Hai giá trị tách hẳn theo nhãn, nên mô hình đoán đúng mọi khách như vậy. Trong fold, mã không có trong phần học, nên khách nhận tỉ lệ chung của phần học, không mang gì về nhãn của mình.

**2.** Hai mô hình đoán một khách 0,6 và 0,2. Trộn với trọng số 0,71 và 0,29 được bao nhiêu?

> [!solution] Lời giải
> 0,71 × 0,6 + 0,29 × 0,2 = 0,426 + 0,058 = 0,484.

**3.** Bảng có 1.000.000 dòng và 50 cột số `float64`. Ép hết sang `float32` tiết kiệm bao nhiêu byte?

> [!solution] Lời giải
> Trước: 1.000.000 × 50 × 8 = 400 triệu byte. Sau: 200 triệu byte. Tiết kiệm 200 triệu byte, khoảng 200 MB, chưa kể cột chuỗi.

**4.** Thêm đặc trưng làm OOF AUC của LogisticRegression tăng 0,0010 nhưng LogLoss xấu đi 0,0033. Sổ thí nghiệm của ví dụ ghi KEEP vì AUC không giảm. Bạn có tính đó là một cải thiện không?

> [!solution] Lời giải
> Không. Ở bài [Quy trình Kaggle: Đọc đề, Metric, Baseline và CV/OOF hợp lệ](/#/lesson/kag-01), AUC giữa các fold đã lệch nhau khoảng 0,03, nên 0,001 nằm trong độ nhiễu, còn LogLoss thì xấu đi. Thêm nữa, C cũng đổi cùng lúc. Ghi lại, nhưng đừng coi là tiến bộ; muốn chắc thì tách thay đổi và chạy lại với vài cách chia fold khác nhau.

## Thực hành với code

File `examples/kaggle-applied/kag-02.py` dùng lại `datasets/telecom_churn.csv` và cách tách 640 dòng dev, 160 dòng test như bài [Quy trình Kaggle: Đọc đề, Metric, Baseline và CV/OOF hợp lệ](/#/lesson/kag-01).

```snippet
memory_optimization
```

```output
RAM DataFrame: 65.69 KB -> 11.19 KB (giảm 82.97%)
```

Lớp `ChurnFeatureEngineer` tính target encoding bằng 5 fold nội bộ trong `fit_transform`, và chỉ áp bảng mã đã học trong `transform`:

```snippet
leak_free_fe_and_oof_encoding
```

```snippet
experiment_ledger
```

```output
        exp_id  oof_auc  oof_logloss  test_auc  delta_best    status
E01_LogReg_Raw   0.8394       0.4261    0.8438      0.0000      KEEP
  E02_LGBM_Raw   0.8037       0.4640    0.8662     -0.0356 REFERENCE
 E03_LogReg_FE   0.8404       0.4294    0.8267      0.0010      KEEP
   E04_LGBM_FE   0.8249       0.4417    0.8563     -0.0154 REFERENCE
```

Dòng XGBoost và các dòng trộn mô hình lệch nhau ở chữ số thứ ba hoặc thứ tư giữa lần chạy trên Windows và trên Linux, dù cùng phiên bản thư viện, nên không chép ở đây. OOF AUC của XGBoost khoảng 0,82 trên cả hai.

```snippet
oof_blending
```

```snippet
te_leak_demo
```

```output
64 dòng/mã: cả bảng 0.575, trong fold 0.506
16 dòng/mã: cả bảng 0.661, trong fold 0.508
4 dòng/mã: cả bảng 0.801, trong fold 0.501
2 dòng/mã: cả bảng 0.887, trong fold 0.513
```

> [!deep] Đào sâu: trộn có trọng số hay mô hình tầng hai
> Stacking thay trọng số cố định bằng một mô hình tầng hai học trên các cột OOF. Ví dụ dùng LogisticRegression làm tầng hai, huấn luyện qua 5 fold lồng nhau, và được OOF AUC khoảng 0,835, thấp hơn bản trộn. Trộn có trọng số chỉ có $M - 1$ tham số tự do, không âm, cộng lại bằng 1; tầng hai không ràng buộc có thể gán trọng số âm lớn khi hai mô hình gốc gần giống nhau, và khớp theo nhiễu của 640 dòng OOF. Với dữ liệu nhỏ, nên thử trộn có trọng số, hoặc trung bình đều, trước.

> [!deep] Đào sâu: target encoding có sẵn trong scikit-learn
> Từ bản 1.3, scikit-learn có `TargetEncoder`. Tài liệu của nó nói `fit_transform` dùng cross fitting để tránh rò rỉ nhãn (bản 1.8 mà repo này dùng mặc định `cv=5`), nên `fit(X, y).transform(X)` cho kết quả khác `fit_transform(X, y)`. Đó chính là điều `ChurnFeatureEngineer` tự làm bằng tay: dữ liệu huấn luyện được mã hóa theo fold, dữ liệu mới được mã hóa bằng bảng học trên toàn bộ phần huấn luyện. Cũng như mọi bước học từ nhãn, nó phải nằm trong `Pipeline` để được fit lại trong từng fold ngoài.

> [!sources]
> - scikit-learn, [Target Encoder's Internal Cross fitting](https://scikit-learn.org/stable/auto_examples/preprocessing/plot_target_encoder_cross_val.html), tài liệu trực tuyến xem ngày 23/12/2026, và docstring `TargetEncoder` của bản 1.8.
> - scikit-learn, [Ensembles: Gradient boosting, random forests, bagging, voting, stacking](https://scikit-learn.org/stable/modules/ensemble.html), mục Stacked generalization, xem ngày 23/12/2026.
> - Bài [Ensemble Learning: Bagging, Boosting, Blending và Stacking](/#/lesson/mla-02) và [Feature Engineering và Feature Selection thực chiến](/#/lesson/ml-21) trên trang này.
