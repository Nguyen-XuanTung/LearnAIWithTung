---
id: kag-02
title: Feature Engineering, Ensemble, Experiment Tracking và Tối ưu Notebook
format: lecture
---

Một cột toàn mã ngẫu nhiên, không liên quan gì tới việc khách rời mạng. Thay mỗi mã bằng tỉ lệ rời mạng của chính nó, tính trên cả bảng, rồi chấm bằng cross-validation: AUC lên tới 0,88. Tính tỉ lệ đó trong từng fold thì AUC về 0,50, đúng mức đoán mò.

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

Với $m = 15$ và $\bar{y} = 0{,}2641$, phần $m\,\bar{y} \approx 3{,}961$. Lấy một mã chỉ có 2 dòng:

- Không ai rời mạng: 3,961/17 ≈ 0,233.
- Một người rời mạng: 4,961/17 ≈ 0,292.
- Cả hai rời mạng: 5,961/17 ≈ 0,351.

Khách rời mạng không bao giờ nhận dưới 0,292, khách ở lại không bao giờ nhận trên 0,292: chính nhãn của dòng đẩy giá trị của nó lên hay xuống. Ở tập test, nhãn không có trong bảng mã, quy luật đó biến mất.

Nhóm càng lớn, nhãn của một dòng càng ít xê dịch giá trị, nhưng rò rỉ vẫn còn: AUC 0,577 ở 64 dòng mỗi mã. Phần làm mượt thì kéo nhóm nhỏ về tỉ lệ chung: cặp hợp đồng hai năm và trả tiền mặt có 22 khách, 3 người rời mạng, được (3 + 3,961)/(22 + 15) ≈ 0,188 thay cho tỉ lệ thô 3/22 ≈ 0,136.

## Sổ thí nghiệm: mỗi lần đổi một thứ

Ví dụ thêm năm đặc trưng: phí trên mỗi GB, số phiếu hỗ trợ mỗi tháng, cờ hợp đồng theo tháng dưới một năm, và hai mã hóa của cặp hợp đồng với cách trả tiền, tính trong fold. Rồi chạy lại trên cùng 5 fold:

- LogisticRegression: OOF AUC giảm từ 0,8238 xuống 0,8183, LogLoss xấu đi từ 0,4368 thành 0,4411.
- LightGBM: OOF AUC 0,7974 lên 0,8083, LogLoss từ 0,4620 xuống 0,4527.

Cùng một thay đổi, cây được lợi, còn mô hình tuyến tính xấu đi trên cả hai metric. Chỉ thấy được điều đó khi mỗi thí nghiệm đo trên cùng các fold và được ghi lại.

Ví dụ còn đổi kèm tham số: C = 0,5 cho LogisticRegression, lấy mẫu con cho LightGBM. Vì vậy chưa tách được phần nào do đặc trưng; một sổ thí nghiệm chặt hơn sẽ ghi hai dòng, mỗi dòng đổi một thứ.

## Trộn mô hình bằng dự đoán OOF

Hai mô hình sai ở những chỗ khác nhau, nên trung bình có trọng số của chúng có thể tốt hơn cả hai. Trọng số được chọn trên dự đoán out-of-fold (OOF) của $M$ mô hình:

$$
\hat{p} = \sum_{j=1}^{M} w_j\,\hat{p}^{(j)}, \quad w_j \ge 0,\ \sum_j w_j = 1
$$

```figure
/images/fig/kag/kag-blend.png
caption: LogLoss trên 640 dự đoán OOF khi trộn w phần LogReg_FE với 1 − w phần LGBM_FE. Trộn khoảng 0,69 phần LogReg cho LogLoss thấp hơn cả hai mô hình được trộn.
```

Bộ tối ưu của ví dụ cho XGBoost trọng số 0, và chọn khoảng 0,69 cho LogisticRegression, 0,31 cho LightGBM. Với một khách mà hai mô hình đoán 0,60 và 0,30, xác suất trộn là 0,69 × 0,60 + 0,31 × 0,30 ≈ 0,507.

Bản trộn đạt OOF AUC khoảng 0,822 và LogLoss khoảng 0,438: tốt hơn hai mô hình được trộn, nhưng chỉ ngang LogisticRegression thô không có đặc trưng mới (0,8238 và 0,4368), không vượt. Trên 160 dòng test, bản trộn được AUC khoảng 0,828, cũng thấp hơn LogisticRegression thô (0,8380). Trộn chỉ bù được một phần cái mà đặc trưng mới đã làm mất ở mô hình tuyến tính; trên bảng này, mốc đơn giản nhất vẫn đứng đầu.

> [!note] Bộ nhớ notebook
> Một cột `float64` 800 dòng tốn 800 × 8 = 6.400 byte, sang `float32` còn 3.200. Cột chuỗi `contract_type` tốn 15.248 byte, sang `category` chỉ còn 855: mỗi dòng một mã 1 byte cộng ba tên nhóm. Cả bảng giảm từ 65,73 KB xuống 11,19 KB.

## Tự kiểm tra

**1.** Một mã chỉ có đúng 1 dòng. Với $m = 15$ và $\bar{y} = 0{,}2641$, giá trị target encoding tính trên cả bảng là bao nhiêu nếu khách đó rời mạng, và nếu ở lại? Còn khi tính trong fold?

> [!solution] Lời giải
> Rời mạng: (1 + 3,961)/16 ≈ 0,310. Ở lại: 3,961/16 ≈ 0,248. Hai giá trị tách hẳn theo nhãn, nên mô hình đoán đúng mọi khách như vậy. Trong fold, mã không có trong phần học, nên khách nhận tỉ lệ chung của phần học, không mang gì về nhãn của mình.

**2.** Hai mô hình đoán một khách 0,6 và 0,2. Trộn với trọng số 0,69 và 0,31 được bao nhiêu?

> [!solution] Lời giải
> 0,69 × 0,6 + 0,31 × 0,2 = 0,414 + 0,062 = 0,476.

**3.** Bảng có 1.000.000 dòng và 50 cột số `float64`. Ép hết sang `float32` tiết kiệm bao nhiêu byte?

> [!solution] Lời giải
> Trước: 1.000.000 × 50 × 8 = 400 triệu byte. Sau: 200 triệu byte. Tiết kiệm 200 triệu byte, khoảng 200 MB, chưa kể cột chuỗi.

**4.** Sổ thí nghiệm của ví dụ chỉ so OOF AUC với mô hình tốt nhất từ trước, nên ghi `E04_LGBM_FE` là REFERENCE (−0,0155), dù đặc trưng mới làm LightGBM tốt lên trên cả AUC lẫn LogLoss. Cách ghi đó bỏ sót điều gì, và mức tăng của LightGBM đã chắc chưa?

> [!solution] Lời giải
> Nó trộn hai câu hỏi: đặc trưng có giúp không, và mô hình nào tốt nhất. Câu đầu phải so `E04` với `E02`, cùng LightGBM: AUC tăng 0,011, LogLoss giảm 0,009. Câu sau mới so với `E01`. Sổ tốt ghi cả hai mốc.
>
> Mức tăng đó chưa chắc. Tham số lấy mẫu con đổi cùng lúc, và ở bài [Quy trình Kaggle: Đọc đề, Metric, Baseline và CV/OOF hợp lệ](/#/lesson/kag-01), AUC từng fold của LightGBM đi từ 0,76 tới 0,83. Ghi lại như một hướng đáng thử; muốn chắc thì tách thay đổi và chạy lại với vài cách chia fold khác nhau.

## Thực hành với code

File `examples/kaggle-applied/kag-02.py` dùng lại `datasets/telecom_churn.csv` và cách tách 640 dòng dev, 160 dòng test như bài [Quy trình Kaggle: Đọc đề, Metric, Baseline và CV/OOF hợp lệ](/#/lesson/kag-01).

```snippet
memory_optimization
```

```output
RAM DataFrame: 65.73 KB -> 11.19 KB (giảm 82.98%)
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
E01_LogReg_Raw   0.8238       0.4368    0.8380      0.0000      KEEP
  E02_LGBM_Raw   0.7974       0.4620    0.8168     -0.0264 REFERENCE
 E03_LogReg_FE   0.8183       0.4411    0.8315     -0.0055 REFERENCE
   E04_LGBM_FE   0.8083       0.4527    0.8045     -0.0155 REFERENCE
```

Dòng XGBoost và các dòng trộn mô hình lệch nhau ở chữ số thứ ba hoặc thứ tư giữa lần chạy trên Windows và trên Linux, dù cùng phiên bản thư viện, nên không chép ở đây. OOF AUC của XGBoost khoảng 0,81 trên cả hai. Trọng số trộn thì lệch nhiều hơn: trên Linux bộ tối ưu cho XGBoost 0,21 (LogisticRegression 0,64, LightGBM 0,15) thay vì 0, mà OOF AUC của bản trộn gần như không đổi (0,8227 so với 0,8216). Nhiều bộ trọng số cho gần cùng một điểm, nên đừng đọc trọng số như thứ hạng của mô hình.

```snippet
oof_blending
```

```snippet
te_leak_demo
```

```output
64 dòng/mã: cả bảng 0.577, trong fold 0.504
16 dòng/mã: cả bảng 0.657, trong fold 0.512
4 dòng/mã: cả bảng 0.804, trong fold 0.507
2 dòng/mã: cả bảng 0.883, trong fold 0.500
```

> [!deep] Đào sâu: trộn có trọng số hay mô hình tầng hai
> Stacking thay trọng số cố định bằng một mô hình tầng hai học trên các cột OOF. Ví dụ dùng LogisticRegression làm tầng hai, huấn luyện qua 5 fold lồng nhau, và được OOF AUC khoảng 0,818, không hơn bản trộn. Trộn có trọng số chỉ có $M - 1$ tham số tự do, không âm, cộng lại bằng 1; tầng hai không ràng buộc có thể gán trọng số âm lớn khi hai mô hình gốc gần giống nhau, và khớp theo nhiễu của 640 dòng OOF. Với dữ liệu nhỏ, nên thử trộn có trọng số, hoặc trung bình đều, trước.

> [!deep] Đào sâu: target encoding có sẵn trong scikit-learn
> Từ bản 1.3, scikit-learn có `TargetEncoder`. Tài liệu của nó nói `fit_transform` dùng cross fitting để tránh rò rỉ nhãn (bản 1.8 mà repo này dùng mặc định `cv=5`), nên `fit(X, y).transform(X)` cho kết quả khác `fit_transform(X, y)`. Đó chính là điều `ChurnFeatureEngineer` tự làm bằng tay: dữ liệu huấn luyện được mã hóa theo fold, dữ liệu mới được mã hóa bằng bảng học trên toàn bộ phần huấn luyện. Cũng như mọi bước học từ nhãn, nó phải nằm trong `Pipeline` để được fit lại trong từng fold ngoài.

> [!sources]
> - scikit-learn, [Target Encoder's Internal Cross fitting](https://scikit-learn.org/stable/auto_examples/preprocessing/plot_target_encoder_cross_val.html), tài liệu trực tuyến xem ngày 23/12/2026, và docstring `TargetEncoder` của bản 1.8.
> - scikit-learn, [Ensembles: Gradient boosting, random forests, bagging, voting, stacking](https://scikit-learn.org/stable/modules/ensemble.html), mục Stacked generalization, xem ngày 23/12/2026.
> - Bài [Ensemble Learning: Bagging, Boosting, Blending và Stacking](/#/lesson/mla-02) và [Feature Engineering và Feature Selection thực chiến](/#/lesson/ml-21) trên trang này.
