---
id: kag-01
title: "Quy trình Kaggle: Đọc đề, Metric, Baseline và CV/OOF hợp lệ"
format: lecture
---

Cùng một mô hình LightGBM, cùng 640 khách hàng của một nhà mạng, cùng tỉ lệ đoán đúng 77,97%. Nộp xác suất thì ROC-AUC được 0,79. Nộp nhãn 0/1 thì ROC-AUC tụt còn 0,69 và LogLoss tăng từ 0,47 lên 3,04. Không đổi gì ở mô hình, chỉ đổi định dạng nộp.

```figure
/images/fig/kag/kag-roc-hard.png
caption: Đường ROC của dự đoán out-of-fold trên 640 khách hàng. Xác suất cho một đường cong đi qua mọi ngưỡng; nhãn 0/1 chỉ còn một góc, ở ngưỡng 0,5. Diện tích dưới đường cam nhỏ hơn hẳn.
```

Vì vậy việc đầu tiên trong một cuộc thi dữ liệu bảng không phải là huấn luyện. Đó là đọc đề: chấm bằng metric nào, tập test được tách ra thế nào. Hai câu trả lời đó quyết định bạn nộp gì và đánh giá ở nhà ra sao.

## Đọc đề: metric quyết định định dạng nộp

- **ROC-AUC, PR-AUC**: chỉ chấm thứ tự. Nộp xác suất, hoặc bất kỳ điểm số nào xếp đúng thứ tự.
- **LogLoss**: chấm độ tự tin. Nộp xác suất, và đoán sai mà quá chắc thì bị phạt rất nặng.
- **Accuracy, F1**: chấm nhãn cứng. Vẫn học xác suất trước, rồi chọn ngưỡng trên dự đoán out-of-fold, như bài [Metrics hồi quy/phân loại, ROC/PR AUC và Threshold](/#/lesson/ml-17).

## Tính tay: vì sao nhãn 0/1 làm hỏng cả hai metric

Trong 640 khách có 169 người rời mạng. Cắt xác suất ở 0,5, mô hình bắt đúng 83 người rời mạng và báo nhầm 55 trên 471 người ở lại.

- Tỉ lệ bắt đúng: TPR = 83/169 ≈ 0,4911. Tỉ lệ báo nhầm: FPR = 55/471 ≈ 0,1168.
- Đường ROC của nhãn 0/1 chỉ có một góc tại (FPR, TPR), nên diện tích là (1 + 0,4911 − 0,1168)/2 ≈ 0,6872.
- 141 trên 640 dự đoán sai. Code kẹp xác suất vào khoảng từ $10^{-6}$ tới $1 - 10^{-6}$, nên mỗi dự đoán sai tốn $-\ln 10^{-6} \approx 13{,}82$, dự đoán đúng gần như không tốn gì. LogLoss ≈ 141/640 × 13,82 ≈ 3,04.

LogLoss $L$ trên $n$ dòng, với $y_i$ là nhãn thật và $p_i$ là xác suất dự đoán:

$$
L = -\frac{1}{n}\sum_{i=1}^{n}\big[y_i \ln p_i + (1 - y_i)\ln(1 - p_i)\big]
$$

Một dòng có $y_i = 1$ mà $p_i$ gần 0 làm $\ln p_i$ tiến về âm vô cùng. Đó là cái giá của việc chắc chắn mà sai.

## CV phải tách giống cách đề tách test

Điểm cross-validation (CV) ở nhà chỉ đáng tin khi mỗi fold kiểm định giống tập test thật:

- **Mỗi dòng độc lập**: `StratifiedKFold` cho phân loại, giữ tỉ lệ nhãn mỗi fold như nhau.
- **Một khách hàng, bệnh nhân hay cửa hàng có nhiều dòng**: `GroupKFold`, để mọi dòng của một nhóm nằm cùng một phía.
- **Dự báo tương lai**: `TimeSeriesSplit`, như bài [Lag Features, Rolling Statistics và Time Series Validation](/#/lesson/ts-01).

Ví dụ trong file code chép mỗi khách thành 3 dòng gần giống nhau. `StratifiedKFold` chia theo dòng, nên hầu hết dòng kiểm định có bản sao của chính khách đó trong phần học:

```figure
/images/fig/kag/kag-group-leak.png
caption: 160 khách, mỗi khách 3 dòng. Với StratifiedKFold, từ 91% tới 97% dòng kiểm định của mỗi fold có bản sao cùng khách trong phần học, nên mô hình chỉ cần nhớ. GroupKFold giữ con số này ở 0%.
```

AUC 0,96 của `StratifiedKFold` là mô hình nhận lại khách quen. AUC 0,70 của `GroupKFold` mới là khả năng đoán khách mới.

## Out-of-fold: mỗi dòng được dự đoán đúng một lần

Với 5 fold trên 640 dòng, mỗi fold học trên 512 dòng và dự đoán 128 dòng còn lại. Ghép 5 phần dự đoán lại được vector out-of-fold (OOF) đủ 640 dòng, mỗi dòng được dự đoán bởi một mô hình chưa từng thấy nó. Tập test được 5 mô hình dự đoán, lấy trung bình:

$$
\hat{p}_{\text{test}} = \frac{1}{K}\sum_{k=1}^{K}\hat{p}^{(k)}_{\text{test}}
$$

Tính metric trên cả vector OOF, đừng chỉ nhìn một lần chia. Năm fold của LightGBM cho AUC từ 0,76 tới 0,83:

```figure
/images/fig/kag/kag-folds.png
caption: AUC của từng fold, chấm tròn cho LogisticRegression, ô vuông cho LightGBM; dấu rỗng là điểm trên tập test 160 dòng. Các fold của LightGBM trải rộng hơn khoảng cách giữa hai mô hình.
```

Trên OOF, LogisticRegression hơn: AUC 0,8238 so với 0,7945, LogLoss 0,4368 so với 0,4684. Trên 160 dòng test, thứ tự cũng vậy: 0,8380 cho LogisticRegression, 0,8186 cho LightGBM. Lần này hai bên khớp nhau, nhưng ngay trong 5 fold ở trên, LightGBM thắng 2 lần. Một phần dữ liệu cỡ 128 đến 160 dòng đủ để đảo thứ tự, nên quyết định dựa trên OOF.

> [!note] Thang baseline
> Luôn chạy một mô hình đoán tỉ lệ chung trước (`DummyClassifier`): AUC quanh 0,5 và LogLoss 0,5773 là mức sàn. Mô hình nào không vượt mức này thì có lỗi trong code hoặc trong dữ liệu.

## Tự kiểm tra

**1.** Một mô hình nộp nhãn 0/1 có TPR = 0,6 và FPR = 0,2. ROC-AUC của bài nộp là bao nhiêu?

> [!solution] Lời giải
> Đường ROC có một góc tại (0,2; 0,6), nên AUC = (1 + 0,6 − 0,2)/2 = 0,7. Nếu nộp xác suất, đường cong qua nhiều ngưỡng và thường có diện tích lớn hơn.

**2.** Vẫn kẹp xác suất ở $10^{-6}$, một bài nộp nhãn 0/1 sai 20% số dòng. LogLoss khoảng bao nhiêu?

> [!solution] Lời giải
> 0,2 × 13,82 ≈ 2,76. Mô hình đoán tỉ lệ chung, không biết gì về từng khách, chỉ có LogLoss 0,5773: nộp nhãn cứng tệ hơn cả không làm gì.

**3.** Bảng có 1.000 dòng, dùng 5 fold. Mỗi fold kiểm định bao nhiêu dòng, mỗi dòng xuất hiện mấy lần trong vector OOF, và mỗi dòng test được bao nhiêu mô hình dự đoán?

> [!solution] Lời giải
> Mỗi fold kiểm định 200 dòng. Mỗi dòng xuất hiện đúng một lần trong vector OOF. Mỗi dòng test được cả 5 mô hình dự đoán, rồi lấy trung bình.

**4.** Dữ liệu khám bệnh có cột `patient_id`, mỗi bệnh nhân vài lần khám, và đề nói tập test là bệnh nhân mới. Chọn cách chia CV nào?

> [!solution] Lời giải
> `GroupKFold` với `groups=patient_id`, có nhãn mất cân bằng thì `StratifiedGroupKFold`. Chia theo dòng sẽ đưa lần khám của cùng một người vào cả hai phía, điểm CV cao ảo như AUC 0,96 ở trên.

## Thực hành với code

File `examples/kaggle-applied/kag-01.py` chạy trên `datasets/telecom_churn.csv`, 800 khách, tách 640 dòng có nhãn để CV và 160 dòng giả làm tập test kín.

```snippet
competition_brief_and_split
```

```output
Dataset shape: (800, 8) | Nulls: {'usage_gb': 15}
Dev shape: (640, 7), churn_rate=0.2641 | Test shape: (160, 7), churn_rate=0.2625
```

Mọi bước tiền xử lý nằm trong `Pipeline`, nên được fit lại trong từng fold. Vòng lặp OOF ghi xác suất kiểm định vào đúng chỉ số và cộng dồn dự đoán test:

```snippet
oof_cv_pipeline
```

```output
Dummy(prior)         | OOF AUC=0.4968 (fold 0.5000+-0.0000) | OOF LogLoss=0.5773 | Test Avg AUC=0.5000
LogisticRegression   | OOF AUC=0.8238 (fold 0.8242+-0.0133) | OOF LogLoss=0.4368 | Test Avg AUC=0.8380
LightGBM             | OOF AUC=0.7945 (fold 0.7965+-0.0236) | OOF LogLoss=0.4684 | Test Avg AUC=0.8186
```

```snippet
metric_alignment
```

```output
                 prediction_type  roc_auc  log_loss  acc_05
         Prior constant (mean y)   0.5000    0.5773  0.7359
Hard binary 0/1 (sai format AUC)   0.6872    3.0437  0.7797
Continuous predict_proba (chuan)   0.7945    0.4684  0.7797
```

```snippet
group_cv_leakage_check
```

```output
StratifiedKFold (rò rỉ nhóm): AUC=0.9566 | GroupKFold (trung thực): AUC=0.6980
```

> [!deep] Đào sâu: metric trên cả vector OOF hay trung bình các fold
> Trung bình AUC của 5 fold (0,7965 với LightGBM) gần bằng AUC trên cả vector OOF (0,7945), nhưng không phải lúc nào cũng vậy. AUC và PR-AUC phụ thuộc thứ tự trên toàn bộ dữ liệu; mỗi fold chỉ có khoảng 34 khách rời mạng, nên AUC của một fold dao động mạnh. Tính trên cả vector OOF dùng mọi dòng một lúc, và vector đó cũng là đầu vào để chọn ngưỡng hay để xếp chồng mô hình trong bài [Feature Engineering, Ensemble, Experiment Tracking và Tối ưu Notebook](/#/lesson/kag-02). Điểm yếu: nếu các mô hình của từng fold lệch thang xác suất với nhau, ghép chung có thể làm AUC thấp hơn trung bình các fold.

> [!deep] Đào sâu: CV là la bàn, bảng xếp hạng công khai thì không
> Bảng xếp hạng công khai (public leaderboard) thường chỉ chấm trên một phần tập test. Sửa mô hình để tăng điểm công khai thêm một chút trong khi điểm OOF giảm là khớp theo đúng phần dữ liệu nhỏ đó, và hay tụt hạng khi bảng xếp hạng kín (private leaderboard) được công bố. Đừng dùng điểm công khai để chọn tham số, và đừng dò nhãn test qua nhiều lần nộp.

> [!sources]
> - scikit-learn, [Cross-validation: evaluating estimator performance](https://scikit-learn.org/stable/modules/cross_validation.html), bản 1.8.
> - LightGBM, [Parameters Tuning](https://lightgbm.readthedocs.io/en/stable/Parameters-Tuning.html), tài liệu trực tuyến.
