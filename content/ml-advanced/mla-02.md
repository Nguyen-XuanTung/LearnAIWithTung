---
id: mla-02
slug: ensemble-stacking-blending
course: ml-advanced
order: 2
title: Ensemble Learning: Bagging, Boosting, Blending và Stacking
englishTitle: Ensemble, Blending & Stacking
difficulty: intermediate
estimatedMinutes: 14
prerequisites: [ml-11, ml-14, ml-18]
tags: [ensemble, stacking, blending, voting]
sources: [sklearn, islp]
libraries: [pandas, scikit-learn, lightgbm]
objectives:
  - Kết hợp các mô hình đa dạng họ (Linear + Random Forest + LightGBM) để giảm sai số tổng quát.
  - Triển khai VotingClassifier và StackingClassifier bằng scikit-learn không bị leakage.
  - Biết khi nào Blending đơn giản hiệu quả hơn Stacking phức tạp.
playground: null
isSupplementary: false
---

<!-- tier:quick -->

## Bài toán thực tế

Trên bài toán dự đoán khách hàng rời bỏ dịch vụ (`datasets/telecom_churn.csv`), một mô hình tuyến tính (`LogisticRegression`) nắm bắt tốt xu hướng tổng quát nhưng bỏ sót tương tác phi tuyến; `RandomForest` ổn định với nhiễu nhưng xác suất đầu ra thường bị co về giữa; còn `LightGBM` tách ranh giới sắc nét nhưng dễ nhạy cảm khi mẫu ít. Thay vì đặt cược toàn bộ vào một mô hình duy nhất, **Ensemble Learning** kết hợp nhiều họ mô hình độc lập thông qua **Voting**, **Stacking (OOF)** hoặc **Blending** để hạ phương sai, mượt hóa dự đoán xác suất và nâng độ ổn định trên tập Test.

## Lý thuyết đủ dùng

Sức mạnh của Ensemble phụ thuộc vào hai trụ cột: mỗi mô hình thành viên phải đạt chất lượng đủ tốt và sai số của chúng không được tương quan hoàn toàn. Nếu `m` mô hình có dự đoán xác suất $p_1(x), \dots, p_m(x)$ với độ đa dạng khác nhau (ví dụ kết hợp tuyến tính + Bagging + Boosting), phần sai số ngẫu nhiên sẽ triệt tiêu lẫn nhau khi tổng hợp.

$$
\hat{p}_{\text{soft}}(x) = \frac{\sum_{j=1}^{m} w_j \, p_j(x)}{\sum_{j=1}^{m} w_j}, \qquad \hat{p}_{\text{stack}}(x) = \sigma\!\left(\beta_0 + \sum_{j=1}^{m} \beta_j \, p_j(x)\right)
$$

![Sơ đồ Ensemble Learning: Soft Voting, Stacking với dự đoán Out-of-Fold và Blending trên tập Validation](/diagrams/mla-02.svg)

**Quan sát hình:** Khối 1 minh họa `VotingClassifier (Soft)` lấy trung bình có trọng số các xác suất đầu ra từ `LogReg`, `RandomForest` và `LightGBM`. Khối 2 mô tả `StackingClassifier` dùng `5-Fold CV` để tạo ma trận dự đoán **Out-of-Fold (OOF)** sạch leakage cho meta-learner `LogisticRegression`, rồi refit các mô hình nền trên 100% tập `Dev`. Khối 3 đối chiếu **Blending**: tách một phần `Val (25%)` từ tập phát triển để huấn luyện meta-model nhanh gọn hơn nhưng làm giảm lượng dữ liệu huấn luyện cho cả hai tầng.

**Đầu vào và đầu ra:** Đầu vào là danh sách các `(tên, Pipeline)` đã đóng gói đầy đủ `SimpleImputer`, `StandardScaler` và `OneHotEncoder` riêng cho từng họ mô hình; đầu ra là xác suất kết hợp `predict_proba(X)[:, 1]` và nhãn phân loại `predict(X)`.

**Phân biệt bốn kỹ thuật Ensemble cốt lõi:**
- **Bagging vs Boosting (`ml-11`, `ml-14`):** Bagging (Random Forest) huấn luyện song song các cây sâu để giảm phương sai; Boosting (LightGBM/XGBoost) huấn luyện tuần tự để giảm độ chệch.
- **`VotingClassifier` (`hard` vs `soft`):** `hard` đếm phiếu nhãn `0/1` (không dùng được `ROC-AUC` hay chỉnh ngưỡng); `soft` lấy trung bình xác suất (có thể gán `weights` ưu tiên mô hình mạnh hơn).
- **`StackingClassifier` (OOF):** Huấn luyện một **meta-learner** (thường là `LogisticRegression` có điều chuẩn L2) trên các dự đoán **Out-of-Fold** do `StratifiedKFold` sinh ra, giúp meta-learner không bao giờ nhìn thấy dự đoán in-sample.
- **Blending (Holdout):** Tách riêng `X_train` (ví dụ `75%` của `Dev`) để fit các mô hình nền và `X_val` (`25%`) để fit meta-learner. Cách này rất dễ viết tay, tránh được vòng CV $K$ lần, nhưng kém ổn định khi tập dữ liệu nhỏ.

**Khi nào nên dùng và không nên dùng:**
- **Nên dùng:** Khi các mô hình đơn lẻ thuộc các họ khác nhau (tuyến tính, rừng cây, GBDT, mạng neural) có tương quan dự đoán vừa phải (`r < 0.92`) và bài toán ưu tiên độ ổn định xác suất (`LogLoss`, `PR-AUC`, `ROC-AUC`).
- **Không nên dùng:** Khi hệ thống sản xuất bị giới hạn chặt độ trễ suy luận (phải chạy nhiều mô hình song song) hoặc khi chỉ gộp nhiều bản sao gần giống nhau của cùng một thuật toán khiến chi phí tăng mà điểm không cải thiện.

## Thư viện sử dụng

| Thư viện | Công dụng trong bài toán | API chính | Input / Output | Tham số & lỗi phổ biến | Thay thế khi cần |
| --- | --- | --- | --- | --- | --- |
| `scikit-learn` ([tài liệu](https://scikit-learn.org/stable/modules/ensemble.html)) | Đóng gói `Pipeline` nền, chạy `VotingClassifier` và `StackingClassifier` với OOF CV | `VotingClassifier`, `StackingClassifier`, `StratifiedKFold`, `LogisticRegression`, `RandomForestClassifier` | Danh sách `(name, Pipeline)` -> xác suất ensemble | Quên `stack_method="predict_proba"` hoặc truyền `cv="prefit"` không chuẩn; dùng `LogisticRegression` không đủ điều chuẩn (`C` lớn) dễ quá khớp khi các mô hình nền tương quan cao | Viết tay Blending khi dữ liệu rất lớn |
| `lightgbm` ([tài liệu](https://lightgbm.readthedocs.io/)) | Cung cấp thành viên Boosting phi tuyến mạnh trong tổ hợp | `LGBMClassifier` | Bảng đặc trưng đã mã hóa -> xác suất | Không đóng gói bước xử lý riêng hoặc để `num_leaves` quá cao khiến meta-learner thiên vị | `XGBClassifier`, `HistGradientBoostingClassifier` |
| `pandas` ([tài liệu](https://pandas.pydata.org/docs/)) | Đọc CSV, tính ma trận tương quan dự đoán giữa các mô hình | `pd.read_csv`, `DataFrame.corr` | CSV / dict xác suất -> bảng đối chiếu | Trộn lẫn cột nhãn `churn` vào đầu vào hoặc quên tách `X_test` trước khi Blending | `NumPy` khi làm việc thuần mảng |

## Workflow thực tế

Quy trình xây dựng và kiểm chứng Ensemble sạch leakage trên `datasets/telecom_churn.csv` gồm 6 bước:

1. **Khóa kín tập Test (`80/20` phân tầng):** Tách `X_dev (640)` và `X_test (160)` bằng `train_test_split(..., stratify=y, random_state=42)`. Không dùng `X_test` để chọn trọng số hay huấn luyện meta-learner.
2. **Đóng gói mỗi mô hình nền thành `Pipeline` độc lập:** `LogisticRegression` đi kèm `StandardScaler`; `RandomForest` và `LightGBM` không cần scale nhưng đều có `SimpleImputer` và `OneHotEncoder` riêng bên trong `Pipeline`.
3. **Đo độ đa dạng giữa các mô hình đơn lẻ:** Kiểm tra tương quan cặp (`corr()`) trên dự đoán của 3 họ mô hình. Nếu tất cả giống hệt nhau (`corr > 0.98`), ensemble hầu như không mang lại giá trị.
4. **Thử baseline đơn giản trước với `VotingClassifier`:** So sánh `voting="hard"`, `voting="soft"` đều và `voting="soft"` với `weights=[1, 1, 2]`.
5. **Thử `StackingClassifier` dùng OOF CV và Blending trên holdout:** Dùng `StratifiedKFold(n_splits=5)` cho `StackingClassifier` với meta-learner `LogisticRegression(C=0.2)` để chống đa cộng tuyến giữa các dự đoán nền; đối chiếu với Blending `75/25` tách từ `X_dev`.
6. **Chốt giải pháp cân bằng hiệu năng và độ phức tạp:** Chỉ giữ `Stacking` hoặc `Blending` nếu thực sự vượt qua `Soft Voting` và mô hình đơn tốt nhất trên nhiều chỉ số (`ROC-AUC`, `PR-AUC`, `LogLoss`).

## Tổng kết nhanh

- **Khi nào dùng:** Kết hợp các họ mô hình đa dạng (tuyến tính + Bagging + Boosting) để giảm phương sai và mượt hóa xác suất dự đoán.
- **Đa dạng là chìa khóa:** Ensemble phát huy hiệu quả rõ nhất khi sai số giữa các mô hình không tương quan chặt (`corr` quanh `0.85 - 0.90`).
- **Voting vs Stacking vs Blending:** `Soft Voting` đơn giản và bền vững trên tập dữ liệu nhỏ/vừa; `StackingClassifier` tận dụng 100% dữ liệu qua dự đoán **Out-of-Fold**; `Blending` dùng một tập holdout cố định để huấn luyện meta-model nhanh trên tập lớn.
- **Chống leakage tầng 2:** Tuyệt đối không fit meta-learner trên dự đoán `predict_proba(X_train)` của chính các mô hình nền đã học trên `X_train` đó.
- **Điều chuẩn meta-learner:** Vì xác suất của các mô hình nền tương quan mạnh với nhau, meta-learner `LogisticRegression` cần phạt L2 đủ chặt (như `C=0.2`) thay vì mô hình phức tạp.

<!-- tier:practice -->

## Giải thích code mẫu theo khối

Code đầy đủ tại [mla-02.py](file:///C:/Users/LaptopK1/Downloads/GitHub_BengBeng/LearnAIWithTung/examples/ml-advanced/mla-02.py) chạy trên `datasets/telecom_churn.csv` và minh họa đủ bốn cơ chế:

1. **Khối chuẩn bị Pipeline đa họ (`load_churn_data`, `build_base_pipelines`):** Chia `80/20` phân tầng ra `Dev (640)` và `Test (160)`. Hàm `build_base_pipelines` tạo danh sách 3 `Pipeline` riêng biệt (`logreg` có `StandardScaler`, `rf` và `lgbm` dùng `SimpleImputer` + `OneHotEncoder`), giúp cả `VotingClassifier` lẫn `StackingClassifier` chạy chuẩn mà không rò rỉ dữ liệu giữa các fold.
2. **Khối Voting (`evaluate_prob_predictions`, `run_voting_ensembles`):** Huấn luyện song song `VotingClassifier(voting="hard")`, `VotingClassifier(voting="soft")` đều nhau và `VotingClassifier(voting="soft", weights=[1.0, 1.0, 2.0])` ưu tiên gấp đôi trọng số cho `LightGBM`.
3. **Khối Stacking OOF (`run_stacking_oof`):** Khởi tạo `StackingClassifier` với `cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`, `stack_method="predict_proba"` và `final_estimator=LogisticRegression(C=0.2)`. Sau khi `fit(X_dev, y_dev)`, code trích `final_estimator_.coef_` để xem mức đóng góp mà meta-learner gán cho từng họ mô hình.
4. **Khối Blending holdout (`run_blending_holdout`):** Tách `X_dev` thành `X_tr (480)` và `X_val (160)`, fit 3 mô hình nền trên `X_tr`, lấy xác suất trên `X_val` làm ma trận đầu vào `Z_val` kích thước `(160, 3)` để fit `LogisticRegression(C=0.2)`, rồi kiểm chứng trên `Z_test`.

## Đọc kết quả thực tế

Khi chạy `examples/ml-advanced/mla-02.py` trên `datasets/telecom_churn.csv` (`640` mẫu Dev, `160` mẫu Test), kết quả thực nghiệm cho thấy những bài học rất thực tế:

1. **Tương quan xác suất giữa 3 họ mô hình trên Test:**
   - `corr(logreg, rf) = 0.9468`, `corr(rf, lgbm) = 0.9019`, và `corr(logreg, lgbm) = 0.8719`. Dù cùng dự đoán bài toán churn, `LogisticRegression` và `LightGBM` có góc nhìn khác nhau rõ rệt (`0.8719`), tạo dư địa bổ sung tốt cho nhau.
2. **Đối chiếu các mô hình đơn lẻ với Voting, Stacking và Blending:**
   - `Single: logreg`: `ROC-AUC = 0.8436`, `PR-AUC = 0.6563`, `LogLoss = 0.4170`, `F1 = 0.5753`, `Acc = 0.8063`.
   - `Single: rf`: `ROC-AUC = 0.8606`, `PR-AUC = 0.6263`, `LogLoss = 0.4098`, `F1 = 0.5152`, `Acc = 0.8000`.
   - `Single: lgbm`: `ROC-AUC = 0.8779`, `PR-AUC = 0.6568`, `LogLoss = 0.3881`, `F1 = 0.5867`, `Acc = 0.8063`.
   - `Voting (soft equal)`: `ROC-AUC = 0.8739`, `PR-AUC = 0.6738`, `LogLoss = 0.3908`, `F1 = 0.5634`, `Acc = 0.8063`.
   - `Voting (soft [1,1,2])`: đạt kết quả tốt nhất trên toàn bộ 5 chỉ số với `ROC-AUC = 0.8783`, `PR-AUC = 0.6788`, `LogLoss = 0.3863`, `F1 = 0.5915`, `Acc = 0.8187` (vượt tất cả mô hình đơn lẻ).
   - `StackingClassifier (OOF 5-fold)`: đạt `ROC-AUC = 0.8697`, `PR-AUC = 0.6706` (cao hơn cả 3 mô hình đơn lẻ), `LogLoss = 0.4241`, `F1 = 0.5373`, `Acc = 0.8063`, với trọng số meta-learner `{'logreg': 1.9508, 'rf': 1.1133, 'lgbm': 0.9269}`.
   - `Blending (75/25 holdout)`: tụt xuống `ROC-AUC = 0.8575`, `PR-AUC = 0.6464`, `LogLoss = 0.4587`, `F1 = 0.2963`, `Acc = 0.7625` với trọng số `{'logreg': 1.0936, 'rf': 0.7365, 'lgbm': 1.0597}`.
   - `VotingClassifier (hard)`: đạt `F1 = 0.5588`, `Acc = 0.8125`.
3. **Bài học thực tiễn quan trọng:**
   - Trên tập dữ liệu vừa và nhỏ (`Dev = 640` mẫu), **Blending** chỉ dùng `480` mẫu cho tầng 1 và chỉ có `160` mẫu cho meta-learner nên trọng số tầng 2 bị lệch ngưỡng nghiêm trọng (kéo `F1` xuống `0.2963`). **Stacking OOF** tốt hơn Blending rõ rệt vì dùng đủ `640` mẫu cho cả hai tầng.
   - Tuy nhiên, **Weighted Soft Voting `[1, 1, 2]`** mới là nhà vô địch thực sự về cả `ROC-AUC`, `PR-AUC`, `LogLoss` lẫn `F1` vì không cần ước lượng thêm hệ số cắt mới trên tập mẫu ít, chứng minh nguyên tắc: không phải Stacking phức tạp lúc nào cũng thắng Soft Voting đơn giản.

## AI Coding Practice

Prompt chuẩn để giao AI coding assistant xây dựng bộ so sánh Ensemble chống leakage:

```text
Tôi có file datasets/telecom_churn.csv (các cột số [tenure_months, monthly_fee, usage_gb, support_tickets, is_vip], cột phân loại [contract_type, payment_method], nhãn churn).
Hãy viết script Python dùng scikit-learn và lightgbm:
1. Tách phân tầng Dev (80%) và Test (20%) với random_state=42.
2. Tạo 3 Pipeline riêng: LogisticRegression (có SimpleImputer + StandardScaler + OneHotEncoder), RandomForestClassifier và LGBMClassifier.
3. Đánh giá từng mô hình đơn lẻ, tính ma trận tương quan xác suất dự đoán trên Test.
4. So sánh VotingClassifier(voting="soft", weights=[1,1,2]), StackingClassifier(cv=StratifiedKFold(5), final_estimator=LogisticRegression(C=0.2)) và Blending (tách 75/25 từ Dev).
5. In bảng tổng hợp ROC-AUC, PR-AUC, LogLoss, F1 và Accuracy trên Test.
```

**Checklist kiểm chứng code AI tạo ra trước khi tin tưởng:**
- [ ] `StandardScaler` chỉ áp dụng trong `Pipeline` của `LogisticRegression`, hoặc nếu dùng chung trong `ColumnTransformer` thì tuyệt đối phải nằm bên trong từng `Pipeline` chứ không fit trên toàn bộ `X_dev` trước `StackingClassifier`?
- [ ] Meta-learner trong Blending có học trên xác suất của một tập `X_val` độc lập thay vì dự đoán `predict_proba(X_train)` từ chính dữ liệu đã train mô hình nền không?
- [ ] Trong `StackingClassifier`, tham số `cv` có dùng `StratifiedKFold` (cho bài toán phân loại) và truyền cùng `random_state` để tái lập kết quả không?
- [ ] Có đối chiếu Ensemble với từng mô hình đơn lẻ tốt nhất thay vì tự mặc định Ensemble luôn thắng không?

<!-- tier:deep -->

## Kiến thức chuyên sâu (Tùy chọn)

Xét phép tổ hợp tuyến tính các xác suất $\hat{p}_{\text{ens}}(x) = \sum_{j=1}^m w_j p_j(x)$ với $\sum_{j=1}^m w_j = 1, w_j \ge 0$ dưới hàm mất mát lồi như Brier Score hoặc Log-Loss (tính lồi theo dự đoán $p$). Theo bất đẳng thức Jensen, sai số của trung bình có trọng số luôn nhỏ hơn hoặc bằng trung bình có trọng số của các sai số thành viên:

$$
\ell\!\left(y, \sum_{j=1}^m w_j p_j(x)\right) \le \sum_{j=1}^m w_j \, \ell(y, p_j(x))
$$

Độ chênh lệch (vế phải trừ vế trái) tỷ lệ thuận với **độ đa dạng dự đoán** giữa các mô hình thành viên: nếu hai mô hình có cùng độ chính xác nhưng bất đồng ở các vùng mẫu khác nhau, Soft Voting hạ trực tiếp phương sai dự đoán xuống dưới mức của từng mô hình đơn lẻ.

Khi chuyển sang **Stacking (Wolpert, 1992)**, mục tiêu là học vector trọng số $\beta$ tối ưu trực tiếp từ dữ liệu OOF:

$$
Z_{\text{oof}}[i, j] = \hat{p}_j^{(-k(i))}(x^{(i)}), \qquad \hat{\beta} = \arg\min_{\beta} \sum_{i=1}^{n_{\text{dev}}} \ell\!\left(y^{(i)}, \sigma\!\left(\beta_0 + \sum_{j=1}^m \beta_j Z_{\text{oof}}[i, j]\right)\right) + \frac{1}{2C}\lVert \beta \rVert_2^2
$$

Vì $Z_{\text{oof}}[:, j]$ có hệ số tương quan cặp rất cao ($0.87 - 0.95$), ma trận hiệp phương sai của các cột meta có số điều kiện lớn (đa cộng tuyến). Điều chuẩn L2 (giá trị `C` nhỏ) hoặc ràng buộc trọng số không âm (Non-Negative Least Squares / Convex Combination) giúp giữ cho bộ trọng số meta-learner ổn định khi số lượng mẫu hiệu chuẩn $n_{\text{dev}}$ nhỏ hoặc vừa.

## Tài liệu chính thức và tham khảo

- scikit-learn Developers (`sklearn`), *1.11 Ensembles: `VotingClassifier` và `StackingClassifier`* tại https://scikit-learn.org/stable/modules/ensemble.html.
- Gareth James et al. (`islp`), *An Introduction to Statistical Learning: with Applications in Python*, Chương 8: Tree-Based Methods (Bagging, Random Forests, Boosting).
- David H. Wolpert (1992), *Stacked Generalization*, Neural Networks, Vol. 5(2), pp. 241-259.
