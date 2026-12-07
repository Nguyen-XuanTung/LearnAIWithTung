---
id: mla-04
slug: model-explainability-shap-calibration
course: ml-advanced
order: 4
title: Giải thích mô hình: Feature Importance, SHAP và Calibration
englishTitle: SHAP, Permutation Importance & Calibration
difficulty: intermediate
estimatedMinutes: 14
prerequisites: [ml-14, ml-17]
tags: [shap, feature-importance, calibration, explainability]
sources: [shap-docs, sklearn]
libraries: [scikit-learn, shap, xgboost, matplotlib]
objectives:
  - Phân biệt Gini importance mặc định dễ thiên lệch và Permutation Importance trên validation.
  - Dùng SHAP TreeExplainer giải thích cả toàn cục lẫn từng dự đoán cá nhân.
  - Kiểm tra và hiệu chỉnh xác suất bằng CalibratedClassifierCV và Brier score.
playground: null
isSupplementary: false
---

<!-- tier:quick -->

## Bài toán thực tế

Khi bộ phận chăm sóc khách hàng dùng mô hình `XGBoost` để dự đoán nguy cơ rời bỏ (`datasets/telecom_churn.csv`), hai câu hỏi nghiệp vụ lập tức xuất hiện: thứ nhất, *"Tại sao hệ thống lại báo khách hàng A có `90.3%` nguy cơ rời mạng, và yếu tố nào kéo tăng hay kéo giảm rủi ro này?"*; thứ hai, *"Con số `90.3%` đó có thực sự phản ánh đúng tần suất rời bỏ ngoài đời để tính giá trị vòng đời kỳ vọng và ngân sách giữ chân không?"*. Bài học này giải quyết trọn vẹn bài toán **Giải thích mô hình (Explainability)** với **`permutation_importance`** và **`shap.TreeExplainer`**, kết hợp **Hiệu chỉnh xác suất (`CalibratedClassifierCV`)** đo bằng **`brier_score_loss`**.

## Lý thuyết đủ dùng

Để tin cậy một mô hình dạng hộp đen trên dữ liệu bảng, ta cần ba lớp kiểm chứng độc lập:

1. **Permutation Importance trên tập Validation:** Thay vì tin thuộc tính `feature_importances_` (Gini/Gain MDI) tính ngay trên tập Train (thường thiên vị các biến số liên tục hoặc nhiều hạng mục, thậm chí chấm điểm dương cho cột nhiễu ngẫu nhiên), Permutation Importance xáo trộn ngẫu nhiên một cột $X_j$ trên tập `Validation` giữ kín và đo độ sụt giảm của metric (như `ROC-AUC`).
2. **SHAP (`TreeExplainer`) dựa trên giá trị Shapley:** Phân rã chính xác mỗi dự đoán cá nhân $f(x)$ thành tổng mức nền kỳ vọng $\phi_0 = \mathbb{E}[f(X)]$ cộng với đóng góp có dấu $\phi_j$ của từng đặc trưng (xem dạng biểu đồ thác nước **Waterfall**):

$$
f(x) = \phi_0 + \sum_{j=1}^{d} \phi_j, \qquad \text{Global Importance}_j = \frac{1}{n}\sum_{i=1}^{n} \lvert \phi_j^{(i)} \rvert
$$

3. **Model Calibration và Brier Score:** Một mô hình xếp hạng tốt (`ROC-AUC` cao) vẫn có thể dự đoán xác suất bị đẩy sát hai biên hoặc lệch dưới tỷ lệ thực tế. Hiệu chỉnh **Sigmoid (Platt scaling)** khớp thêm một đường cong logistic 2 tham số trên tập Calibration, còn **Isotonic Regression** khớp hàm đơn điệu phi tham số. Chất lượng xác suất đo bằng **Brier Score** (càng nhỏ càng tốt):

$$
\text{Brier Score} = \frac{1}{n}\sum_{i=1}^{n}\left(\hat{p}^{(i)} - y^{(i)}\right)^2
$$

![Sơ đồ giải thích mô hình và hiệu chỉnh xác suất: Permutation Importance, SHAP Waterfall và CalibratedClassifierCV](/diagrams/mla-04.svg)

**Quan sát hình:** Khối 1 minh họa cách `Permutation Importance` xáo trộn từng cột trên tập `Val` để loại bỏ các cột nhiễu. Khối 2 mô tả biểu đồ `SHAP Waterfall`: bắt đầu từ mức nền `phi_0`, các thanh đỏ đẩy log-odds tăng (`+phi_j`), thanh xanh kéo giảm (`-phi_j`) để cộng ra đúng dự đoán cá nhân `f(x)`. Khối 3 đối chiếu đường cong độ tin cậy (Reliability Diagram) trước và sau `CalibratedClassifierCV`, đưa xác suất dự đoán sát đường chéo lý tưởng và giảm `Brier Score`.

**Đầu vào và đầu ra:** Đầu vào gồm `Pipeline` đã huấn luyện, tập `Validation` giữ kín cho `permutation_importance` và `CalibratedClassifierCV`, cùng tập `Test` cho `shap.TreeExplainer` và đánh giá `brier_score_loss`; đầu ra gồm bảng xếp hạng đặc trưng toàn cục, phân rã SHAP từng mẫu và bộ dự đoán xác suất đã hiệu chỉnh.

**Khi nào nên dùng và không nên dùng:**
- **Nên dùng:** Mọi dự án triển khai cho nghiệp vụ cần giải trình (tín dụng, bảo hiểm, y tế, giữ chân khách hàng) và mọi bài toán sử dụng xác suất $\hat{p}$ để nhân với giá trị tiền tệ hoặc đặt ngưỡng chi phí Bayes.
- **Cẩn trọng / Không nên dùng:** Không tính Permutation Importance hay chạy Calibration trên chính dữ liệu vừa dùng để train mô hình gốc; không dùng `Isotonic Regression` khi tập calibration có quá ít mẫu (`< 500 - 1,000` mẫu) vì dễ overfit đường bậc thang.

## Thư viện sử dụng

| Thư viện | Công dụng trong bài toán | API chính | Input / Output | Tham số & lỗi phổ biến | Thay thế khi cần |
| --- | --- | --- | --- | --- | --- |
| `shap` ([tài liệu](https://shap.readthedocs.io/)) | Tính giá trị Shapley chính xác cho mô hình cây và vẽ Waterfall | `shap.TreeExplainer`, `explainer(X)`, `shap.plots.waterfall`, `shap.summary_plot` | Mô hình cây + bảng đặc trưng -> đối tượng `Explanation` (`.values`, `.base_values`) | Truyền sai không gian dữ liệu (chưa mã hóa khi mô hình học trên OHE); trên `XGBoost` binary, `TreeExplainer` mặc định giải thích ở thang `log-odds` (logit), cần qua `sigmoid` để ra xác suất | `shap.Explainer` tổng quát cho mô hình bất kỳ |
| `scikit-learn` ([tài liệu](https://scikit-learn.org/stable/modules/calibration.html)) | Tính Permutation Importance và hiệu chỉnh xác suất | `permutation_importance`, `CalibratedClassifierCV`, `FrozenEstimator`, `brier_score_loss`, `CalibrationDisplay` | `Pipeline` + `(X_val, y_val)` -> tầm quan trọng & xác suất hiệu chỉnh | Trên `scikit-learn >= 1.6/1.8`, `cv="prefit"` đã bị gỡ bỏ; phải bọc mô hình đã fit bằng `FrozenEstimator(pipe)` hoặc dùng `cv=5` trên tập huấn luyện | `sklearn.inspection.PartialDependenceDisplay` |
| `xgboost` ([tài liệu](https://xgboost.readthedocs.io/)) | Mô hình cây cơ sở để kiểm chứng MDI, SHAP và Calibration | `XGBClassifier` | Bảng đã xử lý -> logit / xác suất | Để cây quá sâu (`max_depth=6, lr=0.15`) trên tập nhỏ làm xác suất bị lệch biên | `LGBMClassifier`, `RandomForestClassifier` |
| `matplotlib` ([tài liệu](https://matplotlib.org/)) | Vẽ thanh ngang SHAP global và đường cong hiệu chỉnh xác suất | `plt.subplots`, `ax.barh` | Mảng SHAP / xác suất -> biểu đồ chẩn đoán | Quên `plt.close(fig)` trong script hàng loạt gây tốn RAM | `shap.plots` tích hợp |

## Workflow thực tế

Quy trình giải thích và hiệu chỉnh mô hình chuẩn gồm 6 bước tách biệt dữ liệu rõ ràng:

1. **Chia 3 phần phân tầng (`Train 60% / Val-Calib 20% / Test 20%`):** Trên `datasets/telecom_churn.csv`, dùng `480` mẫu huấn luyện, `160` mẫu vừa để đo Permutation Importance và hiệu chỉnh xác suất, khóa `160` mẫu `Test` đến cuối cùng.
2. **Kiểm chứng độ trung thực của cột bằng `permutation_importance` trên `Val`:** Xáo trộn từng cột gốc (như `contract_type`, `tenure_months`, `support_tickets`) trên `X_val` (kèm thử một cột nhiễu giả `random_noise`) để tách tín hiệu thật khỏi thiên vị của Gini/Gain MDI.
3. **Phân tích toàn cục bằng `shap.TreeExplainer`:** Chuyển dữ liệu qua bước tiền xử lý (giữ nguyên tên cột bằng `.set_output(transform="pandas")`), gọi `explainer(X_test_enc)` và xếp hạng theo trung bình trị tuyệt đối `mean(|SHAP|)`.
4. **Giải thích cục bộ dạng Waterfall cho từng khách hàng:** Chọn ca rủi ro cao nhất, đọc `base_value` $\phi_0$ và top đóng góp $\phi_j$ giúp nhân viên CSKH hiểu ngay nguyên nhân cụ thể (ví dụ hợp đồng theo tháng + nhiều vé hỗ trợ).
5. **Kiểm tra độ hiệu chỉnh xác suất trên `Test`:** Nếu `brier_score_loss`, `log_loss` hoặc `mean(p_hat)` lệch xa tỷ lệ thật, tiến hành hiệu chỉnh bằng `CalibratedClassifierCV(FrozenEstimator(raw_pipe), method="sigmoid")` (hoặc `"isotonic"` nếu tập calib đủ lớn) trên `X_val`.
6. **Xác nhận lại trên `Test`:** Đảm bảo phương pháp hiệu chỉnh giảm `brier_score_loss` và `log_loss` mà không làm tụt `ROC-AUC`.

## Tổng kết nhanh

- **Khi nào dùng:** Khi cần giải trình lý do mô hình quyết định (toàn cục và từng cá nhân) và khi cần xác suất $\hat{p}$ tin cậy theo đúng tần suất thật.
- **MDI vs Permutation:** Gini/Gain MDI tính trên Train hay chấm điểm cao giả tạo cho cột nhiễu và cột nhiều mức; `permutation_importance` trên tập `Validation` phản ánh giá trị đóng góp thực tế vào metric dự đoán.
- **SHAP `TreeExplainer`:** Cung cấp thuộc tính cộng tính chính xác $f(x) = \phi_0 + \sum \phi_j$ cho cả xếp hạng toàn cục (`mean(|SHAP|)`) lẫn biểu đồ cục bộ Waterfall từng mẫu.
- **Calibration trong sklearn 1.8:** Bọc mô hình đã huấn luyện bằng `FrozenEstimator(model)` bên trong `CalibratedClassifierCV` (hoặc dùng `cv=5`) thay cho `cv="prefit"` đã bị gỡ bỏ.
- **Chọn Sigmoid vs Isotonic:** Trên tập calibration nhỏ (`160` mẫu), `Sigmoid (Platt)` ổn định và giảm tốt `Brier Score` lẫn `LogLoss`, trong khi `Isotonic` dễ quá khớp.

<!-- tier:practice -->

## Giải thích code mẫu theo khối

Code đầy đủ tại [mla-04.py](file:///C:/Users/LaptopK1/Downloads/GitHub_BengBeng/LearnAIWithTung/examples/ml-advanced/mla-04.py) chạy hoàn chỉnh trên `datasets/telecom_churn.csv`:

1. **Khối chuẩn bị 3 tập và giữ tên cột (`load_and_split_three_way`, `build_xgb_pipeline`):** Chia dữ liệu thành `Train (480) / Val (160) / Test (160)`. `ColumnTransformer(..., verbose_feature_names_out=False).set_output(transform="pandas")` giữ nguyên tên cột dễ đọc sau `OneHotEncoder` để truyền thẳng vào `shap.TreeExplainer`.
2. **Khối kiểm chứng MDI vs Permutation (`compare_mdi_vs_permutation`):** Thêm một cột `random_noise ~ N(0, 1)` độc lập hoàn toàn với `churn`, huấn luyện `XGBoost` rồi đối chiếu `feature_importances_` trên tập Train với `permutation_importance(..., n_repeats=20, scoring="roc_auc")` trên tập `Val`.
3. **Khối giải thích SHAP (`explain_with_shap`):** Dùng `shap.TreeExplainer(xgb_clf)` sinh ma trận Shapley trên tập `Test`, tính `mean(|SHAP|)` toàn cục, chọn mẫu có xác suất churn cao nhất để trích top 5 yếu tố kéo tăng/giảm và kiểm chứng đồng nhất thức $\sigma(\phi_0 + \sum \phi_j) = \hat{p}$.
4. **Khối hiệu chỉnh xác suất (`evaluate_calibration`):** Huấn luyện `XGBoost` cấu hình sâu (`max_depth=6, lr=0.15`) để quan sát hiện tượng lệch xác suất, sau đó bọc qua `FrozenEstimator(raw_pipe)` vào `CalibratedClassifierCV` với `method="sigmoid"` và `method="isotonic"` trên `X_val`, đo `brier_score_loss`, `log_loss`, `roc_auc` và `mean_pred_prob` trên `X_test`.

## Đọc kết quả thực tế

Khi chạy `examples/ml-advanced/mla-04.py` trên `datasets/telecom_churn.csv` (`Train = 480`, `Val/Calib = 160`, `Test = 160`):

1. **Bẫy MDI bị vạch trần bởi Permutation Importance:**
   - Trên tập Train, Gini/Gain MDI chấm cho cột nhiễu thuần túy `random_noise` tỷ trọng `0.0386`, bằng đúng mức điểm của một biến thật là `monthly_fee` (`0.0386`)!
   - Khi chuyển sang `permutation_importance` trên tập `Val`, ba biến dẫn đầu là `contract_type` (`0.1028`), `tenure_months` (`0.0899`) và `support_tickets` (`0.0713`), trong khi `random_noise` nhận điểm âm `-0.0085 +- 0.0089`, chứng minh cột này hoàn toàn vô dụng (thậm chí gây nhiễu nhẹ).
2. **Giải thích toàn cục và cục bộ (Waterfall) bằng `SHAP TreeExplainer`:**
   - Xếp hạng toàn cục `mean(|SHAP|)` trên thang logit: `contract_type_Month-to-month` (`0.6556`), `tenure_months` (`0.5581`), `support_tickets` (`0.5318`), `monthly_fee` (`0.3467`), `contract_type_Two year` (`0.3255`) và `usage_gb` (`0.2765`).
   - Tại mẫu Test `#65` có rủi ro cao nhất: mức nền $\phi_0 = -1.0221$, tổng các đóng góp SHAP kéo log-odds lên `final_logit = +2.2316`, tương ứng $\sigma(2.2316) = 0.9031$ khớp chính xác `P(churn) = 0.9031`. Các động lực đẩy rủi ro mạnh nhất là `support_tickets = 4.0` (`+1.6720`), `contract_type_Month-to-month = 1.0` (`+0.6017`) và `monthly_fee = 384.4` (`+0.5350`).
3. **Hiệu quả của `CalibratedClassifierCV` trên tập `Test` (tỷ lệ churn thật `0.2625`):**
   - `Uncalibrated XGB`: `mean_pred_prob = 0.2051` (bị lệch thấp khá xa mức thật `0.2625`), `Brier = 0.1504`, `LogLoss = 0.4959`, `ROC-AUC = 0.8493`.
   - `Sigmoid (Platt)`: giữ nguyên hoàn toàn thứ tự xếp hạng `ROC-AUC = 0.8493`, kéo `mean_pred_prob` lên `0.2584` (sát tỷ lệ thật `0.2625`), đồng thời giảm `Brier Score` xuống `0.1454` và giảm mạnh `LogLoss` xuống `0.4543`.
   - `Isotonic Regression`: do chỉ fit hàm bậc thang trên `160` mẫu calibration nên bị quá khớp nhẹ (`Brier = 0.1517`, `LogLoss = 0.6579`, `ROC-AUC = 0.8384`). Đây là minh chứng thực nghiệm rõ nét cho quy tắc chọn `method="sigmoid"` khi tập hiệu chỉnh nhỏ.

## AI Coding Practice

Prompt mẫu để AI coding assistant triển khai đúng chuẩn giải thích và hiệu chỉnh mô hình trên `scikit-learn 1.8` và `shap`:

```text
Tôi có file datasets/telecom_churn.csv với nhãn churn và các cột [tenure_months, monthly_fee, usage_gb, support_tickets, is_vip, contract_type, payment_method].
Hãy viết script Python dùng scikit-learn 1.8+, xgboost và shap:
1. Tách phân tầng Train (60%), Val (20%), Test (20%) với random_state=42.
2. Dùng ColumnTransformer(...).set_output(transform="pandas") + XGBClassifier trong Pipeline, sau đó tính permutation_importance trên tập Val.
3. Dùng shap.TreeExplainer trên bước clf của Pipeline cho tập Test: in top 6 mean(|SHAP|) và 5 yếu tố đóng góp lớn nhất (cùng base_value) cho mẫu có xác suất churn cao nhất.
4. Dùng CalibratedClassifierCV(FrozenEstimator(raw_pipe), method="sigmoid") và method="isotonic" fit trên Val, rồi in brier_score_loss, log_loss và roc_auc trên Test.
```

**Checklist kiểm chứng code AI tạo ra trước khi tin tưởng:**
- [ ] `permutation_importance` có chạy trên tập `Val` (hoặc `Test`) giữ kín thay vì tập `Train` không?
- [ ] Khi truyền dữ liệu vào `shap.TreeExplainer(model)`, dữ liệu đó đã đi qua đúng bước `.named_steps["prep"].transform(...)` để khớp số cột và thứ tự cột với lúc `fit` chưa?
- [ ] Code hiệu chỉnh xác suất trên `scikit-learn 1.8` có dùng `FrozenEstimator(pipe)` (hoặc `cv=5`) thay vì `cv="prefit"` đã bị loại bỏ không?
- [ ] Tác giả có kiểm tra `brier_score_loss` và `log_loss` trên `Test` để tránh trường hợp `Isotonic` bị quá khớp khi tập calibration quá nhỏ không?

<!-- tier:deep -->

## Kiến thức chuyên sâu (Tùy chọn)

**Giá trị Shapley (Shapley Values)** xuất phát từ lý thuyết trò chơi hợp tác: đóng góp công bằng $\phi_j$ của đặc trưng $j$ là trung bình có trọng số mức chênh lệch dự đoán khi thêm đặc trưng $j$ vào mọi tập con đặc trưng $S \subseteq F \setminus \{j\}$:

$$
\phi_j(f, x) = \sum_{S \subseteq F \setminus \{j\}} \frac{\lvert S \rvert!\,(\lvert F \rvert - \lvert S \rvert - 1)!}{\lvert F \rvert!} \Big[ f_{S \cup \{j\}}(x_{S \cup \{j\}}) - f_S(x_S) \Big]
$$

Với mô hình bất kỳ, tính tổng trên $2^{\lvert F \rvert}$ tập con là bất khả thi khi $\lvert F \rvert$ lớn. Tuy nhiên, thuật toán **TreeSHAP** (Lundberg et al., 2020) khai thác cấu trúc cây quyết định bằng cách theo dõi đồng thời tỷ lệ mẫu đi qua các nhánh để tính **chính xác** giá trị Shapley trong thời gian đa thức $O(T L D^2)$ (với $T$ cây, $L$ lá và độ sâu tối đa $D$).

Về **Hiệu chỉnh xác suất**: Platt Scaling (Sigmoid) biến đổi đầu ra $f(x)$ qua hai tham số học bằng MLE trên tập calibration:

$$
\hat{p}_{\text{cal}}(x) = \frac{1}{1 + \exp(A f(x) + B)}
$$

Phép biến đổi đơn điệu dương giữ nguyên thứ tự xếp hạng (`ROC-AUC` không đổi khi $A < 0$) nhưng kéo chỉnh độ tự tin để khớp tần suất thực nghiệm. Trong khi đó, Isotonic Regression tối ưu một hàm bậc thang không giảm gồm nhiều tham số tự do hơn (PAVA algorithm), nên chỉ phát huy ưu thế khi dữ liệu hiệu chỉnh đủ lớn (thường trên $1,000$ mẫu) và độ lệch xác suất không mang dạng chữ S đơn thuần.

## Tài liệu chính thức và tham khảo

- Scott M. Lundberg & Su-In Lee (`shap-docs`), *A Unified Approach to Interpreting Model Predictions* (NeurIPS 2017) & *From Local Explanations to Global Understanding with Explainable AI for Trees* (Nature Machine Intelligence 2020).
- scikit-learn Developers (`sklearn`), *1.16 Probability Calibration (`CalibratedClassifierCV`, `FrozenEstimator`)* và *4.2 Permutation Feature Importance*.
- Alexandria Niculescu-Mizil & Rich Caruana (2005), *Predicting Good Probabilities with Supervised Learning* (ICML 2005).
