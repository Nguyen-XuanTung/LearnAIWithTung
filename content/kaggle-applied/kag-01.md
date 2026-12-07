---
id: kag-01
slug: kaggle-workflow-cv-oof
course: kaggle-applied
order: 1
title: Quy trình Kaggle: Đọc đề, Metric, Baseline và CV/OOF hợp lệ
englishTitle: Kaggle Workflow, Metric & CV/OOF
difficulty: intermediate
estimatedMinutes: 14
prerequisites: [ml-14, ml-18, ev-03]
tags: [kaggle, cv-oof, baseline, metric]
sources: [sklearn, gbdt-docs]
libraries: [pandas, scikit-learn, lightgbm]
objectives:
  - Phân tích kỹ đề bài, metric chấm điểm và cấu trúc ID/thời gian/nhóm của tập test trước khi code.
  - Thiết lập chiến lược CV khớp hoàn toàn phân bố test và lưu dự đoán OOF chuẩn chỉnh.
  - Tuyệt đối không dùng nhãn test, không leaderboard probing hay rò rỉ dữ liệu.
playground: null
isSupplementary: false
---

<!-- tier:quick -->

## Bài toán thực tế

Trong các cuộc thi dữ liệu bảng (như Kaggle Tabular Playground hay bài toán nội bộ doanh nghiệp mô phỏng cuộc thi), người mới thường mở notebook lên là huấn luyện ngay LightGBM rồi chia ngẫu nhiên một lần `train_test_split`, hoặc nộp nhãn cứng `0/1` thay cho xác suất trong cuộc thi chấm điểm bằng `ROC-AUC` hay `LogLoss`. Hệ quả là điểm CV nội bộ không phản ánh đúng bảng xếp hạng Public/Private Leaderboard: thay đổi nhỏ cũng không biết có thật sự tốt hơn không, hoặc mô hình bị tụt hạng nặng khi chuyển sang tập kiểm tra ẩn nhãn. Bài học này chuẩn hóa bước khởi động bắt buộc trước mọi thử nghiệm phức tạp: đọc kỹ đề bài, căn chỉnh đúng **Metric** mục tiêu, chọn chiến lược **Cross-Validation (CV)** khớp cấu trúc tập Test, dựng thang Baseline và lưu chuẩn dự đoán **Out-of-Fold (OOF)**.

## Lý thuyết đủ dùng

Quy trình khởi động chuẩn cho một bài toán thi đấu dữ liệu bảng dựa trên ba nguyên tắc cốt lõi:

1. **Đọc đề bài và căn chỉnh đúng Metric mục tiêu:**
   - **Metric xếp hạng / xác suất (`ROC-AUC`, `PR-AUC`, `LogLoss`):** Bắt buộc xuất xác suất liên tục từ `predict_proba(...)[:, 1]`. Nếu nộp nhãn rời rạc `0/1` (`predict()`), đồ thị ROC mất toàn bộ độ phân giải ngưỡng và `LogLoss` bị phạt nặng gần vô cực ở các ca đoán sai tự tin.
   - **Metric phân loại cứng (`Accuracy`, `F1`, `MCC`):** Vẫn huấn luyện để lấy xác suất sạch trên OOF trước, rồi mới tối ưu ngưỡng cắt $\tau^*$ trên OOF theo đúng metric chấm điểm.
2. **Chọn chiến lược CV phản ánh đúng cách ban tổ chức tách tập Test:**
   - Dữ liệu bảng độc lập từng dòng: dùng `StratifiedKFold` (phân loại) hoặc `KFold` (hồi quy).
   - Có thực thể lặp lại (`user_id`, `patient_id`, `store_id`) chia tách giữa Train và Test: bắt buộc dùng `GroupKFold` hoặc `StratifiedGroupKFold`. Nếu dùng `StratifiedKFold` thông thường, các dòng cùng một khách hàng rơi vào cả Train và Validation tạo rò rỉ nhóm (group leakage), khiến CV cao ảo.
   - Dự báo tương lai theo ngày/tháng: bắt buộc dùng `TimeSeriesSplit` hoặc Walk-Forward (`ts-01`).
3. **Dự đoán Out-of-Fold (OOF) và Test Averaging:**
   - Trong `K`-fold CV trên tập `Dev` có $n$ mẫu, tại fold thứ $k$ ta fit toàn bộ `Pipeline` (Imputer, Scaler, Encoder, Model) **chỉ trên tập train của fold $k$**, dự đoán xác suất cho phần validation để điền vào mảng `oof_probs` kích thước `(n,)` và cộng dồn $\frac{1}{K} \hat{p}_{\text{test}}^{(k)}$ cho tập `Test`:

$$
\hat{p}_{\text{test}} = \frac{1}{K} \sum_{k=1}^{K} \hat{p}_{\text{test}}^{(k)}, \qquad \text{Score}_{\text{OOF}} = \mathcal{M}\big(y_{\text{dev}}, \text{oof\_probs}\big)
$$

   - Tính metric trực tiếp trên toàn vector `oof_probs` ổn định hơn nhiều so với trung bình từng fold khi metric phi tuyến (như `ROC-AUC`, `PR-AUC`, hoặc tập validation từng fold nhỏ).

![Sơ đồ quy trình Kaggle: Đọc đề, căn chỉnh Metric, chọn CV hợp lệ và lưu OOF](/diagrams/kag-01.svg)

**Quan sát hình:** Khối 1 minh họa cách kiểm tra phân phối `Dev` vs `Test` và cái bẫy mất `0.128` điểm `ROC-AUC` khi nộp nhãn `0/1` thay cho xác suất liên tục. Khối 2 tóm tắt bản đồ chọn CV (`StratifiedKFold`, `GroupKFold`, `TimeSeriesSplit`) cùng bằng chứng rò rỉ nhóm (`0.9776` ảo so với `0.8450` trung thực). Khối 3 trình bày cách lưu vector `oof_probs` và trung bình 5 fold cho tập Test.

**Khi nào dùng và giới hạn:**
- **Nên dùng:** Áp dụng cho 100% dự án ML có bảng dữ liệu cố định và tập Test ẩn nhãn.
- **Hạn chế:** OOF chỉ trung thực khi mọi phép biến đổi có học tham số (`SimpleImputer`, `StandardScaler`, `TargetEncoder`) đều nằm bên trong vòng lặp CV (trong `Pipeline`), và tuyệt đối không dùng thông tin tập `Test` (leaderboard probing hay chỉnh tham số theo điểm Test).

## Thư viện sử dụng

| Thư viện | Công dụng trong bài toán | API chính | Input / Output | Tham số & lỗi phổ biến | Thay thế khi cần |
| --- | --- | --- | --- | --- | --- |
| `pandas` ([tài liệu](https://pandas.pydata.org/docs/)) | Đọc CSV, soi missing value, kiểm tra phân phối cột và xuất file dự đoán | `pd.read_csv`, `DataFrame.isna()`, `iloc` | Đường dẫn CSV -> `DataFrame` sạch | Dùng `.iloc[train_idx]` trong CV thay vì cắt theo index gốc chưa reset gây lệch vị trí | `Polars` khi bảng vượt vài triệu dòng |
| `scikit-learn` ([tài liệu](https://scikit-learn.org/stable/modules/cross_validation.html)) | Tách CV phân tầng/nhóm, đóng gói `Pipeline`, dựng baseline và tính metric | `StratifiedKFold`, `GroupKFold`, `Pipeline`, `DummyClassifier`, `roc_auc_score`, `log_loss` | `(X_dev, y_dev)` -> `oof_probs`, `test_probs` | Truyền nhầm `predict()` thay `predict_proba()[:, 1]` vào `roc_auc_score`; quên `shuffle=True` trong `StratifiedKFold` | `StratifiedGroupKFold` khi vừa mất cân bằng vừa có nhóm |
| `lightgbm` ([tài liệu](https://lightgbm.readthedocs.io/)) | Mô hình GBDT chuẩn nhanh cho dữ liệu bảng sau khi đã có baseline tuyến tính | `LGBMClassifier` | Ma trận đặc trưng đã encode -> xác suất churn | Để `num_leaves=31, n_estimators=100` mặc định dễ overfit trên bảng nhỏ 640 dòng | `XGBClassifier`, `CatBoostClassifier` |

## Workflow thực tế

1. **Kiểm tra đề bài và đối chiếu cấu trúc dữ liệu:** Đọc `shape`, cột bị thiếu (`usage_gb`), tỷ lệ nhãn mục tiêu và đối chiếu miền giá trị giữa tập có nhãn (`Dev`) và tập ẩn nhãn (`Test`).
2. **Chốt đúng hàm chấm điểm (Evaluation Metric):** Xác định bài toán chấm theo `ROC-AUC`, `LogLoss`, `PR-AUC` hay `RMSE` để giữ đầu ra dạng xác suất liên tục hoặc chuyển đổi thang đo phù hợp.
3. **Đóng băng tập Holdout / Chọn bộ tách CV khớp thực tế:** Tách `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` nếu các dòng độc lập, hoặc `GroupKFold` / `TimeSeriesSplit` nếu có thực thể lặp lại hoặc trục thời gian.
4. **Dựng thang Baseline từ `Dummy` đến `LogisticRegression` và `LightGBM`:** Chạy mọi ứng viên trên cùng một `Pipeline` (`ColumnTransformer` nằm trong mỗi fold) và cùng bộ chỉ số CV.
5. **Lưu vector OOF và kiểm tra toàn vẹn đầu ra:** Kiểm tra `oof_probs.shape == (len(X_dev),)`, không có `NaN`/`Inf`, xác suất nằm trong `[0, 1]`, đồng thời ghi nhận trung bình `test_probs` qua 5 fold.

## Tổng kết nhanh

- Luôn kiểm tra cấu trúc Train vs Test và chốt hàm metric trước khi viết bất kỳ dòng code mô hình nào.
- Chọn chiến lược CV (`StratifiedKFold`, `GroupKFold`, `TimeSeriesSplit`) phản ánh chính xác cách dữ liệu Test được tạo ra ngoài thực tế.
- Với các metric dựa trên xếp hạng hoặc xác suất (`ROC-AUC`, `LogLoss`), luôn xuất `predict_proba()[:, 1]` thay vì nhãn cứng `0/1`.
- Lưu đầy đủ dự đoán Out-of-Fold (`oof_probs`) và trung bình dự đoán `Test` qua các fold làm nền tảng cho Feature Engineering và Ensemble ở bước sau.
- Mọi bước tiền xử lý (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`) phải fit lại riêng trong từng fold CV để giữ điểm OOF trung thực.

<!-- tier:practice -->

## Giải thích code mẫu theo khối

Code hoàn chỉnh tại `examples/kaggle-applied/kag-01.py` chạy quy trình Kaggle chuẩn trên `datasets/telecom_churn.csv` (`800` khách hàng) gồm bốn khối chính:

1. **Khối chuẩn bị và Pipeline sạch (`load_competition_split`, `build_model_pipeline`):** Tách `80% Dev` (`640` mẫu) và `20% Test` (`160` mẫu) theo `stratify=y` để giả lập cuộc thi có tập Test giữ kín. Toàn bộ xử lý thiếu (`SimpleImputer`), chuẩn hóa (`StandardScaler`) và mã hóa (`OneHotEncoder(handle_unknown="ignore")`) được đóng gói trong `Pipeline` để không rò rỉ thống kê giữa các fold.
2. **Khối chạy 5-fold Stratified OOF (`run_stratified_oof`):** Vòng lặp đi qua `5` fold, chỉ fit trên `X_dev.iloc[train_idx]`, ghi xác suất validation vào đúng chỉ số `oof_probs[val_idx]` và cộng dồn `test_probs += ... / n_splits`, đồng thời tính cả điểm OOF tổng hợp lẫn trung bình và độ lệch chuẩn từng fold.
3. **Khối đối chứng căn chỉnh Metric (`demonstrate_metric_alignment`):** So sánh ba dạng đầu ra từ cùng một mô hình `LightGBM`: dự đoán hằng số tỷ lệ nền (`prior`), nhãn nhị phân cứng `0/1`, và xác suất liên tục `predict_proba`.
4. **Khối phát hiện Group Leakage (`demonstrate_group_cv_trap`):** Giả lập tình huống mỗi khách hàng có `3` bản ghi nhật ký gần giống nhau, sau đó chạy cùng `LightGBM` qua `StratifiedKFold` (tách nhầm bản ghi của cùng khách hàng sang hai phía) và `GroupKFold` (khóa toàn bộ bản ghi của một khách hàng nằm gọn một bên).

## Đọc kết quả thực tế

Khi chạy `examples/kaggle-applied/kag-01.py` trên `datasets/telecom_churn.csv`, đầu ra thực tế xác nhận rõ từng nguyên tắc:

1. **Phân phối Dev và Test cân bằng:** Tổng dữ liệu có `(800, 8)` với `15` ô thiếu ở `usage_gb`; tỷ lệ rời mạng là `26.56%` trên `Dev` (`640` mẫu) và `26.25%` trên `Test` (`160` mẫu).
2. **Thang đo Baseline trên 5-fold OOF (`Dev`):**
   - `Dummy(prior)`: `OOF AUC = 0.5000`, `OOF LogLoss = 0.5789` (mốc sàn ngẫu nhiên).
   - `LogisticRegression` (trong `Pipeline`): `OOF AUC = 0.8394` (fold `0.8393 +- 0.0333`), `OOF LogLoss = 0.4261`, `Test Avg AUC = 0.8438`.
   - `LightGBM`: `OOF AUC = 0.8041` (fold `0.8040 +- 0.0480`), `OOF LogLoss = 0.4651`, `Test Avg AUC = 0.8656`.
   - **Quan sát quan trọng:** Trên tập `Dev` chỉ có `640` dòng với độ lệch chuẩn từng fold tới `0.0480`, `LogisticRegression` thực tế ổn định và cho `OOF AUC` lẫn `OOF LogLoss` tốt hơn `LightGBM` mặc định. Nếu chỉ nhìn một lần chia đơn lẻ trên `160` mẫu `Test` (`0.8656` vs `0.8438`), người mới rất dễ kết luận vội vàng về mô hình thắng cuộc. Đây là lý do phải tin vào điểm `OOF` đa fold thay vì biến động ngẫu nhiên của một tập nhỏ.
3. **Hậu quả nộp sai định dạng Metric:** Cùng một mảng xác suất `LightGBM`, giữ nguyên `predict_proba` đạt `ROC-AUC = 0.8041` và `LogLoss = 0.4651`. Nếu cắt thành `0/1` trước khi nộp, `Accuracy` vẫn giữ nguyên `0.7781`, nhưng `ROC-AUC` tụt ngay xuống `0.6762` (mất `0.1279`) và `LogLoss` vọt lên `3.0653` (gấp gần `7` lần).
4. **Bẫy Group Leakage:** Khi mỗi khách hàng lặp lại `3` lần, `StratifiedKFold` cho `AUC = 0.9776` đầy ảo giác vì mô hình ghi nhớ khách hàng đã gặp trong Train fold; chuyển sang `GroupKFold` lập tức kéo `AUC` về mức trung thực `0.8450`.

## AI Coding Practice

Khi nhờ AI thiết lập bộ khung baseline và CV cho một cuộc thi mới, hãy chỉ định rõ cấu trúc CV, định dạng OOF và hàm metric:

```text
Tôi có bài toán phân loại nhị phân trên datasets/telecom_churn.csv (cột nhãn churn, có missing ở usage_gb).
Hãy viết script Python dùng scikit-learn và lightgbm:
1. Tách 80% Dev và 20% Test có stratify=y, random_state=42.
2. Đóng gói SimpleImputer, StandardScaler và OneHotEncoder(handle_unknown="ignore") vào Pipeline.
3. Chạy 5-fold StratifiedKFold trên Dev để lưu đầy đủ vector oof_probs (shape (len(X_dev),)) và tính trung bình test_probs qua 5 fold.
4. So sánh DummyClassifier(strategy="prior"), LogisticRegression và LGBMClassifier theo OOF ROC-AUC và OOF LogLoss; kiểm tra assert không có NaN trong oof_probs và test_probs.
```

**Checklist kiểm chứng code AI tạo ra:**
- [ ] `Pipeline` tiền xử lý có được khởi tạo và `.fit()` lại độc lập trong từng vòng lặp fold CV hay không?
- [ ] Code có truyền `predict_proba(...)[:, 1]` (thay vì `predict(...)`) vào `roc_auc_score` và `log_loss` không?
- [ ] Khi dữ liệu có cột nhóm (`group_id`) hoặc cột thời gian (`date`), AI có đổi `StratifiedKFold` sang `GroupKFold` hoặc `TimeSeriesSplit` không?
- [ ] Vector `oof_probs` có được kiểm tra đầy đủ kích thước và không còn phần tử bằng `0` chưa điền do lỗi index không?

<!-- tier:deep -->

## Kiến thức chuyên sâu (Tùy chọn)

Vì sao trong thực tế thi đấu người ta ưu tiên tính metric trên toàn bộ vector `oof_probs` gộp lại thay vì chỉ lấy trung bình $\frac{1}{K}\sum_{k=1}^{K} \text{AUC}_k$ của từng fold? Đối với các metric không tuyến tính hoặc phụ thuộc thứ hạng toàn cục như `ROC-AUC`, `PR-AUC` hay `F1`, việc xếp hạng chỉ các mẫu trong `1/K` dữ liệu có phương sai lớn hơn khi số ca dương tính ở từng fold ít, và các ngưỡng phân bố xác suất giữa các fold có thể hơi lệch nhau về thang hiệu chuẩn (`calibration`). Tính trực tiếp trên vector `oof_probs` vừa đo độ nhất quán xếp hạng xuyên suốt cả `K` mô hình con, vừa là đầu vào trực tiếp để tối ưu ngưỡng cắt $\tau^*$ hay huấn luyện tầng `Meta-Stacking` ở bài `kag-02`.

Ngoài ra, nguyên tắc bất biến của Kaggle là **CV là chiếc la bàn duy nhất**: Public Leaderboard thường chỉ chấm trên một phần nhỏ tập Test (ví dụ 20% đến 30% Test). Việc thay đổi tham số chỉ để nhích Public Leaderboard lên thêm `0.001` nhưng làm OOF CV đi xuống gần như chắc chắn dẫn tới hiện tượng tụt hạng mạnh (shake-up) khi Private Leaderboard được mở ra.

## Tài liệu chính thức và tham khảo

- scikit-learn Developers (`sklearn`), *3.1 Cross-validation: evaluating estimator performance* (`StratifiedKFold`, `GroupKFold`, `TimeSeriesSplit`) và *Pipelines and composite estimators*.
- LightGBM Documentation (`gbdt-docs`), *Parameters Tuning* và *Python API (`LGBMClassifier`)*.
