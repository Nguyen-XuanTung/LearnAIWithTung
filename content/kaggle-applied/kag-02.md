---
id: kag-02
slug: kaggle-fe-ensemble-notebook
course: kaggle-applied
order: 2
title: Feature Engineering, Ensemble, Experiment Tracking và Tối ưu Notebook
englishTitle: Kaggle FE, Ensembling & Reproducibility
difficulty: intermediate
estimatedMinutes: 15
prerequisites: [kag-01, mla-02, ml-21]
tags: [kaggle, feature-engineering, ensemble, reproducibility]
sources: [sklearn, gbdt-docs]
libraries: [pandas, scikit-learn, lightgbm, xgboost]
objectives:
  - Theo dõi bảng thí nghiệm (CV score vs độ phức tạp) để chỉ giữ lại feature thực sự tăng CV.
  - Kết hợp đa dạng mô hình (LightGBM + XGBoost + LogisticRegression) dựa trên dự đoán OOF tối ưu trọng số.
  - Tối ưu bộ nhớ RAM (`float32`/`category`) và cố định hạt giống tái lập submission.
playground: null
isSupplementary: false
---

<!-- tier:quick -->

## Bài toán thực tế

Sau khi dựng xong đường baseline CV/OOF sạch ở `kag-01`, bài toán tiếp theo là cải thiện điểm xếp hạng một cách có kỷ luật chứ không thử mò ngẫu nhiên. Nếu thêm hàng chục đặc trưng cùng lúc mà không ghi chép thí nghiệm, ta không biết đặc trưng nào tăng điểm và đặc trưng nào chỉ gây nhiễu; nếu tính Target Encoding hay Frequency Encoding trên toàn bảng trước khi chia fold, điểm CV tăng vọt giả tạo nhưng sụp đổ trên Test; nếu chỉ dùng một họ mô hình đơn lẻ khi RAM notebook bị tràn do dữ liệu `float64`/`object`, quá trình chạy thực nghiệm sẽ chậm và thiếu đa dạng. Bài học này trình bày bốn kỹ thuật trụ cột để nâng điểm bền vững: tối ưu RAM notebook, **Feature Engineering + OOF Target/Frequency Encoding** chống rò rỉ trong fold, **Experiment Ledger** ghi vết giả thuyết và **OOF Blending / Stacking** kết hợp đa dạng họ mô hình.

## Lý thuyết đủ dùng

Chiến lược cải thiện điểm có kỷ luật gồm bốn thành phần liên kết chặt chẽ:

1. **Tối ưu bộ nhớ RAM cho Notebook (`float32` & `category`):**
   - Trong `pandas`, cột số mặc định chiếm `float64`/`int64` (`8 bytes`/ô) và cột chuỗi `object` tốn nhiều bộ nhớ con trỏ. Ép kiểu an toàn sang `float32` (`4 bytes`), `int8`/`int32` và `"category"` (khi tỷ lệ giá trị duy nhất thấp) giúp cắt giảm `60% - 85%` RAM và tăng tốc đọc ghi mà không làm mất thông tin mô hình cây/tuyến tính.
2. **Feature Engineering miền & OOF Target/Frequency Encoding trong fold:**
   - **Đặc trưng phi trạng thái (Stateless features):** tính độc lập trên từng dòng (như tỷ lệ `fee_per_gb`, `tickets_per_month`, cờ tương tác `high_risk_short_m2m`, ghép cặp `contract_payment`), hoàn toàn không đụng tới nhãn hay thống kê hàng khác.
   - **Mã hóa phụ thuộc dữ liệu trong fold (`pair_te`, `pair_freq`):** Khi mã hóa cặp tương tác `contract__payment` bằng **Smoothed Target Encoding** $\mathrm{TE}(c) = \frac{s_c + m \cdot \bar{y}_{\text{train}}}{n_c + m}$ và **Frequency Encoding** $\mathrm{Freq}(c) = \frac{n_c}{N_{\text{train}}}$, bộ biến đổi bắt buộc dùng vòng lặp `StratifiedKFold` nội bộ ngay bên trong `fit_transform` để nhãn của mẫu $i$ không bao giờ lọt vào chính đặc trưng `pair_te` của mẫu $i$.
3. **Sổ theo dõi thí nghiệm (Experiment Ledger):**
   - Mỗi lần thử nghiệm chỉ thay đổi một nhóm giả thuyết (tạo đặc trưng mới hoặc đổi họ mô hình), ghi rõ `exp_id`, `oof_auc`, `oof_logloss`, chênh lệch $\Delta\text{OOF}$ so với mốc tốt nhất trước đó và quyết định `KEEP` hay `DROP/REFERENCE`.
4. **Ensemble đa dạng từ ma trận OOF (`Blending` & `Stacking`):**
   - Kết hợp mô hình khác hẳn về bản chất (tuyến tính `LogisticRegression` + cây boosting `LightGBM` và `XGBoost`) giảm phương sai hiệu quả hơn nhiều so với trộn các mô hình cùng một họ.
   - **Weighted OOF Blending:** tìm bộ trọng số không âm $w_1, \dots, w_M$ ($\sum_j w_j = 1$) cực tiểu hóa `LogLoss` (hoặc tối đa `ROC-AUC`) trên ma trận dự đoán OOF:

$$
\hat{p}_{\text{blend}} = \sum_{j=1}^{M} w_j \cdot \hat{p}_{\text{oof}}^{(j)}, \qquad w_j \ge 0, \quad \sum_{j=1}^{M} w_j = 1
$$

   - **Meta-Stacking:** dùng một mô hình đơn giản (`LogisticRegression` có điều chuẩn $L_2$) học cách kết hợp ma trận đầu ra OOF qua **Nested CV** để tránh mô hình tầng hai tự khớp quá mức lên OOF.

![Sơ đồ Feature Engineering, Experiment Ledger, OOF Blending và Tối ưu RAM](/diagrams/kag-02.svg)

**Quan sát hình:** Khối 1 minh họa hai bước tối ưu hóa dữ liệu đầu vào: giảm `82.97%` RAM nhờ downcast kiểu và tạo đặc trưng kèm `pair_te`/`pair_freq` hoàn toàn bên trong fold. Khối 2 hiển thị bảng Experiment Ledger ghi nhận `LightGBM` nhảy vọt `+0.0212` AUC nhờ bộ đặc trưng mới (`0.8037 -> 0.8249`), trong khi `LogReg_FE` đạt mốc đơn lẻ cao nhất (`0.8404`). Khối 3 trình bày cách `Weighted Blend` (`0.7113 * LogReg_FE + 0.2887 * LGBM_FE`) nâng tiếp `OOF AUC` lên `0.8411` và `Meta Stacker` đạt `Test AUC = 0.8448`.

**Khi nào dùng và giới hạn:**
- **Nên dùng:** Mọi bài toán dữ liệu bảng cần cải thiện điểm ổn định từ baseline lên mô hình sản xuất hoặc nộp bài thi.
- **Hạn chế:** Không ép trọng số blend quá khớp trên tập OOF nhỏ (luôn ưu tiên trọng số đơn giản, ít tham số như SLSQP ràng buộc lồi hoặc trung bình đều nếu các mô hình có hiệu năng tương đương); tránh đưa quá nhiều biến tương tác nhiễu khiến mô hình tuyến tính bị đa cộng tuyến.

## Thư viện sử dụng

| Thư viện | Công dụng trong bài toán | API chính | Input / Output | Tham số & lỗi phổ biến | Thay thế khi cần |
| --- | --- | --- | --- | --- | --- |
| `pandas` ([tài liệu](https://pandas.pydata.org/docs/)) | Tối ưu RAM (`astype`, `memory_usage`), tạo đặc trưng ghép cột và quản lý bảng Ledger | `astype(np.float32)`, `astype("category")`, `memory_usage(deep=True)` | `DataFrame` thô -> `DataFrame` gọn nhẹ | Ép `float16` dễ mất chính xác hoặc lỗi `scikit-learn`; giữ `float32` là an toàn nhất | `Polars` khi dữ liệu bảng rất lớn |
| `scikit-learn` ([tài liệu](https://scikit-learn.org/stable/modules/generated/sklearn.base.TransformerMixin.html)) | Tự viết `BaseEstimator`/`TransformerMixin` đóng gói OOF Encoding sạch trong `Pipeline` | `BaseEstimator`, `TransformerMixin`, `LogisticRegression`, `StratifiedKFold` | `(X_train, y_train)` -> đặc trưng không leakage | Quên tách `fit_transform` (OOF nội bộ) khỏi `transform` (áp bảng đã học) gây rò rỉ train fold | `TargetEncoder` tích hợp sẵn ở scikit-learn 1.3+ |
| `lightgbm` & `xgboost` ([tài liệu](https://xgboost.readthedocs.io/)) | Hai thư viện GBDT tạo độ đa dạng cây lá/cây theo tầng cho Ensemble | `LGBMClassifier`, `XGBClassifier` | Ma trận đã encode -> xác suất dự đoán | Để cây quá sâu (`max_depth > 6`) trên dữ liệu nhỏ làm giảm chất lượng xác suất khi blend | `CatBoostClassifier` khi nhiều biến phân loại |
| `scipy` ([tài liệu](https://docs.scipy.org/doc/scipy/reference/optimize.html)) | Tìm trọng số tối ưu lồi không âm cho OOF Blending | `scipy.optimize.minimize(..., method="SLSQP")` | Ma trận OOF `(N, M)` -> vector trọng số `w*` | Quên ràng buộc `sum(w) == 1` và `bounds=[(0, 1)]` làm xác suất vượt ngoài `[0, 1]` | `LogisticRegression` hoặc quét lưới thô (`np.linspace`) |

## Workflow thực tế

1. **Tối ưu kiểu dữ liệu ngay sau khi đọc CSV:** Kiểm tra `memory_usage(deep=True)`, ép cột số thực sang `float32`, số nguyên nhỏ sang `int8`/`int32`, chuỗi lặp lại sang `category`.
2. **Thiết kế `FeatureEngineer` kế thừa `BaseEstimator, TransformerMixin`:** Đặt toàn bộ các phép tính tỷ lệ (`fee_per_gb`, `tickets_per_month`) và OOF Smoothed Target/Frequency Encoding nội bộ vào bên trong `Pipeline`.
3. **Chạy thí nghiệm tuần tự và cập nhật Experiment Ledger:** Ghi nhận đầy đủ `OOF ROC-AUC`, `OOF LogLoss`, mức cải thiện $\Delta$ so với baseline trước khi quyết định giữ đặc trưng.
4. **Huấn luyện ít nhất 2 đến 3 họ mô hình khác biệt trên cùng bộ fold CV:** Sử dụng chung một `StratifiedKFold(..., random_state=42)` để các cột của ma trận OOF khớp từng dòng dữ liệu.
5. **Tối ưu trọng số Blending / Nested Meta-Stacking trên OOF và kiểm chứng lại:** Kiểm tra xem tổ hợp Ensemble có thực sự vượt mọi mô hình thành phần trên OOF hay không trước khi xuất dự đoán cuối cùng.

## Tổng kết nhanh

- Tối ưu kiểu dữ liệu (`float32`, `int8/int32`, `category`) có thể tiết kiệm hơn `80%` RAM mà vẫn giữ nguyên cấu trúc bảng cho các mô hình học máy.
- Feature Engineering bền vững bắt đầu từ ý nghĩa miền bài toán (`fee_per_gb`, `tickets_per_month`) kết hợp OOF Target/Frequency Encoding chạy lồng bên trong `fit_transform` để triệt tiêu rò rỉ nhãn.
- Mọi thay đổi phải đi qua **Experiment Ledger** đo trên cùng một bộ fold CV; đặc trưng không làm tăng CV hoặc làm xấu LogLoss phải mạnh dạn loại bỏ.
- Kết hợp các họ mô hình có cơ chế học khác nhau (`LogisticRegression` tuyến tính + `LightGBM` + `XGBoost` cây boosted) trên ma trận OOF giúp ổn định xác suất và cải thiện tổng quát hóa.
- Cố định `SEED = 42` và giữ Pipeline khép kín từ bước đọc dữ liệu tới ensemble để notebook tái lập được 100%.

<!-- tier:practice -->

## Giải thích code mẫu theo khối

Code hoàn chỉnh tại `examples/kaggle-applied/kag-02.py` minh họa quy trình tối ưu notebook, tạo đặc trưng và hòa trộn mô hình trên `datasets/telecom_churn.csv`:

1. **Khối tối ưu bộ nhớ (`optimize_dataframe_memory`):** Duyệt qua từng cột của `DataFrame`, ép cột thực về `float32`, cột nguyên trong khoảng `[-128, 127]` về `int8`, và cột chuỗi có tỷ lệ giá trị duy nhất nhỏ hơn `50%` về kiểu `category`, trả về bảng mới kèm thống kê dung lượng trước/sau.
2. **Khối Feature Engineering chống rò rỉ (`ChurnFeatureEngineer`):** Thực hiện hai lớp biến đổi: lớp phi trạng thái tạo `fee_per_gb`, `tickets_per_month`, `high_risk_short_m2m`, `contract_payment`; và lớp có trạng thái tính `pair_te` (Smoothed Target Encoding với $m = 15$) cùng `pair_freq` qua `5-fold StratifiedKFold` nội bộ trong `fit_transform` rồi lưu bảng ánh xạ toàn fold cho bước `transform` trên validation và test.
3. **Khối sổ theo dõi thí nghiệm (`run_oof_experiment` và `main`):** Chạy tuần tự 5 thí nghiệm (`E01_LogReg_Raw`, `E02_LGBM_Raw`, `E03_LogReg_FE`, `E04_LGBM_FE`, `E05_XGB_FE`) trên cùng 5 fold, lưu cả vector OOF lẫn trung bình 5 fold Test vào `oof_store` và `test_store`, đồng thời tạo bảng Ledger kèm trạng thái `KEEP`/`REFERENCE`.
4. **Khối Blending & Meta-Stacking (`optimize_oof_blend_weights`):** Dùng `scipy.optimize.minimize` (thuật toán `SLSQP`) tìm bộ trọng số tối thiểu hóa `LogLoss` trên 3 mô hình `E03_LogReg_FE`, `E04_LGBM_FE`, `E05_XGB_FE`, đồng thời đối chiếu với `LogisticRegression` Meta-Stacker chạy qua `5-fold StratifiedKFold` lồng nhau.

## Đọc kết quả thực tế

Khi thực thi `examples/kaggle-applied/kag-02.py` trên `datasets/telecom_churn.csv`, bảng kết quả cho thấy bốn bài học rất sát thực tế:

1. **Tiết kiệm RAM đáng kể:** `telecom_churn.csv` giảm ngay từ `65.69 KB` xuống `11.19 KB`, tức giảm **`82.97%`** dung lượng bộ nhớ chỉ bằng phép ép kiểu an toàn.
2. **Tác động khác nhau của Feature Engineering theo từng họ mô hình (Experiment Ledger):**
   - `E01_LogReg_Raw`: `OOF AUC = 0.8394`, `LogLoss = 0.4261`.
   - `E02_LGBM_Raw`: `OOF AUC = 0.8037`, `LogLoss = 0.4640`.
   - `E03_LogReg_FE`: tăng nhẹ lên `OOF AUC = 0.8404` (`+0.0010`, `KEEP`), `LogLoss = 0.4294`.
   - `E04_LGBM_FE`: nhảy vọt từ `0.8037` lên `OOF AUC = 0.8249` (**`+0.0212`**) và `LogLoss` giảm từ `0.4640` xuống `0.4417`. Điều này chứng tỏ các biến tỷ lệ (`fee_per_gb`, `tickets_per_month`) giúp cây quyết định tách nhánh trực diện hơn thay vì phải xấp xỉ đường chéo bằng nhiều bậc thang.
   - `E05_XGB_FE`: đạt `OOF AUC = 0.8174`, `LogLoss = 0.4482`.
3. **Hiệu quả của Ensemble trên đa dạng mô hình:**
   - Thuật toán `SLSQP` chọn bộ trọng số tối ưu `[0.7113, 0.2887, 0.0]` (kết hợp mô hình tuyến tính mạnh nhất `LogReg_FE` và mô hình cây mạnh nhất `LGBM_FE`, tự động loại `XGB_FE` có tương quan cao nhưng kém hơn `LGBM_FE` trên bảng nhỏ này).
   - `Weighted Blend` nâng `OOF AUC` lên **`0.8411`** (vượt mọi mô hình đơn lẻ) và giảm `OOF LogLoss` xuống `0.4267` (tốt hơn `LogReg_FE` là `0.4294`).
   - `Meta Stacker` (`LogisticRegression` qua Nested CV) đạt `OOF AUC = 0.8354` nhưng đạt `Test AUC = 0.8448` cao nhất trên tập Test ẩn nhãn. Vì `OOF AUC` của `Weighted Blend` (`0.8411`) ổn định và ít tham số hơn trên `640` mẫu `Dev`, theo đúng kỷ luật CV ta ưu tiên `Weighted Blend`.

## AI Coding Practice

Khi giao cho AI nhiệm vụ bổ sung Feature Engineering và Blending từ OOF, hãy dùng prompt nêu rõ cơ chế chống rò rỉ và yêu cầu Ledger:

```text
Từ bài toán phân loại rời mạng trên datasets/telecom_churn.csv (đã chia 80% Dev / 20% Test stratify=y, random_state=42):
1. Viết hàm optimize_dataframe_memory(df) ép kiểu float32, int8/int32 và category, in dung lượng KB trước và sau.
2. Tạo Custom Transformer ChurnFeatureEngineer(BaseEstimator, TransformerMixin) tính fee_per_gb, tickets_per_month và Smoothed Target Encoding cho cặp (contract_type, payment_method) bằng 5-fold StratifiedKFold nội bộ trong fit_transform.
3. Chạy 5-fold OOF cho LogisticRegression, LGBMClassifier và XGBClassifier; lưu bảng Experiment Ledger so sánh OOF ROC-AUC và OOF LogLoss trước/sau khi thêm feature.
4. Dùng scipy.optimize.minimize (SLSQP) tìm trọng số không âm (tổng bằng 1) tối ưu LogLoss từ ma trận OOF của các mô hình và in kết quả OOF/Test của Weighted Blend.
```

**Checklist kiểm chứng code AI tạo ra:**
- [ ] `ChurnFeatureEngineer` có tính `OOF` nội bộ riêng trong `fit_transform` và chỉ dùng `.map(...)` từ bảng đã lưu ở `transform` không?
- [ ] Các mô hình thành phần đưa vào Ensemble có chạy trên **cùng một bộ chia `StratifiedKFold(random_state=42)`** để hàng trong ma trận OOF khớp nhau 1-1 không?
- [ ] Bộ tối ưu trọng số blend có ràng buộc trọng số không âm và tổng bằng `1` không?
- [ ] Code có tránh ép kiểu `float16` (gây mất độ chính xác trong `StandardScaler`) và luôn `fillna` bằng median tính từ train fold không?

<!-- tier:deep -->

## Kiến thức chuyên sâu (Tùy chọn)

Tại sao `Weighted Blend` (tổ hợp lồi với $w_j \ge 0, \sum w_j = 1$) thường an toàn hơn `Meta-Stacking` trên các tập dữ liệu vừa và nhỏ ($N < 5,000$)? Xét không gian giả thuyết của tầng hai: `Weighted Blend` chỉ có $M - 1$ bậc tự do bị chặn chặt trong đơn hình xác suất (simplex), không tự đảo dấu trọng số của mô hình thành phần và không có hệ số chặn lớn làm lệch hiệu chuẩn. Ngược lại, một `Meta-Stacker` tuyến tính không ràng buộc dấu có thể gán trọng số âm lớn cho một mô hình khi hai mô hình gốc tương quan cao ($r > 0.92$, đa cộng tuyến mạnh), dẫn tới hiện tượng **overfit vào ma trận OOF**. Đây chính là lý do trong code thực tế ta thấy `Meta Stacker` bị tụt nhẹ `OOF AUC` (`0.8354`) so với `Weighted Blend` (`0.8411`).

Về mặt hiệu năng bộ nhớ và tái lập Notebook: trên Kaggle/Colab với giới hạn `12 - 16 GB RAM`, việc giải phóng các biến trung gian lớn (`del df_raw; gc.collect()`) sau khi downcast `float32`, lưu trực tiếp mảng `oof_preds.npy` thay vì giữ toàn bộ `5` đối tượng mô hình lớn cùng lúc trong RAM, và cố định toàn bộ `random_state` từ `StratifiedKFold`, `LGBMClassifier`, `XGBClassifier` là điều kiện bắt buộc để ấn `Run All` vẫn ra đúng y nguyên kết quả `submission.csv`.

## Tài liệu chính thức và tham khảo

- scikit-learn Developers (`sklearn`), *Developing scikit-learn estimators* (`BaseEstimator`, `TransformerMixin`) và *Ensembles*.
- XGBoost & LightGBM Documentation (`gbdt-docs`), *XGBClassifier*, *LGBMClassifier* và kiểm soát overfitting trên bảng nhỏ.
