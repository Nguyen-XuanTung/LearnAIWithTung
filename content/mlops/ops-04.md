---
id: ops-04
slug: model-monitoring-data-drift
course: mlops
order: 4
title: Model Monitoring, Data Drift và Batch Inference
englishTitle: Monitoring, Data Drift & Batch Inference
difficulty: intermediate
estimatedMinutes: 14
prerequisites: [ops-01, ds-04]
tags: [monitoring, data-drift, batch-inference, psi, ks-test]
sources: [scipy-docs, pandas-docs]
libraries: [pandas, numpy, scipy, scikit-learn]
objectives:
  - Phân biệt Data Drift (phân phối X thay đổi) và Concept Drift (quan hệ X -> y thay đổi).
  - Tính Population Stability Index (PSI) và kiểm định KS-test bằng SciPy phát hiện trôi dữ liệu sản xuất.
  - Triển khai quy trình Batch Inference theo lô an toàn, ghi log và cảnh báo tái huấn luyện.
playground: null
isSupplementary: false
---

<!-- tier:quick -->

## Bài toán thực tế

Một mô hình phát hiện bất thường thiết bị công nghiệp (`sensor_telemetry.csv`) hoạt động xuất sắc khi kiểm thử trên tập dữ liệu lịch sử (`ROC-AUC = 1.0000` trên lô sản xuất đầu tiên). Nhưng vài tháng sau, cảm biến nhiệt độ bắt đầu bị lệch chuẩn hiệu chỉnh (`+4.2 độ C`), vòng bi mòn làm độ rung tăng lên (`x1.28`) và dòng điện tăng thêm `+1.1 A`. Dù không có ngay nhãn hỏng hóc thực tế từ hiện trường để tính Accuracy, hệ thống cần tự động phát hiện phân phối đầu vào đang trượt khỏi dữ liệu huấn luyện để bật cảnh báo bảo trì hoặc kích hoạt tái huấn luyện kịp thời. Bài học này xây dựng hệ thống **Model Monitoring** đo **Data Drift** bằng **PSI (Population Stability Index)** và kiểm định **KS-test (Kolmogorov-Smirnov)**, theo dõi **Prediction Drift** và vận hành luồng **Batch Inference** an toàn.

## Lý thuyết đủ dùng

Hệ thống giám sát mô hình sau triển khai cần theo dõi đồng thời ba tín hiệu:

1. **Phân biệt Data Drift, Concept Drift và Prediction Drift:**
   - **Data Drift (Covariate Shift):** Phân phối đặc trưng đầu vào $P(X)$ thay đổi so với tập chuẩn `Reference` lúc huấn luyện, dù quy luật gốc $P(y \mid X)$ chưa đổi. Phát hiện được **ngay lập tức** mà không cần chờ nhãn $y$.
   - **Concept Drift:** Bản thân mối liên hệ giữa đầu vào và nhãn $P(y \mid X)$ thay đổi (ví dụ ngưỡng nhiệt độ gây hỏng thay đổi do thay linh kiện mới, hoặc kẻ gian đổi thủ đoạn). Chỉ đo được trực tiếp khi có nhãn thật quay về.
   - **Prediction Drift:** Phân phối xác suất đầu ra $P(\hat{y})$ của mô hình dịch chuyển mạnh (tỷ lệ cảnh báo bất thường bỗng tăng vọt từ `3.3%` lên `12%`).
2. **Population Stability Index (PSI):**
   - Chia phân phối cột số của tập `Reference` thành $B$ khoảng (thường $B = 10$ khoảng phân vị), tính tỷ lệ mẫu rơi vào từng khoảng ở `Reference` ($p_i$) và lô sản xuất hiện tại ($q_i$, làm mịn bằng $\epsilon = 10^{-6}$ tránh $\ln 0$):

$$
\mathrm{PSI} = \sum_{i=1}^{B} (q_i - p_i) \ln\left(\frac{q_i}{p_i}\right)
$$

   - **Ngưỡng quy chuẩn:** $\mathrm{PSI} < 0.10$ (**OK**, phân phối ổn định), $0.10 \le \mathrm{PSI} < 0.25$ (**WARN**, dịch chuyển nhẹ cần để ý), $\mathrm{PSI} \ge 0.25$ (**DRIFT**, trôi dữ liệu nghiêm trọng).
3. **Kiểm định Two-Sample Kolmogorov-Smirnov (`scipy.stats.ks_2samp`):**
   - Kiểm định phi tham số so sánh khoảng cách cực đại $D = \sup_x \lvert F_{\text{ref}}(x) - F_{\text{batch}}(x) \rvert$ giữa hai hàm phân phối tích lũy thực nghiệm (ECDF). Khi kết hợp `PSI >= 0.25` và `ks_pvalue < 0.05`, hệ thống giảm thiểu cảnh báo giả trên các lô kích thước vừa.
4. **Quy trình Batch Inference và Cổng quyết định Retrain:**
   - Định kỳ theo giờ/ngày, script Batch Inference nạp `model`, kiểm tra schema batch mới, tính xác suất dự đoán cho toàn bộ lô, xuất báo cáo `PSI`/`KS` cho từng cột và cho chính xác suất dự đoán (`pred_psi`), rồi tự động phân loại trạng thái `HEALTHY`, `INVESTIGATE`, hoặc `TRIGGER_RETRAIN`.

![Sơ đồ Model Monitoring, Data Drift bằng PSI và KS-test trong Batch Inference](/diagrams/ops-04.svg)

**Quan sát hình:** Khối 1 tách `sensor_telemetry.csv` thành `Reference` (`300` mẫu đầu), `Batch 1` bình thường (`150` mẫu giữa) và `Batch 2` mô phỏng trôi cảm biến (`temp_c +4.2`, `vibration_mm * 1.28`, `current_a +1.1`). Khối 2 đối chiếu bảng `PSI` và `KS p-value`: `Batch 1` hoàn toàn bình thường, còn `Batch 2` bật `DRIFT` ở cả 3 cảm biến trôi với `PSI > 2.2` và `KS p = 0.0000`. Khối 3 trình bày cổng quyết định: `Batch 1 -> HEALTHY` (`pred_psi = 0.0113`), `Batch 2 -> TRIGGER_RETRAIN` (`pred_psi = 0.6245`, tỷ lệ báo động tăng vọt lên `12%`).

**Khi nào dùng và giới hạn:**
- **Nên dùng:** Mọi hệ thống chấm điểm định kỳ theo lô (Batch Inference) hoặc dịch vụ thời gian thực cần báo cáo giám sát hàng ngày/tuần khi nhãn thật đến chậm.
- **Hạn chế:** Với mẫu cực lớn ($N > 100,000$), `ks_2samp` trở nên quá nhạy (một dịch chuyển rất nhỏ vô hại cũng cho `p_value < 0.001`), nên bắt buộc **kết hợp hiệu ứng độ lớn (`PSI >= 0.25`)** thay vì chỉ nhìn `p_value`; đồng thời PSI/KS đơn biến chưa phát hiện được drift tương tác giữa hai biến nếu từng biến riêng lẻ vẫn giữ phân phối cũ.

## Thư viện sử dụng

| Thư viện | Công dụng trong bài toán | API chính | Input / Output | Tham số & lỗi phổ biến | Thay thế khi cần |
| --- | --- | --- | --- | --- | --- |
| `scipy` ([tài liệu](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ks_2samp.html)) | Kiểm định sự khác biệt phân phối giữa lô chuẩn và lô sản xuất | `scipy.stats.ks_2samp` | 2 mảng 1D `(ref, cur)` -> `(statistic, pvalue)` | Chỉ nhìn `pvalue < 0.05` trên lô hàng trăm nghìn dòng gây báo động giả liên tục | `scipy.stats.wasserstein_distance` |
| `numpy` ([tài liệu](https://numpy.org/doc/stable/)) | Chia giỏ phân vị từ tập chuẩn và tính công thức PSI | `np.quantile`, `np.histogram`, `np.clip`, `np.log` | Mảng thực 1D -> giá trị `PSI` vô hướng | Chia giỏ trên `cur` thay vì `ref` làm sai điểm chuẩn; quên làm mịn `eps=1e-6` gây lỗi chia cho `0` hoặc `log(0)` | `evidently`, `nannyml` |
| `pandas` ([tài liệu](https://pandas.pydata.org/docs/)) | Quản lý chuỗi log cảm biến, kiểm tra schema batch và lập bảng báo cáo drift | `sort_values`, `DataFrame` | CSV/Parquet -> bảng báo cáo từng đặc trưng | Trộn lẫn thời gian trước khi tách `Reference` và `Batch` | `Polars` cho batch hàng triệu dòng |
| `scikit-learn` ([tài liệu](https://scikit-learn.org/stable/)) | Huấn luyện và chạy Batch Inference `RandomForestClassifier` trong `Pipeline` | `Pipeline`, `StandardScaler`, `RandomForestClassifier` | Ma trận cảm biến -> `predict_proba` | Gọi `predict()` thay vì `predict_proba()` làm mất khả năng tính `pred_psi` trên xác suất liên tục | `LGBMClassifier`, `IsolationForest` |

## Workflow thực tế

1. **Sắp xếp theo trục thời gian và khóa tập `Reference`:** Lấy `300` bản ghi đầu tiên của `sensor_telemetry.csv` làm chuẩn `Reference`, đồng thời kiểm tra mô hình trên `Batch 1` bình thường (`150` bản ghi tiếp theo).
2. **Xây dựng hàm `calculate_psi` từ giỏ phân vị của `Reference`:** Tính biên giỏ `edges = np.quantile(ref, linspace(0, 1, 11))`, mở rộng hai đầu thành `[-inf, ..., +inf]`, đếm tần suất bằng `np.histogram` và làm mịn bằng `1e-6`.
3. **Tính bảng giám sát đa tín hiệu (`compute_drift_report`):** Chạy song song `PSI`, `ks_2samp` (`ks_stat`, `ks_pvalue`) và độ lệch giá trị trung bình cho từng cảm biến; chỉ bật `drift_alert = True` khi đồng thời `psi >= 0.25` và `ks_pvalue < 0.05`.
4. **Thực thi Batch Inference và đo Prediction Drift:** Kiểm tra đủ cột đầu vào, chạy `model.predict_proba(batch_df[SENSOR_COLS])[:, 1]`, tính `pred_psi` và tỷ lệ cảnh báo bất thường `alert_rate`.
5. **Áp dụng luật quyết định tự động (`HEALTHY` / `INVESTIGATE` / `TRIGGER_RETRAIN`):** Kích hoạt tái huấn luyện nếu có từ `2` đặc trưng trở lên bị `DRIFT` hoặc `pred_psi >= 0.25`.

## Tổng kết nhanh

- **Data Drift** ($P(X)$ dịch chuyển) phát hiện được ngay không cần nhãn thông qua **PSI** và **KS-test**, còn **Concept Drift** ($P(y \mid X)$ đổi) cần thu thập lại nhãn thực tế để kiểm chứng.
- Luôn định nghĩa biên giỏ PSI (`np.quantile`) **chỉ từ tập `Reference`**, mở rộng hai biên ra `[-inf, +inf]` và làm mịn tần suất bằng `eps = 1e-6` để tránh `log(0)`.
- Kết hợp ngưỡng độ lớn (`PSI >= 0.25`) với ngưỡng kiểm định thống kê (`ks_pvalue < 0.05`) để lọc bỏ báo động giả.
- Trong **Batch Inference**, luôn giám sát thêm **Prediction Drift** (`pred_psi` và `alert_rate`) để phát hiện sớm mô hình bắt đầu báo động tràn lan hoặc im lặng bất thường.

<!-- tier:practice -->

## Giải thích code mẫu theo khối

Code hoàn chỉnh tại `examples/mlops/ops-04.py` mô phỏng trọn vẹn một chu kỳ giám sát sản xuất trên `datasets/sensor_telemetry.csv`:

1. **Khối tính PSI (`calculate_psi`, `classify_psi`):** Tạo tối đa `10` khoảng phân vị trên mảng `reference`, loại bỏ biên trùng bằng `np.unique`, gán hai biên ngoài cùng là `-np.inf` và `np.inf` để không bao giờ rớt mẫu mới ngoài dải, rồi tính tổng $(q_i - p_i)\ln(q_i/p_i)$ sau khi chặn đáy `1e-6`.
2. **Khối báo cáo kiểm định đặc trưng (`compute_drift_report`):** Duyệt từng cảm biến trong `["temp_c", "vibration_mm", "pressure_bar", "current_a"]`, tính đồng bộ `PSI`, phân loại `OK`/`WARN`/`DRIFT`, chạy `scipy.stats.ks_2samp` và gắn cờ `drift_alert` khi `psi >= 0.25` và `ks_pvalue < 0.05`.
3. **Khối Batch Inference và cổng Retrain (`run_batch_monitoring_cycle`):** Kiểm tra thiếu cột trước khi suy luận, tính xác suất bất thường trên `ref_df` và `batch_df`, đo `pred_psi`, tỷ lệ báo động `alert_rate` (tại ngưỡng `0.50`) và ra quyết định `HEALTHY`, `INVESTIGATE` hoặc `TRIGGER_RETRAIN`.
4. **Khối mô phỏng đối chứng (`main`):** Huấn luyện `Pipeline([StandardScaler, RandomForestClassifier])` trên `300` mẫu đầu, chấm trên `Batch 1` bình thường (`150` mẫu giữa) và đối chứng với `Batch 2` mô phỏng cảm biến bị trôi (`temp_c + 4.2`, `vibration_mm * 1.28`, `current_a + 1.1`).

## Đọc kết quả thực tế

Khi chạy `examples/mlops/ops-04.py` trên `datasets/sensor_telemetry.csv`, các chỉ số giám sát phản ánh trung thực trạng thái hệ thống:

1. **Độ tin cậy gốc trên `Batch 1` bình thường:** Trên `300` mẫu `Reference` (tỷ lệ bất thường `5.00%`), mô hình đạt `ROC-AUC = 1.0000` và `PR-AUC = 1.0000` khi dự đoán `Batch 1`.
2. **Báo cáo giám sát `Batch 1` (chưa drift):**
   - `temp_c`: `PSI = 0.1819 (WARN)`, `ks_pvalue = 0.1281` -> `drift_alert = False`.
   - `vibration_mm`: `PSI = 0.1464 (WARN)`, `ks_pvalue = 0.0462` -> `drift_alert = False` (nhờ yêu cầu `PSI >= 0.25`, không kích hoạt báo động nhầm!).
   - `pressure_bar`: `PSI = 0.1745 (WARN)`, `ks_pvalue = 0.1736` -> `drift_alert = False`.
   - `current_a`: `PSI = 0.0804 (OK)`, `ks_pvalue = 0.6472`.
   - Tổng kết `Batch 1`: `pred_psi = 0.0113`, `alert_rate = 0.0333` (`3.33%`), `drifted_features = 0` -> **`decision = HEALTHY`**.
3. **Báo cáo giám sát `Batch 2` (cảm biến bị trôi):**
   - Ba cảm biến trôi bật đỏ đồng loạt: `temp_c` (`ref_mean = 62.833 -> 66.903`, `PSI = 2.4952`, `ks_stat = 0.5300`, `p = 0.0000`), `vibration_mm` (`1.571 -> 2.018`, `PSI = 2.2795`, `ks_stat = 0.6000`, `p = 0.0000`), và `current_a` (`13.031 -> 14.175`, `PSI = 3.9727`, `ks_stat = 0.6400`, `p = 0.0000`).
   - Cảm biến không đổi `pressure_bar` giữ nguyên `4.792` (`PSI = 0.1358`, `p = 0.9345`, `drift_alert = False`).
   - Tổng kết `Batch 2`: `pred_psi = 0.6245`, `alert_rate` vọt từ `3.33%` lên **`12.00%`**, `drifted_features = 3` -> **`decision = TRIGGER_RETRAIN`**.

## AI Coding Practice

Khi yêu cầu AI viết hệ thống giám sát Data Drift và Batch Inference, hãy chỉ rõ cách tạo giỏ PSI từ tập chuẩn và kết hợp KS-test:

```text
Từ datasets/sensor_telemetry.csv (cột cảm biến: temp_c, vibration_mm, pressure_bar, current_a; nhãn: is_anomaly):
Hãy viết script Python dùng pandas, numpy, scipy và scikit-learn:
1. Sắp xếp theo timestamp_idx; lấy 300 dòng đầu làm Reference, 150 dòng giữa làm Batch 1 bình thường, 150 dòng cuối cộng nhiễu drift làm Batch 2.
2. Viết hàm calculate_psi(ref, cur, n_bins=10) chia ngưỡng phân vị CHỈ từ ref, mở rộng 2 đầu ra -inf/+inf và làm mịn 1e-6 tránh log(0).
3. Viết hàm compute_drift_report tính đồng thời PSI, scipy.stats.ks_2samp (ks_stat, ks_pvalue) và đánh dấu drift_alert = (psi >= 0.25) and (ks_pvalue < 0.05).
4. Chạy Batch Inference với RandomForestClassifier trong Pipeline, tính pred_psi trên predict_proba và in quyết định HEALTHY / INVESTIGATE / TRIGGER_RETRAIN.
```

**Checklist kiểm chứng code AI tạo ra:**
- [ ] Biên giỏ của `calculate_psi` có được tính **duy nhất từ mảng `reference`** và có xử lý hai biên `[-np.inf, np.inf]` để không bỏ sót ngoại lai của `current` không?
- [ ] Công thức PSI có kẹp giá trị tối thiểu `eps = 1e-6` trước khi lấy `np.log` để tránh `ZeroDivisionError` hoặc `inf` không?
- [ ] Hệ thống có kết hợp cả độ lớn `PSI` lẫn `ks_pvalue` thay vì chỉ dựa vào `p < 0.05` đơn lẻ không?
- [ ] Có kiểm tra schema cột đầu vào trước khi gọi `model.predict_proba` trong bước Batch Inference không?

<!-- tier:deep -->

## Kiến thức chuyên sâu (Tùy chọn)

Tại sao hệ số **PSI** lại đối xứng giữa $p_i$ và $q_i$ trong khi **KL Divergence** bất đối xứng? Nếu viết $D_{\mathrm{KL}}(Q \mid\mid P) = \sum q_i \ln(q_i / p_i)$ và $D_{\mathrm{KL}}(P \mid\mid Q) = \sum p_i \ln(p_i / q_i)$, thì tổng của chúng chính là **Jeffrey's Divergence**:

$$
\mathrm{PSI} = D_{\mathrm{KL}}(Q \mid\mid P) + D_{\mathrm{KL}}(P \mid\mid Q) = \sum_{i=1}^{B} (q_i - p_i) \ln\left(\frac{q_i}{p_i}\right) \ge 0
$$

Tính đối xứng giúp PSI phạt cân bằng cả trường hợp giỏ từng đông mẫu nay vắng hẳn lẫn trường hợp xuất hiện cụm mật độ mới ở vùng đuôi phân phối. Ngoài ra, một hạn chế cố hữu của cả PSI lẫn KS-test là chúng chỉ kiểm tra **phân phối biên từng cột riêng lẻ** (univariate). Nếu `temp_c` và `current_a` giữ nguyên biên độ trung bình nhưng đảo ngược chiều tương quan (ví dụ dòng điện cao trong khi nhiệt độ thấp do lỗi cảm biến), cả PSI và KS đều có thể báo `OK`. Để bắt được **multivariate drift**, các hệ thống nâng cao thường huấn luyện một bộ phân loại phụ (**Adversarial Validation**): gắn nhãn `0` cho tập `Reference`, `1` cho `Batch` hiện tại; nếu `ROC-AUC` phân biệt hai tập vượt quá `0.65`, chứng tỏ phân phối chung $P(X)$ đã dịch chuyển rõ rệt, và feature importance của bộ phân loại đó chỉ ngay ra tổ hợp biến gây trôi.

## Tài liệu chính thức và tham khảo

- SciPy Developers (`scipy-docs`), *Statistical functions (`scipy.stats.ks_2samp`)* và kiểm định phi tham số hai mẫu.
- pandas Developers (`pandas-docs`), *DataFrame cleaning, sorting & batch processing*.
