---
id: kag-03
slug: kaggle-case-study-regression-ts
course: kaggle-applied
order: 3
title: Case Study Regression và Time Series kèm Submission Pipeline
englishTitle: Regression & Time Series Case Study
difficulty: intermediate
estimatedMinutes: 16
prerequisites: [kag-02, ts-02]
tags: [kaggle, regression, time-series, submission]
sources: [sklearn, gbdt-docs]
libraries: [pandas, scikit-learn, lightgbm, matplotlib]
objectives:
  - Giải quyết trọn vẹn bài toán dự báo nhu cầu bán lẻ từ `retail_sales_daily.csv` theo đúng metric RMSE/RMSLE/SMAPE.
  - Thiết kế pipeline tạo lag/calendar feature, validate walk-forward và kiểm tra toàn vẹn file submission (shape, NaN, ID order).
playground: null
isSupplementary: false
---

<!-- tier:quick -->

## Bài toán thực tế

Hai dạng bài toán phổ biến nhất trên Kaggle và trong doanh nghiệp là **Hồi quy giá trị liên tục (Regression)** như định giá bất động sản (`housing_prices.csv`) và **Dự báo chuỗi thời gian (Time Series)** như dự báo doanh số bán lẻ hàng ngày (`retail_sales_daily.csv`). Người mới thường gặp ba lỗi nghiêm trọng ở chặng cuối: (1) ép cứng biến đổi $\ln(1 + y)$ theo thói quen cho mọi bài toán `RMSLE` mà không kiểm tra xem trên CV có thực sự giảm lỗi hay không; (2) quên `.shift(1)` hoặc chia `KFold` ngẫu nhiên trên chuỗi thời gian khiến mô hình rò rỉ tương lai; và (3) xuất file `submission.csv` bị sai tên cột, dư cột index `Unnamed: 0`, lệch thứ tự ID hoặc chứa giá trị âm/`NaN` dẫn đến lỗi chấm bài (`Submission Scoring Error`). Bài học này thực hành trọn vẹn cả hai case study kèm một **Submission Pipeline Validator** tự động.

## Lý thuyết đủ dùng

Để hoàn thành trọn vẹn từ mô hình đến file `submission.csv` đạt chuẩn sản xuất, ta nắm ba khối kiến thức cốt lõi:

1. **Case Study Regression và căn chỉnh Metric `RMSLE`:**
   - Khi cuộc thi chấm theo **RMSLE (Root Mean Squared Logarithmic Error)**, sai số tương đối ở giá trị nhỏ bị phạt tương đương với giá trị lớn:

$$
\text{RMSLE}(y, \hat{y}) = \sqrt{\frac{1}{n} \sum_{i=1}^{n} \Big(\ln(1 + y_i) - \ln(1 + \hat{y}_i)\Big)^2}, \qquad \hat{y}_i \ge 0
$$

   - Để huấn luyện mô hình tối ưu trực tiếp trên thang log, `scikit-learn` cung cấp `TransformedTargetRegressor(regressor=..., func=np.log1p, inverse_func=np.expm1)`. Tuy nhiên, nếu bản chất dữ liệu mục tiêu $y$ vốn có quan hệ **tuyến tính cộng** với đặc trưng $X$ (như giá nhà tuyến tính theo diện tích), ép mô hình tuyến tính fit trên $\ln(1+y)$ sẽ bẻ cong đường khớp thành hàm mũ và làm **xấu** cả `RMSE` lẫn `RMSLE`! Vì vậy luôn phải đối chứng cả hai phương án trên cùng 5-fold CV.
2. **Case Study Time Series với đặc trưng nhân quả và `SMAPE`:**
   - Mọi đặc trưng trễ và trung bình trượt bắt buộc tính sau `.shift(1)` (chẳng hạn `lag_1`, `lag_7`, `sales.shift(1).rolling(7).mean()`) sau khi đã `sort_values("date")`.
   - Tập kiểm định bắt buộc dùng `TimeSeriesSplit` theo thứ tự thời gian, so sánh với mốc **Seasonal-Naive** ($\hat{y}_t = y_{t-7}$) bằng `RMSE` và **SMAPE (Symmetric Mean Absolute Percentage Error)**:

$$
\text{SMAPE}(y, \hat{y}) = \frac{100\%}{n} \sum_{i=1}^{n} \frac{2 \lvert \hat{y}_i - y_i \rvert}{\lvert y_i \rvert + \lvert \hat{y}_i \rvert + \epsilon}
$$

3. **Submission Pipeline Validator (5 cổng kiểm tra bắt buộc):**
   - Trước khi lưu bất kỳ file `submission.csv` nào, pipeline phải tự động kiểm tra: (1) đúng danh sách và thứ tự tên cột với `sample_submission`; (2) đúng số dòng; (3) khớp 100% giá trị và thứ tự cột `ID` / `date`; (4) không tồn tại `NaN` hay `Inf`; (5) mọi dự đoán nằm trong miền hợp lệ (`>= 0` cho giá/doanh số), rồi mới gọi `to_csv(..., index=False)`.

![Sơ đồ Case Study Regression, Time Series và Submission Validator](/diagrams/kag-03.svg)

**Quan sát hình:** Khối 1 đối chiếu `Ridge_raw` vs `Ridge_log1p` trên `housing_prices.csv`, chứng minh quy tắc đo trực tiếp CV trước khi tin vào công thức truyền miệng. Khối 2 tóm tắt luồng tạo đặc trưng nhân quả `.shift(1)` và bước nhảy giảm gần `50%` `SMAPE` của `Ridge` so với `SeasonalNaive(lag_7)` trên `90` ngày Test tương lai. Khối 3 thể hiện 5 cổng kiểm tra tự động bảo vệ file `submission.csv` trước khi nộp.

**Khi nào dùng và giới hạn:**
- **Nên dùng:** `TransformedTargetRegressor(log1p/expm1)` khi phân phối nhãn lệch phải mạnh (như chi phí y tế, thu nhập, lượng truy cập); `TimeSeriesSplit` + `shift(1)` cho mọi bài toán theo dòng thời gian; và `Submission Validator` cho 100% pipeline nộp bài hoặc xuất file batch.
- **Hạn chế:** Khi dự báo nhiều bước vào tương lai ($h > 1$ ngày) mà không có doanh số thực tế của ngày hôm qua, phải dự báo đệ quy (recursive forecasting) từng ngày hoặc chỉ dùng `lag >= h` (`ts-01`).

## Thư viện sử dụng

| Thư viện | Công dụng trong bài toán | API chính | Input / Output | Tham số & lỗi phổ biến | Thay thế khi cần |
| --- | --- | --- | --- | --- | --- |
| `scikit-learn` ([tài liệu](https://scikit-learn.org/stable/modules/generated/sklearn.compose.TransformedTargetRegressor.html)) | Biến đổi mục tiêu `log1p/expm1`, đánh giá `KFold` / `TimeSeriesSplit`, tính `RMSLE` | `TransformedTargetRegressor`, `TimeSeriesSplit`, `root_mean_squared_log_error`, `Ridge` | `(X, y)` -> dự đoán dương trên thang gốc | Truyền dự đoán âm vào `root_mean_squared_log_error` gây `ValueError`; luôn gọi `np.clip(..., 0.0, None)` | Viết hàm loss tùy chỉnh `objective="regression_l2"` trên `log1p(y)` |
| `pandas` ([tài liệu](https://pandas.pydata.org/docs/)) | Sắp xếp ngày, tạo lag/rolling nhân quả, kiểm tra và xuất `submission.csv` | `pd.to_datetime`, `sort_values`, `.shift()`, `.rolling()`, `to_csv(..., index=False)` | CSV -> `DataFrame` & file `submission.csv` | Quên `index=False` trong `to_csv` làm phát sinh cột `Unnamed: 0` gây rớt format nộp bài | `Polars` `write_csv()` |
| `lightgbm` ([tài liệu](https://lightgbm.readthedocs.io/)) | Huấn luyện `LGBMRegressor` cho cả bài toán giá nhà và dự báo bán lẻ | `LGBMRegressor` | Bảng đặc trưng số/phân loại -> giá trị dự đoán | Cây quyết định không ngoại suy tốt xu hướng tăng/giảm ngoài miền train như `Ridge` | `CatBoostRegressor`, `XGBRegressor` |
| `matplotlib` ([tài liệu](https://matplotlib.pydata.org/stable/)) | Vẽ chuỗi dự báo `90` ngày Test so với thực tế và phần dư | `plt.subplots`, `ax.plot` | Chuỗi ngày & doanh số -> biểu đồ kiểm chứng | Quên đóng figure (`plt.close(fig)`) trong script tự động | `seaborn.lineplot` |

## Workflow thực tế

1. **Case Study 1 (Regression):** Tách `480 Dev / 120 Test` trên `housing_prices.csv`, chạy `5-fold KFold OOF` so sánh trực tiếp `Ridge` và `LGBMRegressor` ở hai chế độ mục tiêu thô (`raw`) và mục tiêu `log1p` (`TransformedTargetRegressor`), rồi tạo `Blend_50_50`.
2. **Case Study 2 (Time Series):** Sắp xếp `retail_sales_daily.csv` theo ngày, tạo các cột trễ (`lag_1, lag_2, lag_7, lag_14`), `roll_mean_7/std_7/mean_28` (bắt buộc kèm `.shift(1)`), thuộc tính lịch (`dayofweek, is_weekend, month`) và biến ngoại sinh (`promo, is_holiday, temperature_c`).
3. **Đánh giá Time Series chuẩn nhân quả:** Khóa cứng `90` ngày cuối cùng làm tập `Test`; dùng `TimeSeriesSplit(n_splits=5)` trên tập `Dev` để chấm `RMSE` và `SMAPE`, đối chiếu với `SeasonalNaive(lag_7)` trước khi đánh giá một lần trên `90` ngày cuối.
4. **Kiểm tra Submission Schema tự động:** Đối chiếu `sub_df` với `sample_sub` qua 5 cổng (`columns`, `len`, `ID order`, `NaN/Inf`, `min_val`) trong `tempfile.TemporaryDirectory()` và đọc lại file CSV sau khi ghi để chắc chắn dữ liệu sạch.

## Tổng kết nhanh

- Ngay cả khi metric cuộc thi là `RMSLE`, vẫn phải kiểm chứng trực tiếp trên CV xem biến đổi `log1p` ở mục tiêu có thực sự thắng mục tiêu thô hay không (`Ridge_raw` thắng `Ridge_log1p` trên dữ liệu tuyến tính `housing_prices.csv`).
- Trong bài toán Time Series, khóa cứng cửa sổ cuối làm `Test` và dùng `TimeSeriesSplit` trên `Dev`; mọi đặc trưng trễ và `rolling` trên chuỗi mục tiêu đều bắt buộc đi sau `.shift(1)`.
- Luôn kiểm định mô hình chuỗi thời gian bằng cả metric tuyệt đối (`RMSE`) và metric phần trăm đối xứng (`SMAPE`) so với `Seasonal-Naive`.
- Luôn chạy hàm **Submission Validator** kiểm tra tên cột, số dòng, thứ tự ID, `NaN/Inf` và miền giá trị trước khi nộp `to_csv(..., index=False)`.

<!-- tier:practice -->

## Giải thích code mẫu theo khối

Code hoàn chỉnh tại `examples/kaggle-applied/kag-03.py` giải quyết cả hai bài toán thực tế kèm bộ kiểm tra file nộp:

1. **Khối Regression (`run_housing_rmsle_case`):** Chạy 5-fold `KFold` OOF trên `480` mẫu `Dev` và trung bình 5 fold dự đoán cho `120` mẫu `Test` của `housing_prices.csv`. Bốn cấu hình được đối chứng ngang hàng gồm `Ridge_raw`, `Ridge_log1p` (qua `TransformedTargetRegressor`), `LGBM_raw`, `LGBM_log1p`, cùng tổ hợp `Blend_50_50_log1p`. Mọi đầu ra đều được `np.clip(..., 0.1, None)` để đảm bảo hợp lệ khi tính `root_mean_squared_log_error`.
2. **Khối tạo đặc trưng chuỗi thời gian (`build_causal_sales_features`):** Ép `date` sang `datetime`, gọi `sort_values("date")`, tính `lag_1, lag_2, lag_7, lag_14`, `roll_mean_7`, `roll_std_7`, `roll_mean_28` đều từ `sales.shift(1)` và loại bỏ `28` dòng đầu có `NaN` cửa sổ trượt.
3. **Khối huấn luyện & đánh giá chuỗi thời gian (`run_timeseries_case`):** Cắt cứng `90` ngày cuối cùng (`test_df`) để mô phỏng tương lai chưa biết, đánh giá `SeasonalNaive(lag_7)`, `Ridge` và `LGBMRegressor` bằng `5-fold TimeSeriesSplit` trên phần `Dev` trước khi fit lại toàn bộ `Dev` và chấm `RMSE` cùng `SMAPE` trên `90` ngày cuối.
4. **Khối kiểm tra file nộp (`validate_and_export_submission`):** Nhận DataFrame dự đoán và `sample_sub`, kiểm tra tuần tự 5 điều kiện an toàn, ghi file CSV (`index=False`) vào thư mục tạm (`TemporaryDirectory`) rồi đọc lại để báo cáo thống kê `min/max/mean`.

## Đọc kết quả thực tế

Khi chạy `examples/kaggle-applied/kag-03.py` trên hai bộ dữ liệu thật:

1. **Case Study Regression (`housing_prices.csv`, 600 mẫu):**
   - `Ridge_raw`: `OOF RMSE = 0.5541`, `OOF RMSLE = 0.0866`, `Test RMSLE = 0.0659` (tốt nhất).
   - `Ridge_log1p`: `OOF RMSE = 1.1300`, `OOF RMSLE = 0.1132`, `Test RMSLE = 0.1058`.
   - `LGBM_raw`: `OOF RMSLE = 0.1205`; `LGBM_log1p`: `0.1257`; `Blend_50_50_log1p`: `0.0991`.
   - **Phát hiện thực nghiệm quan trọng:** Mặc dù bài toán chấm theo `RMSLE`, biến mục tiêu `price_billion` trong `housing_prices.csv` tăng tuyến tính theo diện tích và khoảng cách. Khi ép `Ridge` dự đoán $\ln(1+y)$, `Ridge_log1p` áp đặt đường cong hàm mũ lên dữ liệu tuyến tính khiến lỗi `OOF RMSLE` tệ hơn từ `0.0866` lên `0.1132`. Tin theo thực nghiệm CV (`0.0866 < 0.1132`) giúp ta chọn đúng `Ridge_raw`.
2. **Case Study Time Series (`retail_sales_daily.csv`, 730 ngày, 90 ngày cuối làm Test):**
   - `SeasonalNaive(lag_7)`: `TSCV RMSE = 18.3375`, `TSCV SMAPE = 9.3575%`, `Test RMSE = 19.4355`, `Test SMAPE = 8.8666%`.
   - `Ridge`: `TSCV RMSE = 11.4882`, `TSCV SMAPE = 6.5176%`, `Test RMSE = 9.0436`, `Test SMAPE = 4.7745%`.
   - `LGBMRegressor`: `TSCV RMSE = 13.0757`, `TSCV SMAPE = 7.0299%`, `Test RMSE = 10.4010`, `Test SMAPE = 4.7888%`.
   - Cả `Ridge` và `LGBMRegressor` đều giảm gần một nửa sai số `SMAPE` so với `SeasonalNaive(lag_7)`, trong đó `Ridge` thắng nhẹ trên cả `TSCV` lẫn `Test` nhờ nắm bắt mượt quan hệ cộng tính giữa hiệu ứng cuối tuần, khuyến mãi và nhiệt độ.
3. **Submission Pipeline Validator:** Cả `sub_housing.csv` (`120` dòng, cột `['id', 'price_billion']`, miền dự đoán `2.2137 .. 15.4344`) và `sub_sales.csv` (`90` dòng, cột `['date', 'sales']`, miền dự đoán `132.0 .. 201.64`) đều vượt qua 5 cổng kiểm tra với `valid: True` và không để sót file rác ngoài thư mục tạm.

## AI Coding Practice

Khi nhờ AI viết pipeline cho bài toán Time Series hoặc Regression có xuất file `submission.csv`, hãy yêu cầu rõ phần kiểm tra ràng buộc submission và chống rò rỉ:

```text
Hãy viết script Python giải bài toán dự báo chuỗi thời gian trên datasets/retail_sales_daily.csv:
1. Ép date sang datetime, sort_values("date"), tạo lag_1, lag_2, lag_7, lag_14 và roll_mean_7, roll_std_7 có .shift(1) trước .rolling().
2. Lấy 90 ngày cuối làm tập Test, dùng TimeSeriesSplit(n_splits=5) trên phần Dev để so sánh SeasonalNaive(lag_7), Ridge (trong Pipeline có StandardScaler) và LGBMRegressor theo RMSE và SMAPE.
3. Viết hàm validate_and_export_submission(sub_df, sample_sub, id_col, target_col, out_path) kiểm tra đúng cột, đúng số dòng, khớp thứ tự ID, không NaN/Inf, không giá trị âm trước khi to_csv(..., index=False).
```

**Checklist kiểm chứng code AI tạo ra:**
- [ ] Mọi cột rolling trên `sales` có gọi `.shift(1)` trước `.rolling(...)` và dữ liệu đã được `sort_values("date")` chưa?
- [ ] Tập Test chuỗi thời gian có cắt theo thứ tự thời gian (90 ngày cuối) thay vì `train_test_split(..., shuffle=True)` không?
- [ ] Hàm xuất `submission.csv` có đặt `index=False` và kiểm tra chính xác `(sub_df[id_col].values == sample_sub[id_col].values).all()` không?
- [ ] Khi chạy mô hình với `log1p`, code có kiểm chứng lại `RMSLE` so với mô hình trên mục tiêu gốc hay mặc nhiên cho rằng `log1p` luôn tốt hơn?

<!-- tier:deep -->

## Kiến thức chuyên sâu (Tùy chọn)

Ở góc độ tối ưu hóa, tại sao `TransformedTargetRegressor(func=np.log1p, inverse_func=np.expm1)` đôi khi tạo sai số lệch hệ thống (**retransformation bias**)? Khi mô hình dự đoán $\hat{z} = \mathbb{E}[\ln(1 + y) \mid x]$ trên thang logarit với phần dư $\epsilon \sim \mathcal{N}(0, \sigma^2)$, nếu biến đổi ngược trực tiếp bằng $\hat{y} = \exp(\hat{z}) - 1$, kỳ vọng thực tế trên thang gốc là:

$$
\mathbb{E}[1 + y \mid x] = \exp\big(\hat{z} + \tfrac{1}{2}\sigma^2\big) > \exp(\hat{z})
$$

Nghĩa là biến đổi ngược $\exp(\hat{z}) - 1$ sẽ dự đoán **trung vị** thay vì **kỳ vọng trung bình** (có xu hướng đánh giá thấp nhẹ khi đo bằng `RMSE`, nhưng lại tối ưu đúng điểm trung vị hình học cho `RMSLE`). Hiểu rõ tính chất này giải thích vì sao trên `housing_prices.csv`, `Ridge_log1p` vừa tăng `OOF RMSE` (`0.5541 -> 1.1300`) vừa không phù hợp cấu trúc cộng tính của bài toán, trong khi trên các bài toán giá trị trải rộng nhiều bậc độ lớn (`10^2` đến `10^6`) như lượt xem hoặc doanh số cửa hàng đa quy mô, `log1p` lại cực kỳ hữu hiệu.

## Tài liệu chính thức và tham khảo

- scikit-learn Developers (`sklearn`), *TransformedTargetRegressor*, *TimeSeriesSplit* và *Metrics (`root_mean_squared_log_error`)*.
- LightGBM Documentation (`gbdt-docs`), *Regression Objectives & Python API (`LGBMRegressor`)*.
