---
id: kag-03
title: Case Study Regression và Time Series kèm Submission Pipeline
format: lecture
---

Đề chấm giá nhà bằng RMSLE, và thói quen bảo: hãy cho mô hình học trên $\ln(1 + y)$, với $y$ là giá. Trên 480 căn nhà của ví dụ, Ridge học trên log có OOF RMSLE 0,1065. Cùng Ridge đó học trên giá gốc: 0,0723.

```figure
/images/fig/kag/kag-log-target.png
caption: Giá dự đoán out-of-fold so với giá thật của 480 căn nhà. Bản học trên log cong: đoán cao ở căn rẻ và căn đắt, đoán thấp ở khoảng giữa, và đoán 22 tới 34 tỷ cho sáu trong tám căn trên 15 tỷ.
```

Giá trong bảng này khớp tốt với một tổng các phần như diện tích, quận, tình trạng nhà: Ridge trên giá gốc chỉ lệch khoảng 0,51 tỷ (OOF RMSE). Học trên log biến mỗi phần cộng thành một hệ số nhân, nên căn càng lớn thì dự đoán càng bị nhân lên. Thói quen chỉ đúng khi dữ liệu thật sự như vậy; cách duy nhất để biết là đo cả hai trên cùng các fold.

## Tính tay: RMSLE phạt sai số tương đối

$$
\text{RMSLE} = \sqrt{\frac{1}{n}\sum_{i=1}^{n}\big(\ln(1 + \hat{y}_i) - \ln(1 + y_i)\big)^2}
$$

Mỗi số hạng là $\ln\big((1 + \hat{y})/(1 + y)\big)$, tức chỉ phụ thuộc tỉ lệ giữa dự đoán và giá thật:

- Đoán 3 tỷ cho căn 2 tỷ: ln(4/3) ≈ 0,288.
- Đoán 11 tỷ cho căn 10 tỷ: ln(12/11) ≈ 0,087. Cùng lệch 1 tỷ, căn rẻ bị phạt gấp hơn ba lần.
- Căn 21,1 tỷ: bản log đoán khoảng 32,4, số hạng ln(33,4/22,1) ≈ 0,413; bản giá gốc đoán khoảng 21,7, số hạng ln(22,7/22,1) ≈ 0,027.

Những căn đắt bị đoán vọt lên dễ thấy nhất, nhưng chưa phải phần lớn lỗi: tám căn trên 15 tỷ chỉ góp khoảng 13% tổng các số hạng bình phương trong RMSLE của bản log. Phần còn lại trải khắp bảng: 19 căn dưới 3 tỷ bị đoán cao trung bình 0,91 tỷ, còn căn 5 đến 12 tỷ bị đoán thấp. Bỏ hẳn tám căn đắt ra, bản log vẫn có RMSLE 0,100, bản giá gốc 0,073. File ví dụ chọn mô hình nộp theo OOF RMSLE thấp nhất, và chọn Ridge trên giá gốc.

## Chuỗi thời gian: chia theo thời gian, đặc trưng chỉ từ quá khứ

Bài thứ hai dự báo doanh số bán lẻ theo ngày. Mọi đặc trưng trễ và trung bình trượt đều tính sau `shift(1)`: trung bình 7 ngày của hôm nay dùng 7 ngày trước đó, không dùng hôm nay.

Ví dụ bỏ 28 ngày đầu thiếu đặc trưng, khóa 90 ngày cuối làm test, còn 612 ngày để kiểm định. `TimeSeriesSplit(n_splits=5)` chia thành 6 khúc liên tiếp, mỗi khúc 612 // 6 = 102 ngày:

```figure
/images/fig/kag/kag-tscv.png
caption: Năm fold của TimeSeriesSplit trên 612 ngày. Mỗi fold học trên mọi ngày trước khúc kiểm định, không bao giờ nhìn ngày sau. 90 ngày test chỉ dùng một lần ở cuối.
```

Chấm bằng SMAPE, sai số phần trăm đối xứng. Ngày bán thật 150 mà đoán 135 tốn 2 × 15/(150 + 135) ≈ 10,5%:

$$
\text{SMAPE} = \frac{100\%}{n}\sum_{i=1}^{n}\frac{2\,\lvert \hat{y}_i - y_i \rvert}{\lvert y_i \rvert + \lvert \hat{y}_i \rvert}
$$

Trung bình 5 fold: dự báo bằng doanh số cùng thứ tuần trước (seasonal naive) có SMAPE 8,42%, Ridge 5,53%, LightGBM 6,63%. Ridge thắng mốc so sánh rõ ràng.

> [!warn] Cần lưu ý
> Điểm test 90 ngày của ví dụ (Ridge 5,34%) được tính từng ngày một, biết doanh số thật của hôm trước. Nếu đề bắt nộp cả 90 ngày cùng lúc, `lag_1` của ngày thứ hai trở đi chưa có. Khi đó chỉ dùng được độ trễ từ 90 ngày trở lên, hoặc dự báo nối tiếp từng ngày, như bài [Lag Features, Rolling Statistics và Time Series Validation](/#/lesson/ts-01).

## File nộp: kiểm tra trước khi ghi

Một file nộp sai định dạng bị từ chối hoặc chấm sai, dù mô hình tốt. Hàm kiểm tra của ví dụ chạy năm cổng rồi mới ghi:

```pipeline
Cột | đúng tên và thứ tự như sample_submission
Số dòng | bằng sample_submission
*Cột ID | cùng giá trị, cùng thứ tự
NaN, Inf | không có
Miền giá trị | không dưới ngưỡng, như giá trên 0,1 tỷ
Ghi file | to_csv với index=False, rồi đọc lại
caption: Năm cổng kiểm tra trước khi ghi file nộp. Quên index=False sẽ thêm một cột không tên ở đầu file.
```

Xáo thứ tự các dòng của bản nộp, mỗi ID vẫn đi cùng dự đoán của nó, cổng thứ ba vẫn chặn lại. Tùy hệ thống chấm, có nơi ghép theo ID, có nơi so theo vị trí dòng. Giữ đúng thứ tự của sample_submission thì an toàn với cả hai, và cổng này còn bắt lỗi hay gặp hơn: dự đoán bị tách khỏi ID rồi ghép lại sai.

## Tự kiểm tra

**1.** Tính số hạng RMSLE khi đoán 4 tỷ cho căn 3 tỷ, và khi đoán 14 tỷ cho căn 13 tỷ.

> [!solution] Lời giải
> ln(5/4) ≈ 0,223 và ln(15/14) ≈ 0,069. Cùng lệch 1 tỷ, căn rẻ bị phạt gấp hơn ba lần.

**2.** Phần kiểm định có 700 ngày, dùng `TimeSeriesSplit(n_splits=4)`. Mỗi khúc kiểm định dài bao nhiêu ngày, và fold đầu học trên bao nhiêu ngày?

> [!solution] Lời giải
> 700 // 5 = 140 ngày mỗi khúc. Fold đầu học trên 140 ngày đầu và kiểm định trên 140 ngày tiếp theo; fold cuối học trên 560 ngày.

**3.** Doanh số 5 ngày là 100, 120, 110, 130, 150. Tính trung bình 3 ngày cho ngày thứ năm, có và không có `shift(1)`.

> [!solution] Lời giải
> Có `shift(1)`: (120 + 110 + 130)/3 = 120. Không có: (110 + 130 + 150)/3 = 130, đã chứa 150, chính con số cần dự báo. Đặc trưng đó làm điểm kiểm định đẹp giả.

**4.** Đề bắt nộp dự báo cả 90 ngày tới cùng một lúc. Trong các cột của ví dụ, cột nào còn dùng được?

> [!solution] Lời giải
> Thứ trong tuần, cuối tuần, tháng: luôn biết trước. Khuyến mãi và ngày lễ: dùng được nếu lịch đã có từ trước. Nhiệt độ: chỉ khi có dự báo thời tiết, và nên dùng chính dự báo đó khi huấn luyện. Các cột trễ 1 tới 14 ngày và trung bình trượt thì không, trừ khi dự báo nối tiếp từng ngày.

## Thực hành với code

File `examples/kaggle-applied/kag-03.py` dùng `datasets/housing_prices.csv` (600 căn, tách 480 và 120) và `datasets/retail_sales_daily.csv` (730 ngày).

```snippet
regression_rmsle_oof
```

```output
            model  oof_rmse  oof_rmsle  test_rmsle
        Ridge_raw    0.5120     0.0723      0.0718
      Ridge_log1p    1.1842     0.1065      0.0909
         LGBM_raw    1.1075     0.1144      0.0987
       LGBM_log1p    1.0866     0.1125      0.0931
Blend_50_50_log1p    0.6777     0.0919      0.0781
Nộp theo OOF RMSLE thấp nhất: Ridge_raw
```

```snippet
timeseries_causal_features
```

```output
               model  tscv_rmse  tscv_smape  test_rmse  test_smape
SeasonalNaive(lag_7)    16.8292      8.4163    18.0544      8.3104
               Ridge    10.0754      5.5278    10.2863      5.3356
       LGBMRegressor    12.5693      6.6315    11.9145      5.4632
```

```snippet
submission_pipeline_validator
```

```output
sub_housing.csv: 120 dòng, cột id, price_billion
  dự đoán từ 2.1066 tới 16.8852, valid=True
sub_sales.csv: 90 dòng, cột date, sales
  dự đoán từ 128.57 tới 203.92, valid=True
Bản nộp bị xáo dòng: Thứ tự hoặc giá trị cột ID không khớp sample_submission.
File đã ghi: ['sub_housing.csv', 'sub_sales.csv']
```

Bản nộp bị xáo không được ghi ra đĩa: hàm kiểm tra dừng trước bước `to_csv`.

> [!deep] Đào sâu: khi nào học trên log là đúng
> Học trên log hợp khi giá trị trải nhiều bậc độ lớn và các yếu tố tác động theo tỉ lệ, như lượt xem hay doanh số của cửa hàng nhỏ lẫn lớn. Khi đó mô hình tuyến tính trên log là mô hình nhân trên thang gốc. Một điểm cần nhớ: nếu sai số trên thang log có phân phối chuẩn với phương sai $\sigma^2$, thì $\exp(\hat{z}) - 1$ cho trung vị chứ không cho trung bình, vì $\mathbb{E}[1 + y \mid x] = \exp(\hat{z} + \sigma^2/2)$. Đo bằng RMSE, dự đoán đó thường thấp hơn một chút; đo bằng RMSLE thì không sao.

> [!deep] Đào sâu: đọc kết quả hồi quy kỹ hơn
> Trộn đều hai bản log (OOF RMSLE 0,0919) tốt hơn từng bản, nhưng vẫn thua Ridge trên giá gốc: trộn hai mô hình cùng một lỗi hệ thống không xóa được lỗi đó. Ridge trên giá gốc cũng có điểm yếu: một căn 1,5 tỷ bị đoán chỉ khoảng 0,6 tỷ, trên thang log là sai số lớn, vì ln(1,6/2,5) ≈ −0,45. Mô hình tuyến tính trên giá gốc có thể đoán gần 0 hay âm, nên code kẹp dự đoán ở 0,1 tỷ. Nếu đề cấm dự đoán dưới một mức nào đó, cổng miền giá trị của hàm kiểm tra sẽ báo.

> [!sources]
> - scikit-learn, [TransformedTargetRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.compose.TransformedTargetRegressor.html) và [TimeSeriesSplit](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html), tài liệu trực tuyến.
> - LightGBM, [Python API: LGBMRegressor](https://lightgbm.readthedocs.io/en/stable/pythonapi/lightgbm.LGBMRegressor.html), tài liệu trực tuyến.
