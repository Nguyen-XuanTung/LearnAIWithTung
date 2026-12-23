---
id: ops-01
title: Model Serialization với joblib, Inference Pipeline và Model Testing
format: lecture
---

Một ứng dụng gửi yêu cầu định giá nhà dạng JSON, với `"district": null` vì người dùng bỏ trống ô quận. Mô hình vẫn trả một con số, không báo lỗi: 5,21 tỷ. Bạn tưởng ô trống đã được điền bằng quận phổ biến nhất trong dữ liệu học, Thu Duc, và căn nhà lẽ ra nhận giá của Thu Duc: 3,86 tỷ.

```figure
/images/fig/ops/ops-missing-district.png
caption: Cùng một căn 50 m², chỉ đổi quận. Quận chưa gặp và None đi thẳng vào pipeline cho cùng một giá; chỉ khi None được đổi thành NaN, bước điền giá trị thiếu mới chạy và cho giá của Thu Duc.
```

JSON `null` thành `None` trong Python. `SimpleImputer` mặc định chỉ điền ô có giá trị `np.nan`, nên `None` lọt qua. `OneHotEncoder(handle_unknown="ignore")` coi nó là một quận lạ và cho cả hàng mã bằng 0. Không có lỗi nào xuất hiện; con số chỉ lặng lẽ khác.

## Đường đi của một yêu cầu

Mô hình được lưu cùng bước tiền xử lý trong một `Pipeline`, nên ở máy chủ không phải viết lại phép chuẩn hóa hay one-hot. Hàm suy luận bọc pipeline bằng vài lớp kiểm tra:

```pipeline
Yêu cầu | một hay nhiều căn nhà
Kiểm tra cột | đủ 8 cột như metadata ghi
Kiểm tra miền | diện tích dương, số phòng không âm
*Đổi None thành NaN | để bước điền giá trị thiếu chạy
Pipeline | điền, chuẩn hóa, one-hot, Ridge
Kiểm tra đầu ra | không có NaN hay Inf
caption: Hàm predict_with_schema_guard của ví dụ. Lớp đổi None thành NaN là phần bài này thêm vào.
```

Gói lưu bằng `joblib` gồm pipeline và metadata: tên và phiên bản mô hình, danh sách cột, phiên bản scikit-learn, sai số trên tập test. Thiếu danh sách cột thì máy chủ không biết đầu vào phải trông thế nào.

## Tính tay: kiểm tra bất biến

Một bài kiểm tra mô hình không so với đáp án đúng; nó kiểm tra những điều phải luôn đúng. Ví dụ giữ nguyên mọi cột của căn 50 m², cách trung tâm 4 km, và đổi từng cột một:

- 50 m²: 5,201 tỷ. Đổi thành 120 m²: 10,675 tỷ. Mỗi m² thêm khoảng (10,675 − 5,201)/70 ≈ 0,078 tỷ, tức 78 triệu đồng.
- Đổi thành cách 12 km: 4,418 tỷ. Mỗi km xa hơn bớt khoảng (5,201 − 4,418)/8 ≈ 0,098 tỷ.

Bài kiểm tra chỉ đòi chiều: nhà to hơn thì đắt hơn, xa hơn thì rẻ hơn. Một lần huấn luyện lại làm đảo chiều sẽ bị chặn trước khi lên máy chủ.

Ba kiểm tra còn lại: dự đoán trước và sau khi lưu rồi nạp lại phải trùng nhau; thiếu cột hay diện tích âm phải bị từ chối; giá trị thiếu và quận lạ vẫn phải cho một số hữu hạn. Bài kiểm tra cuối này đã qua cả khi `None` chưa được điền, vì nó chỉ đòi số hữu hạn. Ví dụ thêm một kiểm tra thứ năm: `None` qua hàm suy luận phải cho cùng kết quả với `np.nan`.

> [!warn] Cần lưu ý
> `joblib` dùng pickle. Tài liệu scikit-learn cảnh báo nạp một file pickle có thể chạy mã tùy ý, nên chỉ nạp file từ nguồn đã xác minh. Nạp mô hình bằng phiên bản scikit-learn khác lúc lưu cũng không được hỗ trợ: có thể chạy, có thể cho kết quả khác, có thể làm sập tiến trình.

## Tự kiểm tra

**1.** Yêu cầu gửi `"condition": null`. Không có lớp đổi None thành NaN, pipeline làm gì với cột này? Có lớp đó thì sao?

> [!solution] Lời giải
> Không có: `None` không được điền, one-hot coi nó là tình trạng lạ, mọi cột mã của `condition` bằng 0. Có: `None` thành NaN, `SimpleImputer` điền tình trạng phổ biến nhất trong dữ liệu học, là Tot.

**2.** Mô hình là Ridge, tuyến tính theo diện tích. Với 5,201 tỷ ở 50 m² và 10,675 tỷ ở 120 m², căn 85 m² cùng các cột khác được đoán bao nhiêu?

> [!solution] Lời giải
> 85 m² nằm giữa 50 và 120, nên giá nằm giữa: 5,201 + (10,675 − 5,201)/2 = 7,938 tỷ.

**3.** Giả sử một lần gọi cho một căn mất 4 ms, một lần gọi cho lô 120 căn mất 8 ms. Đêm nay cần định giá 10.000 căn. Gọi từng căn hay theo lô?

> [!solution] Lời giải
> Từng căn: 10.000 × 4 ms = 40 giây. Theo lô 120: cần 84 lô, 84 × 8 ms ≈ 0,7 giây. Phần lớn thời gian của một lần gọi là chi phí cố định, không phải tính toán trên từng dòng. Số đo thời gian đổi theo máy; tỉ lệ mới là điều đáng nhớ.

**4.** Một người lạ gửi bạn file `model.joblib` "đã huấn luyện sẵn, tốt hơn của bạn". Bạn có nạp thử không?

> [!solution] Lời giải
> Không trên máy có dữ liệu thật. Nạp file pickle có thể chạy mã tùy ý ngay lúc nạp, trước khi bạn kịp gọi `predict`. Nếu cần dùng mô hình của người khác, yêu cầu định dạng không dựa trên pickle, hoặc nạp trong môi trường cách ly.

## Thực hành với code

File `examples/mlops/ops-01.py` huấn luyện Ridge trên `datasets/housing_prices.csv`, lưu gói vào thư mục tạm, nạp lại và chạy các kiểm tra.

```snippet
train_and_serialize
```

```snippet
schema_guard_predict
```

```snippet
model_testing_suite
```

```output
Các cổng đều qua: parity_exact, edge_nan_unknown_ok, schema_rejection_ok, monotonicity_ok, none_imputed_ok
Nhà 50 m2, cách 4 km: 5.201 tỷ
Đổi thành 120 m2: 10.675 tỷ
Đổi thành cách 12 km: 4.418 tỷ
district=None, đi thẳng: 5.206 tỷ
district=None, qua guard: 3.861 tỷ
```

```snippet
latency_benchmark
```

Kích thước file và thời gian suy luận đổi theo máy và theo lần chạy nên không chép vào đây. Trên máy viết bài, một căn mất vài mili giây, và cả lô 120 căn cũng chỉ tốn cỡ đó.

> [!deep] Đào sâu: định dạng lưu an toàn hơn pickle
> Tài liệu scikit-learn giới thiệu `skops.io`: định dạng này không dùng pickle và chỉ nạp những kiểu dữ liệu, hàm đã được tin cậy, sẵn có hoặc do bạn duyệt qua `get_untrusted_types`. Đổi lại, nó chậm hơn và hỗ trợ ít kiểu hơn pickle, và vẫn cần môi trường giống lúc huấn luyện. Dù dùng định dạng nào, hãy ghi phiên bản thư viện vào metadata như ví dụ, và cố định phiên bản trong môi trường chạy.

> [!deep] Đào sâu: vì sao không thấy lỗi
> `OneHotEncoder(handle_unknown="ignore")` được bật để máy chủ không sập khi gặp quận mới, và đó là lựa chọn đúng. Cái giá là mọi giá trị nó không nhận ra, kể cả `None`, đều thành hàng 0 mà không báo. Nên ghi log mỗi khi một giá trị phân loại không có trong metadata đi vào, để biết khi nào dữ liệu thật bắt đầu khác dữ liệu học; bài [Model Monitoring, Data Drift và Batch Inference](/#/lesson/ops-04) đi tiếp hướng này.

> [!sources]
> - scikit-learn, [Model persistence](https://scikit-learn.org/stable/model_persistence.html), tài liệu trực tuyến xem ngày 23/12/2026: cảnh báo bảo mật của pickle, phiên bản, `skops.io`.
> - scikit-learn, [SimpleImputer](https://scikit-learn.org/stable/modules/generated/sklearn.impute.SimpleImputer.html), tham số `missing_values` mặc định `np.nan`.
