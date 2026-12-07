---
id: ops-01
slug: model-serialization-testing
course: mlops
order: 1
title: Model Serialization với joblib, Inference Pipeline và Model Testing
englishTitle: joblib Serialization & Model Testing
difficulty: intermediate
estimatedMinutes: 13
prerequisites: [ml-03, ml-14]
tags: [joblib, serialization, inference, model-testing]
sources: [sklearn, pandas-docs]
libraries: [joblib, scikit-learn, pandas]
objectives:
  - Lưu trọn gói Pipeline tiền xử lý + mô hình + metadata phiên bản bằng joblib để tránh sai khác train-serve.
  - Viết unit test cho mô hình (kiểm tra schema đầu vào, xử lý missing, tính bất biến và ngưỡng độ trễ).
  - Tránh dùng pickle trực tiếp cho dữ liệu không tin cậy và lưu kèm danh sách cột/phiên bản thư viện.
playground: null
isSupplementary: false
---

<!-- tier:quick -->

## Bài toán thực tế

Sau khi huấn luyện được mô hình dự đoán giá nhà tốt trên notebook (`Test RMSE = 0.5673 tỷ`), nhiều người chỉ lưu riêng đối tượng `Ridge()` hoặc `LGBMRegressor()` mà quên lưu `SimpleImputer`, `StandardScaler` và `OneHotEncoder`. Đến khi triển khai lên server hoặc chạy suy luận tuần sau, kỹ sư backend viết lại công thức scale bằng tay, đặt sai thứ tự cột hoặc quên xử lý giá trị thiếu `NaN` khiến mô hình sụp đổ hoặc dự đoán sai lệch hoàn toàn (**Train-Serve Skew**). Bài học này hướng dẫn cách đóng gói toàn bộ `Pipeline` kèm metadata phiên bản bằng `joblib`, xây dựng lớp bảo vệ đầu vào (`Schema Guard`), viết bộ **Model Unit Tests** tự động và đo độ trễ suy luận thực tế trên CPU.

## Lý thuyết đủ dùng

Để chuyển mô hình từ thí nghiệm sang thành phần phần mềm tin cậy, ta áp dụng ba kỹ thuật cốt lõi:

1. **Model Serialization trọn gói với `joblib`:**
   - Luôn gọi `joblib.dump(bundle, path, compress=3)` cho **toàn bộ `sklearn.pipeline.Pipeline`** (`ColumnTransformer` + `Estimator`) cùng từ điển `metadata` (`model_version`, `feature_columns`, `sklearn_version`, `test_rmse`).
   - Tại sao ưu tiên `joblib` thay vì `pickle` thuần? `joblib` tối ưu nén và lưu trữ các mảng NumPy lớn bên trong trọng số cây/ma trận của `scikit-learn` gọn và nhanh hơn đáng kể.
   - **Cảnh báo bảo mật:** Cả `pickle` lẫn `joblib` đều có thể thực thi mã tùy ý khi giải tuần tự hóa (`deserialization`), do đó **tuyệt đối không `joblib.load()` file nhận từ nguồn không tin cậy**; luôn kiểm tra nguồn hoặc hash SHA-256 trước khi nạp.
2. **Schema Guard trước khi suy luận:**
   - Trước khi truyền `DataFrame` vào `bundle["pipeline"].predict(...)`, hàm suy luận phải kiểm tra đủ danh sách cột bắt buộc, sắp xếp lại đúng thứ tự `work[feature_columns]` (phòng trường hợp client gửi thừa cột hoặc đảo thứ tự) và từ chối giá trị phi lý (như `area_m2 <= 0`) bằng `ValueError` tường minh.
3. **Bốn cổng kiểm thử mô hình (Model Testing Gates):**
   - **Parity Test:** Dự đoán trước và sau `joblib.dump/load` trên cùng tập `X_test` phải khớp tuyệt đối (`np.allclose(..., atol=1e-12)`).
   - **Resilience Test:** Đưa một mẫu chứa `NaN` ở cột số/phân loại và một `district` mới chưa từng gặp lúc train để xác nhận `SimpleImputer` và `OneHotEncoder(handle_unknown="ignore")` không làm sập service.
   - **Schema Rejection Test:** Xác nhận hàm suy luận chủ động ném `ValueError` khi thiếu cột hoặc nhận dữ liệu âm phi lý.
   - **Behavioral Invariant Test (Tính đơn điệu):** Kiểm tra tri thức miền (ví dụ giữ nguyên mọi biến, tăng `area_m2` từ `50` lên `120` thì giá dự đoán phải tăng; tăng `distance_km` từ `4` lên `12` thì giá dự đoán phải giảm).

![Sơ đồ đóng gói Pipeline với joblib, bảo vệ schema và 4 cổng kiểm thử mô hình](/diagrams/ops-01.svg)

**Quan sát hình:** Khối 1 minh họa cấu trúc file `housing_pipeline_v1.joblib` (`2.09 KB`) đóng gói chung `ColumnTransformer + Ridge` và metadata phiên bản chống Train-Serve Skew. Khối 2 liệt kê 4 cổng kiểm thử tự động (`Parity`, `Missing/Unknown`, `Schema Rejection`, `Monotonicity`). Khối 3 trình bày kết quả đo độ trễ suy luận trên CPU (`p50 = 10.323 ms`, `batch 120 = 11.099 ms`) cùng quy tắc bảo mật file artifact.

**Khi nào dùng và giới hạn:**
- **Nên dùng:** Mọi dự án `scikit-learn` / `LightGBM` / `XGBoost` triển khai dịch vụ Python hoặc batch scoring.
- **Hạn chế:** Artifact `joblib` phụ thuộc chặt vào phiên bản thư viện (`scikit-learn 1.8.0`). Nếu nâng cấp lớn phiên bản `scikit-learn` trên server mà chưa re-train hoặc chưa pin version trong `requirements.txt`, việc nạp file cũ có thể gặp cảnh báo hoặc lỗi tương thích; với môi trường đa ngôn ngữ (C++, Rust, Java) nên cân nhắc định dạng chuẩn hóa **ONNX**.

## Thư viện sử dụng

| Thư viện | Công dụng trong bài toán | API chính | Input / Output | Tham số & lỗi phổ biến | Thay thế khi cần |
| --- | --- | --- | --- | --- | --- |
| `joblib` ([tài liệu](https://joblib.readthedocs.io/)) | Lưu và nạp trọn gói `Pipeline` + metadata dưới dạng nén an toàn nội bộ | `joblib.dump`, `joblib.load` | Dict `{"pipeline", "metadata"}` <-> file `.joblib` | Lưu nhầm chỉ `model` mà thiếu `ColumnTransformer`; gọi `joblib.load` trên file lạ gây rủi ro bảo mật RCE | `skops.io` (an toàn hơn `pickle`), `ONNX` |
| `scikit-learn` ([tài liệu](https://scikit-learn.org/stable/model_persistence.html)) | Đóng gói tiền xử lý và mô hình vào một `Pipeline` thống nhất | `Pipeline`, `ColumnTransformer`, `SimpleImputer`, `OneHotEncoder` | `DataFrame` -> mảng dự đoán | Quên `handle_unknown="ignore"` ở `OneHotEncoder` làm server trả lỗi 500 khi gặp danh mục mới | `lightgbm.Booster.save_model` cho cây thuần |
| `pandas` ([tài liệu](https://pandas.pydata.org/docs/)) | Chuẩn hóa tên/thứ tự cột đầu vào và tạo mẫu test biên | `DataFrame`, `isna`, `dropna` | Dict/JSON -> `DataFrame` đúng thứ tự cột | Truyền mảng NumPy thô mất tên cột khiến `ColumnTransformer` chọn theo tên bị lỗi | `Pydantic` validation ở tầng API (`ops-02`) |

## Workflow thực tế

1. **Huấn luyện và đóng gói `Pipeline` kèm `metadata`:** Chạy `pipe.fit(X_train, y_train)`, đóng gói thành từ điển gồm `pipeline`, `feature_columns`, `sklearn_version`, `model_version` và metric `test_rmse`/`test_mae`.
2. **Lưu file tạm hoặc thư mục artifact sạch bằng `joblib.dump(..., compress=3)`:** Trong script học tập hoặc CI test, dùng `tempfile.TemporaryDirectory()` để không bao giờ để rác file `.joblib` trong kho mã nguồn Git.
3. **Bọc suy luận bằng hàm `Schema Guard`:** Kiểm tra đủ cột, ép đúng thứ tự `input_df[required_cols]`, kiểm tra ràng buộc miền giá trị dương và chặn `NaN`/`Inf` đầu ra.
4. **Chạy 4 bài Model Unit Tests tự động sau khi `joblib.load`:** Xác nhận parity tuyệt đối `1e-12`, khả năng chịu `NaN`/danh mục lạ, từ chối schema sai và tính đơn điệu theo miền nghiệp vụ.
5. **Đo benchmark độ trễ `p50`/`p95` và lô (`batch`):** Đo thời gian thực tế một request đơn lẻ và một lô `120` dòng để đảm bảo đạt SLA trước khi chuyển sang FastAPI (`ops-02`).

## Tổng kết nhanh

- Luôn serialize **toàn bộ `Pipeline` (`ColumnTransformer` + `Estimator`)** kèm `metadata` (`feature_columns`, `sklearn_version`, `model_version`) bằng `joblib.dump` để loại bỏ Train-Serve Skew.
- Bọc `pipeline.predict` trong lớp **Schema Guard** kiểm tra đủ cột, đúng thứ tự cột và chặn đầu vào phi lý trước khi tính toán.
- Kiểm thử mô hình không chỉ đo `RMSE` mà phải có Unit Test tự động kiểm tra **Parity**, **Missing/Unknown**, **Schema Rejection** và **Monotonicity**.
- Tuyệt đối không gọi `joblib.load()` trên file không rõ nguồn gốc; đồng thời ưu tiên suy luận theo lô (`batch`) khi có thể vì xử lý `120` dòng (`11.1 ms`) nhanh gần tương đương `1` dòng (`10.3 ms`).

<!-- tier:practice -->

## Giải thích code mẫu theo khối

Code hoàn chỉnh tại `examples/mlops/ops-01.py` triển khai quy trình đóng gói và kiểm thử mô hình giá nhà qua bốn khối:

1. **Khối huấn luyện và đóng gói (`train_and_save_bundle`):** Chia `housing_prices.csv` theo tỷ lệ `80/20` (`random_state=42`), fit `Pipeline(ColumnTransformer + Ridge(alpha=1.0))` và ghi `bundle` chứa `pipeline` cùng `metadata` xuống file `housing_pipeline_v1.joblib` trong `TemporaryDirectory` với `compress=3`.
2. **Khối bảo vệ suy luận (`predict_with_schema_guard`):** Nhận `bundle` và `input_df`, kiểm tra thiếu cột bắt buộc, sắp xếp lại `input_df[required_cols]`, kiểm tra `area_m2 > 0` và `bedrooms >= 0`, sau đó dự đoán và xác nhận đầu ra không chứa `NaN`/`Inf`.
3. **Khối kiểm thử tự động (`run_model_unit_tests`):** Nạp lại file bằng `joblib.load` và chạy lần lượt `4` bộ `assert`: (1) so sánh sai lệch với mô hình gốc nhỏ hơn `1e-12`; (2) đưa mẫu có `NaN` ở `distance_km`/`house_age`/`condition` và quận lạ `"Quan Moi Chua Gap"`; (3) xác nhận ném `ValueError` khi thiếu cột hoặc `area_m2 = -15.0`; (4) xác nhận giá dự đoán tăng khi `area_m2` tăng `50 -> 120` và giảm khi `distance_km` tăng `4 -> 12`.
4. **Khối đo độ trễ (`benchmark_inference_latency`):** Chạy `100` lần gọi đơn lẻ để tính phân vị `p50`, `p95` (theo mili-giây) và đối chiếu với một lần gọi batch `120` dòng.

## Đọc kết quả thực tế

Khi chạy `examples/mlops/ops-01.py`, hệ thống trả về các thông số thực tế sau:

1. **Kích thước và thông tin gói Artifact:**
   - File `housing_pipeline_v1.joblib` có dung lượng chỉ **`2.09 KB`** nhờ nén `compress=3`.
   - Metadata lưu kèm ghi nhận `sklearn_version: '1.8.0'`, `model_version: '1.0.0'`, `test_mae: 0.3595`, `test_rmse: 0.5673`.
2. **Kết quả 4 cổng kiểm thử sau `joblib.load`:**
   - `parity_exact: True`, `edge_nan_unknown_ok: True`, `schema_rejection_ok: True`, `monotonicity_ok: True`. Toàn bộ bất biến mô hình được bảo toàn sau khi đọc từ đĩa.
3. **Bài học từ Benchmark độ trễ suy luận:**
   - Độ trễ trung vị `1` dòng đơn lẻ là `single_p50_ms = 10.323 ms` (`single_p95_ms = 17.765 ms`).
   - Toàn bộ lô **`120` dòng** chạy mất **`batch_120_ms = 11.099 ms`**, tức chỉ lâu hơn `1` dòng chưa tới `1 ms`! Nguyên nhân là chi phí khởi tạo `DataFrame` và điều phối bên trong `ColumnTransformer` chiếm gần như toàn bộ `10 ms` cố định, còn phép nhân ma trận của `Ridge` chạy vector hóa gần như tức thì. Đây là cơ sở kỹ thuật lý giải vì sao Batch Inference (`ops-04`) và endpoint `/predict/batch` (`ops-02`) tiết kiệm CPU gấp hàng chục lần so với gọi từng dòng một.

## AI Coding Practice

Khi nhờ AI viết code lưu mô hình và test cho giai đoạn triển khai, hãy yêu cầu đóng gói trọn `Pipeline`, kiểm tra metadata và chạy 4 test bất biến:

```text
Từ datasets/housing_prices.csv, hãy viết script Python dùng scikit-learn và joblib:
1. Xây dựng Pipeline(ColumnTransformer + Ridge(alpha=1.0)) trên split 80/20 (random_state=42).
2. Lưu dict {"pipeline": pipe, "metadata": {"feature_columns": ..., "sklearn_version": ..., "test_rmse": ...}} bằng joblib.dump(..., compress=3) vào tempfile.TemporaryDirectory().
3. Viết hàm predict_with_schema_guard(bundle, input_df) kiểm tra thiếu cột, thứ tự cột và area_m2 > 0 trước khi gọi predict.
4. Viết hàm test kiểm tra: parity trước/sau joblib.load (atol=1e-12), xử lý NaN + district lạ, ném ValueError khi schema lỗi, và tính đơn điệu tăng theo area_m2.
```

**Checklist kiểm chứng code AI tạo ra:**
- [ ] File `.joblib` có chứa cả `ColumnTransformer` (trong `Pipeline`) lẫn `feature_columns` thay vì chỉ lưu `Ridge()` rời không?
- [ ] Khi test hoặc chạy mẫu, file `.joblib` có được tạo trong `tempfile.TemporaryDirectory()` để không xả rác vào thư mục repo không?
- [ ] Hàm suy luận có chọn đúng `input_df[required_cols]` để tránh lỗi khi đầu vào bị đảo thứ tự cột không?
- [ ] Bộ test có kiểm tra cả trường hợp thiếu cột / giá trị âm (`ValueError`) và tính đơn điệu vật lý của bài toán không?

<!-- tier:deep -->

## Kiến thức chuyên sâu (Tùy chọn)

Tại sao `scikit-learn` lại khuyến cáo mạnh việc lưu metadata phiên bản (`sklearn.__version__`, `numpy.__version__`, `joblib.__version__`) bên cạnh `Pipeline`? Khi giải tuần tự hóa bằng `pickle`/`joblib`, Python lưu tên class và cấu trúc thuộc tính nội bộ của từng đối tượng (ví dụ `_sklearn_version` hay thuộc tính `_infrequent_enabled` trong `OneHotEncoder`). Nếu mô hình được train trên `scikit-learn 1.5` rồi nạp lên server cài `scikit-learn 1.8`, thuộc tính nội bộ có thể thay đổi dẫn tới ngoại lệ `AttributeError` âm thầm lúc gọi `predict` chứ không phải lúc `load`. Chạy ngay bộ `run_model_unit_tests` (smoke test + parity test) mỗi khi khởi động container Docker hoặc trong pipeline CI/CD là tuyến phòng thủ bắt buộc.

Nếu hệ thống cần bảo mật cao hơn (ví dụ chia sẻ trọng số từ bên ngoài hoặc phục vụ đa ngôn ngữ), có hai hướng nâng cấp thay thế `joblib`: (1) thư viện **`skops`** dùng định dạng tệp `.skops` cho phép kiểm định danh sách các kiểu Python an toàn trước khi load; hoặc (2) xuất sang **`ONNX`** (`skl2onnx` + `onnxruntime`) chỉ lưu đồ thị toán tử thuần túy, vừa loại bỏ hoàn toàn rủi ro thực thi mã Python vừa cắt giảm độ trễ gọi đơn lẻ từ `~10 ms` (do overhead `pandas`/`ColumnTransformer`) xuống dưới `0.2 ms`.

## Tài liệu chính thức và tham khảo

- scikit-learn Developers (`sklearn`), *9. Model persistence* (`joblib`, security & maintainability warnings).
- pandas Developers (`pandas-docs`), *DataFrame indexing & column validation*.
