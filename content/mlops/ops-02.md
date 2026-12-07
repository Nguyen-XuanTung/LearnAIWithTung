---
id: ops-02
slug: fastapi-streamlit-gradio-serving
course: mlops
order: 2
title: Xây dựng ML API với FastAPI, API Testing và Demo UI
englishTitle: FastAPI Serving, Testing & Demo UI
difficulty: intermediate
estimatedMinutes: 15
prerequisites: [ops-01]
tags: [fastapi, streamlit, gradio, api-testing]
sources: [fastapi-docs, streamlit-docs, gradio-docs]
libraries: [fastapi, httpx, joblib, pydantic]
objectives:
  - Đóng gói mô hình đã huấn luyện thành REST API với FastAPI và kiểm tra dữ liệu đầu vào bằng Pydantic.
  - Viết test tự động gọi endpoint `/health` và `/predict` bằng `fastapi.testclient.TestClient`.
  - Biết cách tạo giao diện demo nhanh bằng Streamlit và Gradio kết nối tới Pipeline suy luận.
playground: null
isSupplementary: false
---

<!-- tier:quick -->

## Bài toán thực tế

Một mô hình phân loại khách hàng rời mạng (`telecom_churn.csv`) sau khi được đóng gói thành `churn_bundle.joblib` ở bài `ops-01` vẫn chưa thể phục vụ hệ thống CRM hay ứng dụng web nếu chưa có giao diện lập trình qua mạng (**REST API**) hoặc giao diện thử nghiệm trực quan cho đội kinh doanh. Nếu viết server thủ công mà không kiểm tra kiểu dữ liệu JSON gửi lên, một giá trị âm (`monthly_fee = -100`) hoặc chuỗi sai chính tả (`contract_type = "Lifetime"`) có thể lọt thẳng vào mô hình và trả về xác suất vô nghĩa. Bài học này hướng dẫn cách xây dựng REST API chuẩn sản xuất với **FastAPI** và **Pydantic**, kiểm thử tự động toàn bộ endpoint ngoại tuyến bằng **`TestClient`**, và kết nối với giao diện demo nhanh qua **Streamlit** và **Gradio**.

## Lý thuyết đủ dùng

Kiến trúc phục vụ mô hình (Model Serving) chuẩn thực tế tách bạch ba tầng rõ ràng:

1. **Tầng xác thực Schema với `Pydantic` (`BaseModel`):**
   - Định nghĩa chặt chẽ kiểu dữ liệu, giá trị mặc định cho phép thiếu (`usage_gb: float | None = None`) và miền giá trị hợp lệ bằng `Field(..., gt=0.0, le=5000.0)` hoặc `Literal["Month-to-month", "One year", "Two year"]`.
   - Mọi request sai định dạng đều bị `FastAPI` tự động chặn ngay ở cửa với mã HTTP **`422 Unprocessable Entity`** trước khi chạm tới hàm `predict_proba` của mô hình.
2. **Tầng dịch vụ `FastAPI` (`/health`, `/predict`, `/predict/batch`):**
   - Nạp file `.joblib` **một lần duy nhất** lúc khởi tạo `app` (không đọc lại từ ổ cứng mỗi request!).
   - Bắt buộc có endpoint `GET /health` trả về `status`, `model_loaded` và `model_version` để Docker (`HEALTHCHECK`) hoặc Kubernetes biết dịch vụ đã sẵn sàng nhận lưu lượng.
   - Hỗ trợ cả `POST /predict` (1 khách hàng) và `POST /predict/batch` (tối đa 100 khách hàng/lần) để tối ưu hiệu năng vector hóa.
3. **Kiểm thử API tự động với `fastapi.testclient.TestClient`:**
   - `TestClient(app)` (chạy trên nền `httpx`) cho phép gửi request `GET`/`POST` giả lập trực tiếp vào ứng dụng `FastAPI` trong bộ nhớ mà không cần mở cổng mạng hay chạy `uvicorn` nền, cực kỳ thuận tiện cho CI/CD và Google Colab.
4. **Tầng Demo UI nhanh (`Streamlit` và `Gradio`):**
   - Khi cần thuyết trình với khách hàng hoặc cho đội vận hành nhập thử thông số trên trình duyệt, `Streamlit` (`st.form`, `st.slider`) hoặc `Gradio` (`gr.Interface`) chỉ cần vài chục dòng code gọi `httpx.post("http://localhost:8000/predict", json=...)`.

![Sơ đồ triển khai ML API bằng FastAPI, Pydantic, TestClient và Demo UI](/diagrams/ops-02.svg)

**Quan sát hình:** Khối 1 minh họa người dùng tương tác qua Streamlit/Gradio gửi JSON payload. Khối 2 thể hiện lõi xử lý: `Pydantic ChurnRequest` lọc bỏ payload lỗi (`422`), còn payload hợp lệ đi qua `churn_bundle.joblib` (đã nạp 1 lần) tới các endpoint `/health`, `/predict`, `/predict/batch`. Khối 3 trình bày kết quả kiểm thử tự động offline bằng `TestClient` cho cả ca rủi ro cao (`0.9242`), ca thiếu `usage_gb = null` (`0.0879`), ca sai dữ liệu (`422`) và batch scoring (`16.65 ms`).

**Khi nào dùng và giới hạn:**
- **Nên dùng:** `FastAPI` + `Pydantic` cho mọi dịch vụ ML API cần tốc độ cao, tài liệu OpenAPI `/docs` tự động và kiểm soát schema nghiêm ngặt; `Streamlit`/`Gradio` cho bản prototype demo nội bộ.
- **Hạn chế:** `Streamlit` chạy lại toàn bộ script từ trên xuống mỗi lần người dùng bấm nút nên không phù hợp làm API backend chịu tải cao; với mô hình nặng (Deep Learning) cần dùng `lifespan` event bất đồng bộ hoặc cơ chế gộp lô động (`dynamic batching`).

## Thư viện sử dụng

| Thư viện | Công dụng trong bài toán | API chính | Input / Output | Tham số & lỗi phổ biến | Thay thế khi cần |
| --- | --- | --- | --- | --- | --- |
| `fastapi` ([tài liệu](https://fastapi.tiangolo.com/)) | Xây dựng REST API bất đồng bộ kèm kiểm thử nội bộ qua `TestClient` | `FastAPI`, `@app.get`, `@app.post`, `TestClient` | HTTP JSON -> JSON Response + mã HTTP | Nạp `joblib.load()` bên trong hàm `@app.post("/predict")` khiến mỗi request phải đọc lại file từ đĩa | `Flask`, `Litestar`, `BentoML` |
| `pydantic` ([tài liệu](https://docs.pydantic.dev/)) | Khai báo và ép kiểu schema request/response tự động | `BaseModel`, `Field`, `Literal`, `model_dump()` | JSON thô -> đối tượng Python đã kiểm chứng | Dùng nhầm `.dict()` (Pydantic v1) thay vì `.model_dump()` trên Pydantic v2 | `marshmallow`, `attrs` |
| `httpx` ([tài liệu](https://www.python-httpx.org/)) | Client HTTP hiện đại được `TestClient` dùng bên dưới và dùng trong Demo UI gọi API | `httpx.post`, `httpx.Client` | URL + JSON -> `Response` | Quên đặt `timeout=5.0` khi UI gọi API làm treo giao diện nếu server chậm | `requests`, `aiohttp` |
| `streamlit` / `gradio` ([docs](https://docs.streamlit.io/)) | Tạo web demo tương tác cho đội nghiệp vụ dùng thử mô hình | `st.form`, `gr.Interface` | Widget người dùng -> gọi API hiển thị kết quả | Nhúng thẳng code huấn luyện nặng vào file Streamlit làm app treo khi nhiều người mở | `Dash`, frontend React gọi FastAPI |

## Workflow thực tế

1. **Chuẩn bị Artifact từ bước huấn luyện:** Xuất `Pipeline` phân loại Churn (`telecom_churn.csv`) kèm ngưỡng và phiên bản bằng `joblib.dump`.
2. **Định nghĩa Pydantic Schemas (`ChurnRequest`, `ChurnResponse`, `BatchChurnRequest`):** Đặt rõ `ge`/`gt`/`le` cho số, `Literal[...]` cho biến phân loại và `| None = None` cho biến cho phép thiếu (`usage_gb`).
3. **Viết hàm `build_ml_api(artifact_path)`:** Nạp `joblib` một lần khi khởi tạo `FastAPI`, viết hàm dùng chung `_score_rows` phục vụ cả `/predict` lẫn `/predict/batch` và khai báo `/health`.
4. **Chạy bộ Test tự động với `TestClient`:** Kiểm tra ít nhất 4 kịch bản: `/health` (`200`), `/predict` hợp lệ (`200`), `/predict` chứa `null` hợp lệ (`200`), `/predict` sai ràng buộc (`422`) và `/predict/batch` (`200`).
5. **Tách rời Demo UI (`Streamlit` / `Gradio`) gọi qua HTTP API:** Kết nối giao diện demo tới `/predict` thông qua `httpx.post(..., timeout=5.0)` thay vì trộn logic ML vào code giao diện.

## Tổng kết nhanh

- Sử dụng **FastAPI** kết hợp **Pydantic (`BaseModel`, `Field`, `Literal`)** để tự động chặn dữ liệu lỗi bằng mã `422` trước khi gọi mô hình.
- Luôn nạp model bundle từ `joblib` **một lần lúc khởi động** và cung cấp endpoint `GET /health` kèm `model_version` phục vụ giám sát hạ tầng.
- Dùng `fastapi.testclient.TestClient` để kiểm thử tự động toàn bộ luồng `/health`, `/predict`, xử lý `null` và lỗi `422` ngay trong script/CI mà không cần bật server thật.
- Xây dựng Demo UI bằng **Streamlit** hoặc **Gradio** giao tiếp với FastAPI qua HTTP JSON (`httpx`) để giữ ranh giới kiến trúc sạch giữa giao diện và mô hình.

<!-- tier:practice -->

## Giải thích code mẫu theo khối

Code hoàn chỉnh tại `examples/mlops/ops-02.py` minh họa quy trình đóng gói và kiểm thử API hoàn chỉnh mà không cần mở cổng mạng hay cài đặt thêm server phụ thuộc:

1. **Khối huấn luyện Artifact (`train_and_export_churn_model`):** Chia `telecom_churn.csv` `80/20` phân tầng, fit `Pipeline(ColumnTransformer + LogisticRegression)` và xuất bundle gồm `pipeline`, `version = "churn-lr-1.0.0"`, `feature_columns`, `threshold = 0.50`, `test_auc` vào `TemporaryDirectory`.
2. **Khối Schema & Ứng dụng FastAPI (`ChurnRequest`, `ChurnResponse`, `build_ml_api`):** Khai báo đầy đủ ràng buộc Pydantic v2 (`Field(..., gt=0.0, le=5000.0)`, `Literal["Month-to-month", "One year", "Two year"]`, `usage_gb: float | None = Field(default=None)`). Hàm `build_ml_api` nạp bundle một lần và định nghĩa `/health`, `/predict`, `/predict/batch` dùng chung hàm `_score_rows` để tránh lặp code.
3. **Khối kiểm thử tích hợp (`run_api_tests`):** Dùng `TestClient(app)` bắn 5 request thật qua luồng ASGI: kiểm tra `/health`, dự đoán ca rủi ro cao, dự đoán ca thiếu `usage_gb: None`, kiểm tra `422` với `monthly_fee: -100` và `contract_type: "Lifetime"`, và kiểm tra `/predict/batch`.
4. **Khối mẫu Demo UI (`STREAMLIT_DEMO_SNIPPET`, `GRADIO_DEMO_SNIPPET`):** Cung cấp cấu hình hoàn chỉnh cho Streamlit (`17` dòng) và Gradio (`12` dòng) gọi endpoint `/predict` bằng `httpx.post` (được lưu dạng chuỗi cấu hình để script chạy sạch trong môi trường CI không cài Streamlit/Gradio).

## Đọc kết quả thực tế

Khi chạy `examples/mlops/ops-02.py`, kết quả kiểm thử tích hợp `TestClient` thu được như sau:

1. **Kiểm tra trạng thái `/health`:** Trả về HTTP `200` với `{'status': 'ok', 'model_loaded': True, 'model_version': 'churn-lr-1.0.0', 'test_auc': 0.8436}`.
2. **Dự đoán ca rủi ro cao (`POST /predict`):** Với khách hàng `tenure_months=2, monthly_fee=350.0, usage_gb=18.5, support_tickets=4, contract_type="Month-to-month"`, API trả về `{'churn_probability': 0.9242, 'will_churn': True, 'risk_tier': 'HIGH', 'model_version': 'churn-lr-1.0.0'}`.
3. **Dự đoán khi thiếu `usage_gb: null`:** Khách hàng `Two year, support_tickets=0, usage_gb=None` không gây lỗi `NaN` mà được `SimpleImputer(median)` xử lý trơn tru và trả về `{'churn_probability': 0.0879, 'will_churn': False, 'risk_tier': 'LOW', 'model_version': 'churn-lr-1.0.0'}`.
4. **Chặn dữ liệu lỗi và đo hiệu năng:** Payload chứa `monthly_fee = -100.0` và `contract_type = "Lifetime"` bị Pydantic chặn ngay với mã trạng thái **`422`**; `/predict/batch` chấm `2` bản ghi thành công và tổng độ trễ ASGI qua `TestClient` chỉ mất **`16.65 ms`**.

## AI Coding Practice

Khi yêu cầu AI xây dựng API phục vụ mô hình ML bằng FastAPI, hãy nêu rõ cấu trúc Pydantic, endpoint và test bằng `TestClient`:

```text
Tôi đã có mô hình phân loại churn lưu bằng joblib gồm dict {"pipeline", "version", "feature_columns", "threshold"}.
Hãy viết script Python dùng fastapi, pydantic và joblib:
1. Định nghĩa Pydantic v2 BaseModel ChurnRequest (chặn monthly_fee > 0, tenure_months >= 0, contract_type thuộc Literal["Month-to-month", "One year", "Two year"], cho phép usage_gb: float | None = None).
2. Xây dựng FastAPI app nạp joblib 1 lần khi khởi tạo với 3 route: GET /health, POST /predict và POST /predict/batch.
3. Viết hàm test dùng fastapi.testclient.TestClient kiểm tra HTTP 200 cho /health, /predict hợp lệ, /predict có usage_gb=None, và HTTP 422 khi monthly_fee âm hoặc contract_type sai.
```

**Checklist kiểm chứng code AI tạo ra:**
- [ ] `joblib.load()` có được gọi **bên ngoài** hàm `@app.post("/predict")` (chỉ nạp 1 lần khi startup) không?
- [ ] Pydantic model có dùng `.model_dump()` (chuẩn v2) thay cho `.dict()` (deprecated) và có khai báo `| None = None` cho cột có thể thiếu không?
- [ ] Endpoint `POST /predict` có trả về đầy đủ `model_version` để truy vết khi xảy ra sự cố không?
- [ ] Bộ test bằng `TestClient` có kiểm tra cả đường thành công (`200`) lẫn đường bị từ chối (`422`) không?

<!-- tier:deep -->

## Kiến thức chuyên sâu (Tùy chọn)

Khi đưa FastAPI lên môi trường thực tế bằng `uvicorn app.main:app --workers 4`, cần nắm hai điểm kỹ thuật quan trọng về đồng thời (concurrency) và hiệu năng:

1. **`def predict(...)` đồng bộ vs `async def predict(...)`:** Trong FastAPI, hàm `async def` chạy trực tiếp trên vòng lặp sự kiện chính (event loop). Vì `scikit-learn` / `LightGBM` thực hiện tính toán CPU-bound đồng bộ, nếu viết `async def predict(...)` rồi gọi thẳng `pipe.predict_proba(...)` bên trong, một request nặng sẽ chặn đứng toàn bộ event loop (kể cả `/health` cũng bị treo). Viết bằng hàm **`def predict_one(...)` thông thường** (như trong `ops-02.py`) khiến FastAPI tự động đẩy tác vụ CPU vào threadpool riêng, giữ `/health` luôn phản hồi tức thì.
2. **Đa tiến trình (`--workers`) và bộ nhớ RAM:** Mỗi worker của `uvicorn`/`gunicorn` là một tiến trình Python độc lập tự nạp bản sao `churn_bundle.joblib` vào RAM. Nếu mô hình nhỏ (`2 KB` đến `50 MB`) như dữ liệu bảng, chạy `4` workers rất hiệu quả; nhưng nếu phục vụ mô hình nhúng/LLM nặng hàng GB, phải giới hạn số worker hoặc dùng chung dịch vụ suy luận chuyên dụng để tránh tràn OOM RAM container.

## Tài liệu chính thức và tham khảo

- FastAPI Documentation (`fastapi-docs`), *Testing (`TestClient`)*, *Request Body (`Pydantic BaseModel`)* và *Deployment (`uvicorn`, `async` vs `def`)*.
- Streamlit Documentation (`streamlit-docs`), *Forms (`st.form`) & Execution Model*.
- Gradio Documentation (`gradio-docs`), *Quickstart (`gr.Interface`)*.
