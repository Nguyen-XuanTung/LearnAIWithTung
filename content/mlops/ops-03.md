---
id: ops-03
slug: mlflow-docker-packaging
course: mlops
order: 3
title: Experiment Tracking với MLflow và đóng gói Docker
englishTitle: MLflow Tracking & Docker Packaging
difficulty: intermediate
estimatedMinutes: 14
prerequisites: [ops-02]
tags: [mlflow, docker, reproducibility, experiment-tracking]
sources: [mlflow-docs, fastapi-docs]
libraries: [python, scikit-learn, joblib]
objectives:
  - Thiết kế quy trình ghi nhận params, metrics, artifacts và model signature theo chuẩn MLflow.
  - Đọc hiểu và viết Dockerfile gọn nhẹ (multi-stage/slim, pin dependency, non-root) cho dịch vụ ML API.
  - Kiểm soát reproducibility giữa môi trường phát triển và container chạy thật.
playground: null
isSupplementary: false
---

<!-- tier:quick -->

## Bài toán thực tế

Khi nhóm ML chạy hàng chục thí nghiệm trên các mô hình khác nhau (`LogisticRegression`, `RandomForest`, `LightGBM`), nếu chỉ ghi kết quả rời rạc vào tên file như `model_final_v2_new.joblib`, chỉ sau hai tuần sẽ không ai nhớ bộ siêu tham số nào đã sinh ra file đó, điểm CV là bao nhiêu, và file nào đang thực sự chạy trên Production. Tệ hơn nữa, khi gửi code sang máy khác hoặc lên cloud, dịch vụ sụp đổ vì lệch phiên bản thư viện (`scikit-learn` khác version, thiếu hệ thư viện OS) hoặc tạo ra Docker image phình to vài GB chứa cả `.git`, dữ liệu thô và chạy bằng quyền `root` kém an toàn. Bài học này hướng dẫn quy trình **Experiment Tracking & Model Registry** chuẩn MLflow (kèm bản triển khai cục bộ gọn nhẹ bằng SQLite/JSON chạy được ngay không cần server) và kỹ thuật đóng gói **Docker Multi-stage** an toàn cho ML API.

## Lý thuyết đủ dùng

Hệ thống quản lý vòng đời mô hình chuyên nghiệp kết hợp hai mảnh ghép:

1. **Experiment Tracking & Model Registry theo chuẩn MLflow:**
   - **Experiment & Run:** Mỗi lần thử nghiệm là một `run` gắn mã định danh `run_id`, ghi nhận bốn thành phần không thể thiếu: (a) **Parameters** (`model`, `C`, `max_depth`), (b) **Metrics** (`cv_auc`, `cv_logloss`, `test_auc`), (c) **Artifacts** (file `.joblib` kèm `sha256` và dung lượng `KB`), và (d) **Signature** (schema đầu vào/ra).
   - **Model Registry (Vòng đời Staging -> Production -> Archived):** Chỉ mô hình thắng cuộc trên CV mới được đăng ký phiên bản (`v1`, `v2`) và chuyển trạng thái lên `Production` để hệ thống đóng gói tự động lấy đúng artifact này đưa vào Docker.
2. **Đóng gói Docker Multi-stage cho ML Service:**
   - **Tách `builder` và `runtime`:** Tầng `builder` (`python:3.11-slim`) cài đặt thư viện từ `requirements.txt` với cờ `--no-cache-dir` vào thư mục `/install`; tầng `runtime` chỉ chép đúng thư viện đã cài, thư mục `app/` và artifact `Production` sang nên image rất nhẹ.
   - **Bảo mật & gọn nhẹ:** Tạo người dùng thường `USER appuser` (tránh chạy `root`), khai báo `HEALTHCHECK` kiểm tra `/health`, và dùng `.dockerignore` loại bỏ `.venv/`, `.git/`, `datasets/`, `*.ipynb` khỏi build context.

![Sơ đồ Experiment Tracking, Model Registry chuẩn MLflow và đóng gói Docker Multi-stage](/diagrams/ops-03.svg)

**Quan sát hình:** Khối 1 hiển thị bảng lịch sử thí nghiệm lưu trong SQLite (mô phỏng MLflow Tracking UI) đối chiếu 4 mô hình kèm `cv_auc`, `sha256` và dung lượng file. Khối 2 thể hiện vòng đời Model Registry thăng hạng `v2: logreg_c10` lên `Production`. Khối 3 trình bày cấu trúc `Dockerfile` 2 tầng (`builder` -> `slim runtime`) với non-root user và `.dockerignore`.

**Khi nào dùng và giới hạn:**
- **Nên dùng:** MLflow khi nhóm có từ 2 người trở lên hoặc chạy trên 10 vòng thử nghiệm; Docker cho mọi dịch vụ API cần triển khai đồng nhất từ laptop lên Cloud/Server.
- **Hạn chế:** Không bao giờ nhúng dữ liệu huấn luyện khổng lồ (hàng GB) hoặc mật khẩu/API key vào trong `Dockerfile`; luôn cài thư viện với phiên bản cố định (`scikit-learn==1.8.0`) trong `requirements.txt`.

## Thư viện sử dụng

| Thư viện | Công dụng trong bài toán | API chính | Input / Output | Tham số & lỗi phổ biến | Thay thế khi cần |
| --- | --- | --- | --- | --- | --- |
| `sqlite3` & `json` (Python chuẩn) | Triển khai local tracking DB & Model Registry không cần server phụ | `sqlite3.connect`, `json.dumps` | `params`, `metrics`, `artifact_path` -> bảng `runs` & `model_registry` | Quên đóng kết nối SQLite trên Windows gây lỗi khóa file tạm (`PermissionError`) | `mlflow`, `Weights & Biases`, `Neptune` |
| `mlflow` ([tài liệu](https://mlflow.org/docs/latest/)) | Chuẩn công nghiệp lưu vết thí nghiệm, chữ ký mô hình và Model Registry | `mlflow.start_run`, `log_params`, `log_metrics`, `log_model`, `infer_signature` | `Pipeline` + metrics -> MLflow Tracking Server | Gọi `log_model` thiếu `signature` khiến khi serve không biết schema cột mong đợi | `DVC` (quản lý version data + model) |
| `Docker` ([tài liệu](https://fastapi.tiangolo.com/deployment/docker/)) | Đóng gói môi trường Python, thư viện và FastAPI service thành container bất biến | `FROM`, `COPY --from=builder`, `USER`, `HEALTHCHECK`, `CMD` | Source + `requirements.txt` -> Docker Image chạy mọi nơi | Không có `.dockerignore` làm Docker gửi cả `.venv` và `datasets/` vào build context | `Podman`, `Nixpacks` |

## Workflow thực tế

1. **Khởi tạo Experiment Tracker và tạo bảng `runs` + `model_registry`:** Mỗi run lưu kèm thời gian UTC, tham số cấu hình, điểm CV/Test và mã băm SHA-256 của file `.joblib`.
2. **Chạy có hệ thống các ứng viên mô hình trên cùng CV split:** Ghi log đồng bộ `logreg_c01`, `logreg_c10`, `rf_depth5`, `lgbm_d4` vào tracker và truy vấn bảng xếp hạng theo `cv_auc` giảm dần.
3. **Đăng ký và thăng hạng lên `Production`:** Đăng ký 2 phiên bản tốt nhất vào `model_registry`, thăng hạng phiên bản đứng đầu CV lên `Production` (tự động chuyển bản cũ về `Archived`), rồi nạp lại artifact `Production` để xác nhận hoạt động.
4. **Chuẩn bị `requirements.txt` cố định phiên bản và `.dockerignore`:** Loại bỏ `.venv/`, `.git/`, `notebooks/`, `datasets/`, tránh lọt file thừa hay bí mật vào image.
5. **Viết `Dockerfile` Multi-stage (`builder` + `runtime`):** Cài dependency với `--no-cache-dir`, chuyển sang `USER appuser`, cấu hình `HEALTHCHECK` gọi `/health` và chạy `uvicorn`.

## Tổng kết nhanh

- Không lưu mô hình theo kiểu đặt tên thủ công rời rạc; luôn ghi đồng thời **parameters**, **CV/Test metrics**, **artifact SHA-256** và **schema signature** cho mỗi thí nghiệm.
- Tách bạch trạng thái **Staging** và **Production** trong Model Registry giúp pipeline triển khai luôn lấy đúng phiên bản đã kiểm chứng, không bao giờ đẩy nhầm mô hình thử nghiệm.
- Cấu hình `mlflow` (`mlflow.log_params`, `mlflow.log_metrics`, `mlflow.sklearn.log_model`) có thể mô phỏng trung thực ngay bằng `sqlite3` và `json` cục bộ trong thư mục tạm khi chạy offline.
- Một `Dockerfile` chuẩn cho ML API luôn dùng base `slim`, tách 2 tầng **multi-stage**, cài gói với `--no-cache-dir`, chạy dưới quyền **non-root** (`USER appuser`), có `HEALTHCHECK` và đi kèm `.dockerignore`.

<!-- tier:practice -->

## Giải thích code mẫu theo khối

Code hoàn chỉnh tại `examples/mlops/ops-03.py` hoạt động hoàn toàn offline trên Python chuẩn + `scikit-learn` + `joblib` (không cần cài `mlflow` hay Docker daemon cục bộ):

1. **Khối Tracking Engine (`LocalExperimentTracker`):** Dùng `sqlite3` (kết hợp `contextlib.closing` để đóng kết nối ngay sau mỗi truy vấn, sạch trên cả Windows lẫn Linux) tạo 2 bảng `runs` và `model_registry` bên trong `TemporaryDirectory`. Các phương thức `log_run`, `search_runs`, `register_model` và `promote_to_production` tái hiện trọn vẹn luồng MLflow.
2. **Khối chạy chuỗi thí nghiệm (`run_experiment_suite`):** Chạy 5-fold `StratifiedKFold` trên `telecom_churn.csv` cho 4 cấu hình (`logreg_c01`, `logreg_c10`, `rf_depth5`, `lgbm_d4`), tính SHA-256 và dung lượng KB từng file `.joblib`, đăng ký 2 phiên bản và thăng hạng bản cao điểm CV nhất lên `Production`.
3. **Khối chuẩn hóa MLflow & Docker (`MLFLOW_WORKFLOW_SNIPPET`, `DOCKERFILE_TEMPLATE`, `validate_docker_artifacts`):** Cung cấp đoạn code `mlflow` tương đương (11 dòng), `Dockerfile` multi-stage 16 dòng, `.dockerignore`, kèm hàm tự động kiểm tra 5 quy tắc bảo mật và tối ưu hóa image.

## Đọc kết quả thực tế

Khi thực thi `examples/mlops/ops-03.py`, hệ thống xuất ra bảng thí nghiệm và kết quả kiểm tra như sau:

1. **Bảng so sánh 4 thí nghiệm từ SQLite Tracker (`search_runs`):**
   - `logreg_c10`: `cv_auc = 0.8394`, `cv_logloss = 0.4261`, `test_auc = 0.8436`, `size = 2.01 KB`, `sha256 = 878031528e022775`.
   - `logreg_c01`: `cv_auc = 0.8391`, `cv_logloss = 0.4302`, `test_auc = 0.8392`, `size = 2.01 KB`.
   - `rf_depth5`: `cv_auc = 0.8133`, `cv_logloss = 0.4558`, `test_auc = 0.8491`, `size = 102.49 KB` (nặng gấp `50` lần `LogisticRegression`).
   - `lgbm_d4`: `cv_auc = 0.8041`, `cv_logloss = 0.4651`, `test_auc = 0.8680`, `size = 40.89 KB`.
   - **Nhận xét:** Dù `lgbm_d4` có `test_auc` nhỉnh hơn trên một tập test nhỏ 160 dòng, hệ thống Registry chọn đúng **`logreg_c10`** lên `Production` dựa trên kỷ luật **`cv_auc` cao nhất (`0.8394`)** và `cv_logloss` thấp nhất (`0.4261`), đồng thời artifact gọn chỉ `2.01 KB`.
2. **Xác nhận nạp lại bản `Production`:** `joblib.load(prod_path)` trả về đúng `Pipeline` với 2 bước `['prep', 'model']`.
3. **Kiểm tra cấu hình Docker:** Toàn bộ 5 tiêu chí (`has_multi_stage`, `has_no_cache_dir`, `has_non_root_user`, `has_healthcheck`, `ignores_venv_and_git`) đều đạt `True`.

## AI Coding Practice

Khi nhờ AI viết cấu hình MLflow tracking và Dockerfile cho dự án ML API, hãy đưa ra yêu cầu kiểm soát bảo mật và tách tầng:

```text
Tôi có dịch vụ FastAPI chấm điểm churn (app/main.py) dùng model bundle lưu trong artifacts/churn_bundle.joblib.
Hãy viết:
1. Đoạn code Python dùng mlflow để log params, metrics (cv_auc, cv_logloss), infer_signature và đăng ký model vào Registry.
2. File Dockerfile multi-stage dựa trên python:3.11-slim: tầng builder cài pip --no-cache-dir từ requirements.txt, tầng runtime chạy bằng user không phải root (appuser), expose cổng 8000, có HEALTHCHECK gọi /health và chạy uvicorn.
3. File .dockerignore loại bỏ .venv, .git, notebooks, datasets và __pycache__.
```

**Checklist kiểm chứng cấu hình AI tạo ra:**
- [ ] `Dockerfile` có dùng cờ `--no-cache-dir` và mô hình 2 tầng (`AS builder` -> `AS runtime`) để không mang trình biên dịch/cache thừa vào image cuối không?
- [ ] Container có chuyển sang tài khoản non-root (`USER appuser`) trước lệnh `CMD` không?
- [ ] `.dockerignore` có loại trừ `.venv/`, `.git/`, tệp bí mật `.env` và `datasets/` nếu API không cần đọc CSV lúc chạy thật không?
- [ ] Khi chạy code MLflow/SQLite trên Windows, mọi kết nối DB có được đóng sạch trước khi dọn thư mục tạm không?

<!-- tier:deep -->

## Kiến thức chuyên sâu (Tùy chọn)

Tại sao thứ tự các lệnh `COPY` và `RUN` trong `Dockerfile` lại quyết định tốc độ build CI/CD? Docker xây dựng image theo cơ chế **layer caching**: nếu một layer thay đổi, toàn bộ các layer đứng sau nó đều bị vô hiệu hóa cache và phải chạy lại. Do đó quy tắc bắt buộc là đặt `COPY requirements.txt .` và `RUN pip install ...` **trước** lệnh `COPY app/ ./app/`. Khi bạn chỉ sửa một dòng code trong `app/main.py`, Docker dùng lại hoàn toàn layer thư viện `scikit-learn`/`lightgbm` đã cài sẵn chỉ trong `1` giây thay vì tải và cài lại vài trăm MB từ đầu.

Về khía cạnh **reproducibility tuyệt đối**: chỉ lưu `requirements.txt` với `scikit-learn==1.8.0` đôi khi vẫn chưa đủ nếu image gốc `python:3.11-slim` thay đổi bản vá hệ điều hành hoặc phiên bản `pip` tạo khác biệt biên dịch C++. Trong hệ thống sản xuất khắt khe, các kỹ sư MLOps dùng `pip-compile` / `uv.lock` để khóa hash SHA-256 cho toàn bộ cây phụ thuộc chuyển tiếp, gắn tag Docker image theo **Git commit SHA** (tuyệt đối không dùng tag `:latest` trên Production), và lưu cặp `(git_commit_sha, mlflow_run_id, docker_image_digest)` vào nhật ký phát hành để có thể rollback trong vài giây nếu phát hiện sự cố.

## Tài liệu chính thức và tham khảo

- MLflow Documentation (`mlflow-docs`), *MLflow Tracking*, *Model Signature (`infer_signature`)* và *MLflow Model Registry*.
- FastAPI Documentation (`fastapi-docs`), *FastAPI in Containers - Docker* (Multi-stage builds & Best practices).
