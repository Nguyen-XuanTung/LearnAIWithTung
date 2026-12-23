---
id: ops-03
title: Experiment Tracking với MLflow và đóng gói Docker
format: lecture
---

Ba tuần sau khi đưa mô hình rời mạng lên máy chủ, có người hỏi: bản đang chạy là bản nào, tham số gì, điểm bao nhiêu, và vì sao không chọn LightGBM, bản có AUC test cao nhất? Không có sổ ghi thí nghiệm thì không ai trả lời được.

```figure
/images/fig/ops/ops-cv-vs-test.png
caption: Bốn lần chạy được ghi vào sổ: AUC cross-validation trên 640 dòng và AUC trên 160 dòng test. Thứ tự theo test ngược hẳn thứ tự theo CV; ở logreg_c01 hai điểm gần như trùng nhau.
```

Sổ thí nghiệm của ví dụ chọn `logreg_c10` vì CV cao nhất, 0,8394, dù `lgbm_d4` có test 0,8680. Vì sao CV đáng tin hơn được tính ngay dưới đây. Điều quan trọng là quyết định đó được ghi lại cùng lý do.

## Mỗi lần chạy ghi những gì

```pipeline
Huấn luyện | tham số, 5 fold, rồi học lại trên cả 640 dòng
*Ghi lần chạy | tham số, CV, test, file mô hình, sha256
Đăng ký phiên bản | churn_classifier, bản 1, bản 2
Gắn nhãn | bản đang chạy, MLflow gọi là alias
Đóng gói | Docker image chứa API và file mô hình
caption: Vòng đời trong ví dụ. Mã băm sha256 của file mô hình cho phép kiểm tra file nạp lên máy chủ đúng là file đã ghi.
```

Ví dụ tự viết một sổ nhỏ bằng SQLite để chạy được không cần cài thêm gì, và đặt cạnh đó một mẫu mã MLflow làm đúng việc đó. Mẫu MLflow ghi chính `params` và `metrics` vừa tính, không gõ số tay.

## Tính tay: vì sao chọn theo CV

ROC-AUC là tỉ lệ các cặp (khách rời mạng, khách ở lại) được xếp đúng thứ tự. Số cặp quyết định một điểm AUC đáng tin đến đâu:

- Test: 42 khách rời mạng và 118 khách ở lại, tức 42 × 118 = 4.956 cặp.
- CV: 170 và 470, tức 79.900 cặp, nhiều gấp khoảng 16 lần.
- Test của LightGBM hơn LogisticRegression 0,0244, khoảng 0,0244 × 4.956 ≈ 121 cặp. CV của LogisticRegression hơn LightGBM 0,0353, khoảng 0,0353 × 79.900 ≈ 2.820 cặp.

Một khác biệt cỡ 120 cặp trong 160 khách dễ đảo chiều ở lần lấy mẫu sau. Khác biệt cỡ 2.800 cặp trên gần 80 nghìn cặp thì khó đảo chiều hơn nhiều.

> [!note] Docker trong bài này
> Ví dụ không build image; nó chỉ kiểm tra văn bản Dockerfile có bốn thực hành: build hai tầng (tầng đầu cài thư viện, tầng sau chỉ chép phần đã cài), `pip install --no-cache-dir`, chạy bằng người dùng không phải root, và `HEALTHCHECK` gọi `/health`. File `.dockerignore` loại `.venv/`, `.git/` và dữ liệu khỏi image.

## Tự kiểm tra

**1.** Một tập test có 30 khách rời mạng và 270 khách ở lại. Một cặp xếp sai làm AUC đổi bao nhiêu?

> [!solution] Lời giải
> Có 30 × 270 = 8.100 cặp, nên mỗi cặp là 1/8.100 ≈ 0,00012. Chênh lệch AUC 0,01 tương ứng khoảng 81 cặp.

**2.** `logreg_c10` và `logreg_c01` có CV 0,8394 và 0,8391. Có nên coi `logreg_c10` tốt hơn?

> [!solution] Lời giải
> Không thật sự. 0,0003 × 79.900 ≈ 24 cặp, nằm trong độ dao động giữa các fold. Hai bản ngang nhau; có thể chọn bản đơn giản hơn hoặc ổn định hơn. Sổ thí nghiệm nên ghi cả độ lệch giữa các fold để thấy điều này.

**3.** Máy chủ nạp một file `model.joblib`. Làm sao biết đó đúng là bản đã đăng ký?

> [!solution] Lời giải
> Tính sha256 của file trên máy chủ và so với mã băm đã ghi cùng lần chạy. Khác một byte thì mã băm khác hẳn.

**4.** Vì sao image chạy bằng người dùng `appuser` thay vì root?

> [!solution] Lời giải
> Nếu API bị khai thác, kẻ tấn công chỉ có quyền của `appuser` trong container, không có quyền root. Đó là lớp phòng thủ rẻ, chỉ tốn hai dòng trong Dockerfile.

## Thực hành với code

File `examples/mlops/ops-03.py` dùng `datasets/telecom_churn.csv`, chạy bốn cấu hình, ghi vào sổ SQLite trong thư mục tạm, đăng ký hai phiên bản và đưa bản tốt nhất theo CV lên production.

```snippet
local_experiment_tracker
```

```snippet
run_tracked_experiments
```

```output
      run_id   run_name  cv_auc  cv_logloss  test_auc
fb374ae5aa65 logreg_c10  0.8394      0.4261    0.8436
fb0c8fef41a6 logreg_c01  0.8391      0.4302    0.8392
ef545e952c3c  rf_depth5  0.8133      0.4558    0.8491
b1aeefa2a524    lgbm_d4  0.8041      0.4651    0.8680
Production model promoted: logreg_c10 (cv_auc=0.8394)
```

Mã sha256 và kích thước file được in riêng vì chúng đổi theo phiên bản thư viện và máy, dù mô hình cho cùng dự đoán.

```snippet
mlflow_and_docker_configs
```

```output
Mẫu MLflow: 18 dòng, đúng cú pháp | Dockerfile: 16 dòng
```

MLflow không được cài trong repo này, nên mẫu MLflow chỉ được kiểm tra cú pháp, chưa chạy thật. Tên hàm và tham số theo tài liệu MLflow 3.

> [!deep] Đào sâu: stage và alias trong MLflow
> Sổ tự viết của ví dụ dùng các trạng thái Staging, Production, Archived. Tài liệu MLflow ghi rằng từ bản 2.9 các stage này đã bị đánh dấu bỏ dần và sẽ bị gỡ trong một bản lớn sau; thay vào đó là tag và alias. Một phiên bản có thể mang nhiều alias, ví dụ `champion` cho bản đang chạy, và nạp bằng `models:/churn_classifier@champion`. Đổi bản đang chạy chỉ là chuyển alias sang phiên bản khác, mã phía máy chủ không đổi.

> [!deep] Đào sâu: ghi gì để tái lập được
> Muốn chạy lại đúng một lần huấn luyện cần: commit của mã, phiên bản thư viện, dữ liệu (hoặc mã băm của file dữ liệu), seed, và tham số. Sổ của ví dụ mới ghi tham số, điểm số và file mô hình. Thêm commit và mã băm dữ liệu là hai cột rẻ nhất giúp trả lời câu "bản này học từ dữ liệu nào".

> [!sources]
> - MLflow, [Model Registry Workflows](https://mlflow.org/docs/latest/ml/model-registry/workflow/), phần Migrating from Stages, xem ngày 23/12/2026.
> - MLflow, [mlflow.sklearn API](https://mlflow.org/docs/latest/api_reference/python_api/mlflow.sklearn.html), bản 3.19: `artifact_path` đã bị thay bằng `name`.
> - Docker, [Multi-stage builds](https://docs.docker.com/build/building/multi-stage/) và [Dockerfile reference: HEALTHCHECK, USER](https://docs.docker.com/reference/dockerfile/), tài liệu trực tuyến.
