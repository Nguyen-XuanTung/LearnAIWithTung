---
id: ops-02
title: Xây dựng ML API với FastAPI, API Testing và Demo UI
format: lecture
---

Một ứng dụng chăm sóc khách hàng gọi API dự đoán rời mạng cho từng khách. Nó cần biết gửi gì, nhận gì, và lỗi trông ra sao. Hình dưới là chính API của ví dụ trả lời cho cùng một khách, chỉ đổi thâm niên và loại hợp đồng.

```figure
/images/fig/ops/ops-tier-curve.png
caption: churn_probability do API trả về, gọi qua TestClient, cho khách cước 350, bốn phiếu hỗ trợ. Hợp đồng theo tháng chỉ xuống dưới 0,5 quanh tháng 54; hợp đồng hai năm không lần nào lên mức HIGH.
```

Mỗi câu trả lời có bốn trường: xác suất, nhãn `will_churn` cắt ở 0,5, mức rủi ro LOW, MEDIUM hay HIGH cắt ở 0,35 và 0,65, và phiên bản mô hình. Ba ngưỡng đó là lựa chọn của ví dụ, không phải quy tắc chung.

## Một yêu cầu đi qua API

```sequence
actors: App, API, Schema, Model
App -> API: POST /predict, JSON một khách
API -> Schema: kiểm tra kiểu và miền giá trị
Schema --> API: sai thì trả 422 kèm danh sách lỗi
API -> Model: DataFrame một dòng
Model --> API: xác suất
API --> App: JSON bốn trường, có model_version
caption: Schema là lớp Pydantic ChurnRequest; Model là pipeline nạp từ file joblib một lần khi API khởi động.
```

Schema là hợp đồng với phía gọi. Cước phải dương, số phiếu hỗ trợ từ 0 tới 50, loại hợp đồng là một trong ba giá trị. Gửi cước âm và hợp đồng "Lifetime" trong cùng một yêu cầu, API trả 422 và liệt kê cả hai trường sai, để phía gọi sửa một lần.

Phiên bản đầu của ví dụ nhận `payment_method` là chuỗi bất kỳ dài 2 tới 40 ký tự. Gửi "E-Wallet", viết hoa chữ W, vẫn được 200 và một xác suất: bộ one-hot coi đó là cách trả tiền lạ và bỏ qua, như bài [Model Serialization với joblib, Inference Pipeline và Model Testing](/#/lesson/ops-01) đã thấy. Giờ trường này chỉ nhận bốn giá trị có trong dữ liệu học, và "E-Wallet" nhận 422.

`usage_gb` thì được phép để trống. Cột số được đổi sang kiểu số thực trước khi điền, `None` thành NaN, và bước điền trung vị chạy đúng: khách hợp đồng hai năm có `usage_gb` rỗng nhận xác suất 0,0818, mức LOW.

## Tính tay: đọc câu trả lời

- Xác suất 0,8557: từ 0,65 trở lên nên HIGH, và từ 0,5 trở lên nên `will_churn` là true.
- Hợp đồng theo tháng ở tháng 54: xác suất vừa dưới 0,5, nên `will_churn` là false nhưng mức vẫn là MEDIUM.
- Một lô tối đa 100 khách theo schema `BatchChurnRequest`: 250 khách cần 3 lần gọi, 100, 100 và 50.

## Tự kiểm tra

**1.** API trả xác suất 0,62. Mức rủi ro và `will_churn` là gì? Có gì đáng ngại khi đưa cả hai lên giao diện?

> [!solution] Lời giải
> MEDIUM và true. Người xem có thể thấy mâu thuẫn: "rủi ro trung bình" nhưng "sẽ rời mạng". Hai ngưỡng được chọn riêng; nên chỉ hiện một, hoặc giải thích cả hai trên giao diện.

**2.** Phía gọi gửi một lô 101 khách. Chuyện gì xảy ra?

> [!solution] Lời giải
> `records` có `max_length=100`, nên Pydantic từ chối cả lô với 422. Phía gọi phải chia thành lô 100 và lô 1.

**3.** Vì sao `usage_gb` được để trống còn `payment_method` thì không?

> [!solution] Lời giải
> Cột số trống được đổi thành NaN và điền trung vị, mô hình vẫn có giá trị hợp lý. Cột phân loại trống hay lạ sẽ thành hàng mã 0 mà không ai biết, nên chặn ngay ở schema rẻ hơn nhiều so với tìm lỗi sau.

**4.** Đổi mô hình mới, xác suất của nhiều khách thay đổi. Phía gọi làm sao biết câu trả lời đến từ mô hình nào?

> [!solution] Lời giải
> Mỗi câu trả lời có `model_version`, và `/health` trả phiên bản cùng AUC trên tập test. Phía gọi lưu `model_version` kèm từng quyết định để sau này đối chiếu.

## Thực hành với code

File `examples/mlops/ops-02.py` huấn luyện LogisticRegression trên `datasets/telecom_churn.csv`, dựng API FastAPI và gọi thử bằng `TestClient`, không cần mở cổng mạng.

```snippet
train_churn_artifact
```

```snippet
pydantic_and_fastapi_app
```

```snippet
testclient_api_suite
```

```output
Health check: {'status': 'ok', 'model_loaded': True, 'model_version': 'churn-lr-1.0.0', 'test_auc': 0.8376}
Khách rủi ro cao: {'churn_probability': 0.8557, 'will_churn': True, 'risk_tier': 'HIGH', 'model_version': 'churn-lr-1.0.0'}
usage_gb = null: {'churn_probability': 0.0818, 'will_churn': False, 'risk_tier': 'LOW', 'model_version': 'churn-lr-1.0.0'}
Payload sai: 422, các trường lỗi ['monthly_fee', 'contract_type']
payment_method 'E-Wallet': 422
Batch: 2 dự đoán
```

Độ trễ một yêu cầu qua `TestClient` cũng được in ra, nhưng đổi theo máy và theo lần chạy nên không chép ở đây.

> [!note] Giao diện demo
> Hai đoạn mẫu cuối file dựng một form bằng Streamlit hoặc Gradio, gửi yêu cầu tới `http://localhost:8000/predict` bằng `httpx` và hiện JSON trả về. Giao diện chỉ là một phía gọi khác: mọi kiểm tra vẫn nằm ở API.

```snippet
demo_ui_snippets
```

> [!deep] Đào sâu: chạy API thật và kiểm thử trong CI
> `TestClient` gọi thẳng ứng dụng trong cùng tiến trình, nên bộ kiểm thử chạy nhanh và chạy được trong CI. Khi triển khai, cùng ứng dụng đó chạy bằng một máy chủ ASGI như `uvicorn`, thường với lệnh dạng `uvicorn module:app`. Hãy giữ kiểm thử 422 trong bộ kiểm thử: chúng bảo vệ hợp đồng với phía gọi khi có người sửa schema.

> [!deep] Đào sâu: tách ngưỡng khỏi mã nguồn
> Ngưỡng 0,5 nằm trong gói joblib (`threshold`), còn hai ngưỡng mức rủi ro nằm cứng trong hàm `_score_rows`. Khi nhóm kinh doanh muốn đổi mức HIGH, phải sửa mã và triển khai lại. Đưa cả ba vào metadata của gói, cùng `model_version`, giúp mỗi phiên bản mô hình mang theo ngưỡng đã được kiểm chứng với nó, như cách chọn ngưỡng theo chi phí ở bài [Case Study Imbalanced Classification: Phát hiện gian lận](/#/lesson/ml-26).

> [!sources]
> - FastAPI, [Testing](https://fastapi.tiangolo.com/tutorial/testing/) và [Request Body](https://fastapi.tiangolo.com/tutorial/body/), tài liệu trực tuyến xem ngày 23/12/2026: `TestClient` lấy từ Starlette, dựa trên HTTPX, nhận thẳng đối tượng ứng dụng.
> - Streamlit, [st.form](https://docs.streamlit.io/develop/api-reference/execution-flow/st.form); Gradio, [Interface](https://www.gradio.app/docs/gradio/interface), tài liệu trực tuyến.
