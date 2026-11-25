# Báo cáo thực thi code mẫu Python (`examples/`)

Tất cả ví dụ Python của LearnAIWithTung đều được viết để chạy độc lập trên CPU trong môi trường ảo `.venv`, tuyệt đối không bịa hoặc suy đoán đầu ra.

## 1. Quy trình xác minh (`scripts/verify_examples.py`)

1. Quét toàn bộ danh sách bài học trong `content/curriculum.json`.
2. Thực thi từng tệp `examples/<course>/<id>.py` bằng `.venv\Scripts\python.exe` với giới hạn thời gian mặc định `60` giây cho mỗi script và đặt `PYTHONUTF8=1`.
3. Tách các đoạn `# === SNIPPET: <key> | <label> ===` để hiển thị tab trực quan trên giao diện web.
4. Tính hash SHA-256 của mã nguồn và lưu kết quả thực thi thật (`stdout`, thời gian chạy `elapsedSec`, timestamp) vào `src/generated/examples/<id>.json`.

## 2. Kết quả thực thi theo từng môn học

| Môn học | Thư mục | Số script chạy thật | Kết quả |
|---|---|---|---|
| Course 00: Foundations | `examples/foundations/` | 8 (`fnd-01` đến `fnd-08`) | 8/8 PASS |
| Course 01: Machine Learning | `examples/machine-learning/` | 26 (`ml-01` đến `ml-26`) | 26/26 PASS |
| Course 02: Deep Learning | `examples/deep-learning/` | 20 (`dl-01` đến `dl-20`) | 20/20 PASS |
| Course 03: Computer Vision | `examples/computer-vision/` | 16 (`cv-01` đến `cv-16`) | 16/16 PASS |
| Course 04: Natural Language Processing | `examples/natural-language-processing/` | 12 (`nlp-01` đến `nlp-12`) | 12/12 PASS |
| **Tổng cộng** | **`examples/`** | **82 script** | **82/82 PASS** |

Ghi chú hiệu năng CPU trên khóa NLP: bài `nlp-07.py` (Seq2Seq GRU dịch máy tổng hợp) hoàn thành trong `16.668` giây dưới ngưỡng timeout mới `60` giây của `scripts/verify_examples.py`; 11 script còn lại của khóa NLP chạy trong khoảng `0.49` đến `14.29` giây.

## 3. Kiểm thử đơn vị thuật toán Python (`pytest tests/python`)

Ngoài việc chạy từng bài học, bộ kiểm thử `tests/python/test_numerical_algorithms.py` kiểm tra tính đúng đắn toán học của các cài đặt thuật toán tự viết bằng NumPy trước khi xuất bản:
- Kết quả chạy `.venv\Scripts\python.exe -m pytest tests/python`: **9 passed**.
