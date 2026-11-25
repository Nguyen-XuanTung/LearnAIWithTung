# Báo cáo kiểm chứng Jupyter Notebook (`notebooks/`)

Tất cả 82 bài học đều đi kèm một Jupyter Notebook tương ứng tại `notebooks/<course>/<id>.ipynb`, kết hợp giữa phần giải thích bằng Markdown/KaTeX, code chạy từng bước và đầu ra đã được thực thi sẵn.

## 1. Quy trình xác minh (`scripts/verify_notebooks.py`)

1. Mỗi notebook được mở và thực thi từ cell đầu tiên đến cell cuối cùng thông qua `jupyter nbconvert --to notebook --execute --inplace` trong môi trường `.venv`.
2. Sau khi thực thi không có bất kỳ lỗi runtime nào, script `scripts/verify_notebooks.py` đồng bộ tệp `.ipynb` đã có đầy đủ cell output sang `public/downloads/notebooks/<course>/<id>.ipynb` và cập nhật `src/generated/notebook-manifest.json` để người học tải trực tiếp từ giao diện web.

## 2. Kết quả thực thi theo từng môn học

| Môn học | Thư mục | Số notebook đã thực thi | Kết quả |
|---|---|---|---|
| Course 00: Foundations | `notebooks/foundations/` | 8 | 8/8 PASS |
| Course 01: Machine Learning | `notebooks/machine-learning/` | 26 | 26/26 PASS |
| Course 02: Deep Learning | `notebooks/deep-learning/` | 20 | 20/20 PASS |
| Course 03: Computer Vision | `notebooks/computer-vision/` | 16 | 16/16 PASS |
| Course 04: Natural Language Processing | `notebooks/natural-language-processing/` | 12 | 12/12 PASS |
| **Tổng cộng** | **`notebooks/`** | **82 notebook** | **82/82 PASS** |

Toàn bộ `src/generated/notebook-manifest.json` xác nhận đủ 82 bản ghi hợp lệ tương ứng 82/82 bài giảng.
