# Hướng dẫn chạy Notebook trên Google Colab

Mọi notebook trong thư mục `notebooks/` đều có thể chạy trực tiếp trên CPU của máy cá nhân hoặc chạy trên Google Colab miễn phí mà không cần mount Google Drive hay nhập API key.

## Cách 1: Tải file `.ipynb` từ website và upload lên Colab

1. Tại trang bài học trên website, bấm nút **Tải .ipynb**.
2. Truy cập Google Colab và chọn **File -> Upload notebook**.
3. Chọn **Runtime -> Run all** để chạy tuần tự từ đầu đến cuối.

## Cách 2: Mở trực tiếp từ GitHub công khai

Sau khi repository được push lên GitHub, mỗi notebook có thể mở bằng liên kết chuẩn của Colab theo dạng:

```text
https://colab.research.google.com/github/Nguyen-XuanTung/LearnAIWithTung/blob/main/notebooks/<course>/<lesson-id>.ipynb
```

## Lưu ý cho các dự án cuối môn (`ml-26`, `dl-20`, `cv-16`, `nlp-12`)

Các bài dự án mặc định chạy trên tập dữ liệu gọn để kiểm chứng nhanh trên CPU. Nếu bạn muốn thử nghiệm chế độ mở rộng trên GPU của Colab (chẳng hạn bật `FULL_COLAB_MODE = True` trong `dl-20`), hãy đổi runtime sang T4 GPU tại **Runtime -> Change runtime type**.
