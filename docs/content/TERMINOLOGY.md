# Bảng thuật ngữ chuẩn (Terminology Standard)

Quy chuẩn thuật ngữ tiếng Việt và tiếng Anh sử dụng thống nhất trong toàn bộ 82 bài học của LearnAIWithTung.

| Thuật ngữ tiếng Anh | Cách dùng chuẩn trong bài | Ghi chú phân biệt |
| --- | --- | --- |
| Feature | đặc trưng | Không dùng lẫn với thuộc tính hệ thống |
| Sample / Data point | mẫu dữ liệu | Một hàng trong ma trận $X$ |
| Target / Label | biến mục tiêu / nhãn | Dùng "biến mục tiêu" cho regression, "nhãn" cho classification |
| Weight | trọng số | Vector $w$ hoặc ma trận trọng số $W$ |
| Bias (neuron / linear) | hệ số chặn / bias | Phân biệt rõ với bias trong phân tích bias-variance |
| Bias-Variance Trade-off | đánh đổi độ chệch và phương sai | Ghi rõ độ chệch (bias của bộ ước lượng) khác bias của neuron |
| Loss function | hàm mất mát | Đo sai số trên từng mẫu hoặc tập dữ liệu |
| Objective function | hàm mục tiêu | Hàm tổng quát cần tối ưu (có thể gồm loss cộng regularization) |
| Gradient | gradient | Vector đạo hàm riêng bậc một theo các tham số |
| Training | huấn luyện | Giai đoạn học tham số từ tập huấn luyện |
| Inference | suy luận / dự đoán | Giai đoạn chạy mô hình đã học trên dữ liệu mới |
| Generalization | khả năng tổng quát hóa | Hiệu năng trên dữ liệu chưa từng thấy |
| Overfitting | quá khớp | Mô hình khớp cả nhiễu của tập huấn luyện |
| Underfitting | chưa khớp | Mô hình quá đơn giản để nắm quy luật dữ liệu |
| Decision boundary | ranh giới quyết định | Mặt phân chia giữa các lớp dự đoán |
| Embedding | biểu diễn embedding | Vector đặc trưng liên tục biểu diễn đối tượng rời rạc |
| Data leakage | rò rỉ dữ liệu | Thông tin từ validation hoặc test lọt vào quá trình huấn luyện |
| Logits | logits | Đầu ra thô trước hàm sigmoid hoặc softmax |
| Residual | phần dư | Hiệu $y - \hat{y}$; phân biệt với pseudo-residual trong Gradient Boosting và không dùng "thặng dư" |
| Epoch | epoch | Một lượt đi qua toàn bộ tập huấn luyện |
| Batch / Mini-batch | batch / mini-batch | Tập con dữ liệu dùng cho một bước cập nhật tham số |
| Hyperparameter | siêu tham số | Tham số cấu hình trước khi huấn luyện |
| Parameter | tham số mô hình | Giá trị được học từ dữ liệu trong quá trình huấn luyện |
| Regularization | điều chuẩn | Kỹ thuật ràng buộc độ phức tạp mô hình để giảm quá khớp |
| Tokenization | tách token | Chia văn bản thành các đơn vị token |
| Attention | cơ chế chú ý / attention | Cơ chế gán trọng số động theo ngữ cảnh |
| Receptive field | vùng cảm thụ | Vùng điểm ảnh đầu vào mà một neuron CNN quan sát được |
| Segmentation | phân vùng | Gán nhãn mức pixel cho ảnh; thống nhất dùng "phân vùng" |
| Outlier | điểm ngoại lai | Điểm dữ liệu khác biệt cực đoan; không dùng "ngoại lệ" (exception) |
| Neuron | neuron | Đơn vị tính toán cơ bản trong mạng neural (thống nhất dùng "neuron" và "mạng neural") |
