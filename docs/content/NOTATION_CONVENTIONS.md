# Quy ước ký hiệu toán học (Notation Conventions)

Mọi bài học, công thức, code mẫu và trang Formula Reference tuân theo bảng ký hiệu thống nhất dưới đây. Nếu một bài dùng ký hiệu riêng (ví dụ trong ma trận ảnh hoặc chuỗi thời gian), bài đó phải định nghĩa tường minh ngay bên dưới công thức.

## 1. Ký hiệu cơ bản

| Ký hiệu | Ý nghĩa | Kích thước / Miền giá trị chuẩn |
| --- | --- | --- |
| $n$ | Số lượng mẫu dữ liệu | Số nguyên dương ($n \ge 1$) |
| $d$ | Số lượng đặc trưng đầu vào | Số nguyên dương ($d \ge 1$) |
| $K$ hoặc $C$ | Số lượng lớp hoặc số cụm | Số nguyên dương ($K \ge 2$) |
| $X$ | Ma trận đặc trưng đầu vào | $\mathbb{R}^{n \times d}$ (mỗi hàng là một mẫu $x^{(i)\top}$) |
| $x$ hoặc $x^{(i)}$ | Vector đặc trưng của một mẫu | $\mathbb{R}^d$ (mặc định là vector cột khi viết công thức) |
| $y$ hoặc $y^{(i)}$ | Giá trị mục tiêu thật | $\mathbb{R}$ (hồi quy) hoặc $\{0, 1, \dots, K-1\}$ (phân loại) |
| $\hat{y}$ | Giá trị dự đoán của mô hình | Khớp kiểu và chiều với $y$ |
| $w$ | Vector trọng số | $\mathbb{R}^d$ |
| $b$ | Hệ số chặn (bias) | $\mathbb{R}$ |
| $\theta$ | Toàn bộ vector hoặc tập tham số mô hình | Tùy mô hình |
| $\eta$ | Tốc độ học (learning rate) | $\eta > 0$ |
| $L(\theta)$ hoặc $J(\theta)$ | Hàm mất mát / hàm mục tiêu | Giá trị vô hướng $\mathbb{R}$ |
| $\nabla_\theta L$ | Gradient của hàm mất mát theo $\theta$ | Cùng kích thước với $\theta$ |
| $\sigma(z)$ | Hàm Sigmoid | $(0, 1)$ |

## 2. Quy ước Tensor trong Deep Learning, CV và NLP

- **Bảng dữ liệu / Batch vector**: `(batch_size, d)` ký hiệu $(N, d)$.
- **Ảnh màu trong NumPy / OpenCV**: `(H, W, C)` với `uint8` trong $[0, 255]$; ghi rõ hệ màu `RGB` hay `BGR`.
- **Batch ảnh trong PyTorch**: `(N, C, H, W)` với `float32` thường chuẩn hóa về $[0, 1]$ hoặc theo mean/std.
- **Chuỗi văn bản / Attention**: `(N, T, d_model)` trong đó $N$ là batch size, $T$ là độ dài chuỗi, $d_{\text{model}}$ là chiều ẩn.
- **Ma trận trọng số lớp tuyến tính $y = xW^\top + b$ hoặc $z = Wx + b$**: Ghi rõ quy ước hàng hay cột ngay cạnh phương trình khi cài đặt bằng NumPy và `nn.Linear(in_features, out_features)`.
