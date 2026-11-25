---
id: fnd-01
slug: python-for-ml
course: foundations
order: 1
title: Python dành cho Machine Learning
englishTitle: Python for Machine Learning
difficulty: beginner
estimatedMinutes: 20
prerequisites: []
tags: [python, syntax, oop]
sources: [numpy-docs, islp]
---

## Mục tiêu bài học

Sau bài học này, bạn sẽ nắm vững các cấu trúc Python xuất hiện thường xuyên nhất trong mã nguồn AI và Machine Learning:

1. Phân biệt và sử dụng thành thạo `list`, `tuple`, `dict` để biểu diễn mẫu dữ liệu, cấu hình siêu tham số và kết quả huấn luyện.
2. Viết `list comprehension` và `dict comprehension` gọn gàng để tiền xử lý chuỗi đặc trưng.
3. Đọc hiểu cách tổ chức `class` với phương thức `fit` và `predict` theo chuẩn của thư viện `scikit-learn`.
4. Tránh được lỗi tham chiếu bộ nhớ khi sao chép danh sách hoặc mảng dữ liệu trong Python.

## Kiến thức cần biết

Đây là bài học mở đầu của môn Nền tảng cho AI nên chưa yêu cầu bài tiên quyết. Bạn chỉ cần biết các khái niệm lập trình cơ bản như biến, vòng lặp `for`, câu lệnh điều kiện `if` và hàm `def`.

## Bài toán cần giải quyết

Giả sử bạn thu thập dữ liệu điểm thi và số giờ tự học của một nhóm sinh viên để chuẩn bị đưa vào mô hình dự đoán. Dữ liệu thô từ file CSV thường chứa chuỗi ký tự lẫn giá trị thiếu, tên cột lộn xộn hoặc các bản ghi cần lọc theo ngưỡng. Nếu viết vòng lặp thủ công quá dài dòng hoặc gán biến không cẩn thận, bạn dễ gặp lỗi sửa nhầm dữ liệu gốc trước khi đưa vào thuật toán học máy.

## Ý tưởng cốt lõi

Python được dùng làm ngôn ngữ chính trong AI không phải vì Python chạy nhanh nhất ở mức từng phép tính đơn lẻ, mà vì cú pháp rõ ràng giúp bạn ghép nối các khối xử lý dữ liệu và mô hình toán học rất nhanh. Phần tính toán ma trận nặng bên dưới sẽ được giao cho các thư viện viết bằng C hoặc CUDA như NumPy và PyTorch.

Trong mã nguồn AI, bạn sẽ gặp lặp đi lặp lại bốn mẫu thiết kế cốt lõi:

- **Tuple cho kích thước cố định**: Kích thước ma trận như `(100, 4)` hay kích thước ảnh `(224, 224, 3)` dùng `tuple` vì chúng không nên bị thay đổi kích thước một cách vô tình.
- **Dictionary cho siêu tham số và nhật ký**: Cấu hình mô hình như `{"learning_rate": 0.01, "epochs": 50}` hoặc lịch sử loss qua từng epoch được lưu bằng `dict` để tra cứu theo tên.
- **Comprehension cho biến đổi dữ liệu ngắn gọn**: Tạo danh sách đặc trưng mới hoặc chuẩn hóa tên cột chỉ trong một dòng dễ đọc.
- **Class đóng gói trạng thái mô hình**: Một mô hình học máy cần ghi nhớ tham số đã học (như trọng số) bên trong đối tượng sau khi gọi `fit(X, y)` để sử dụng lại khi gọi `predict(X_new)`.

## Công thức toán học liên quan

Khi chuẩn hóa một danh sách giá trị số $x_1, x_2, \dots, x_n$ bằng tay trước khi học NumPy, ta thường tính giá trị trung bình mẫu $\bar{x}$ (trong thống kê hay dùng $\bar{x}$ cho trung bình của một tập mẫu hữu hạn, phân biệt với $\mu$ thường dùng cho kỳ vọng lý thuyết hoặc trung bình tổng thể) để đưa dữ liệu về tâm $0$:

$$
\bar{x} = \frac{1}{n} \sum_{i=1}^{n} x_i
$$

Trong đó:
- $n$ là số phần tử trong danh sách đầu vào ($n \ge 1$).
- $x_i \in \mathbb{R}$ là giá trị thứ $i$ của mẫu dữ liệu.
- $\bar{x} \in \mathbb{R}$ là giá trị trung bình cộng mẫu, có cùng đơn vị với $x_i$.

Công thức này dùng ở bước tiền xử lý căn giữa dữ liệu, với giả định danh sách không rỗng để tránh phép chia cho $0$.

## Ví dụ tính bằng tay

Cho danh sách số giờ học trong tuần của $n = 4$ sinh viên: $x = [4, 6, 8, 10]$ (đơn vị: giờ).

1. Tính tổng: $4 + 6 + 8 + 10 = 28$.
2. Tính trung bình: $\bar{x} = \frac{28}{4} = 7.0$ giờ.
3. Căn giữa từng phần tử bằng cách lấy $x_i - \bar{x}$: ta thu được $[-3.0, -1.0, 1.0, 3.0]$. Tổng của dãy sau khi căn giữa luôn bằng $0$.

## Các bước đọc và tổ chức code chuẩn AI

1. Tách dữ liệu đầu vào thành cấu trúc rõ ràng (`list` các bản ghi hoặc `dict` đặc trưng).
2. Lọc bỏ hoặc xử lý giá trị `None` trước khi tính toán thống kê.
3. Đóng gói logic học tham số vào `fit()` và logic dự đoán vào `predict()`.
4. Luôn đặt `seed` cố định khi dùng `random` để kết quả có thể tái lập.

## Đọc hiểu code mẫu

Trong file ví dụ `fnd-01.py` bên dưới, chương trình được chia thành hai khối chính:

- **Khối 1 (`preprocess_records` và `dict comprehension`)**: Nhận danh sách dictionary thô gồm tên sinh viên và số giờ học. Dùng `list comprehension` kết hợp điều kiện `if (hours_val := item.get("hours")) is not None` để lọc bỏ mẫu thiếu dữ liệu an toàn (tránh cả trường hợp thiếu khóa `"hours"`), đồng thời chuẩn hóa tên về chữ thường bằng `.strip().lower()`. Sau đó trong `main()`, biểu thức `dict comprehension` dạng `{row["name"]: row["hours"] for row in cleaned}` tạo nhanh từ điển ánh xạ tên sinh viên sang số giờ học để tra cứu trực tiếp theo khóa.
- **Khối 2 (`MeanRegressor`)**: Minh họa một lớp mô hình tối giản theo giao diện `fit` và `predict`. Khi gọi `fit(targets)`, thuộc tính `self.mean_` lưu lại trung bình mẫu; khi gọi `predict(n_samples)`, mô hình trả về danh sách dự đoán có độ dài đúng bằng `n_samples`. Vì đây là mô hình cơ sở tối giản chỉ dự đoán theo trung bình của biến mục tiêu nên `fit` nhận `targets` thay vì cặp `(X, y)` như các mô hình học có giám sát đầy đủ. Quy ước thêm dấu gạch dưới cuối tên biến (`mean_`) là chuẩn của `scikit-learn` để phân biệt tham số học được từ dữ liệu với siêu tham số truyền vào lúc khởi tạo.

Nếu bạn bỏ kiểm tra `if not targets:` trong `MeanRegressor.fit`, hàm sẽ gặp lỗi `ZeroDivisionError` khi nhận danh sách rỗng.

## Khi nào nên dùng cấu trúc Python thuần thay vì NumPy?

Python thuần phù hợp cho việc đọc cấu hình, xử lý chuỗi tên tệp, lọc nhật ký hoặc quản lý vòng lặp huấn luyện ở mức điều phối. Tuy nhiên, khi dữ liệu có hàng nghìn đến hàng triệu phần tử số học, dùng vòng lặp Python thuần sẽ rất chậm vì Python phải kiểm tra kiểu dữ liệu động ở mỗi phần tử. Khi đó, bạn nên chuyển sang mảng `ndarray` của NumPy ở bài kế tiếp.

## Lỗi thường gặp

- **Gán tham chiếu thay vì sao chép**: Viết `b = a` với `list` khiến thay đổi `b[0]` làm biến dạng luôn danh sách `a` gốc. Hãy dùng `a.copy()` hoặc `copy.deepcopy()` cho danh sách lồng nhau.
- **Tham số mặc định là đối tượng khả biến**: Viết `def add_item(x, items=[]):` khiến `items` giữ nguyên trạng thái qua nhiều lần gọi hàm. Hãy dùng `items=None` rồi khởi tạo bên trong hàm.
- **Chia cho 0 khi danh sách rỗng**: Luôn kiểm tra độ dài dữ liệu trước khi tính trung bình.

## Bài tập và kiểm tra nhanh

Hoàn thành phần câu hỏi trắc nghiệm và bài tập lập trình ngay bên dưới để kiểm tra khả năng đọc hiểu `comprehension` và lớp mô hình `fit`/`predict`.

## Tóm tắt

- Dùng `tuple` cho kích thước cố định, `dict` cho cấu hình và ánh xạ tên, `list comprehension` cho biến đổi gọn gàng.
- Đóng gói trạng thái học được vào thuộc tính có hậu tố `_` trong `class` theo chuẩn `fit`/`predict`.
- Luôn sao chép dữ liệu một cách tường minh và kiểm tra danh sách rỗng trước khi chia.

## Tài liệu tham khảo

- Tài liệu chính thức NumPy (nguồn `numpy-docs`): Basics và Array creation.
- Giáo trình *An Introduction to Statistical Learning: with Applications in Python* (nguồn `islp`), Chương 2, Mục 2.3: Lab Introduction to Python.
