# Báo cáo rà soát học thuật độc lập (Academic Review)

Tài liệu này ghi nhận kết quả kiểm chứng độc lập về tính chính xác toán học, giả định, kích thước tensor, ví dụ tính tay, tránh rò rỉ dữ liệu, chính xác API và tính nhất quán của bài tập/quiz cho từng môn học.

## Course 00: Foundations (`fnd-01` đến `fnd-08`)

Lượt rà soát độc lập kiểm tra toàn bộ `fnd-01` đến `fnd-08` và khắc phục triệt để các vấn đề sau:

- `fnd-01` (LOW): Đồng bộ chữ ký hàm `fit(targets)` và `predict(n_samples)` giữa prose, code mẫu và sơ đồ SVG; thêm kiểm tra `n_samples < 0` và `SEED = 42`.
- `fnd-02` (MEDIUM, LOW): Sửa thống nhất quy ước hướng vector thống kê theo cột trong `NOTATION_CONVENTIONS.md`; thêm kiểm tra cột rỗng `X.shape[1] == 0`; đồng bộ format `.tolist()` ở starter code.
- `fnd-03` (HIGH, MEDIUM, LOW): Phát hiện và loại bỏ **target leakage** (cột `efficiency` từng dùng nhãn `score` để tính đặc trưng đầu vào `X`), thay bằng đặc trưng hợp lệ `effective_hours = study_hours * attendance` trên cả bài giảng, code Python, lời giải, JSON bài tập, SVG và notebook; thêm kiểm tra bảng rỗng và fallback trung vị toàn cục.
- `fnd-04` (MEDIUM, LOW): Bổ sung giả định trị riêng phức cho ma trận vuông tổng quát và làm rõ ma trận thực đối xứng đảm bảo trị riêng thực; thêm kiểm tra vuông, đối xứng trước `np.linalg.eigh` trong `fnd-04.py` và `fnd-04.ipynb`.
- `fnd-05` (MEDIUM, LOW): Làm rõ khai triển Taylor cho sai phân trung tâm $O(h^2)$; bổ sung phương trình quy tắc dây chuyền 1 biến trước khi sang batch gradient; định nghĩa tường minh $\mathbf{1}_n$ và vector đơn vị $e_j$.
- `fnd-06` (MEDIUM, LOW): Sửa kiểm tra `NaN` trong bài tập Bayes (`not np.all(...)`), sửa đường dẫn SVG tương đối, làm rõ mẫu số `ddof=1` trong công thức tương quan Pearson.
- `fnd-07` (MEDIUM, LOW): Thêm kiểm tra ma trận vuông rỗng và tính đối xứng cho Hessian trong `classify_critical_point`; bổ sung trường hợp cực đại địa phương và nghiệm không kết luận trong prose; bổ sung giả định ma trận $A$ đối xứng xác định dương vào đề bài tập.
- `fnd-08` (LOW): Tránh lỗi chọn trùng 2 cột DataFrame khi `col_x == col_y` bằng `.iloc[:, 0]` và `.iloc[:, 1]`.

Trạng thái gate Course 00: **VERIFIED**.
