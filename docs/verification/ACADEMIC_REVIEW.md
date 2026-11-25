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

## Course 01: Machine Learning (`ml-01` đến `ml-26`)

Lượt rà soát độc lập kiểm tra toàn bộ 26 bài Machine Learning và khắc phục triệt để các lỗi phát hiện được:

- `ml-01`..`ml-04` (MEDIUM, LOW): Chuẩn hóa ký hiệu vector hàng/cột và broadcasting trong `ml-01`, đồng bộ xử lý `NaN` cột phân loại trong `ScratchTabularPreprocessor` của `ml-02`, thêm kiểm tra chiều `(n,)` và giả định phương sai dương trong `ml-03`, sửa ký hiệu chỉ số gradient mini-batch trong `ml-04`.
- `ml-05`..`ml-08` (LOW): Chuẩn hóa ký hiệu cặp mẫu có thứ tự, bổ sung điều kiện biên cho Laplace smoothing và phân phối chuẩn.
- `ml-09`..`ml-12` (HIGH, MEDIUM, LOW): Làm rõ công thức shrinkage của QDA `reg_param` so với LDA `shrinkage` và điều kiện bất biến affine trong `ml-09`; sửa tiêu chuẩn cắt tỉa cost-complexity pruning theo trọng số $n_t/n$ trong `ml-10`; sửa lỗi **HIGH** `DecisionTreeScratch.fit` ghi đè `n_classes_` làm lệch kích thước dự đoán OOB đa lớp trong `ml-11`; bổ sung kiểm tra dữ liệu 0-feature trong `ml-12`.
- `ml-13`..`ml-16` (HIGH, MEDIUM, LOW): Sửa bước suy luận `ml-13` dùng $\gamma_m(X_{\text{test}})$ thay cho cây thô $h_m$; sửa lỗi chuyển vị ma trận ví dụ tính tay `ml-14`; chỉnh tọa độ điểm vi phạm lề trong sơ đồ SVG `ml-15.svg` nằm đúng vùng biên; bổ sung giả định chuẩn cột khác không trong Lasso Coordinate Descent `ml-16`.
- `ml-17`..`ml-20` (HIGH, MEDIUM, LOW): Sửa hàm `average_precision_scratch` trong `ml-17` để gộp đúng các ngưỡng xác suất đồng hạng khớp `sklearn`; đồng bộ kết quả thực thi và diễn giải notebook `ml-18`; sửa diễn đạt trọng số $\beta^2 = 4$ của $F_2$ và giả định $n_1 \ge 2$ cho SMOTE trong `ml-20`.
- `ml-21`..`ml-24` (HIGH/MEDIUM, MEDIUM, LOW): Sửa lỗi đảo số liệu ROC-AUC giữa mô hình 5 cột và 9 cột trong `ml-21.md`; bổ sung fallback khi cụm K-Means rỗng trong `ml-22`; sửa mô tả cơ chế hấp thụ điểm biên DBSCAN theo thứ tự loang cụm trong `ml-23`; bổ sung giả định tổng trị riêng dương cho EVR trong `ml-24`.
- `ml-25`..`ml-26` (HIGH, MEDIUM, LOW): Khôi phục đồng bộ `np.random.default_rng(SEED)` trong notebook `ml-25` để khớp số liệu PR-AUC/F1 với prose và script; sửa 9 lỗi phân tích cú pháp KaTeX do dùng ký hiệu tiền tệ `\$` bên trong toán học `$...$` ở `ml-26.md`, `ml-26.json` và `ml-26.ipynb`.

Trạng thái gate Course 01: **VERIFIED** (26/26 Python examples PASS, 26/26 notebooks PASS, 0 lỗi lint tiếng Việt, 0 lỗi KaTeX).
