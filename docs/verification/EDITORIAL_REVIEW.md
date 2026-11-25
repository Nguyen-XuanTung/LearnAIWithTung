# Báo cáo biên tập tiếng Việt (Editorial Review)

Tài liệu này tổng hợp kết quả kiểm tra văn phong tiếng Việt tự nhiên, tính nhất quán thuật ngữ, quy chuẩn dấu câu (không em dash/en dash, không emoji, tiêu đề sentence-case, hạn chế ngoặc đơn lồng ghép) trên toàn bộ bài giảng, bài tập và giao diện.

## Course 00: Foundations (`fnd-01` đến `fnd-08`)

- Tự động kiểm tra bằng `scripts/lint_vietnamese.py`: **0 vi phạm**.
- Chỉnh sửa biên tập theo ngữ cảnh:
  - Chuẩn hóa các cụm pha tiếng Anh chưa tự nhiên (ví dụ thay *"ở Course 01"* trong `fnd-06.md` bằng *"trong khóa Học máy"*).
  - Rà soát thống nhất thuật ngữ `đặc trưng`, `biến mục tiêu`, `hệ số chặn`, `giả định` theo `docs/content/TERMINOLOGY.md`.
  - Xác nhận toàn bộ công thức inline dùng `\mid` thay cho ký tự `|` thô và vượt qua kiểm tra `node scripts/validate_math.mjs`.
