# Báo cáo biên tập tiếng Việt (Editorial Review)

Tài liệu này tổng hợp kết quả kiểm tra văn phong tiếng Việt tự nhiên, tính nhất quán thuật ngữ, quy chuẩn dấu câu (không em dash/en dash, không emoji, tiêu đề sentence-case, hạn chế ngoặc đơn lồng ghép) trên toàn bộ bài giảng, bài tập và giao diện.

## Course 00: Foundations (`fnd-01` đến `fnd-08`)

- Tự động kiểm tra bằng `scripts/lint_vietnamese.py`: **0 vi phạm**.
- Chỉnh sửa biên tập theo ngữ cảnh:
  - Chuẩn hóa các cụm pha tiếng Anh chưa tự nhiên (ví dụ thay *"ở Course 01"* trong `fnd-06.md` bằng *"trong khóa Học máy"*).
  - Rà soát thống nhất thuật ngữ `đặc trưng`, `biến mục tiêu`, `hệ số chặn`, `giả định` theo `docs/content/TERMINOLOGY.md`.
  - Xác nhận toàn bộ công thức inline dùng `\mid` thay cho ký tự `|` thô và vượt qua kiểm tra `node scripts/validate_math.mjs`.

## Course 01: Machine Learning (`ml-01` đến `ml-26`)

- Tự động kiểm tra bằng `scripts/lint_vietnamese.py`: **0 vi phạm**.
- Chỉnh sửa biên tập theo ngữ cảnh:
  - Chuẩn hóa các từ dịch chưa tự nhiên hoặc mang tính khẩu ngữ (*"mục tiêu tối hậu"* -> *"mục tiêu cốt lõi"*, *"văng ngoại lệ"* -> *"ném ngoại lệ"*, *"gây lỗi crash"* -> *"gây lỗi dừng chương trình"*, *"chiều cao ($d$ quá lớn)"* -> *"số chiều lớn ($d$ quá lớn)"*, *"hiệu chuẩn chuẩn xác"* -> *"hiệu chuẩn chính xác"*).
  - Việt hóa các tiêu đề mục trong notebook `ml-18.ipynb`, `ml-24.ipynb` và sửa lỗi thiếu dấu trong `ml-14.svg`.
  - Xác nhận toàn bộ công thức inline tuân thủ KaTeX và không chứa em dash/en dash hoặc emoji.

## Course 02: Deep Learning (`dl-01` đến `dl-20`)

- Tự động kiểm tra bằng `scripts/lint_vietnamese.py`: **0 vi phạm**.
- Chỉnh sửa biên tập theo ngữ cảnh:
  - Việt hóa toàn bộ tiêu đề mục trong `dl-04.ipynb` theo chuẩn sentence-case tiếng Việt.
  - Sửa cụm từ lặp/chưa tự nhiên (*"cấu trúc kiến trúc"* -> *"thiết kế kiến trúc"* trong `dl-15.md`, *"Bài toán có checkpoint dài nhiều giờ"* -> *"Quá trình huấn luyện kéo dài nhiều giờ"* trong `dl-09.md`).
  - Chuẩn hóa toàn bộ ký tự toán học KaTeX (`\lvert z \rvert`, `\\rho`, `0` lỗi KaTeX).

## Course 03: Computer Vision (`cv-01` đến `cv-16`)

- Tự động kiểm tra bằng `scripts/lint_vietnamese.py`: **0 vi phạm**.
- Chỉnh sửa biên tập theo ngữ cảnh:
  - Sửa lỗi chính tả *"kiến sư"* -> *"kỹ sư"* (`cv-15.md`), cụm *"một số kiểu uint8"* -> *"kiểu số nguyên uint8"* (`cv-02.md`), và nhãn SVG *"Hàm mất mát và Đo"* -> *"Hàm mất mát và Chỉ số"* (`cv-14.svg`).
  - Thay các mốc thời gian phần cứng cứng nhắc (ví dụ `0.0006s`, `71.86 ms`, `4.30 giây`) bằng diễn đạt ổn định theo độ lớn tương đối.

## Course 04: Natural Language Processing (`nlp-01` đến `nlp-12`)

- Tự động kiểm tra bằng `scripts/lint_vietnamese.py`: **0 vi phạm**.
- Chỉnh sửa biên tập theo ngữ cảnh:
  - Thay cụm mang tính khẩu ngữ hoặc tiếp thị (*"ở rất nhiều điểm chạm"* -> *"ở rất nhiều bài toán quen thuộc"* trong `nlp-03.md`, *"trả về True tuyệt đối"* -> *"trả về True"* trong `nlp-02.md`).
  - Dịch các cụm tiếng Anh còn sót (*"3rd ed. draft"* -> *"bản nháp web ấn bản thứ 3"* trong `nlp-12.md`).
  - Khôi phục toàn vẹn định dạng Markdown và KaTeX trong `nlp-10.ipynb`.

## Cập nhật sau đợt kiểm toán độc lập lần 2

- Mở rộng `docs/content/TERMINOLOGY.md` thêm `Receptive field -> vùng cảm thụ`, `Segmentation -> phân vùng`, `Outlier -> điểm ngoại lai`, `Neuron -> neuron`, đồng thời rà soát thay thế thống nhất các biến thể `nơ-ron`, `mạng nơ-ron`, `phân đoạn` (theo nghĩa segmentation), `ngoại lệ` (theo nghĩa outlier) và `thặng dư` (theo nghĩa phần dư/residual) trên toàn bộ 5 môn.
- Việt hóa toàn bộ tiêu đề cell trong 82 Jupyter Notebook, loại bỏ các dòng comment/tiêu đề thừa như `(không dùng plt.show())` và bảo đảm mọi biểu đồ đều gọi `plt.show()` trước `plt.close()` để nhúng ảnh PNG trực tiếp vào file `.ipynb` tải về (81/82 notebook có ảnh biểu đồ nhúng).
- Thay thế các lựa chọn nhiễu mang tính hài hước/phi thực tế ở quiz `nlp-01`, `nlp-03`, `nlp-12`, chuẩn hóa wording ở `cv-09`, `dl-02/04/06/07/09`, `ml-assess-04/11/21`, sửa 1 lỗi ngoặc đơn nối tiếp ở `content/references/algorithms.json`.
- Xác nhận `.venv\Scripts\python.exe scripts/lint_vietnamese.py` đạt **0 vi phạm**.
