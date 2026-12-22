# Cải tổ khóa Xử lý ảnh

Ngày 22/12/2026, nhánh `xla/overhaul`. Chưa merge vào `main`, chưa đưa lên GitHub Pages. Tài liệu này ghi lại khóa học đã đổi những gì, mỗi bài được kiểm chứng ra sao, và những chỗ cần chủ dự án hoặc giảng viên xem lại.

## Tóm tắt

- Khóa học có 52 bài, trước đây 14 bài. Bài xếp theo thứ tự chương của giáo trình *Xử lý ảnh* (Lê Thanh Hà), mỗi bài ghi mục và trang sách.
- Mỗi chương từ 2 tới 7 kết thúc bằng một bài bài tập, đề tương tự đề sách nhưng số liệu khác.
- Phụ lục toán có ba bài đọc thêm: tích chập, Fourier, DCT. Phụ lục MATLAB có một bài đối chiếu với Python, NumPy và OpenCV.
- Phòng thí nghiệm ảnh mới ở `/#/lab`, xử lý ảnh ngay trên trình duyệt.
- Mỗi bài có một script Python chạy thật. Mỗi đoạn kết quả trong bài được chép từ stdout của script, và mỗi hình tĩnh do script sinh ra.
- 84 chỗ sách in sai, thiếu hoặc tự mâu thuẫn được ghi riêng trong `docs/sources/xla-index.md`. Bài nói rõ chỗ đó trong khung "Đối chiếu giáo trình" và khuyên hỏi giảng viên; không tự sửa sách.

## Cấu trúc

| Chương | Số bài | Bài bài tập | Công cụ mở sẵn ở /lab |
|---|---|---|---|
| 1. Giới thiệu | 1 | | |
| 2. Thu nhận và biểu diễn ảnh số | 6 | xla-01, BT 2.1-2.10 | Lấy mẫu |
| 3. Biến đổi ảnh đa cấp xám | 9 | xla-25, BT 3.1-3.10 | Lược đồ xám |
| 4. Tăng cường chất lượng ảnh | 10 | xla-32, BT 4.1-4.13 | Nhiễu và lọc |
| 5. Xử lý ảnh màu | 7 | xla-38, BT 5.1-5.9 | Kênh màu |
| 6. Trích rút đặc trưng của ảnh | 7 | xla-42, BT 6.1-6.6 | Cạnh |
| 7. Nén ảnh | 8 | xla-48, BT 7.1-7.10 | JPEG |
| Phụ lục | 4 | | |

Bảng đầy đủ từng bài với mục và trang sách nằm ở cuối `docs/sources/xla-index.md`. Bảng đó sinh từ `content/curriculum.json`; siêu dữ liệu của bài nằm trong `scripts/xla_curriculum/`.

Tổng thời gian học ước lượng là 624 phút. Bài ngắn nhất 6 phút, bài dài nhất 25 phút (các bài bài tập).

## Khuôn một bài

Mỗi bài đi theo thứ tự brief yêu cầu: một ảnh hoặc tình huống, vấn đề cần giải, giải thích đơn giản, hình minh họa, công thức, ví dụ tính tay trên số nhỏ, rồi phần tự kiểm tra.

- Phần tự kiểm tra là câu hỏi có gợi ý và lời giải gấp lại. Trong sáu bài bài tập, mỗi bài đánh số có gợi ý đặt trước lời giải. Mục "Câu hỏi vấn đáp" chỉ có câu trả lời ngắn gấp lại.
- Không bài nào nói một câu hỏi sẽ có trong đề thi.
- Phần đọc thêm và chứng minh nằm trong khung "Đào sâu", gấp lại sẵn.
- Liên kết giữa các bài ghi bằng tên bài, không dùng "bài trước" hay "bài sau".

## Hình và kết quả

- 571 hình tĩnh trong `public/images/xla/fig/`, khoảng 17 MB, sinh bằng `scripts/gen_xla_figures.py`, mỗi chương một nhóm (c1 tới c7, pa cho phụ lục). Phần lớn các nhóm nạp đúng module ví dụ của bài, nên hình khớp với con số script in ra.
- Ảnh nguồn là ảnh tự tạo bằng code hoặc ảnh mẫu của scikit-image, giấy phép ghi trong `public/images/xla/samples/LICENSES.md`. Không dùng hình của sách, không dùng ảnh do AI tạo để thay kết quả thuật toán.
- 18 loại hình tương tác được nhúng vào bài, tổng cộng 33 lần. Mọi con số hình tương tác hiển thị được kiểm trong unit test với kết quả tính bằng numpy, scipy và chính các module ví dụ.
- Hình bấm vào để phóng to. Nhiều hình đặt cạnh nhau trên máy tính; trên điện thoại mỗi hàng tối đa hai hình. Mọi bài đã chụp ở bề rộng 390 và 1440 điểm ảnh, không trang nào phải cuộn ngang.

## Phòng thí nghiệm ảnh

- Chọn một trong chín ảnh mẫu hoặc mở một ảnh trên máy. Ảnh được giải mã và xử lý ngay trên trình duyệt, không gửi lên máy chủ nào. Bài kiểm thử Playwright xác nhận trang không phát yêu cầu nào khác GET.
- Ảnh lớn được thu nhỏ để cạnh dài nhất tối đa 256 điểm, cắt về bội của 8 cho JPEG. Mỗi phép xử lý chạy dưới 100 ms trên máy thử.
- Có 13 công cụ: lấy mẫu, lượng tử hóa, âm tính, gamma, tương phản, lược đồ xám, nhiễu và lọc, tích chập, tách ngưỡng, hình thái, cạnh, kênh màu, JPEG. Công cụ tích chập đặt tương quan cạnh tích chập trên cùng một cửa sổ và đếm số điểm khác nhau. Mục "Tích chập từng bước" hiện chín tích của một vùng 3 × 3 trước khi cộng, và cửa sổ đã xoay 180° khi chọn tích chập.
- Phần toán dùng lại các hàm đã kiểm thử của hình tương tác (`src/sims/math/image.ts`, `xla.ts`), nên không cần dữ liệu đối chiếu mới.

## Dữ liệu người học

- Không mã bài nào bị xóa hay đổi. Mã câu hỏi cũ của mọi tệp `exercises/image-processing/xla-01.json` tới `xla-14.json` vẫn đứng đầu tệp theo đúng thứ tự (đã so với `main`). Một số câu được sửa chữ cho đúng hơn hoặc thêm câu mới ở cuối. Bốn tệp câu hỏi mới: xla-43 tới xla-46.
- Mười bốn mã cũ được đặt lại vào bài mà câu hỏi của chúng thuộc về, nên tên và nội dung đã khác. Ví dụ xla-01 trước là "Ảnh số, lấy mẫu và lượng tử hóa", nay là "Bài tập chương 2". Người đã học bài cũ sẽ thấy bài mới mang mã đó được đánh dấu hoàn thành, và ghi chú cũ vẫn gắn vào nó. Vị trí đọc dở trỏ tới một mục không còn thì trang chỉ bỏ qua lời nhắc đọc tiếp.
- Các bài mới không có tệp câu hỏi; phần tự kiểm tra của chúng không lưu điểm.

## Cách kiểm tra

Mỗi bài qua các bước sau trước khi commit:

1. `scripts/verify_examples.py --lesson <id>` chạy script ví dụ và ghi lại stdout.
2. `scripts/validate_content.py` kiểm từng khối `output` có trong stdout, khối `sim`, `figure`, `matrix`, liên kết giữa các bài.
3. `scripts/lint_vietnamese.py` và `scripts/validate_math.mjs` kiểm văn phong và công thức.
4. Chụp màn hình ở 390 và 1440 điểm ảnh, kiểm tra không cuộn ngang và không có dấu câu bị rơi một mình xuống dòng.
5. Đối chiếu số trang, ký hiệu và ví dụ với ảnh trang sách. Ma trận của sách chỉ được tính lại trong thư mục nháp, không đưa vào kho.

Lần chạy cuối ngày 22/12/2026 trên cả kho: 162/162 script ví dụ, Vitest 111/111, pytest 19/19, Playwright 4/4 (gồm phòng thí nghiệm ảnh và mọi đường dẫn bài học), ESLint và TypeScript không lỗi, build production thành công. Cả 52 bài và trang `/lab` được chụp ở 390 và 1440 điểm ảnh: không trang nào cuộn ngang, không lỗi console, không ảnh hỏng.

## Việc cần chủ dự án hoặc giảng viên xem

- Đọc thử bản preview, nhất là bốn bài đầu và sáu bài bài tập.
- Các mục 1 tới 84 trong phần "Điểm cần lưu ý khi soạn bài" của `docs/sources/xla-index.md`. Những mục về công thức in sai (ví dụ dấu của độ tương phản ở tr.36, các cửa sổ $S_5$ tới $S_7$ ở tr.185) nên hỏi giảng viên dùng cách nào khi làm bài thi.
- Bài xla-52 ghi rằng mặc định của `imfilter` theo tài liệu MathWorks khác cách sách mô tả. Chưa chạy được MATLAB thật để đối chiếu.
- Các ý nằm ngoài sách, như tán xạ Rayleigh hay cách gọi ba loại nón là S, M, L, được ghi rõ trong bài là ngoài sách. Riêng bằng sáng chế bộ lọc Bayer có nguồn `bayer-patent` trong `docs/research/SOURCE_REGISTRY.md`; các ý vật lý phổ thông còn lại chưa có dòng nguồn riêng.
- Khoảng 400 dòng kết quả trong các bài viết trước đợt này dài hơn 40 ký tự. Trên điện thoại chúng xuống dòng với thụt lề treo, vẫn đọc được nhưng cột thẳng hàng bị gãy. Các bài viết sau giữ dòng ngắn; bài cũ có thể rút gọn dần bằng cách sửa lệnh in trong script ví dụ.
- Bốn bài "Chuyên sâu" của học phần Computer Vision vẫn trùng chủ đề với khóa này, như `docs/audit/V2_AUDIT.md` đã ghi. Đợt này chưa gộp.
