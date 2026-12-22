# Cải tổ khóa Xử lý ảnh

Ngày 22/12/2026, nhánh `xla/overhaul`. Tài liệu này ghi lại khóa học đã đổi những gì, mỗi bài được kiểm chứng ra sao, dữ liệu của người học cũ được chuyển thế nào, và những chỗ cần chủ dự án hoặc giảng viên xem lại.

## Tóm tắt

- Khóa học có 52 bài, trước đây 14 bài. Bài xếp theo thứ tự chương của giáo trình *Xử lý ảnh* (Lê Thanh Hà), mỗi bài ghi mục và trang sách.
- Hai cách học trên cùng một bộ bài: cốt lõi 31 bài, khoảng 5 giờ 19 phút; đầy đủ 52 bài, khoảng 10 giờ 25 phút.
- Mỗi chương từ 2 tới 7 kết thúc bằng một bài bài tập, đề tương tự đề sách nhưng số liệu khác.
- Phụ lục toán có ba bài đọc thêm: tích chập, Fourier, DCT. Phụ lục MATLAB có một bài đối chiếu với Python, NumPy và OpenCV.
- Phòng thí nghiệm ảnh ở `/#/lab`, 13 công cụ, xử lý ảnh ngay trên trình duyệt. Bài học có liên kết thẳng tới công cụ của nó.
- Mỗi bài có một script Python chạy thật. Mỗi đoạn kết quả trong bài được chép từ stdout của script, và mỗi hình tĩnh do script sinh ra.
- 84 điểm chênh lệch với giáo trình được phân thành năm loại trong `docs/sources/xla-index.md`. Trong bài, chúng nằm trong khung "Đối chiếu giáo trình" gập sẵn; không tự sửa sách.
- Dữ liệu của người đã học bản 14 bài được chuyển một lần khi mở trang, không mất ghi chú, dấu trang hay lịch sử làm bài.

## Cấu trúc

| Chương | Số bài | Cốt lõi | Bài bài tập | Công cụ mở sẵn ở /lab |
|---|---|---|---|---|
| 1. Giới thiệu | 1 | 1 | | |
| 2. Thu nhận và biểu diễn ảnh số | 6 | 3 | xla-01, BT 2.1-2.10 | Lấy mẫu |
| 3. Biến đổi ảnh đa cấp xám | 9 | 7 | xla-25, BT 3.1-3.10 | Lược đồ xám |
| 4. Tăng cường chất lượng ảnh | 10 | 6 | xla-32, BT 4.1-4.13 | Nhiễu và lọc |
| 5. Xử lý ảnh màu | 7 | 4 | xla-38, BT 5.1-5.9 | Kênh màu |
| 6. Trích rút đặc trưng của ảnh | 7 | 5 | xla-42, BT 6.1-6.6 | Cạnh |
| 7. Nén ảnh | 8 | 5 | xla-48, BT 7.1-7.10 | JPEG |
| Phụ lục | 4 | 0 | | |

Bảng đầy đủ từng bài với mục và trang sách nằm ở cuối `docs/sources/xla-index.md`. Bảng đó sinh từ `content/curriculum.json`; siêu dữ liệu của bài, gồm cả tập bài cốt lõi `CORE`, nằm trong `scripts/xla_curriculum/`.

Thời gian học ước lượng: bài ngắn nhất 6 phút, bài dài nhất 25 phút (các bài bài tập).

## Học cốt lõi và học đầy đủ

- Trang môn học có hai lựa chọn. "Cốt lõi" hiện trong mỗi chương các bài nên học trước, theo thứ tự sách; các bài còn lại nằm trong danh sách "Đọc sau, khi đã nắm các bài trên". "Đầy đủ" hiện mọi bài theo thứ tự sách và ghi bài nên bắt đầu của chương. Bài bài tập của chương luôn hiện riêng ở cuối chương, cạnh liên kết tới công cụ của phòng thí nghiệm.
- Cùng một bộ bài, không có bản rút gọn. Bài ngoài lộ trình cốt lõi ghi "Đọc sau, ngoài lộ trình cốt lõi" ở đầu bài; nút bài trước và bài sau đi theo lộ trình đang chọn. Lựa chọn lưu trong trình duyệt.
- Bài bài tập và bốn bài phụ lục nằm ngoài lộ trình cốt lõi, vì chúng luyện hoặc mở rộng các bài cốt lõi của chương.
- Trang ghi rõ: cách chia này là của trang web để học nhanh, không phải phạm vi thi; phạm vi thi hãy hỏi giảng viên. Không bài nào nói một câu hỏi sẽ có trong đề thi.

## Khuôn một bài

Mỗi bài đi theo thứ tự: một ảnh hoặc tình huống, vấn đề cần giải, giải thích đơn giản, hình minh họa, ví dụ tính tay trên số nhỏ, công thức, rồi phần tự kiểm tra.

- Phần tự kiểm tra là câu hỏi có gợi ý và lời giải gấp lại. Trong sáu bài bài tập, mỗi bài đánh số có gợi ý đặt trước lời giải.
- Phần chứng minh và toán sâu nằm trong khung "Đào sâu", gấp lại sẵn và ghi "Tùy chọn".
- Liên kết giữa các bài ghi bằng tên bài, không dùng "bài trước" hay "bài sau".
- Đợt rà soát cuối đọc lại cả 52 bài theo các dấu hiệu: mở bài dài, thuật ngữ dùng trước khi giải thích, công thức đứng trước hình và ví dụ, câu lặp, số công thức trong mạch chính. Đã sửa năm bài: xla-07 và xla-30 đưa hình lên trước công thức, xla-44 giải thích vì sao sự kiện hiếm mang nhiều thông tin trước khi đưa $\log_2(1/P)$, xla-14 nói ZRL là gì ngay chỗ nó xuất hiện lần đầu, xla-12 rút gọn mở bài.

## Hình và kết quả

- 571 hình tĩnh trong `public/images/xla/fig/`, khoảng 17 MB, sinh bằng `scripts/gen_xla_figures.py`, mỗi chương một nhóm (c1 tới c7, pa cho phụ lục). Phần lớn các nhóm nạp đúng module ví dụ của bài, nên hình khớp với con số script in ra.
- `scripts/audit_xla_figures.py` kiểm: mọi hình bài dùng đều có tệp và có chú thích; tham số ghi trong chú thích (D0, σ, γ, A) khớp với `figures.json`; mọi ảnh nguồn mà script nạp đều có dòng giấy phép. Lần chạy cuối: 537 hình được dùng, 40 tham số khớp, không lỗi. 35 hình sinh ra nhưng không bài nào dùng; trang không tải chúng.
- 47 lần một ảnh xuất hiện hai lần trong cùng bài, đều là ảnh gốc đặt cạnh một kết quả mới để so trên cùng ảnh vào. Các khối so sánh có kích thước khác nhau đều có lý do: ảnh vị trí cạnh vùng phóng to, ảnh cạnh đồ thị, hoặc ảnh hiệu nhỏ hơn một điểm.
- Ảnh nguồn là ảnh tự tạo bằng code hoặc ảnh mẫu của scikit-image, giấy phép ghi trong `public/images/xla/samples/LICENSES.md`. Không dùng hình của sách, không dùng ảnh do AI tạo để thay kết quả thuật toán.
- Hình bấm vào để phóng to. Trên điện thoại, ảnh phóng to rộng 94% màn hình trên nền gần đen; mỗi hàng của khối hình có tối đa hai hình. Lược đồ xám đặt dưới ảnh được tính ngay từ chính ảnh đó.
- Bài nặng nhất về ảnh là xla-36 (khoảng 1,4 MB), trung vị khoảng 240 KB mỗi bài; ảnh chỉ tải khi cuộn tới. Hình giữ định dạng PNG vì bài trích giá trị điểm ảnh chính xác.
- 18 loại hình tương tác được nhúng vào bài, tổng cộng 33 lần. Mọi con số hình tương tác hiển thị được kiểm trong unit test với kết quả tính bằng numpy, scipy và chính các module ví dụ.

## Kết quả trên điện thoại

- Khối kết quả giữ nguyên hàng và cột: dòng có cột căn bằng nhiều dấu cách, dòng mở đầu bằng `[` và dòng có từ năm số liền nhau trở lên không xuống dòng (`isFixedOutputLine` trong `MarkdownView.tsx`). Khối đó cuộn ngang bên trong, có vệt mờ ở mép phía còn nội dung, và nhận được tiêu điểm bàn phím. Câu văn thường vẫn xuống dòng.
- Bảng, công thức dài và ma trận dùng cùng cách cuộn trong khối.
- Đã kiểm cả 52 bài ở 320, 390 và 430 điểm ảnh: không dòng cố định nào bị gãy, trang không cuộn ngang, chữ nhỏ nhất 12,48 px.

## Đối chiếu giáo trình

- 84 điểm trong `docs/sources/xla-index.md` mang một trong năm nhãn: In (36 điểm), Tính (15), Quy ước (18), Thư viện (2), Chưa đủ căn cứ (13). Bảng tóm tắt đứng đầu mục đó. Điểm chưa chắc ghi "cần giảng viên xác nhận".
- Trong bài, 80 khung "Đối chiếu giáo trình" ở 45 bài mặc định gập lại và ghi trang sách đầu tiên được nhắc, ví dụ "Đối chiếu giáo trình, tr.79". Người học đọc mạch chính trước, mở khung khi cần. Một số câu quá dứt khoát đã viết lại trung tính.
- Không điểm nào được kiểm bằng MATLAB. Quy tắc của MATLAB trong bài lấy từ tài liệu của MathWorks; bài xla-52 nói rõ điều này.

## Phòng thí nghiệm ảnh

- Chọn một trong chín ảnh mẫu hoặc mở một ảnh trên máy. Ảnh được giải mã và xử lý ngay trên trình duyệt, không gửi lên máy chủ nào. Bài kiểm thử Playwright xác nhận trang không phát yêu cầu nào khác GET.
- 13 công cụ: lấy mẫu, lượng tử hóa, âm tính, gamma, tương phản, lược đồ xám, nhiễu và lọc, tích chập, tách ngưỡng, hình thái, cạnh, kênh màu, JPEG. Mỗi công cụ có ảnh vào, ảnh ra, tham số mặc định hợp lý, dòng "Thử" gợi ý nên đổi gì, đoạn giải thích cách đọc các con số, và nút "Đặt lại tham số" (trừ âm tính và lược đồ xám, vốn không có tham số). Công cụ kênh màu gợi ý đổi sang ảnh màu khi ảnh đang chọn là ảnh xám. Lượng tử hóa, gamma, tương phản và lược đồ xám hiện thêm lược đồ xám của ảnh vào và ảnh ra; tách ngưỡng hiện lược đồ ảnh vào với vạch ngưỡng.
- Bài học ghi "Thử công cụ ..." ở đầu bài và mở thẳng công cụ đó, ví dụ bài "Ảnh âm tính và luật số mũ" mở công cụ Gamma. Danh sách bài của từng công cụ nằm trong `src/features/lab/labTools.ts`.
- Đã thử cả 13 công cụ: đổi một tham số thì kết quả đổi, bấm đặt lại thì về đúng kết quả ban đầu, không lỗi console, không cuộn ngang ở 390 và 1440 điểm ảnh.
- Phần toán dùng lại các hàm đã kiểm thử của hình tương tác (`src/sims/math/image.ts`, `xla.ts`).

## Dữ liệu người học

Mã bài và mã câu hỏi không đổi, nhưng mười bốn mã cũ xla-01 tới xla-14 nay mang bài khác hoặc bài đã mở rộng. Ví dụ xla-01 trước là "Ảnh số, lấy mẫu và lượng tử hóa", nay là "Bài tập chương 2". Vì vậy lần đầu mở trang, cơ sở dữ liệu trong trình duyệt được nâng lên phiên bản 4 và chuyển dữ liệu một lần (`src/storage/legacyXla.ts`):

- Bảng `LEGACY_XLA` ghi, cho từng bài cũ, bài mới nào thật sự dạy cùng nội dung. Đánh dấu hoàn thành chỉ được chép sang những bài đó, kèm ghi chú "Đã học ở bản trước"; không bài nào bị hạ trạng thái. Ví dụ bài cũ xla-01 ứng với xla-18, 19, 20; bài cũ xla-04 ứng với chính xla-04 và xla-21.
- Riêng xla-01, nội dung cũ không còn ở mã đó, nên trạng thái hoàn thành của nó không giữ lại. Nếu người học đã làm câu hỏi của bài, điểm và lịch ôn câu sai vẫn giữ, vì các câu hỏi đó vẫn thuộc xla-01.
- Ghi chú của bài đã chuyển hoặc tách được giữ nguyên chữ, gắn vào bài mới tương ứng và hiện chỉ đọc với dòng "Ghi chú bạn viết cho bài cũ «…»", cùng nút chép vào ghi chú mới và nút xóa có hỏi lại. Trang Ôn tập cũng ghi dòng đó dưới tên bài. Dấu trang của xla-01 chuyển sang xla-18; bài đọc dở cuối cùng cũng vậy.
- Mọi bản ghi bị đổi đều được lưu nguyên bản trong bảng `legacyArchive`, có trong tệp sao lưu. Tệp sao lưu cũ khi nhập vào cũng được chuyển theo cùng quy tắc.
- Câu hỏi cũ không còn khớp nội dung của mã bài đó được gắn `reviewOf`, hiện "ôn lại bài …" kèm liên kết tới bài mới dạy nội dung ấy (19 câu ở xla-02, 03, 04, 05, 10, 11).
- Kiểm thử: 13 unit test cho hàm chuyển dữ liệu, gồm chạy lại ba lần không đổi gì, nâng cấp Dexie từ phiên bản 3 lên 4 rồi mở lại, và nhập cùng một tệp sao lưu hai lần không nhân đôi. Một kiểm thử Playwright tạo cơ sở dữ liệu phiên bản 3 như của người học cũ, mở trang và kiểm kết quả trên giao diện, kể cả sau khi tải lại.

## Cách kiểm tra

Mỗi bài qua các bước sau trước khi commit:

1. `scripts/verify_examples.py --lesson <id>` chạy script ví dụ và ghi lại stdout.
2. `scripts/validate_content.py` kiểm từng khối `output` có trong stdout, khối `sim`, `figure`, `matrix`, liên kết giữa các bài.
3. `scripts/lint_vietnamese.py` và `scripts/validate_math.mjs` kiểm văn phong và công thức.
4. Chụp màn hình ở 390 và 1440 điểm ảnh, kiểm tra không cuộn ngang và không có dấu câu bị rơi một mình xuống dòng.
5. Đối chiếu số trang, ký hiệu và ví dụ với ảnh trang sách. Ma trận của sách chỉ được tính lại trong thư mục nháp, không đưa vào kho.

Lần chạy cuối ngày 22/12/2026 trên cả kho: 162/162 script ví dụ, 109/109 notebook, Vitest 127/127, pytest 19/19, Playwright 7/7 (phòng thí nghiệm ảnh, chuyển dữ liệu người học, lộ trình học, mọi đường dẫn bài học), ESLint và TypeScript không lỗi, kiểm văn phong và công thức đạt, `audit_xla_figures.py` đạt, kiểm vệ sinh Git đạt, build production thành công. Cả 52 bài được kiểm ở 320, 390, 430 và 1440 điểm ảnh: không trang nào cuộn ngang, không lỗi console, không ảnh hỏng. Các khóa LLM, Agent và Agent Harness không đổi hiển thị.

Chuyển dữ liệu còn được thử trên dữ liệu thật: bản build của `main` chạy trong một hồ sơ trình duyệt riêng, người dùng giả lập đánh dấu đã học xla-01, xla-04, xla-10, viết ghi chú cho xla-01 và xla-10, lưu dấu trang xla-01. Mở bản mới trên cùng địa chỉ và hồ sơ đó: cơ sở dữ liệu lên phiên bản 4, xla-18, 19, 20, 21, 33, 34, 35 được đánh dấu "Đã học ở bản trước", xla-01 mới không bị đánh dấu, hai ghi chú giữ nguyên chữ, dấu trang chuyển sang xla-18, bốn bản ghi gốc nằm trong `legacyArchive`; tải lại trang không nhân đôi gì.

Đã rà diff so với `main`: không có tệp PDF hay thư mục `sources/`, không có địa chỉ email, đường dẫn máy cá nhân hay khóa bí mật. So chuỗi 12 từ liên tiếp giữa bài học và văn bản giáo trình chỉ trùng ở dãy số (đệm 0 trong ma trận, bảng lượng tử chuẩn của JPEG, cửa sổ Gaussian 5 × 5), không trùng câu văn.

## Việc cần chủ dự án hoặc giảng viên xem

- Đọc thử bản preview, nhất là bốn bài đầu và sáu bài bài tập.
- 13 điểm nhãn "Chưa đủ căn cứ" và 15 điểm nhãn "Tính" trong `docs/sources/xla-index.md`. Những chỗ công thức in khác cách thông dụng (ví dụ cân bằng lược đồ xám nhân với $L$ hay $L - 1$ ở tr.79) nên hỏi giảng viên dùng cách nào khi làm bài thi.
- Tập bài cốt lõi là đề xuất của trang web dựa trên mạch của sách, chưa có căn cứ từ giảng viên hay đề thi.
- Bài xla-52 ghi rằng mặc định của `imfilter` theo tài liệu MathWorks khác cách sách mô tả. Chưa chạy được MATLAB thật để đối chiếu.
- Các ý nằm ngoài sách, như tán xạ Rayleigh hay cách gọi ba loại nón là S, M, L, được ghi rõ trong bài là ngoài sách. Riêng bằng sáng chế bộ lọc Bayer có nguồn `bayer-patent` trong `docs/research/SOURCE_REGISTRY.md`; các ý vật lý phổ thông còn lại chưa có dòng nguồn riêng.
- Bốn bài "Chuyên sâu" của học phần Computer Vision vẫn trùng chủ đề với khóa này, như `docs/audit/V2_AUDIT.md` đã ghi. Đợt này chưa gộp.
