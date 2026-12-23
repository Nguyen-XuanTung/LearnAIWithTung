# Bàn giao đợt V3: bài giảng nhìn hình trước

Tệp này tóm tắt đợt V3 để chủ dự án nghiệm thu. Chi tiết từng bài (hiện trạng trước, việc đã làm, hình, giới hạn) nằm trong `docs/audit/V3_CURRICULUM_REVIEW.md`, sinh từ `docs/audit/v3_status.json` bằng `scripts/v3_review.py`. Khuôn bài nằm trong `docs/content/LESSON_STYLE_V3.md`.

## Tóm tắt

- Nhánh `feature/visual-learning-v3`, tách từ bản đã phát hành `a3cfabf` (đang chạy trên GitHub Pages). Chưa gộp vào `main`, chưa triển khai.
- 231 bài được rà: 179 bài viết lại theo khuôn V3, 52 bài Xử lý ảnh giữ nguyên theo yêu cầu, không còn bài nào chưa xử lý.
- Mỗi bài viết lại mở bằng một tình huống và một hình tính từ ví dụ đã chạy, có tính tay, công thức sau ví dụ, tự kiểm tra với lời giải gập, phần đào sâu gập và nguồn.
- 298 hình vẽ bằng chương trình trong 15 nhóm (`scripts/figlib/`), tổng 5,7 MB. Chạy lại cho đúng từng byte; mỗi hình có dòng trong `public/images/fig/figures.json` ghi con số nó thể hiện, và mọi hình đều được một bài dùng.

## Số bài theo môn

| Môn | Số bài | Đã sửa | Giữ nguyên |
|---|---|---|---|
| AI căn bản | 8 | 8 | 0 |
| Python thực dụng | 4 | 4 | 0 |
| Data Science | 8 | 8 | 0 |
| ML cơ bản | 14 | 14 | 0 |
| Đánh giá mô hình | 3 | 3 | 0 |
| ML nâng cao | 5 | 5 | 0 |
| Unsupervised | 5 | 5 | 0 |
| Time Series & FinML | 4 | 4 | 0 |
| Xử lý ảnh | 52 | 0 | 52 |
| Deep Learning | 20 | 20 | 0 |
| Computer Vision | 17 | 17 | 0 |
| NLP | 12 | 12 | 0 |
| GenAI & LLM | 6 | 6 | 0 |
| LLM | 15 | 15 | 0 |
| Ứng dụng LLM | 15 | 15 | 0 |
| AI Agent | 11 | 11 | 0 |
| Agent Harness | 21 | 21 | 0 |
| Kaggle & Applied ML | 4 | 4 | 0 |
| MLOps & Deploy | 4 | 4 | 0 |
| Đọc & tái lập Paper | 3 | 3 | 0 |
| Tổng | 231 | 179 | 52 |

## Trước và sau

Ảnh chụp ở 390 điểm ảnh, "trước" từ trang đang phát hành, "sau" từ bản preview của nhánh. Ảnh nằm trong `.ai-local/handover/` trên máy làm việc, không đưa vào kho.

- ops-04, giám sát drift. Trước: trang dài 17.107 điểm ảnh, mở bằng một đoạn văn dài, viết "Batch 1 hoàn toàn bình thường" trong khi bảng in WARN cho ba trong bốn cảm biến. Sau: 8.356 điểm ảnh, mở bằng hình PSI do nhiễu lấy mẫu, cho thấy ở lô 150 bản ghi nhiễu vượt ngưỡng 0,10 trong 35 đến 39% số lần chia.
- pap-03, tái lập paper. Trước: 18.025 điểm ảnh, kết luận bản tái lập thắng LogReg từ một split, một seed và đúng 80 epoch. Sau: 8.049 điểm ảnh, hình theo epoch và theo seed, và 5-fold CV cho thấy lợi thế biến mất (LogReg 0,8399, bản tái lập 0,8283).
- ml-26, phát hiện gian lận. Trước: 19.464 điểm ảnh. Sau: 8.287 điểm ảnh, mở bằng chi phí theo ngưỡng của LightGBM, tính tay ngưỡng 10/210.

## Lỗi tìm thấy trong ví dụ và đã sửa

Viết lại bài buộc phải đọc lại từng file ví dụ. Các lỗi thật đã sửa trong file ví dụ, có kiểm tra mới để không tái phát; danh sách đầy đủ theo từng bài nằm trong cột "Đã làm" của bản rà soát. Vài ví dụ:

- ops-01: JSON `null` thành `None`, `SimpleImputer` chỉ điền `np.nan`, nên quận bị thiếu đi thẳng qua pipeline như một quận lạ (5,248 tỷ thay vì 4,097 tỷ). Bộ kiểm tra cũ vẫn qua vì chỉ đòi một số hữu hạn.
- ops-02: schema nhận mọi chuỗi `payment_method`, nên "E-Wallet" viết sai hoa thường vẫn được chấm điểm từ một hàng one-hot toàn số 0. Nay trả 422.
- ops-03: mẫu MLflow ghi số gõ tay không khớp lần chạy nào và dùng tham số `artifact_path` đã bị thay.
- kag-03: file nộp dùng mô hình khác với mô hình bài kết luận.
- pap-02 in thời gian chạy ngay trong bảng ablation, câu hỏi cũ của ops-01 trích thời gian của một lần chạy cũ; thời gian đổi theo máy, và lời bài cũ trích những con số không lần chạy nào cho ra.
- Tám bài để chữ có dấu ngoài bảng Latin-1 trong `\text{}` của công thức, nơi KaTeX không có nét chữ và trình duyệt phải mượn phông khác; nay chữ nằm ngoài công thức, cả kho không còn chỗ nào.

## Kiểm tra

Lần chạy cuối ngày 23/12/2026 trên cả kho, máy Windows:

- `verify_examples.py`: 163/163 file ví dụ chạy đạt.
- `verify_notebooks.py`: 109/109 notebook. Notebook ml-20 hết giờ một lần (60 giây một ô) khi chạy cùng lúc với việc khác, chạy riêng đạt trong 14 giây.
- pytest 19/19, Vitest 145/145, Playwright 9/9 (phòng thí nghiệm ảnh không gửi yêu cầu nào ngoài GET, chuyển dữ liệu người học của khóa 14 bài cũ, hai lộ trình Xử lý ảnh, trang chủ và ghim môn, playground, mọi đường dẫn bài học không lỗi trang và không ảnh hỏng).
- TypeScript và ESLint không lỗi; `validate_content.py` đạt cho 231 bài và 568 câu hỏi; kiểm văn phong và công thức đạt; `check_git_hygiene.py` sạch.
- 298 hình: đủ tệp, đủ dòng trong `figures.json`, mọi hình đều được dùng; chạy lại cho đúng từng byte.
- CI "Full Academic Verification" trên Linux, lần 51233913782 ở commit `5c1f3fb`: đạt. Mọi dòng trong khối `output` của 11 bài viết lại ở chặng cuối đều có trong stdout Linux; các dòng khác nhau giữa hai máy (XGBoost, thời gian chạy, mã băm, kích thước tệp) đều nằm ngoài khối `output`.
- Build production đạt. Gói chính 554 kB (157 kB nén gzip); chỉ mục tìm kiếm 628 kB tải khi mở ô tìm kiếm. Hình tải theo từng bài, khung ảnh giữ sẵn kích thước nên trang không nhảy.
- Mỗi bài viết lại được chụp và kiểm ở 390 điểm ảnh: không cuộn ngang. Trang môn kiểm thêm ở 1440 điểm ảnh.
- Kiểm nhanh khả năng tiếp cận bằng Playwright trên 12 trang (trang chủ, trang môn, tám bài, playground, phòng thí nghiệm ảnh): mỗi trang một h1, không ảnh thiếu chữ thay thế, không nút hay liên kết thiếu tên, không nhảy cấp tiêu đề, không trùng id. Chưa đo độ tương phản màu bằng công cụ.

## Xem bản preview

```text
git checkout feature/visual-learning-v3
npm ci
npm run build
npm run preview
```

Mở `http://localhost:5701/`. Chưa có bản preview công khai, vì triển khai GitHub Pages chỉ làm sau khi nghiệm thu.

## Xử lý ảnh và dữ liệu người học

- 52 bài Xử lý ảnh giữ nguyên nội dung. Sáu bài có sửa nhỏ: liên kết hiển thị tên cũ của bài được nối (xla-38, xla-49, do `validate_content.py` nay bắt liên kết sai tên), và các dòng in mà mọi máy đều tái lập được ở xla-14, xla-43, xla-44, xla-52 (commit `114b317`, ví dụ xla-52 in "nhỏ hơn 1e-9: True" thay cho một sai số làm tròn); một câu trắc nghiệm của xla-14 đổi chữ theo.
- Không đổi `src/storage`: Dexie vẫn phiên bản 4, chuyển dữ liệu cũ của Xử lý ảnh giữ nguyên, kiểm thử `legacy-xla-migration.test.ts` và `migration.spec.ts` vẫn chạy.
- Không đổi ID bài hay ID câu hỏi nào. Câu hỏi cũ của các bài viết lại vẫn còn, gập ở cuối bài; vài câu được sửa chữ khi trích số không còn đúng (ví dụ ops-01-q2 bỏ thời gian chạy cũ).

## Giới hạn còn lại

- Nguồn gốc các tệp dữ liệu mẫu (`telecom_churn.csv`, `housing_prices.csv`, `retail_sales_daily.csv`, `sensor_telemetry.csv`) chưa được ghi; bài gọi chúng là tập mẫu minh họa.
- Một số con số đổi theo nền tảng (XGBoost, vài lần huấn luyện mạng, chữ số cuối của statsmodels) được giữ ngoài khối `output`; stdout Linux làm bằng chứng nằm trong `docs/audit/platform_runs/`.
- Thời gian học (`estimatedMinutes`) trên trang môn chưa tính lại sau khi bài ngắn đi; trang bài hiện thời gian đọc tính từ chữ.
- Phòng thực hành cũ (`/playground`) vẫn dùng dấu chấm thập phân ở vài chỗ; công thức của tfidf-explorer khác cách bài NLP trình bày.
- Notebook dựa vào gói có sẵn trên Colab; OpenCV chưa được ghim phiên bản.
- Lịch sử Git của `main` còn đường dẫn máy cá nhân ở các commit cũ; diff của nhánh này đã sạch (`check_git_hygiene.py`).
- Build báo một chunk lớn hơn 500 KB.

## Việc cần chủ dự án quyết định

- Đọc thử bản preview và nghiệm thu trước khi gộp vào `main` và triển khai.
- Có tính lại `estimatedMinutes` cho các bài đã ngắn đi không.
- Có ghi nguồn hoặc thay các tệp dữ liệu mẫu bằng dữ liệu có giấy phép rõ không.
- VNPT AI Hackathon 2026 đã công bố chủ đề và hai bảng thi qua bài đăng của hai trường đại học (15 và 19/12/2026); tới ngày viết chưa có thể lệ, vòng thi hay cách chấm. Bài hns-21 nói rõ điều này.
