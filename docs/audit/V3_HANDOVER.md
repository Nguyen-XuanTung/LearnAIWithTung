# Bàn giao đợt V3: bài giảng nhìn hình trước

Tệp này tóm tắt đợt V3 để chủ dự án nghiệm thu. Chi tiết từng bài (hiện trạng trước, việc đã làm, hình, giới hạn) nằm trong `docs/audit/V3_CURRICULUM_REVIEW.md`, sinh từ `docs/audit/v3_status.json` bằng `scripts/v3_review.py`. Khuôn bài nằm trong `docs/content/LESSON_STYLE_V3.md`.

## Tóm tắt

- Nhánh `feature/visual-learning-v3`, tách từ bản đã phát hành `a3cfabf`. Sau khi nghiệm thu, chủ dự án yêu cầu một vòng hoàn thiện cuối (mục dưới) rồi cho phép gộp vào `main` và triển khai khi CI đạt.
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

## Vòng hoàn thiện cuối (23/12/2026)

Theo yêu cầu sau nghiệm thu: không viết lại thêm bài, không thêm bài, không làm lại giao diện.

- **Thời gian học.** `estimatedMinutes` của 179 bài ngoài Xử lý ảnh nay chỉ tính phần học bắt buộc (`scripts/set_minutes.py`): chữ, chú thích và sơ đồ chữ theo 200 âm tiết một phút, cộng 0,25 phút cho mỗi hình, ma trận hay công thức hiển thị và 1 phút cho mỗi mô phỏng; không tính code, output, lời giải và phần đào sâu đang gập. Tổng 179 bài từ 1.859 xuống 922 phút, trung vị từ 12 xuống 5 phút, mỗi bài từ 3 đến 9 phút. Trang chủ, trang môn và trang bài hiện cùng một số; `validate_content.py` báo lỗi khi số cũ. Không bài nào bị cắt chữ để đạt một con số. Xử lý ảnh giữ cách tính riêng của `apply_xla.py`.
- **Dữ liệu mẫu.** Tám tệp CSV có từ commit `9d66853`, không kèm script sinh hay nguồn. Không xác minh được nguồn, nên bảy tệp số được thay bằng dữ liệu tổng hợp sinh từ `scripts/gen_datasets.py`, mỗi tệp một seed; `product_reviews_vi.csv` được dựng lại đúng từng byte. Cách sinh, seed và lịch sử ghi trong `datasets/README.md`; giấy phép MIT cùng mã nguồn; `tests/python/test_datasets.py` kiểm sinh lại đúng từng byte. Script giữ tên cột, số dòng, ô trống và quy ước của bản cũ (`return_pct` của tệp cổ phiếu là lợi suất log), và thêm GARCH(1,1) trong từng trạng thái của tệp cổ phiếu để biến động tụ cụm như bài ts-03 dạy.
- **Kiểm lại sau khi thay dữ liệu.** 50 file ví dụ chạy lại; khối output và lời của 50 bài; 51 câu trắc nghiệm và 114 bài tập (đầu bài, đáp án mẫu, lời giải); 85 hình trong tám nhóm; notebook của 50 bài và 5 dự án; lời dẫn của 14 bài trong `curriculum.json`. Mọi câu hỏi dạng đoán output được chạy thử và in đúng đáp án đã đánh dấu. Khi số mới đổi kết luận, lời bài viết theo số mới; không chọn seed cho khớp lời cũ. Ví dụ: ts-04 nói rõ quy tắc giao dịch có lãi một phần vì cách sinh dữ liệu; uns-03 nói BIC còn giảm tới biên lưới (K = 7) trên một tập vốn không chia nhóm; dự án proj-02 nay ghi LogReg thắng LightGBM; mla-02 ghi không cách kết hợp nào vượt LogReg.
- **Giao diện.** Nút Mục lục nằm trên thanh đầu trang, không còn phần tử nổi đè lên chữ, hình, chú thích hay công thức (`tests/e2e/reader-mobile.spec.ts`). Trang chủ giữ bố cục, thêm một hàng nhảy tới năm nhóm môn trên điện thoại và máy tính bảng. Độ tương phản đo bằng axe-core (wcag2a, wcag2aa, wcag21aa) trên 16 trang, nền sáng và tối, 390 và 1440 điểm ảnh: không vi phạm (`tests/e2e/a11y.spec.ts`).
- **Nhất quán.** tfidf-explorer dùng đúng công thức của bài NLP (đếm thô, idf làm mượt, chuẩn hóa L2 như `TfidfVectorizer`, có kiểm thử so với scikit-learn). Dấu phẩy thập phân trong phòng thực hành, mô phỏng, công thức, thuật ngữ, câu hỏi và trang dự án; code giữ nguyên. hns-02 nói ngay đầu bài rằng đây là mô phỏng có kịch bản; hns-06, hns-17, llm-09, agt-06 bỏ các câu khái quát từ một ví dụ nhỏ. `opencv-python-headless` ghim 5.1.0.95, notebook dùng OpenCV in phiên bản đang chạy cạnh bản đã kiểm. Phần Hackathon 2026 giữ đúng các dữ kiện đã xác minh.
- **Build.** Cảnh báo chunk trên 500 kB được đo bằng tải lạnh có giới hạn mạng: tách KaTeX và markdown khỏi `react/jsx-runtime` làm trang chủ từ 2,9 xuống 2,1 giây vì trang không có bài học không còn tải 435 kB đó. Ngưỡng cảnh báo đặt 700 kB vì chỉ còn chỉ mục tìm kiếm (630 kB, chỉ tải khi mở ô tìm kiếm) lớn hơn 500 kB. Không refactor lớn.
- **CI.** Các action chuyển sang bản chạy Node 24: `checkout@v7`, `setup-node@v7`, `setup-python@v7`, `upload-artifact@v7`, `upload-pages-artifact@v5`, `deploy-pages@v5`.
- **Lịch sử Git.** Đã rà 279 commit: không có khóa bí mật, tệp giáo trình hay thư mục `sources/`. Diff của vài commit cũ có đường dẫn thư mục máy cá nhân (tên tài khoản Windows); ghi nhận, không viết lại lịch sử, không force push.
- **Gói npm.** Gói chạy trên web không có lỗ hổng theo `npm audit`; `minimatch` đã cập nhật. Còn `parse5` qua `jsdom`, chỉ dùng khi chạy kiểm thử, mức cao (DoS); sửa cần `jsdom` 29, thay đổi lớn, nên để lại.
- Thay đổi chưa commit của chủ dự án trong `docs/verification/CURRICULUM_COVERAGE.md` được giữ nguyên và không đưa vào commit nào.

## Kiểm tra

Lần chạy cuối ngày 23/12/2026 trên cả kho, máy Windows, sau vòng hoàn thiện cuối:

- `verify_examples.py`: 163/163 file ví dụ đạt. cv-10 hết giờ (60 giây) một lần khi máy đang bận, chạy riêng đạt trong 18 giây.
- `verify_notebooks.py`: 109/109 notebook bài học và 30/30 notebook dự án.
- pytest 29/29 (thêm kiểm tra sinh lại dữ liệu đúng từng byte), Vitest 145/145, Playwright 13/13: phòng thí nghiệm ảnh không gửi yêu cầu nào ngoài GET, chuyển dữ liệu người học của khóa Xử lý ảnh 14 bài cũ, hai lộ trình Xử lý ảnh, trang chủ, nhóm môn và ghim môn, playground, đọc trên điện thoại không có phần tử nổi đè lên bài, axe-core sáng và tối, mọi đường dẫn bài học không lỗi trang và không ảnh hỏng.
- TypeScript và ESLint không lỗi; `validate_content.py` đạt cho 231 bài, 568 câu hỏi và 416 bài tập; kiểm văn phong và công thức đạt; `check_git_hygiene.py` sạch; `audit_xla_figures.py` đạt.
- 298 hình: đủ tệp, đủ dòng trong `figures.json`, mọi hình đều được dùng; chạy lại cho đúng từng byte.
- Build production đạt, không còn cảnh báo. Gói chính 85 kB và thư viện 262 kB (23 và 83 kB nén gzip); KaTeX và markdown 445 kB chỉ tải khi mở bài; chỉ mục tìm kiếm 630 kB chỉ tải khi mở ô tìm kiếm.
- CI "Full Academic Verification" trên Linux chạy lại trên commit phát hành; kết quả ghi ở mục Phát hành.

## Phát hành

- CI trên commit `9c4c88f` (dữ liệu mới và mọi bài đã sửa theo): "Full Academic Verification" lần 51283700548 và "CI (Lightweight Verification)" lần 51283811974 của PR #2, cả hai đạt. Lần trước đạt ở `5c1f3fb` (51233913782); giữa hai lần là `94834f6` (chữ trong công thức), `24c8d3a` và `c61d323` (tài liệu, ảnh chụp), `bc83405` (vòng hoàn thiện) và `9c4c88f` (dữ liệu).
- So stdout Linux với Windows trên cả 163 ví dụ: mọi dòng trong khối `output` đều có trong stdout Linux. Khác nhau chỉ ở thời gian chạy, phiên bản Python, các lần huấn luyện mạng PyTorch (CV, DL), XGBoost (ml-14, mla-04, kag-02) và ETS (ts-02); bốn bài sau ghi số Linux ngay trong bài, stdout Linux nằm trong `docs/audit/platform_runs/`.
- Commit cuối chỉ thêm các ghi chú Linux đó và tài liệu; CI của nó chạy lại trong PR #2 trước khi gộp. Gộp vào `main` bằng fast-forward, GitHub Pages triển khai từ `main`: https://nguyen-xuantung.github.io/LearnAIWithTung/

Chạy bản cục bộ:

```text
npm ci
npm run build
npm run preview
```

Mở `http://localhost:5701/`.

## Xử lý ảnh và dữ liệu người học

- 52 bài Xử lý ảnh giữ nguyên nội dung. Sáu bài có sửa nhỏ: liên kết hiển thị tên cũ của bài được nối (xla-38, xla-49, do `validate_content.py` nay bắt liên kết sai tên), và các dòng in mà mọi máy đều tái lập được ở xla-14, xla-43, xla-44, xla-52 (commit `114b317`, ví dụ xla-52 in "nhỏ hơn 1e-9: True" thay cho một sai số làm tròn); một câu trắc nghiệm của xla-14 đổi chữ theo.
- Không đổi `src/storage`: Dexie vẫn phiên bản 4, chuyển dữ liệu cũ của Xử lý ảnh giữ nguyên, kiểm thử `legacy-xla-migration.test.ts` và `migration.spec.ts` vẫn chạy.
- Không đổi ID bài hay ID câu hỏi nào. Câu hỏi cũ của các bài viết lại vẫn còn, gập ở cuối bài; vài câu được sửa chữ khi trích số không còn đúng (ví dụ ops-01-q2 bỏ thời gian chạy cũ).

## Giới hạn còn lại

- Một số con số đổi theo nền tảng (XGBoost, vài lần huấn luyện mạng, chữ số cuối của statsmodels) được giữ ngoài khối `output`; stdout Linux làm bằng chứng nằm trong `docs/audit/platform_runs/`.
- Cột việc đã làm trong `V3_CURRICULUM_REVIEW.md` ghi lại lúc viết lại từng bài, nên với các bài dùng bảy tệp dữ liệu đã sinh lại, con số ở đó có thể khác bài hiện hành; tệp ghi chú điều này ở đầu.
- Dữ liệu mẫu là dữ liệu tổng hợp: kết luận rút ra chỉ minh họa phương pháp.
- `parse5` (qua `jsdom`, chỉ trong kiểm thử) còn một cảnh báo `npm audit` mức cao.
- Lịch sử Git của `main` còn đường dẫn máy cá nhân ở các commit cũ; diff của nhánh này sạch (`check_git_hygiene.py`).

## Sau phát hành

- Cải tiến nội dung tiếp theo dựa trên phản hồi khi chủ dự án học bài.
- VNPT AI Hackathon 2026 đã công bố chủ đề và hai bảng thi qua bài đăng của hai trường đại học (15 và 19/12/2026); tới ngày viết chưa có thể lệ, vòng thi hay cách chấm. Bài hns-21 nói rõ điều này.
