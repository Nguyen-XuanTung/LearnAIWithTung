# Báo cáo bàn giao phát hành v1.0: LearnAIWithTung (Học AI cùng Tùng)

> **Trạng thái phát hành:** `RELEASE READY: LOCAL VERIFIED` sau đợt kiểm toán độc lập toàn diện 82/82 bài học, 82 ví dụ Python, 82 Jupyter Notebook, 25 playground, 327 câu quiz bài học, 5 đề kiểm tra môn (138 câu), nền tảng web và các cổng kiểm thử tự động (chưa tự ý `git push` hoặc deploy công khai lên GitHub Pages). Xem chi tiết từng phát hiện và bằng chứng tại [FINAL_EDUCATIONAL_AUDIT.md](FINAL_EDUCATIONAL_AUDIT.md).

---

## 1. Thông tin repository và danh tính sản phẩm

- **Tên sản phẩm:** Learn AI with Tung / Học AI cùng Tùng
- **Khẩu hiệu:** *Hiểu ý tưởng, đọc code, tự thực hành.*
- **Repository GitHub chính thức:** `https://github.com/Nguyen-XuanTung/LearnAIWithTung.git`
- **Xác nhận đổi tên GitHub:** Repository cũ `Nguyen-XuanTung/H-c-ML-c-ng-T-ng` đã được đổi tên thành công sang `Nguyen-XuanTung/LearnAIWithTung` (`id: 1471061654`, nhánh mặc định `main`, git remote `origin` đã trỏ về URL mới).
- **Cổng mạng quy ước (tuyệt đối cô lập):** `5700` (dev & local demo chuẩn), `5701` (preview), `5702` (Playwright E2E).

---

## 2. Thống kê toàn bộ tài nguyên đã xây dựng

| Hạng mục | Số lượng hoàn thiện | Ghi chú xác minh |
|---|---|---|
| Môn học bắt buộc | 5 môn | Foundations, Machine Learning, Deep Learning, Computer Vision, NLP |
| Bài giảng lý thuyết chuyên sâu | 82 bài | Kèm sơ đồ SVG minh họa riêng, công thức KaTeX và tài liệu bổ sung ISLP (5 chủ đề) |
| Ví dụ Python chạy kiểm chứng CPU | 82 tệp (`examples/<course>/<id>.py`) | Thực thi thật trong `.venv`, lưu stdout và SHA-256 tại `src/generated/examples/` |
| Jupyter Notebook thực hành | 82 tệp (`notebooks/<course>/<id>.ipynb`) | Thực thi tuần tự qua `nbformat`/`nbclient` (81/82 có nhúng PNG biểu đồ, 0 lỗi/warning) |
| Công cụ mô phỏng tương tác | 25 playground TypeScript | Tính toán thuần TS khớp fixture Python/scikit-learn/PyTorch, có nút Reset và kiểm tra biên |
| Quiz trong từng bài học | 327 câu | Hỗ trợ render Markdown/KaTeX trực tiếp, cân bằng phân bố vị trí đáp án (<= 26,1%/slot) |
| Bài tập lập trình tự thực hành | 82 bài | Có input/output mẫu, starter code, gợi ý từng bước (render KaTeX) và lời giải mẫu |
| Bài kiểm tra tổng hợp theo môn | 5 bộ đề (138 câu hỏi) | `foundations` (16), `machine-learning` (42), `deep-learning` (32), `cv` (26), `nlp` (22) |
| Từ điển thuật ngữ (Glossary) | 161 thuật ngữ | Song ngữ Anh-Việt khớp `docs/content/TERMINOLOGY.md` |
| Thư viện thuật toán & công thức | 21 thuật toán, 45 công thức | Render đầy đủ KaTeX cho công thức chính, ý tưởng cốt lõi và giả định |

---

## 3. Tóm tắt rà soát học thuật và biên tập tiếng Việt

- **Kiểm toán độc lập bổ sung ([FINAL_EDUCATIONAL_AUDIT.md](FINAL_EDUCATIONAL_AUDIT.md)) & [ACADEMIC_REVIEW.md](docs/verification/ACADEMIC_REVIEW.md):** Khắc phục nhiều lỗi nền tảng quan trọng gồm: lỗi UI không render KaTeX trong Quiz/Exercise/Algorithms/Formulas, ảnh sơ đồ SVG trùng lặp và sai base path `/LearnAIWithTung/`, TOC `<a href="#...">` bị điều hướng sai trong `HashRouter`, race autosave ghi chú, vòng lặp tiên quyết `cv-03 -> dl-14`, `ml-04/12/14/19/20/25` đánh dấu nhầm `isSupplementary`, target/test leakage ở `fnd-03`, `ml-16`, `ml-26`, `nlp-10`, `nlp-11`, sai lệch toán/biên ở `fnd-05/07`, `ml-08/11`, `dl-11/12/13/14/16/17`, `cv-02/03/07/10/11/12/14`, `nlp-07/08/12`, thiên lệch vị trí đáp án quiz, và nâng cấp playground (SVM SMO 2D thật, ROC-PR, Polynomial U-curve, BPE theo kho từ, Sobel + Max/Avg Pooling).
- **Biên tập tiếng Việt ([EDITORIAL_REVIEW.md](docs/verification/EDITORIAL_REVIEW.md)):** Chuẩn hóa thuật ngữ nhất quán (`neuron`, `phần dư`/`sai số dự đoán`, `vùng cảm thụ`, `phân vùng`, `điểm ngoại lai`), 0 ký tự em dash/en dash, 0 emoji trong bài giảng và 0 cảnh báo `react-hooks/exhaustive-deps`.

---

## 4. Ma trận cổng kiểm chứng kỹ thuật (Verification Gates)

| Cổng kiểm tra | Lệnh | Kết quả |
|---|---|---|
| Lint văn phong tiếng Việt | `.venv\Scripts\python.exe scripts/lint_vietnamese.py` | PASS (`0` vi phạm trên 237+ tệp) |
| Kiểm tra cấu trúc nội dung | `.venv\Scripts\python.exe scripts/validate_content.py` | PASS (`82/82` bài, `327` quiz, `82` exercise, `161` glossary, `search-index.json` `393.6 KB`) |
| Kiểm tra cú pháp toán học KaTeX | `node scripts/validate_math.mjs` | PASS (`0` lỗi trên `13.620` lượt biểu thức / `7.535` duy nhất / `778` display duy nhất) |
| Thực thi toàn bộ code mẫu Python | `.venv\Scripts\python.exe scripts/verify_examples.py` | PASS (`82/82` script) |
| Thực thi toàn bộ Jupyter Notebook | `.venv\Scripts\python.exe scripts/verify_notebooks.py` | PASS (`82/82` notebook, `81/82` có ảnh PNG, 0 stderr warning) |
| Kiểm thử thuật toán & regression Python | `.venv\Scripts\python.exe -m pytest tests/python` | PASS (`17 passed`) |
| TypeScript, ESLint, Vitest & Build | `npm run typecheck; npm run lint; npm run test:unit; npm run build` | PASS (`0` warning ESLint, `21 passed` Vitest, `index` JS `289.65 kB` / `84.87 kB` gzip) |
| Cài đặt sạch trong thư mục cô lập | `npm ci; typecheck; lint; test:unit; build` tại `%TEMP%\learnai-fresh-verify` | PASS (`21 passed`, build `4.14s`) |
| Kiểm thử đầu cuối Playwright E2E | `npx playwright test --reporter=list` | PASS (`2/2` tests, phủ `82` route, `0` ảnh hỏng, `download/review/backup` round-trip) |
| Kiểm định Lighthouse CLI (cổng `5701`) | `lighthouse` trên `/` và `/#/lesson/ml-03` | PASS (Home Perf `99`/A11y `95`/BP `100`; `ml-03` Perf `66` do KaTeX nặng/A11y `97`/BP `100`) |
| Vệ sinh Git (`check_git_hygiene.py`) | `.venv\Scripts\python.exe scripts/check_git_hygiene.py` | PASS (không theo dõi secret/venv/dist) |

---

## 5. Công cụ khởi chạy demo một lệnh và quản lý tiến trình

- Lệnh khởi chạy chuẩn: `python scripts/run_demo.py` (hoặc `--no-open` nếu không cần tự mở trình duyệt).
- Địa chỉ mặc định: `http://localhost:5700`.
- Kiểm tra trạng thái: `python scripts/run_demo.py --status`.
- Dừng hoàn toàn server demo: `python scripts/run_demo.py --stop`.
- Sau đợt kiểm thử bàn giao, server demo trên cổng `5700` đã được dừng sạch sẽ để nhường cổng gọn gàng.

---

## 6. Bộ tài liệu hướng dẫn và pháp lý đi kèm

- Hướng dẫn sử dụng chính: [README.md](README.md) và bản tóm tắt tiếng Anh [README.en.md](README.en.md).
- Cẩm nang người học và môi trường: [HOW_TO_LEARN.md](docs/guides/HOW_TO_LEARN.md), [PYTHON_SETUP.md](docs/guides/PYTHON_SETUP.md), [COLAB_GUIDE.md](docs/guides/COLAB_GUIDE.md), [PROGRESS_BACKUP.md](docs/guides/PROGRESS_BACKUP.md), [DEPLOYMENT_GUIDE.md](docs/guides/DEPLOYMENT_GUIDE.md), [CONTENT_AUTHORING.md](docs/guides/CONTENT_AUTHORING.md).
- Báo cáo kiểm chứng: `docs/verification/` (`CONTENT_VERIFICATION.md`, `PYTHON_EXECUTION_REPORT.md`, `NOTEBOOK_VERIFICATION.md`, `TEST_REPORT.md`, `PERFORMANCE_REPORT.md`, `ACADEMIC_REVIEW.md`, `EDITORIAL_REVIEW.md`, `CURRICULUM_COVERAGE.md`).
- Giấy phép: [LICENSE](LICENSE) (MIT), [CONTENT_LICENSE.md](CONTENT_LICENSE.md) (CC BY 4.0), [ATTRIBUTION.md](ATTRIBUTION.md), [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

---

## 7. Trạng thái Git cục bộ và hướng dẫn đẩy lên GitHub công khai

Tất cả thay đổi đã được commit sạch sẽ trên nhánh cục bộ `main`, không tự ý push ra Internet theo nguyên tắc an toàn. Khi bạn sẵn sàng công khai repository và triển khai GitHub Pages:

```powershell
# 1. Đẩy nhánh main lên GitHub
git push -u origin main
```

Sau khi push:
1. Mở repository `https://github.com/Nguyen-XuanTung/LearnAIWithTung` trên trình duyệt.
2. Vào **Settings -> Pages -> Build and deployment -> Source**, chọn **GitHub Actions**.
3. Workflow `.github/workflows/deploy-pages.yml` sẽ tự động build (`GITHUB_PAGES=true`) và xuất bản trang học tập tại `https://nguyen-xuantung.github.io/LearnAIWithTung/`.
4. Các liên kết mở notebook trên Google Colab tích hợp sẵn trong từng bài học cũng sẽ hoạt động trực tiếp sau khi nhánh `main` được đẩy lên GitHub.

---

## 8. Những mục cần lưu ý và kiểm tra công khai (`NOT RUN`)

- **Hiệu năng trang bài học dày công thức trên di động chậm:** Dashboard đạt Lighthouse Performance **99** (FCP `0.9s`, LCP `0.9s`, TBT `90ms`), riêng bài `ml-03` đạt Performance **66** (LCP `3.7s`, TBT `1.230ms`, Accessibility `97`) do render đồng thời hàng trăm công thức KaTeX. Dung lượng toàn `dist/` sau khi nhúng ảnh PNG vào 81 notebook đạt `17.30 MB`.
- **Cảnh báo `npm audit`:** Còn 7 cảnh báo mức nền (`4 low` ở chuỗi `katex` chạy với `trust: false` trên nội dung tĩnh; `1 moderate` + `2 critical` chỉ nằm ở `vitest`/`tinypool`/`@vitest/mocker` thuộc `devDependencies`).
- **Remote `git push` & GitHub Pages live:** Chủ động chưa đẩy lên GitHub công khai để bạn tự kiểm tra và thực hiện `git push -u origin main` khi sẵn sàng.
