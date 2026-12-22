# Học AI cùng Tùng (LearnAIWithTung)

Trang học tĩnh bằng tiếng Việt: mỗi bài là một bài giảng trọn vẹn. Bài mở đầu bằng lý do cần ý tưởng, tính tay trên vài con số nhỏ, đọc công thức, thử trên hình tương tác, rồi làm bài tập có lời giải đã kiểm chứng.

Production GitHub Pages: https://nguyen-xuantung.github.io/LearnAIWithTung/

---

## 1. Nội dung

Lộ trình chính có 5 bước, mỗi bài một ý, đọc trong 3 tới 7 phút, kết thúc bằng vài câu tự kiểm tra có lời giải:

| Bước | Môn | Số bài | Nội dung |
|---|---|---|---|
| 1 | AI căn bản | 8 | AI, ML, DL; train, validation, test; overfitting; precision, recall; data leakage; mạng nơ-ron |
| 2 | Mô hình ngôn ngữ lớn | 15 | token, embedding, attention, huấn luyện, inference, context window, sampling, hallucination, giới hạn |
| 3 | Xây ứng dụng với LLM | 15 | API, prompt, structured output, tool calling, RAG, MCP, caching, chi phí, routing, đánh giá, bảo mật |
| 4 | AI Agent | 11 | vòng lặp agent, lập kế hoạch, bộ nhớ, workflow hay agent, human-in-the-loop, đánh giá agent |
| 5 | Agent Harness | 21 | các bộ phận bao quanh mô hình: công cụ, context, quyền, sandbox, checkpoint, retry, verifier, một harness tối giản chạy được |

Ngoài lộ trình:

| Môn | Số bài | Ghi chú |
|---|---|---|
| Xử lý ảnh (môn trên lớp) | 52 | Bám giáo trình *Xử lý ảnh* của Lê Thanh Hà, ghi số trang từng mục |
| 14 module thực hành có code | 109 (89 cốt lõi, 20 tùy chọn) | Python, Data Science, ML, Deep Learning, CV, NLP, GenAI, MLOps |

Môn Xử lý ảnh đi theo thứ tự chương của sách: bảy chương, mỗi chương từ 2 tới 7 kết thúc bằng một bài bài tập có gợi ý và lời giải, rồi ba bài đọc thêm về toán (tích chập, Fourier, DCT) và một bài đối chiếu MATLAB với Python, NumPy, OpenCV. Bảng bài học với mục và trang sách nằm trong `docs/sources/xla-index.md`.

- Phòng thí nghiệm ảnh (`/#/lab`): chọn ảnh mẫu hoặc mở một ảnh trên máy, ảnh được xử lý ngay trên trình duyệt và không tải lên đâu cả. Có lấy mẫu, lượng tử hóa, âm bản, gamma, giãn tương phản, cân bằng lược đồ xám, nhiễu và bộ lọc, tích chập so với tương quan, ngưỡng, hình thái học, tách cạnh, kênh màu và JPEG.

- Phòng mô phỏng (`/#/playground`) gom các hình tương tác về LLM và agent: tách token, temperature, embedding, attention, cửa sổ ngữ cảnh, tool calling, RAG, vòng lặp agent, gỡ lỗi harness, chiến lược thử lại. Dữ liệu là giả lập, chạy hoàn toàn trên trình duyệt, không gọi API trả phí.
- Hình tương tác Xử lý ảnh (`src/sims`): mọi con số hình hiển thị đều được kiểm tra trong unit test với kết quả tính bằng numpy và scipy.
- Hình tĩnh trong bài Xử lý ảnh là kết quả chạy thật của `scripts/gen_xla_figures.py` trên ảnh tự tạo hoặc ảnh mẫu có giấy phép (`public/images/xla/samples/LICENSES.md`); không dùng hình của sách, không dùng ảnh do AI tạo thay cho kết quả thuật toán.
- Chỗ nào giáo trình in sai hoặc tự mâu thuẫn, bài ghi trong khung "Đối chiếu giáo trình" và khuyên hỏi giảng viên, không tự sửa sách.
- Mỗi bài có một script Python chạy thật; các đoạn output trong bài được chép từ stdout của script.
- Các module AI có thêm notebook bài học, 15 dự án (notebook Starter và Solution) và các trang phụ: từ điển thư viện, chọn mô hình, đọc code, debug, công thức, thuật toán, thuật ngữ.

Giáo trình PDF không nằm trong kho và không được đưa lên mạng. Bài được viết lại bằng lời riêng với ví dụ mới.

---

## 2. Khởi chạy nhanh và phát triển cục bộ

Yêu cầu: Node.js >= 20, npm >= 10, Python >= 3.11.

```powershell
# Cài đặt phụ thuộc JS
npm install

# Khởi chạy dev server tại http://localhost:5700
npm run dev

# Hoặc chạy demo server tĩnh an toàn trên cổng 5700
python scripts/run_demo.py
```

Quy ước cổng của dự án: `5700` (dev/demo), `5701` (preview), `5702` (Playwright E2E).

---

## 3. Cổng kiểm chứng tự động (Verification Gates)

1. `.venv\Scripts\python.exe scripts/lint_vietnamese.py`: 0 em dash/en dash, 0 emoji, tiêu đề tiếng Việt tự nhiên.
2. `.venv\Scripts\python.exe scripts/verify_examples.py`: chạy thật 123/123 script `.py` trong `.venv` và ghi nhận `stdout` kèm SHA-256.
3. `.venv\Scripts\python.exe scripts/verify_notebooks.py`: thực thi top-to-bottom 109/109 notebook bài học (`--projects` để kiểm chứng 15/15 cặp notebook dự án).
4. `.venv\Scripts\python.exe scripts/validate_content.py`: biên dịch và kiểm tra 123 bài học, quiz, khối `sim`/`snippet`/`output` trong bài và các trang phụ.
5. `node scripts/validate_math.mjs`: kiểm tra toàn bộ biểu thức LaTeX bằng KaTeX.
6. `.venv\Scripts\python.exe -m pytest tests/python`: chạy unit và regression tests Python.
   Hình tương tác Xử lý ảnh dùng `tests/fixtures/xla_reference.json`, sinh lại bằng `scripts/gen_xla_fixtures.py` khi đổi phần toán.
7. `npm run typecheck && npm run lint && npm run test:unit && npm run build`: kiểm tra TypeScript, ESLint, Vitest và bản build production (kèm `GITHUB_PAGES=true`).
8. `.venv\Scripts\python.exe scripts/check_git_hygiene.py`: kiểm tra vệ sinh Git trước khi commit.

---

## 4. Cơ chế lưu tiến độ cục bộ & Giấy phép

- Tiến độ học tập, vị trí đọc dở, điểm quiz, ghi chú và bookmark được lưu cục bộ trong IndexedDB (Dexie schema v3 tự động migrate dữ liệu người dùng v1 sang module v2 mà không làm mất lịch sử học).
- Mã nguồn phần mềm: **MIT** ([LICENSE](LICENSE)). Nội dung bài giảng & bài tập: **CC BY 4.0** ([CONTENT_LICENSE.md](CONTENT_LICENSE.md)). Thông báo bên thứ ba: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
