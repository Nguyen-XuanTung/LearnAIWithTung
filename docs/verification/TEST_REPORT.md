# Báo cáo kiểm thử phần mềm và vận hành hệ thống

Tài liệu này ghi nhận trung thực toàn bộ các bài kiểm thử tĩnh, kiểm thử đơn vị, kiểm thử tích hợp, kiểm thử đầu cuối Playwright E2E và vòng đời chạy demo cục bộ của nền tảng LearnAIWithTung.

## 1. Kiểm thử mã nguồn TypeScript, ESLint và Vitest

| Bộ kiểm thử | Lệnh thực thi | Phạm vi | Kết quả |
|---|---|---|---|
| TypeScript strict typecheck | `npm run typecheck` | Toàn bộ `src/` và `tests/` | PASS (`0` lỗi) |
| ESLint | `npm run lint` | Quy tắc React Hooks, TypeScript, chất lượng mã | PASS (`0` lỗi, `0` cảnh báo `exhaustive-deps`) |
| Unit & Integration (Vitest) | `npm run test:unit` | 5 tệp kiểm thử, 21 test case (chấm điểm quiz, search-index thực, DAG không vòng lặp, cân bằng quiz, playground math vs fixture Python/PyTorch, IndexedDB/backup/merge, UI KaTeX & note autosave) | PASS (`21 passed`) |
| Python Algorithm & Regression Tests | `.venv\Scripts\python.exe -m pytest tests/python` | 9 test thuật toán + 8 test regression cho các lỗi lời giải đã sửa | PASS (`17 passed`) |

## 2. Kiểm thử đầu cuối Playwright E2E (`npx playwright test --reporter=list`)

- Cấu hình máy chủ thử nghiệm: `vite preview` trên `http://127.0.0.1:5702` (`strictPort: true`), hoàn toàn tách biệt khỏi cổng `5700` và cổng của ứng dụng khác.
- Kết quả chạy đầy đủ trên trình duyệt Chromium sau đợt kiểm toán và sửa lỗi: **2/2 tests PASS** (`51.0s`).
  1. **Test 1 (`core learning flow, references, multi-viewport checks, and screenshots`, 12.0s) - PASS**:
     - Kiểm tra trạng thái khởi đầu (0% hoàn thành), tải `.py`/`.ipynb` trả về HTTP 200 hợp lệ, nút TOC giữ nguyên trang bài học, Playground reset, chấm điểm quiz + KaTeX trong `#quiz-section`, đánh dấu hoàn thành, bookmark, ghi chú, hàng đợi ôn tập (`#/review` -> `Đã ôn xong`), khôi phục backup JSON sau khi xóa dữ liệu và từ chối JSON hỏng (`role="alert"`), tìm kiếm không dấu (`"hoi quy tuyen tinh"`), và đáp ứng khung nhìn `1920x1080` đến `390x844`.
  2. **Test 2 (`all 82 lesson routes render cleanly without page errors or broken images`, 32.4s) - PASS**:
     - Điều hướng tuần tự qua tất cả 82/82 tuyến bài học `/#/lesson/<id>`, xác nhận khớp đúng `h1`, 0 lỗi `pageerror` và 0 ảnh/sơ đồ SVG hỏng trên toàn bộ 82 bài.

## 3. Kiểm thử vòng đời script chạy demo (`scripts/run_demo.py`)

Đã kiểm thử đầy đủ trên cổng chuẩn `5700`:
- `python scripts/run_demo.py --no-open`: kiểm tra độ mới của `dist/`, phục vụ bản tĩnh trên `http://localhost:5700`, trả về HTTP `200`.
- `python scripts/run_demo.py --status`: trả về JSON trạng thái `RUNNING` cùng `pid`, `mode: "production-static"`, `httpStatus: 200`.
- Chạy lặp lại `python scripts/run_demo.py --no-open` khi đã có tiến trình chạy sẵn: phát hiện an toàn và thông báo server đang chạy, không khởi tạo tiến trình trùng lặp.
- `python scripts/run_demo.py --stop`: dừng tiến trình quản lý trên cổng `5700` an toàn; `--status` xác nhận `STATUS: STOPPED (port 5700 is free)`.
