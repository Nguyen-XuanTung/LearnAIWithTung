# Báo cáo kiểm thử phần mềm và vận hành hệ thống

Tài liệu này ghi nhận trung thực toàn bộ các bài kiểm thử tĩnh, kiểm thử đơn vị, kiểm thử tích hợp, kiểm thử đầu cuối Playwright E2E và vòng đời chạy demo cục bộ của nền tảng LearnAIWithTung.

## 1. Kiểm thử mã nguồn TypeScript, ESLint và Vitest

| Bộ kiểm thử | Lệnh thực thi | Phạm vi | Kết quả |
|---|---|---|---|
| TypeScript strict typecheck | `npm run typecheck` | Toàn bộ `src/` và `tests/` | PASS (`0` lỗi) |
| ESLint | `npm run lint` | Quy tắc React Hooks, TypeScript, chất lượng mã | PASS (`0` lỗi) |
| Unit & Integration (Vitest) | `npm run test:unit` | 5 tệp kiểm thử, 14 test case (chấm điểm quiz, search engine, playground math, lưu trữ IndexedDB & backup JSON) | PASS (`14 passed`) |
| Python Algorithm Tests | `.venv\Scripts\python.exe -m pytest tests/python` | Kiểm chứng thuật toán số học Python | PASS (`9 passed`) |

## 2. Kiểm thử đầu cuối Playwright E2E (`npx playwright test --reporter=list`)

- Cấu hình máy chủ thử nghiệm: `vite preview` trên `http://127.0.0.1:5702` (`strictPort: true`), hoàn toàn tách biệt khỏi cổng `5700` và cổng của ứng dụng khác.
- Kết quả chạy đầy đủ trên trình duyệt Chromium sau lần sửa responsive cuối cùng: **2/2 tests PASS** (`28.7s`).
  1. **Test 1 (`core learning flow, references, multi-viewport checks, and screenshots`, 3.5s) - PASS**:
     - Kiểm tra trạng thái khởi đầu (0% hoàn thành).
     - Mở bài `fnd-04`, kiểm tra hiển thị KaTeX, nút tải `.py`/`.ipynb`, khu vực Interactive Playground, chấm điểm quiz, đánh dấu hoàn thành, bookmark bài học, lưu ghi chú cá nhân, giữ dữ liệu sau reload và tiếp tục học từ Dashboard.
     - Kiểm tra tìm kiếm tiếng Việt không dấu (`"hoi quy tuyen tinh"`), trang Thuật toán (`#/algorithms`), Công thức (`#/formulas`), Từ điển (`#/glossary`), Kiểm tra môn (`#/assessments`), Ôn tập (`#/review`).
     - Kiểm tra xuất sao lưu JSON hợp lệ và từ chối nhập JSON hỏng (`role="alert"`).
     - Kiểm tra chế độ sáng/tối trên `ml-03` và xác nhận không tràn ngang (`scrollWidth <= innerWidth + 4`) trên các khung nhìn `1920x1080`, `1366x768`, `768x1024` và `390x844`.
     - Xuất 5 ảnh chụp màn hình thật vào `docs/screenshots/`.
  2. **Test 2 (`all 82 lesson routes render cleanly without page errors`, 22.5s) - PASS**:
     - Điều hướng tuần tự qua tất cả 82/82 tuyến bài học `/#/lesson/<id>`, xác nhận 0 lỗi `pageerror` và nội dung chính hiển thị đầy đủ.

## 3. Kiểm thử vòng đời script chạy demo (`scripts/run_demo.py`)

Đã kiểm thử đầy đủ trên cổng chuẩn `5700`:
- `python scripts/run_demo.py --no-open`: kiểm tra độ mới của `dist/`, phục vụ bản tĩnh trên `http://localhost:5700`, trả về HTTP `200`.
- `python scripts/run_demo.py --status`: trả về JSON trạng thái `RUNNING` cùng `pid`, `mode: "production-static"`, `httpStatus: 200`.
- Chạy lặp lại `python scripts/run_demo.py --no-open` khi đã có tiến trình chạy sẵn: phát hiện an toàn và thông báo server đang chạy, không khởi tạo tiến trình trùng lặp.
- `python scripts/run_demo.py --stop`: dừng tiến trình quản lý trên cổng `5700` an toàn; `--status` xác nhận `STATUS: STOPPED (port 5700 is free)`.
