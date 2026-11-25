# Báo cáo hiệu năng build, tối ưu chunk và Lighthouse CLI

Tài liệu này báo cáo các thông số đo đạc thực tế từ bản build production của Vite (`npm run build`) và kết quả chạy Lighthouse CLI trực tiếp trên cổng xem trước `http://127.0.0.1:5701/`.

## 1. Thông số bundle thực tế (`dist/`)

- Thời gian build production (`vite v7.3.8`): **4.14 giây** trong môi trường cài đặt sạch (`2087` module).
- Tổng dung lượng toàn bộ thư mục `dist/` (bao gồm asset KaTeX fonts, sơ đồ SVG, bản sao tải về `.py`/`.ipynb` với ảnh PNG nhúng trong 81/82 notebook và các chunk JavaScript): **17.30 MB** (`18.138.986` byte).
- CSS tổng sau nén gzip (`index-*.css`): **57.95 kB** (`14.43 kB` gzip).

## 2. Phân tách mã nguồn (Code splitting & lazy loading)

Ứng dụng sử dụng `React.lazy` cho mọi trang phụ ngoài Dashboard và dynamic import cho từng bài học để giảm kích thước tải lần đầu:

| Nhóm chunk | Kích thước raw | Kích thước gzip | Chiến lược tải |
|---|---|---|---|
| `index-*.js` (App shell, router, Dashboard) | 289.65 kB | 84.87 kB | Tải lần đầu (giảm từ `347.56 kB` / `98.58 kB`) |
| `markdown-*.js` (ReactMarkdown, remark/rehype, KaTeX) | 444.87 kB | 133.94 kB | Dùng khi mở bài học / trang chi tiết |
| `storage-*.js` (Dexie IndexedDB & backup) | 100.92 kB | 33.04 kB | Lưu trữ cục bộ |
| `PlaygroundSwitch-*.js` (25 công cụ mô phỏng TS) | 66.32 kB | 16.08 kB | Lazy-load qua `React.lazy` |
| `search-index-*.js` (chỉ mục tìm kiếm đã lược mã/LaTeX trùng) | 373.40 kB | 126.73 kB | Chỉ nạp khi mở tìm kiếm (giảm 77% từ `1.640,56 kB`) |

## 3. Kết quả kiểm định Lighthouse CLI (Chromium headless, cổng `5701`)

| Đường dẫn kiểm tra | Performance | Accessibility | Best Practices | SEO | FCP | LCP | TBT | CLS |
|---|---|---|---|---|---|---|---|---|
| `http://127.0.0.1:5701/` (Dashboard) | **99** | **95** | **100** | **91** | 0.9 s | 0.9 s | 90 ms | 0 |
| `http://127.0.0.1:5701/#/lesson/ml-03` (Bài dày KaTeX) | **66** | **97** | **100** | **92** | 0.9 s | 3.7 s | 1.230 ms | 0 |

Nhận xét trung thực: trang Dashboard khởi động rất nhanh (`Performance 99`, `TBT 90 ms`, `CLS 0`), trong khi bài học có mật độ công thức toán KaTeX lớn như `ml-03` cần thời gian biên dịch DOM toán học khi điều hướng (`TBT 1.230 ms` trên cấu hình mô phỏng thiết bị di động của Lighthouse). Trên thiết bị thực tế, 25 interactive playground phản hồi tức thì khi kéo thanh trượt nhờ tính toán bằng TypeScript thuần trên canvas/SVG.
