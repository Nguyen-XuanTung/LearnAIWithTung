# Báo cáo hiệu năng build và tách chunk tĩnh

Tài liệu này báo cáo các thông số đo đạc thực tế từ bản build production của Vite (`npm run build`). Không có bất kỳ điểm số Lighthouse giả lập nào được đưa vào báo cáo này.

## 1. Thông số bundle thực tế (`dist/`)

- Thời gian build production (`vite v7.3.8`): **4.56 giây** (`2087` module).
- Tổng dung lượng toàn bộ thư mục `dist/` (bao gồm toàn bộ asset KaTeX fonts, sơ đồ SVG, bản sao tải về `.py`/`.ipynb` cho 82 bài học và các chunk JavaScript): **12.71 MB**.
- CSS tổng sau nén gzip (`index-*.css`): **56.59 kB** (`14.31 kB` gzip).

## 2. Phân tách mã nguồn (Code splitting & lazy loading)

Ứng dụng sử dụng dynamic import để chỉ tải nội dung cần thiết cho bài học đang mở thay vì tải toàn bộ 82 bài vào bundle khởi động:

| Nhóm chunk | Kích thước raw | Kích thước gzip | Chiến lược tải |
|---|---|---|---|
| `index-*.js` (App shell, router, UI cốt lõi) | 347.56 kB | 98.58 kB | Tải lần đầu |
| `markdown-*.js` (ReactMarkdown, remark/rehype, KaTeX) | 444.87 kB | 133.94 kB | Dùng cho trình đọc bài |
| `storage-*.js` (Dexie IndexedDB & backup) | 100.92 kB | 33.04 kB | Lưu trữ cục bộ |
| `PlaygroundSwitch-*.js` (25 công cụ mô phỏng TS) | 48.75 kB | 11.70 kB | Lazy-load qua `React.lazy` |
| Mỗi chunk bài học / ví dụ (`fnd-*` .. `nlp-*`) | 5.67 kB đến 108.41 kB | ~1.65 kB đến 32.15 kB | Lazy-load theo đúng bài đang đọc |
| `search-index-*.js` (chỉ mục tìm kiếm toàn văn 82 bài) | 1.640,56 kB | 482.90 kB | Chỉ nạp khi người học vào trang tìm kiếm |

## 3. Đánh giá kiểm tra hiệu năng bổ sung

- **Lighthouse CLI audit**: `NOT RUN` (chưa chạy Lighthouse CLI độc lập trong môi trường hiện tại; các chỉ số bundle trên được đo trực tiếp từ đầu ra `vite build` và tệp trên ổ đĩa).
- **Trình duyệt trên máy cá nhân & di động**: 25 interactive playground được tính toán nhẹ bằng TypeScript thuần trên canvas/SVG nên phản hồi tức thì khi kéo thanh trượt trên cả desktop lẫn di động.
