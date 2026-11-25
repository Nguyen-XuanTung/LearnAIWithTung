# Hướng dẫn Deploy Website tĩnh và chạy từ xa

Website **LearnAIWithTung** là ứng dụng web tĩnh hoàn toàn (Single Page Application dùng `HashRouter`), không cần server cơ sở dữ liệu hay API backend.

## 1. Deploy lên GitHub Pages

Repository đã cấu hình sẵn workflow `.github/workflows/deploy-pages.yml` và `vite.config.ts` với biến môi trường `GITHUB_PAGES=true` để đặt `base: '/LearnAIWithTung/'`.

Các bước bật GitHub Pages cho chủ sở hữu repository:
1. Push mã nguồn lên nhánh `main` của repository `Nguyen-XuanTung/LearnAIWithTung`.
2. Vào **Settings -> Pages** trên GitHub, chọn **Source: GitHub Actions**.
3. Khi workflow chạy xong, trang web sẽ truy cập được tại `https://nguyen-xuantung.github.io/LearnAIWithTung/`.

## 2. Chạy trên VPS cá nhân

Build gói tĩnh bằng lệnh `npm run build`, sau đó phục vụ thư mục `dist/` thông qua Nginx hoặc Caddy đứng sau HTTPS (chứng chỉ TLS) hoặc qua mạng riêng ảo (Tailscale / WireGuard). Không mở trực tiếp Vite dev server ra Internet công cộng.
