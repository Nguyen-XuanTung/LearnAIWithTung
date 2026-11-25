# Sao lưu và khôi phục tiến độ học tập

## 1. Dữ liệu được lưu ở đâu?

Toàn bộ tiến độ bài học, điểm quiz, danh sách cần ôn, ghi chú cá nhân, bookmark và thời gian học ước tính được lưu trong **IndexedDB** của trình duyệt hiện tại, gắn với địa chỉ origin (chẳng hạn `http://localhost:5700` khi chạy cục bộ hoặc URL GitHub Pages khi dùng trực tuyến).

**Lưu ý quan trọng**:
- Nếu bạn đổi trình duyệt, xóa dữ liệu trang web hoặc mở website ở một cổng khác (như `5701` thay vì `5700`), trình duyệt sẽ coi đó là origin khác nên không thấy dữ liệu cũ.
- Ứng dụng không gửi dữ liệu cá nhân lên máy chủ bên ngoài và không đồng bộ tự động giữa điện thoại với máy tính.

## 2. Chuyển tiến độ giữa các thiết bị bằng JSON

1. Vào mục **Sao lưu** trên thanh điều hướng.
2. Bấm **Tải tệp JSON sao lưu** để xuất toàn bộ dữ liệu ra file `.json`.
3. Trên thiết bị mới, mở mục **Sao lưu**, chọn tệp `.json`, xem bản tóm tắt xem trước rồi chọn **Gộp vào tiến độ hiện tại** hoặc **Thay thế toàn bộ dữ liệu cũ**.
4. Các tệp JSON bị hỏng cấu trúc hoặc vượt quá 5 MB sẽ bị từ chối tự động mà không làm mất dữ liệu đang có.
