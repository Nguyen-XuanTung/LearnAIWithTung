# Chỉ mục giáo trình Xử lý ảnh (để không phải đọc lại PDF)

- Sách: *Giáo trình Xử lý ảnh*, Lê Thanh Hà, NXB Đại học Quốc gia Hà Nội. File `XuLyAnh-In20.4.pdf` (280 trang, tạo 04/2016). PDF chỉ để học cục bộ, đã nằm trong `.gitignore`, không đưa lên GitHub.
- Số trang PDF trùng số trang in. PDF không có bookmark.
- Lớp chữ: văn xuôi trích xuất tốt (PyMuPDF `get_text`). Công thức dùng font Cambria Math nên trích ra ký tự rác: phải render trang (`page.get_pixmap(dpi=95)`) rồi đọc ảnh. Trang 86, 148, 177 trích sai thứ tự chữ.
- Bài tập cuối chương không có đáp án. Chỉ ví dụ ở Phụ lục A có lời giải. Đáp án trên web do script tính, ghi rõ không phải đáp án chính thức.

## Mục lục theo trang

| Mục | Nội dung | Trang |
|---|---|---|
| Ch.1 | Giới thiệu | 17-24 |
| 2.1 | Ánh sáng, phổ điện từ (25), cấu tạo mắt (27), hình thành ảnh trong mắt (30) | 25-37 |
| 2.2 | Thu nhận ảnh bằng cảm quang | 38-40 |
| 2.3 | Lấy mẫu (2.3.1, 43), lượng tử hóa (2.3.2, 47) | 41-51 |
| 2.4 | Biểu diễn ảnh số | 52-55 |
| BT2 | 2.1-2.10 (2.9: số bit gây viền giả; 2.10: độ phân giải theo khoảng cách xem) | 56-57 |
| 3.1 | Biến đổi tuyến tính dùng cửa sổ: công thức (3.2)-(3.5) tr.61; xử lý biên tr.62; cửa sổ đơn vị 62; đạo hàm (3.8)(3.9) 63; trung bình (3.10) 64 | 59-64 |
| 3.2 | Phi tuyến: ảnh âm tính (3.11) 65; luật số mũ (3.13) 66-67 | 65-67 |
| 3.3 | Hình thái: đối xứng, tịnh tiến, công thức 3.14 và 3.15 tr.68; xói mòn 3.16 tr.68; mở rộng 3.17 tr.70; opening/closing 3.18 tới 3.21 tr.71-74 | 68-74 |
| 3.4 | Lược đồ xám 74; cân bằng (3.22)-(3.29) 76-79; thuật toán Hình 3.16 tr.79 | 74-80 |
| 3.5 | Miền tần số: các bước (3.30) 81; ví dụ 82; quan hệ với cửa sổ (3.32)-(3.36) 84-85 | 80-85 |
| BT3 | 3.1 độ phức tạp; 3.2 lọc trung bình ma trận 6x6; 3.3 xói mòn/mở rộng ảnh I; 3.4-3.5 cân bằng; 3.6-3.10 Fourier | 85-87 |
| 4.1.1 | Khử nhiễu: trung bình 90; Gaussian (4.2) 93; trung vị 96; thông thấp lý tưởng 98; Butterworth 103; Gaussian LP 105 | 90-106 |
| 4.1.2-4.1.5 | Phóng đại tương phản 107; tách ngưỡng 109; làm đầy lỗ (4.14)-(4.18) 110; làm mượt biên 111 | 107-112 |
| 4.2.1-4.2.2 | Mô hình suy giảm 113; nhiễu Gaussian 115, Rayleigh 115, xung (muối tiêu) 116, Gamma 117, lũy thừa 118, uniform 119, tuần hoàn 120; ước lượng nhiễu 122 | 113-122 |
| 4.2.3 | Lọc trung bình số học/hình học (4.39)(4.40) 124; điều hòa (4.41), điều hòa nghịch (4.42) 125; trung vị, max/min, điểm giữa, alpha thu gọn 127-129; thích nghi 132-136; nhiễu tuần hoàn tần số 137 | 123-139 |
| 4.2.4 | Ước lượng hàm suy giảm 140-144; Wiener 145; bình phương tối thiểu ràng buộc 146 | 140-147 |
| BT4 | 4.1 ảnh sọc dọc (rộng 7, cách 15, cao 160) với TB 3x3/7x7/9x9; 4.2-4.5 các bộ lọc khác; 4.6-4.13 | 148-150 |
| 5.1-5.2 | Màu; RGB 154; CMY/CMYK 155; HSI 156-160; YCbCr 161-162 | 151-162 |
| 5.3 | Xử lý màu 163; bù màu 166; tách ngưỡng màu 167; làm mịn 169; màu giả 171 | 163-172 |
| BT5 | 5.3 YCbCr dạng ma trận; 5.4 RGB sang CMY và HSI (8 màu cơ bản); 5.7 L*a*b* | 173-175 |
| 6.1.1 | Tách cạnh gradient: (6.1)-(6.23), Roberts 180, Prewitt/Sobel (6.15)-(6.20) | 178-183 |
| 6.1.2-6.1.4 | Compa (6.25) 184-185; Laplace (6.26)-(6.30) 185; Canny 186-187 | 184-187 |
| 6.1.5 | Tách cạnh miền tần số: thông cao lý tưởng 189, Butterworth, Gaussian 193 | 188-193 |
| 6.2 | Phân vùng ảnh (ngắn) | 194-198 |
| BT6 | 6.1 Laplace trên ma trận 4x4; 6.2 chứng minh Prewitt/Sobel; 6.3-6.6 | 199-200 |
| 7.1 | Dư thừa 204-205; entropy (7.5)-(7.7) 207-208; độ đo chất lượng (7.8)(7.9) 209 | 201-209 |
| 7.2 | Huffman 210; số học 212; loạt dài 214; dự đoán (7.11)-(7.13) 215 | 210-217 |
| 7.3 | JPEG 218; DCT (7.14), bảng lượng tử (7.15)(7.16), (7.17)(7.18) tr.221; đánh giá 224-229 | 218-229 |
| BT7 | 7.1 entropy; 7.2 Huffman; 7.4 mã số học 'aaabbab'; 7.7 khối 4x4 DCT, QP=2, zig-zag | 230-231 |
| PL A | Fourier liên tục 234; DFT 1D 237, 2D 239; tính chất 239-242; FFT 243; DCT 246; tích chập 248-253 (A.68)(A.69) 252 | 233-253 |
| PL B | MATLAB | 254-276 |

## Điểm cần lưu ý khi soạn bài (đã kiểm tra trên ảnh trang)

1. Tr.79, Hình 3.16: thuật toán cân bằng dùng `S[r] = round(T[r]*L)`. Với mức xám có T = 1, kết quả là L, nằm ngoài [0, L-1]. Tài liệu phổ biến dùng L - 1. Vòng lặp "For k = 1 to L", "For r = 0 to L" vượt chỉ số. Trình bày cả hai cách, chưa khẳng định giảng viên chấm cách nào.
2. Tr.61 (3.2): `g(x,y) = sum w(s,t) f(x+s, y+t)` là tương quan (không lật cửa sổ), ký hiệu ⊗. Tr.252 (A.69): ⊗ là tích chập thật `f(k,t) g(x-k, y-t)` (có lật). Cửa sổ đối xứng cho cùng kết quả.
3. Tr.62: ba cách xử lý biên: không tính ở biên, chèn 0, sao chép điểm gần nhất (sách khuyên dùng cách cuối).
4. Tr.185 (6.25): S5, S6, S7 in giống hệt nhau; theo quy luật xoay thì S6 = -S2, S7 = -S3. (6.28) và (6.30) cùng tên L4.
5. Tr.208 (7.7): chỉ số tổng ghi i=1 nhưng biến là k (đúng: k = 0..L-1). Ví dụ 1,444 bit/điểm ảnh đã tính lại, đúng.
6. Tr.221 (7.18): giải lượng tử viết F(u,v) thay vì F̂(u,v), nhiều khả năng lỗi ký hiệu.
7. Tr.6: mục lục thiếu trang của 3.4.2 (thực tế 76). Tr.194 nhắc "phần 5.4.3" không tồn tại (tách ngưỡng màu là 5.3.3, tr.167). BT 5.7 hỏi L*a*b* nhưng chương 5 không trình bày.
8. Tr.125: điều hòa nghịch Q > 0 khử nhiễu tiêu (đen), Q < 0 khử nhiễu muối (trắng); Q = 0 thành trung bình số học, Q = -1 thành điều hòa.
9. Tr.86, BT 3.5: đề viết cân bằng lần hai cho kết quả "không giống hệt" lần một. Tính trên ví dụ của bài xla-03 và lập luận chung cho thấy với cùng quy tắc làm tròn, lần hai giữ nguyên ảnh. Bài web trình bày phép tính, không khẳng định đề sai, khuyên hỏi lại giảng viên.
10. Tr.91 (4.1): cửa sổ w_a16 in hàng cuối là 1 1 1 (tổng 15, không khớp hệ số 1/16 và mô tả đối xứng ngay dưới). Bài web dùng 1 2 1 và ghi chú.
11. Tr.129 (4.47): sách viết d = (mn-1)/2 thì alpha thu gọn thành trung vị. Đếm thử với 3x3: d = 4 còn 5 giá trị, trung bình của chúng thường khác trung vị (ví dụ 20,8 so với 21); d = mn - 1 = 8 mới còn đúng một giá trị giữa. Bài web nêu phép thử, không tự sửa sách.
12. Tr.124 nói lọc hình học "mịn hơn nhưng mất chi tiết", còn tr.125 (Hình 4.31) lại nói lọc số học làm mờ nhiều hơn lọc hình học. Bài web chỉ dẫn kết quả hình 4.31.
13. Tr.62-63: (3.8) đặt +1 ở bên phải tâm nên là hiệu theo chiều ngang (cột), (3.9) đặt +1 ở dưới tâm nên là hiệu theo chiều dọc (hàng). Sách gọi là "theo trục x" và "theo trục y"; bài web nói theo hàng, cột cho khỏi nhầm hướng trục.

## Ma trận bài tập đã kiểm chứng

- BT 3.2 (tr.85): I = [[1,2,1,2,1,1],[1,3,3,2,3,1],[1,5,6,5,5,1],[2,5,7,7,4,2],[1,3,3,2,3,1],[1,2,1,1,1,2]].
- BT 6.1 (tr.199): I = [[2,2,1,1],[3,3,2,2],[4,3,3,2],[4,4,4,1]].
- BT 7.7 (tr.230): X = [[7,6,6,6],[6,6,6,5],[6,6,5,5],[6,5,5,4]].

## Bài trên web gắn với giáo trình

| ID | Bài | Trang |
|---|---|---|
| xla-03 | Lược đồ xám và cân bằng lược đồ xám | 74-79 |
| xla-04 | Cửa sổ trượt | 59-64, 248-253 |
| xla-07 | Lọc nhiễu và khôi phục ảnh | 90-97, 113-136 |
