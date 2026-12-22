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
| 3.2 | Phi tuyến: dạng chung 3.11 và ảnh âm tính 3.12 tr.65; luật số mũ (3.13) 66-67 | 65-67 |
| 3.3 | Hình thái: đối xứng, tịnh tiến, công thức 3.14 và 3.15 tr.68; xói mòn 3.16 tr.68; mở rộng 3.17 tr.70; opening/closing 3.18 tới 3.21 tr.71-74 | 68-74 |
| 3.4 | Lược đồ xám 74; cân bằng (3.22)-(3.29) 76-79; thuật toán Hình 3.16 tr.79 | 74-80 |
| 3.5 | Miền tần số: các bước (3.30) 81; ví dụ 82; quan hệ với cửa sổ (3.32)-(3.36) 84-85 | 80-85 |
| BT3 | 3.1 độ phức tạp; 3.2 lọc trung bình ma trận 6x6; 3.3 xói mòn/mở rộng ảnh I; 3.4-3.5 cân bằng; 3.6-3.10 Fourier | 85-87 |
| 4.1.1 | Khử nhiễu: trung bình 90; Gaussian (4.2) 93; trung vị 96; thông thấp lý tưởng 98; Butterworth 103; Gaussian LP 105 | 90-106 |
| 4.1.2-4.1.5 | Phóng đại tương phản 107; tách ngưỡng 109; làm đầy lỗ (4.14)-(4.18) 110; làm mượt biên 111 | 107-112 |
| 4.2.1-4.2.2 | Mô hình suy giảm 113; nhiễu Gaussian 115, Rayleigh 115, xung (muối tiêu) 116, Gamma 117, lũy thừa 118, uniform 119, tuần hoàn 120; ước lượng nhiễu 122-123 | 113-123 |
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
| BT7 | 7.1 entropy; 7.2 Huffman; 7.3, 7.6, 7.10 lập trình; 7.4 mã số học 'aaabbab'; 7.5 so sánh; 7.7 khối 4x4 DCT, QP=2, zig-zag; 7.8-7.9 dự đoán rồi JPEG | 230-231 |
| PL A | Fourier liên tục 234; DFT 1D 237, 2D 239; tính chất 239-242; FFT 243; DCT 246-247; tích chập 248-253 (A.68)(A.69) 252 | 233-253 |
| PL B | MATLAB | 254-275 (tr.276 để trống) |

## Điểm cần lưu ý khi soạn bài (đã kiểm tra trên ảnh trang)

Mỗi điểm mang một nhãn cho biết đây là loại chênh lệch nào. Nhãn nói về mức chắc chắn của chúng tôi,
không phải đánh giá giáo trình. Chỗ nào chưa chắc thì ghi "cần giảng viên xác nhận". Không điểm nào
được kiểm bằng MATLAB: chúng tôi không cài MATLAB, các quy tắc MATLAB lấy từ tài liệu của MathWorks.

| Nhãn | Nghĩa | Số điểm | Các điểm |
| --- | --- | --- | --- |
| In | Lỗi in hoặc dẫn chiếu rõ ràng: số hình, số công thức, chữ, chỉ số | 36 | 4, 5, 6, 7, 10, 15, 16, 22, 26, 29, 31, 34, 35, 36, 41, 42, 43, 45, 46, 48, 49, 52, 54, 55, 56, 59, 60, 61, 64, 65, 66, 69, 70, 79, 81, 83 |
| Tính | Lỗi tính toán chứng minh được bằng phép tính lặp lại được; điểm 76 là mốc năm đối chiếu với nguồn gốc | 15 | 1, 11, 18, 24, 25, 32, 47, 50, 58, 62, 63, 74, 76, 77, 78 |
| Quy ước | Khác ký hiệu, cách đặt trục, cách gọi tên hoặc quy ước so với tài liệu thông dụng; không phải sai | 18 | 2, 8, 13, 14, 17, 20, 23, 27, 28, 30, 33, 37, 38, 44, 57, 67, 82, 84 |
| Thư viện | Thư viện (MATLAB, SciPy, OpenCV) làm khác với mô tả trong sách | 2 | 3, 80 |
| Chưa đủ căn cứ | Đề hoặc hình thiếu dữ kiện, hoặc có nhiều cách hiểu; cần giảng viên xác nhận | 13 | 9, 12, 19, 21, 39, 40, 51, 53, 68, 71, 72, 73, 75 |

Trong bài học, các điểm này nằm trong khung "Đối chiếu giáo trình", mặc định gập lại và ghi số trang,
để người học đọc mạch chính trước rồi mới mở khi cần.

1. **[Tính]** Tr.79, Hình 3.16: thuật toán cân bằng dùng `S[r] = round(T[r]*L)`. Với mức xám có T = 1, kết quả là L, nằm ngoài [0, L-1]. Tài liệu phổ biến dùng L - 1. Vòng lặp "For k = 1 to L", "For r = 0 to L" vượt chỉ số. Trình bày cả hai cách, chưa khẳng định giảng viên chấm cách nào.
2. **[Quy ước]** Tr.61 (3.2): `g(x,y) = sum w(s,t) f(x+s, y+t)` là tương quan (không lật cửa sổ), ký hiệu ⊗. Tr.252 (A.69): ⊗ là tích chập thật `f(k,t) g(x-k, y-t)` (có lật). Cửa sổ đối xứng cho cùng kết quả.
3. **[Thư viện]** Tr.62: ba cách xử lý biên: không tính ở biên, chèn 0, sao chép điểm gần nhất (sách khuyên dùng cách cuối). Thư viện Python có mặc định khác: `scipy.ndimage` dùng `reflect`, OpenCV dùng `BORDER_REFLECT_101`; khi so số với sách cần đặt chế độ biên cho khớp.
4. **[In]** Tr.185 (6.25): S5, S6, S7 in giống hệt nhau; theo quy luật xoay thì S6 = -S2, S7 = -S3. (6.28) và (6.30) cùng tên L4.
5. **[In]** Tr.208 (7.7): chỉ số tổng ghi i=1 nhưng biến là k (đúng: k = 0..L-1). Ví dụ 1,444 bit/điểm ảnh đã tính lại, đúng.
6. **[In]** Tr.221 (7.18): giải lượng tử viết F(u,v) thay vì F̂(u,v), nhiều khả năng lỗi ký hiệu.
7. **[In]** Tr.6: mục lục thiếu trang của 3.4.2 (thực tế 76). Tr.194 nhắc "phần 5.4.3" không tồn tại (tách ngưỡng màu là 5.3.3, tr.167). BT 5.7 hỏi L*a*b* nhưng chương 5 không trình bày.
8. **[Quy ước]** Tr.125: điều hòa nghịch Q > 0 khử nhiễu tiêu (đen), Q < 0 khử nhiễu muối (trắng); Q = 0 thành trung bình số học, Q = -1 thành điều hòa.
9. **[Chưa đủ căn cứ]** Tr.86, BT 3.5: đề viết cân bằng lần hai cho kết quả "không giống hệt" lần một. Tính trên ví dụ của bài xla-03 và lập luận chung cho thấy với cùng quy tắc làm tròn, lần hai giữ nguyên ảnh. Bài web trình bày phép tính, không khẳng định đề sai, khuyên hỏi lại giảng viên. Cần giảng viên xác nhận.
10. **[In]** Tr.91 (4.1): cửa sổ w_a16 in hàng cuối là 1 1 1 (tổng 15, không khớp hệ số 1/16 và mô tả đối xứng ngay dưới). Bài web dùng 1 2 1 và ghi chú.
11. **[Tính]** Tr.129 (4.47): sách viết d = (mn-1)/2 thì alpha thu gọn thành trung vị. Đếm thử với 3x3: d = 4 còn 5 giá trị, trung bình của chúng thường khác trung vị (ví dụ 20,8 so với 21); d = mn - 1 = 8 mới còn đúng một giá trị giữa. Bài web nêu phép thử, không tự sửa sách.
12. **[Chưa đủ căn cứ]** Tr.124 nói lọc hình học "mịn hơn nhưng mất chi tiết", còn tr.125 (Hình 4.31) lại nói lọc số học làm mờ nhiều hơn lọc hình học. Bài xla-07 đo cả hai: lọc hình học giữ nét tối mảnh rõ hơn nhưng làm nhạt nét sáng mảnh, nên mỗi câu đúng với một loại chi tiết; bài vẫn ghi đây là chỗ cần hỏi giảng viên. Cần giảng viên xác nhận.
13. **[Quy ước]** Tr.62-63: (3.8) đặt +1 ở bên phải tâm nên là hiệu theo chiều ngang (cột), (3.9) đặt +1 ở dưới tâm nên là hiệu theo chiều dọc (hàng). Sách gọi là "theo trục x" và "theo trục y"; bài web nói theo hàng, cột cho khỏi nhầm hướng trục.

14. **[Quy ước]** Tr.65 (3.12): ảnh âm tính viết $s = L - f$, giải thích $L$ là "giá trị mức xám tối đa". Hiểu $L$ = 256 thì điểm đen thành 256, ngoài thang. Bài xla-02 nêu cả hai cách hiểu. Tr.107 (4.13) dùng $L$ ở đoạn cuối, mức 255 cho ra 255,66; bài web kẹp về 255.
15. **[In]** Tr.110: hai cấu tử B2 (4.17) và B3 (4.18) in giống hệt nhau trong khi tr.111 ngụ ý B3 lớn hơn. Tr.72: câu mô tả phép đóng lại viết "Openning".
16. **[In]** Tr.73: điều kiện "$(B)_z \cap A = \emptyset$" có lẽ thiếu gạch, nên là ≠ ∅; (3.20) dùng ∈ ở chỗ nên đọc là ⊆. Cần giảng viên xác nhận.
17. **[Quy ước]** Tr.238 (A.13): viết lại (A.10) bằng Euler nhưng lại có hệ số 1/M đứng trước, trong khi (A.10) không có và hệ số nằm ở (A.11). Bài xla-50 theo (A.10)-(A.11) và ghi chú điểm này.
18. **[Tính]** Tr.161-162: (5.18) in 0,244 trước Cb ở hàng G; thay số vào (5.16) của sách được 0,344, khớp BT.601. Câu "tổng Cb, Cr, Cg luôn bằng 1" không khớp với công thức: tổng có trọng số mới bằng 0.
19. **[Chưa đủ căn cứ]** BT 2.10 tr.57 không cho kích thước hai màn hình nên chưa đủ dữ kiện để ra một con số. Bài xla-01 giải một bài tương tự với kích thước giả định (TV 55 inch, điện thoại rộng 14 cm) và cho thấy kết quả phụ thuộc hẳn vào giả định đó. Cần giảng viên xác nhận.
20. **[Quy ước]** Tr.179-182: công thức 6.13 và 6.17 lấy x theo hàng, còn cửa sổ 6.15 và 6.19 lại lấy hiệu theo cột. Compa 6.24 đánh chỉ số i = 1..8 nhưng tám cửa sổ ở 6.25 có ba cái in trùng, xem mục 4.
21. **[Chưa đủ căn cứ]** Tr.187, bước 5 của Canny: chữ "nằm cạnh" không nói rõ là kề 8 hướng; bài web dùng kề 8 hướng và ghi chú. Cần giảng viên xác nhận.
22. **[In]** Tr.197 (6.39): giới hạn tổng ghi A+1..255 và chia cho P_b ở chỗ nhóm tối là 0..A, chia cho P_o. Tên "đối tượng" và "nền" bị đảo giữa lời và công thức. Đoạn [A, B] gồm cả A trong khi (6.35) không gồm.
23. **[Quy ước]** Tr.204 (7.1): tỉ số b'/b được gọi là tỉ số nén, ngược với cách gọi thông thường b/b'. Tr.210-212: số "Hình 7.2" dùng cho hai hình khác nhau.
24. **[Tính]** Tr.247 (A.55): hàng 2 và hàng 4 của ma trận DCT 4x4 ngược dấu ở một số phần tử. BT 7.7 dẫn (7.19) ở chỗ cần (A.55). Tr.220-221 không nói bước trừ 128 trước DCT.
25. **[Tính]** Tr.224-229: số ví dụ và số bảng được dẫn lệch; một hệ số in (2,-1) ở chỗ phải là (2,1); tính lại SAD được 176, sách ghi E1 = 178. Đã kiểm riêng trên ma trận của sách, không chép ma trận vào kho.
26. **[In]** Tr.36: tỉ số tương phản in là C = (Lmin - Lmax)/(Lmin + Lmax), luôn không dương, trái với câu "C thuộc [0, 1]" ngay sau. Dạng thường dùng là (Lmax - Lmin)/(Lmax + Lmin).
27. **[Quy ước]** Tr.60: Hình 3.1 vẽ trục x hướng xuống, tức x là hàng. Nhưng tr.52 nói điểm f(x, y) nằm ở hàng y, cột x. Cửa sổ 3.8 với số 1 bên phải tâm khớp quy ước tr.52. Bài web dùng quy ước tr.52 và ghi chú.
28. **[Quy ước]** Tên màu lam: ở tr.151-152 sách gọi kênh B là "xanh nước biển", nhưng nhiều chỗ khác lại gọi là "xanh lục", từ thường dùng cho màu lục G. Ví dụ tr.30 nói nón S đáp ứng 400-500 nm "đến màu xanh lục", tr.53-54 gọi ba kênh là "đỏ, xanh lá cây và xanh lục", tr.151 nói 2% tế bào nón nhạy với "xanh lục". Ở những chỗ đó cần đọc "xanh lục" là lam B.
29. **[In]** Tr.152: "Magenta (Red kết hợp với Green)" chưa khớp: magenta là đỏ cộng lam; ngay sau đó Yellow mới là đỏ cộng lục.
30. **[Quy ước]** Tr.46: câu "loại bỏ aliasing bằng cách xóa các tần số cao hơn f_max" cần hiểu là xóa các tần số cao hơn 1/(2T), tức một nửa tần số lấy mẫu, trước khi lấy mẫu.
31. **[In]** Tr.179 (6.8): in "tan α = tan^-1(Gy/Gx)", vế trái thừa chữ tan. Đúng là α = tan^-1(Gy/Gx); khi lập trình nên dùng atan2(Gy, Gx) để phân biệt bốn góc phần tư.
32. **[Tính]** Tr.184 (6.24): sách nói 0° ứng với cạnh thẳng đứng, nhưng S0 ở (6.25) là hàng 3 trừ hàng 1, mạnh nhất với cạnh nằm ngang. Công thức lấy trị tuyệt đối, mà trị tuyệt đối của S(i) và S(i+4) luôn bằng nhau, nên chỉ phân biệt được 4 hướng; muốn có 8 hướng phải chọn theo giá trị có dấu. Bài xla-41 mô tả mỗi cửa sổ bằng phía sáng của nó.
33. **[Quy ước]** Tr.185 (6.27): biểu thức 4z5 trừ tổng bốn lân cận là số đối của xấp xỉ rời rạc của (6.26), nhưng vẫn ghi là Laplace của f. Cả hai dấu đều được dùng; OpenCV và SciPy dùng dấu theo (6.26). Bài xla-41 giữ dấu của sách và ghi chú.
34. **[In]** Tr.252-253 (A.65): tính chất phân phối in thành f ⊗ (g + h) = (f + g) ⊗ h, đúng phải là f ⊗ g + f ⊗ h. Bản hai chiều của (A.67) in F(u, y)G(u, y), cần đọc là F(u, v)G(u, v). Bản hai chiều dùng lại số hiệu (A.63)-(A.67).
35. **[In]** Tr.84: sau khi giới thiệu Hình 3.20, sách viết "Hình 3.24 (trái dưới)" và "Hình 3.24 (giữa) và (phải)". Chương 3 chỉ có tới Hình 3.20, và theo nội dung thì là Hình 3.20. Bài xla-06 ghi chú.
36. **[In]** Tr.242: hai tiểu mục đánh số "4.1.5.4 Tính chất xoay" và "4.1.5.5 Tính tuần hoàn", theo mạch phụ lục là A.1.5.4 và A.1.5.5. Tr.244 viết "từ (4.33) ta có W_K^ux = W_2K^2ux"; đẳng thức này suy từ định nghĩa (A.42). Bài xla-50 ghi chú.
37. **[Quy ước]** Tr.243-244 (A.43)-(A.48): phần FFT đặt hệ số 1/M (viết 1/2K, 1/K) vào biến đổi xuôi, khác (A.10) ở tr.237 không có hệ số này. Cùng chuyện với điểm 17. Bài xla-50 viết công thức FFT theo quy ước (A.10).
38. **[Quy ước]** Tr.84-85 (3.32)-(3.36): với DFT, tích chập trong (3.33) là tích chập vòng (chỉ số x - m tính theo mod M); muốn tích chập thường phải đệm ảnh. Bản rời rạc của (3.35) theo quy ước (A.15)-(A.16) cần thêm hệ số 1/MN. Sách không nói hai điều này. Bài xla-06 kiểm chứng bằng ví dụ chạy được.
39. **[Chưa đủ căn cứ]** Tr.85, BT 3.3: mục 3.3 chỉ định nghĩa xói mòn và mở rộng cho ảnh nhị phân, nhưng ma trận I có các mức 1 tới 7. Đề không nói làm trên ảnh xám (nhỏ nhất, lớn nhất trong cửa sổ) hay phải chọn ngưỡng trước. Bài xla-25 trình bày cả hai cách. Cần giảng viên xác nhận.
40. **[Chưa đủ căn cứ]** Tr.86-87, BT 3.9: thừa số viết $e^{-i(au+bv)}$, không có 2π/M. Ảnh chỉ dời đúng x0 hàng khi a = 2πx0/M theo (A.27); với a, b bất kỳ kết quả có phần ảo. Bài xla-25 hiểu đề theo (A.27) và nói rõ cách hiểu. Cần giảng viên xác nhận.
41. **[In]** Tr.98: đoạn so sánh trung bình và trung vị gọi hai ảnh kết quả là "Hình 3.13 (giữa)" và "(phải)"; Hình 3.13 là ví dụ closing, đúng là Hình 4.6 (b) và (c). Tr.98 và tr.101 dẫn công thức G = HF là "(3.40)", trong khi công thức này là (3.30) ở tr.81. Bài xla-27 và xla-28 ghi chú.
42. **[In]** Tr.106, Hình 4.15 (phải): trục tung đánh dấu 0.667 tại D = D0, trong khi tr.105 viết đúng 1/√e ≈ 0.607. Bài xla-28 ghi chú.
43. **[In]** Tr.114 (4.20): biến đổi Fourier viết $G(x, y) = H(x, y)F(x, y) + N(x, y)$, dùng biến của miền điểm ảnh; trong miền tần số phải là $(u, v)$, như (4.38) ở tr.123. Bài xla-30 viết theo $(u, v)$.
44. **[Quy ước]** Tr.116: phân bố Rayleigh được tả là "lệch sang trái". Đồ thị Hình 4.23 có đỉnh gần $a$ và đuôi dài về bên phải, nên theo cách gọi thông dụng của thống kê là lệch phải (độ bất đối xứng dương). Bài xla-30 nói theo hình và nêu cả hai cách gọi.
45. **[In]** Tr.122: chữ dẫn Hình 4.29 gọi ảnh nhiễu Gaussian là "(phải giữa)" và ảnh nhiễu Rayleigh là "(phải dưới)", nhưng trong hình các ảnh nằm ở cột trái, cột phải là lược đồ xám (chú thích của hình nói theo hàng, đúng với hình). Bài xla-30 ghi chú.
46. **[In]** Tr.130: lọc cực đại được nói là áp cho nhiễu tiêu "trong Hình 4.34 (trái trên)" và lọc cực tiểu cho nhiễu muối "trong Hình 4.34 (phải trên)". Hình 4.34 chỉ có hai ảnh kết quả; ảnh đầu vào là Hình 4.32 (trái trên) và (phải trên) ở tr.127. Bài xla-07 ghi chú.
47. **[Tính]** Tr.132: so sánh Hình 4.35 dùng alpha thu gọn với d = 5, trong khi (4.47) bỏ d/2 giá trị ở mỗi đầu nên d phải chẵn. Bài xla-07 dùng d chẵn (6 và 14) và nói rõ.
48. **[In]** Số (4.48) dùng hai lần: bộ lọc thích nghi địa phương ở tr.133 và bộ lọc chặn dải lý tưởng ở tr.137 (sau đó là (4.49), (4.50)). Bài xla-31 trích kèm trang.
49. **[In]** Tr.135 định nghĩa $z_{med}$ là "giá trị trung bình của mức độ xám trong $S_{xy}$", nhưng theo tên và cách dùng trong thuật toán đây là trung vị. Bài xla-31 ghi chú và dùng trung vị.
50. **[Tính]** Tr.133, tính chất 2 của bộ lọc thích nghi địa phương: "Nếu $\sigma_L^2$ và $\sigma_\eta^2$ đều lớn như nhau thì bộ lọc nên trả về giá trị gần với $g(x, y)$", trong khi tính chất 3 nói hai phương sai bằng nhau thì trả về trung bình. Theo (4.48), kết quả gần $g$ khi $\sigma_L^2$ lớn hơn nhiều so với $\sigma_\eta^2$. Bài xla-31 trích nguyên văn và giải thích theo công thức.
51. **[Chưa đủ căn cứ]** Tr.133 viết nhiễu trong mô hình là "nhiễu cộng và phụ thuộc vị trí" để biện minh cho quy ước $\sigma_\eta^2 \le \sigma_L^2$. Lập luận và việc dùng một $\sigma_\eta^2$ chung cho cả ảnh chỉ hợp khi nhiễu như nhau ở mọi vị trí. Bài xla-31 ghi chú, đề nghị hỏi giảng viên. Cần giảng viên xác nhận.
52. **[In]** Tr.141: tiêu đề mục 4.2.4.1 là "Giảm chất lượng tuyến tính hoặc bất biến vị trí", nhưng (4.61) cần cả hai tính chất cùng lúc. Bài xla-09 hiểu là "và".
53. **[Chưa đủ căn cứ]** Tr.143: chú thích Hình 4.41 là "Xung sáng và phổ của nó", văn bản cũng nói vậy. Ảnh bên phải trông giống ảnh chụp xung sáng đã nhòe (tức $h$) hơn là một phổ. Bài xla-09 ghi chú, đề nghị hỏi giảng viên; công thức (4.65) không đổi. Cần giảng viên xác nhận.
54. **[In]** Tr.147: vế trái của (4.75) in là $F(x, y)$, phải là $\hat F(u, v)$.
55. **[In]** Tr.147: câu sau (4.76) nói bù 0 cho $p(x, y)$ "để thu được $P(x, y)$"; biến đổi Fourier phải là $P(u, v)$.
56. **[In]** Tr.147: trong (4.73) cả hai tổng đều chạy tới $M - 1$; với ảnh $M \times N$, tổng theo $y$ chạy tới $N - 1$.
57. **[Quy ước]** Tr.151: ngay sau khi gọi nón 2% là nón "xanh lục" (theo tr.152 là nón lam), câu kế tiếp dùng "xanh lục" cho dải 540-550 nm (màu lục) và nói chỉ nón "xanh lục" phản ứng. Theo chính tr.152, phổ của nón đỏ và nón lục chồng lấn nhiều, nên ở dải này nón đỏ cũng phản ứng đáng kể. Bài xla-33 ghi chú, xem thêm điểm 28.
58. **[Tính]** Tr.159: sau khi trừ H đi 120° (5.8) hoặc 240° (5.12), sách bảo tính R, G, B theo nguyên (5.5)-(5.7) của cung đầu; làm đúng từng chữ thì ba kênh bị hoán vị. Phải xoay vai trò các kênh (cung hai: R nhỏ nhất, G có cos; cung ba: G nhỏ nhất, B có cos). Số công thức nhảy từ (5.8) sang (5.12); cung ba ghi "H ≤ 360°". Bài xla-35 trình bày bảng xoay kênh và ghi chú.
59. **[In]** Tr.160: Hình 5.5 được chú thích là công cụ chọn màu theo HSI, nhưng ảnh chụp là thẻ HSL (Lightness = (max + min)/2, khác I của (5.4)). Cùng trang viết "HIS" thay cho HSI. Bài xla-35 ghi chú.
60. **[In]** Tr.162: câu dẫn ngay trước (5.17) nói thay hệ số vào công thức 5.14 và 5.15; công thức được thay thực ra là 5.15 và 5.16. Bài xla-10 ghi chú cùng chỗ với điểm 18.
61. **[In]** Tr.165-169: các số 5.23 đến 5.26 mỗi số dùng cho hai công thức, một lần cho phép đổi cường độ ở tr.165-166, một lần cho tách ngưỡng màu và làm mịn ở tr.168-169. Bài xla-36 trích kèm trang.
62. **[Tính]** Tr.166, công thức 5.26: áp s_i = k r_i + (1 - k) cho cả bốn thành phần CMYK. Dạng này đúng cho CMY; với CMYK tách theo K = min(C, M, Y), chỉ K cần đổi, đổi cả bốn làm ảnh tối đi k^2 lần. Bài xla-36 kiểm bằng số và đề nghị hỏi giảng viên.
63. **[Tính]** Tr.168, công thức 5.23: điều kiện loại màu viết "với mọi j"; đúng cho hình hộp phải là "với một j nào đó". Đọc theo chữ, hộp W = 0,5 trên ảnh mẫu không loại điểm nào. Nhánh còn lại của 5.23 và 5.24 ghi r_j, cần đọc là r_i.
64. **[In]** Tr.169-170: công thức 5.25 dùng (x, y) vừa làm biến chạy trong tổng vừa làm điểm đang xét. Tr.170 nhắc "Hình 5.19 (trái trên)", theo mạch văn là Hình 5.10.
65. **[In]** Tr.171: đoạn mô tả các ảnh của Hình 5.13 ghi "Hình 5.12 (trái dưới)", "5.12 (phải giữa)" và "Hình 5.12 (phải dưới)"; Hình 5.12 là kết quả làm mịn ở tr.170, cần đọc là Hình 5.13 ở tr.172.
66. **[In]** Tr.174, BT 5.4: bảng màu ghi "While"; theo giá trị (1, 1, 1) là White. Bài xla-38 ghi chú.
67. **[Quy ước]** Tr.173, BT 5.2: trục ngang chạy từ 0 đến N - 1 nhưng mốc 0,5 đặt tại cột N/2; giá trị đúng tại N/2 chỉ xấp xỉ 0,5, cột chính giữa là (N - 1)/2. Bài tương tự dùng 101 cột.
68. **[Chưa đủ căn cứ]** Tr.175, BT 5.7: ngoài việc chương 5 không trình bày L*a*b* (mục 7), đề không cho điểm trắng. Bài xla-38 dùng công thức theo tài liệu OpenCV và điểm trắng là ảnh của (1, 1, 1) qua ma trận của sách, và đề nghị hỏi giảng viên. Cần giảng viên xác nhận.
69. **[In]** Tr.193: "Hình 6.11 minh họa bộ lọc thông cao Gaussian với bậc 3"; bộ lọc Gaussian (6.34) không có bậc, "bậc 3" là tham số Butterworth của Hình 6.10. Bài xla-08 ghi chú.
70. **[In]** Tr.196: dẫn "phần 4.2.3" cho tách ngưỡng độ sáng; mục 4.2.3 là khôi phục ảnh nhiễu (tr.123), tách ngưỡng là mục 4.1.3 (tr.109). Bài xla-12 ghi chú.
71. **[Chưa đủ căn cứ]** Tr.195-196, Hình 6.12: nhiễu ghi "σ = 0,003" và "σ = 0,01", lời gọi là độ lệch. Hiểu là độ lệch chuẩn trên thang 0..1 thì chưa tới 1 mức xám, không khớp lược đồ nở rộng trong hình; hiểu là phương sai thì khoảng 14 và 26 mức. Sách không nói rõ; bài xla-12 đề nghị hỏi giảng viên. Cần giảng viên xác nhận.
72. **[Chưa đủ căn cứ]** Tr.199, BT 6.2: "đẳng hướng" không được định nghĩa. Hiểu là hướng gradient đúng thì mệnh đề đúng nhờ đối xứng ở 0, 90, ±45 độ (thêm một góc trùng ngẫu nhiên mỗi bậc); hiểu là độ lớn không đổi thì với cạnh bậc thang lấy mẫu tại tâm ô, ngay cả cạnh chéo cũng không đạt (Prewitt 3 và 2,83). Bài xla-42 nêu cả hai. Cần giảng viên xác nhận.
73. **[Chưa đủ căn cứ]** Tr.199-200, BT 6.4 nói "bộ lọc thông cao" rồi mới nhắc Butterworth và Gaussian, không ghi bộ lọc đầu là lý tưởng; BT 6.6 hỏi "độ lớn của các điểm cực đại" mà không nói là chiều cao cột hay độ lớn gradient. Bài xla-42 ghi rõ cách hiểu. Cần giảng viên xác nhận.
74. **[Tính]** Tr.215: Hình 7.4 có khối "Bộ lượng tử" sau bộ dự đoán, tức làm tròn giá trị dự đoán; Hình 7.5 không vẽ khối này, trong khi bộ giải mã phải làm tròn y hệt mới khôi phục đúng. Bài xla-13 làm tròn ở cả hai phía.
75. **[Chưa đủ căn cứ]** Tr.216-217, Hình 7.6 và 7.8: entropy 3,06 và 1,44 bit/điểm ảnh không nói ảnh nào và không cho k1..k4, nên không kiểm lại được. Trên ảnh camera, bài xla-13 đo 4,706 (một chiều) và 4,471 (hệ số khớp nhất). Cần giảng viên xác nhận.
76. **[Tính]** Tr.218: "JPEG giới thiệu chuẩn định dạng ảnh tĩnh vào năm 1987". Theo bài của István Sebestyén trên ITU Journal (2020), nguồn `itu-jpeg-history`, nhóm JPEG lập năm 1986, ITU-T T.81 được thông qua ngày 18/9/1992 và bản ISO/IEC 10918-1 mang năm 1993. Bài xla-14 ghi chú. Đây là mốc năm, đối chiếu với nguồn gốc chứ không phải phép tính.
77. **[Tính]** Tr.220: hệ số DC "cho biết giá trị trung bình của các hệ số trong khối". Với ma trận (7.14), DC bằng 8 lần trung bình các điểm ảnh của khối (sau khi trừ 128). Bài xla-14 ghi chú.
78. **[Tính]** Tr.228-229, ví dụ khối nhiều chi tiết: tính lại từ khối (7.24) thì khớp hai ma trận sách in tiếp theo, nhưng SAD là 876 (sách ghi E2 = 867). Dãy zig-zag in thừa một số 0 ở gần cuối. Danh sách các cặp run, coef ghi (0,-3) ở chỗ phải là (0,-1), (1,-3), rồi dừng ở (1,1) trong khi còn 7 cặp nữa trước EOB; với bảng Huffman chuẩn đầy đủ, khối cần 146 bit, không phải R2 = 104. Ví dụ khối ít chi tiết thì R1 = 44 bit là đúng, sau khi sửa (2,-1) thành (2,1). Kết luận của sách không đổi. Đã kiểm trong thư mục nháp, không chép ma trận vào kho; bài xla-47 ghi chú.
79. **[In]** Tr.231: BT 7.8 dẫn khối "(7.25)" và BT 7.9 dẫn khối "(7.30)", nhưng chương 7 chỉ đánh số tới (7.26) và (7.25) là một ma trận của ví dụ 2. Khối đầu vào của hai ví dụ là (7.19) và (7.24), cùng lệch 6 so với hai số đề dẫn; đề bảo so với ví dụ 1 và 2 nên nhiều khả năng ý đề là hai khối này. Bài xla-48 ghi chú và giải bài tương tự trên hai khối của ảnh camera. Cần giảng viên xác nhận.
80. **[Thư viện]** Tr.263-265, Ví dụ B.8 và B.9: sách viết imfilter thực hiện tích chập, nhưng theo tài liệu MathWorks (nguồn `matlab-docs`) mặc định là tương quan, đệm 0 và trả về cùng kiểu với ảnh vào. Ví dụ B.9 lọc ảnh uint8 rồi mới đổi sang double, nên phần âm của Gc và Gr đã bị cắt về 0; bản mô phỏng trên ảnh camera chỉ giữ 53,9% số điểm cạnh mạnh. Bài xla-52 ghi chú; chưa đối chiếu được bằng MATLAB thật.
81. **[In]** Tr.266-275: Ví dụ B.12 tên là tách cạnh nhưng dùng bộ lọc Butterworth thông thấp, và đặt tâm cu = M/2 lệch một mẫu so với tâm phổ sau fftshift. Chú thích đầu hàm của B.11 và B.12 chép từ ví dụ hình thái. Số Hình B.10 dùng cho hai hình ở tr.269 và tr.271. Chú thích trong B.16 ghi kênh S trong khi mã lọc kênh V. Bài xla-52 ghi chú.
82. **[Quy ước]** Tr.27-30, phần giải phẫu mắt: tr.27 gọi giác mạc là lớp mô trong suốt rồi câu sau nói giác mạc và màng cứng chắn ánh sáng; chữ "mi mắt" ở tr.27-30 nhiều khả năng là thể mi (ciliary body); tr.30 gọi ba loại nón là S, I, L, tài liệu tiếng Anh thường gọi S, M, L. Không ảnh hưởng phép tính; bài xla-16 ghi chú. Cần giảng viên xác nhận.
83. **[In]** Tr.36: công thức độ tương phản in là C = (Lmin - Lmax)/(Lmin + Lmax), nhưng câu sau nói C nằm trong khoảng 0 tới 1. Theo thứ tự in, C luôn âm hoặc bằng 0; thứ tự Lmax - Lmin ở tử số mới cho 0 tới 1. Bài xla-16 dùng thứ tự đó và ghi chú. Trùng với điểm 26.
84. **[Quy ước]** Tr.37-38: sách định nghĩa độ cảm nhận tương phản là chính ngưỡng tương phản, nên Hình 2.13 có đáy ở khoảng 8 chu kỳ/độ; nhiều tài liệu tiếng Anh dùng nghịch đảo của ngưỡng nên đồ thị có đỉnh. Bài xla-16 giải thích cả hai cách đọc.
## Ma trận bài tập đã kiểm chứng

- BT 3.2 (tr.85): I = [[1,2,1,2,1,1],[1,3,3,2,3,1],[1,5,6,5,5,1],[2,5,7,7,4,2],[1,3,3,2,3,1],[1,2,1,1,1,2]].
- BT 6.1 (tr.199): I = [[2,2,1,1],[3,3,2,2],[4,3,3,2],[4,4,4,1]].
- BT 7.7 (tr.230): X = [[7,6,6,6],[6,6,6,5],[6,6,5,5],[6,5,5,4]].

## Bài trên web gắn với giáo trình

Thứ tự trên trang môn học theo thứ tự chương của sách. Bảng này sinh từ `content/curriculum.json`; các ID cũ xla-01 tới xla-14 giữ nguyên để không mất tiến độ và câu trắc nghiệm của người học, nên số ID không theo thứ tự. Mỗi chương còn có nút mở phòng thí nghiệm ảnh `/lab` với phép xử lý tương ứng.

| Thứ tự | ID | Bài | Mục | Trang |
|---|---|---|---|---|
| 1 | xla-15 | Xử lý ảnh là gì | 1.1-1.4 | 17-24 |
| 2 | xla-16 | Ánh sáng và mắt người | 2.1 | 25-38 |
| 3 | xla-17 | Cảm biến ảnh | 2.2 | 38-41 |
| 4 | xla-18 | Lấy mẫu và độ phân giải | 2.3.1 | 41-46 |
| 5 | xla-19 | Lượng tử hóa và mức xám | 2.3.2 | 47-52 |
| 6 | xla-20 | Pixel và ma trận ảnh | 2.4 | 52-55 |
| 7 | xla-01 | Bài tập chương 2 | BT 2.1-2.10 | 56-57 |
| 8 | xla-21 | Cửa sổ trượt: nhân rồi cộng | 3.1 | 59-62 |
| 9 | xla-04 | Cửa sổ đơn vị, đạo hàm và trung bình | 3.1.1-3.1.3 | 62-65 |
| 10 | xla-22 | Ảnh âm tính và luật số mũ | 3.2 | 65-67 |
| 11 | xla-23 | Xói mòn và mở rộng | 3.3.1-3.3.2 | 68-71 |
| 12 | xla-05 | Opening và closing | 3.3.3 | 71-74 |
| 13 | xla-24 | Lược đồ xám | 3.4.1 | 74-76 |
| 14 | xla-03 | Cân bằng lược đồ xám | 3.4.2 | 76-80 |
| 15 | xla-06 | Biến đổi ảnh trong miền tần số | 3.5 | 80-85 |
| 16 | xla-25 | Bài tập chương 3 | BT 3.1-3.10 | 85-87 |
| 17 | xla-26 | Làm mượt: lọc trung bình và lọc Gaussian | 4.1.1 | 90-95 |
| 18 | xla-27 | Lọc trung vị | 4.1.1.3 | 96-97 |
| 19 | xla-28 | Làm mượt trong miền tần số | 4.1.1 | 98-106 |
| 20 | xla-02 | Tăng tương phản và tách ngưỡng | 4.1.2-4.1.3 | 107-110 |
| 21 | xla-29 | Làm đầy lỗ trống và làm mượt biên | 4.1.4-4.1.5 | 110-113 |
| 22 | xla-30 | Mô hình suy giảm và các loại nhiễu | 4.2.1-4.2.2 | 113-123 |
| 23 | xla-07 | Khôi phục ảnh khi chỉ có nhiễu | 4.2.3.1-4.2.3.2 | 123-132 |
| 24 | xla-31 | Lọc thích nghi và nhiễu tuần hoàn | 4.2.3.3-4.2.3.4 | 132-140 |
| 25 | xla-09 | Hàm suy giảm, lọc ngược và lọc Wiener | 4.2.4 | 140-147 |
| 26 | xla-32 | Bài tập chương 4 | BT 4.1-4.13 | 148-150 |
| 27 | xla-33 | Màu sắc và mô hình RGB | 5.1-5.2.1 | 151-155 |
| 28 | xla-34 | CMY và CMYK | 5.2.2 | 155 |
| 29 | xla-35 | Mô hình HSI | 5.2.3 | 156-160 |
| 30 | xla-10 | YCbCr và chuyển đổi giữa các mô hình | 5.2.4 | 161-162 |
| 31 | xla-36 | Xử lý ảnh màu: bù màu, tách ngưỡng, làm mịn | 5.3.1-5.3.4 | 163-170 |
| 32 | xla-37 | Ảnh màu giả | 5.3.5 | 171-172 |
| 33 | xla-38 | Bài tập chương 5 | BT 5.1-5.9 | 173-175 |
| 34 | xla-39 | Cạnh và gradient | 6.1.1 | 178-181 |
| 35 | xla-40 | Roberts, Prewitt và Sobel | 6.1.1 | 180-183 |
| 36 | xla-41 | Toán tử la bàn và Laplace | 6.1.2-6.1.3 | 184-186 |
| 37 | xla-11 | Bộ tách cạnh Canny | 6.1.4 | 186-187 |
| 38 | xla-08 | Tách cạnh trong miền tần số | 6.1.5 | 188-193 |
| 39 | xla-12 | Phân vùng ảnh | 6.2 | 194-198 |
| 40 | xla-42 | Bài tập chương 6 | BT 6.1-6.6 | 199-200 |
| 41 | xla-43 | Vì sao nén được ảnh | 7.1-7.1.3 | 201-207 |
| 42 | xla-44 | Độ đo thông tin và chất lượng ảnh | 7.1.4-7.1.5 | 207-209 |
| 43 | xla-45 | Mã Huffman | 7.2.1 | 210-212 |
| 44 | xla-46 | Mã số học | 7.2.2 | 212-214 |
| 45 | xla-13 | Mã loạt dài và mã dự đoán | 7.2.3-7.2.4 | 214-218 |
| 46 | xla-14 | Chuẩn nén JPEG | 7.3-7.3.1 | 218-224 |
| 47 | xla-47 | Đánh giá chất lượng nén JPEG | 7.3.2 | 224-229 |
| 48 | xla-48 | Bài tập chương 7 | BT 7.1-7.10 | 230-231 |
| 49 | xla-49 | Đọc thêm: tích chập | A.3 | 248-253 |
| 50 | xla-50 | Đọc thêm: biến đổi Fourier | A.1 | 233-245 |
| 51 | xla-51 | Đọc thêm: biến đổi cosin rời rạc | A.2 | 246-247 |
| 52 | xla-52 | Từ MATLAB sang Python | Phụ lục B | 254-275 |
