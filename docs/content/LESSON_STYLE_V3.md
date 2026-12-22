# Chuẩn bài học V3: hình trước, chữ ngắn

Đợt V3 làm lại mọi môn đã đăng, trừ Xử lý ảnh (giữ nguyên, chỉ sửa lỗi thật và phần hiển thị dùng chung). Giọng văn vẫn theo `LESSON_STYLE_V2.md`; quy tắc tiếng Việt, dấu gạch và công thức theo `AGENTS.md`. Tệp này chỉ nói phần mới.

## Thứ tự một bài

1. Tình huống: một đến ba câu, một bài toán cụ thể người đọc gặp được.
2. Hình chính ngay sau tình huống: hình tính từ dữ liệu thật hoặc sơ đồ, nhìn vào là thấy ý của bài.
3. Giải thích ngắn: đoạn một đến ba câu.
4. Ví dụ tính tay với số nhỏ, khớp với số trên hình.
5. Công thức, sau khi đã có ví dụ; giải thích ký hiệu bằng lời.
6. Hình hoặc mô phỏng khi đổi tham số, nếu nó giúp thấy điều mà hình tĩnh không cho thấy.
7. "Khi nào dùng" hoặc "Cần lưu ý": giới hạn và lỗi hay gặp.
8. "Tự kiểm tra": hai đến bốn câu, lời giải gập trong `> [!solution]`.
9. "Thực hành với code" (không bắt buộc): `snippet` và `output` từ file ví dụ đã chạy.
10. `> [!deep] Đào sâu: ...` cho phần lý thuyết dài, rồi `> [!sources]` cuối cùng.

Bài cũ dạng `classic` được chuyển sang `format: lecture`. Câu trắc nghiệm, bài tập lập trình, file ví dụ và notebook giữ nguyên ID; trang bài tự gập chúng ở cuối.

## Độ dài

- Phần đọc chính dưới khoảng 700 âm tiết, tức khoảng 4 phút. `scripts/v3_review.py` đo con số này: bỏ code, output, hình, công thức hiển thị, các khối gập và mục "Thực hành với code".
- Một đoạn văn không quá ba câu. Bảng rộng hơn ba cột thì đổi thành danh sách hoặc hình, vì điện thoại 390 px không chứa nổi.

## Hình

- Vẽ bằng `scripts/gen_figures.py <nhóm>`; mỗi môn một module trong `scripts/figlib/` (ml, dl, llm, agent...). Ảnh ghi vào `public/images/fig/<nhóm>/`, kèm `figures.json` ghi kích thước và các con số hình đang thể hiện.
- Số trên hình phải đến từ tính toán thật:
  - lấy hàm của file ví dụ qua `figlib.example(course, lesson)`;
  - hoặc đọc chính dữ liệu của mô phỏng (`llmData.ts`, `agent.ts`, `curvedDataset` của KNN);
  - khi phải huấn luyện lại một mô hình, so độ chính xác với stdout đã ghi của file ví dụ và dừng nếu lệch (xem `figlib/dl.py`).
- Không dùng ảnh do AI tạo để thay cho kết quả tính toán, dự đoán, ranh giới, biểu đồ hay ma trận.
- Chữ trong hình to (11 pt trở lên ở khổ 4,6 inch) và ít; số chi tiết để trong chú thích. Số thập phân dùng dấu phẩy (`figlib.pct`). Màu dữ liệu: xanh chấm tròn và cam ô vuông, luôn có chú giải.
- Khối `figure` có thể bỏ chú thích riêng của ảnh nếu chỉ có một ảnh; chú thích chung khi đó làm chữ thay thế. `phone: 1` xếp một cột trên điện thoại.

## Tương tác

- Mô phỏng mới viết vào `src/sims/` như trước, có kiểm thử số.
- Phòng thực hành cũ (`src/visualizations`) nhúng tại chỗ bằng khối `playground` với id của nó; chỉ dùng khi nó thật sự giúp, và sửa lời hướng dẫn nếu sai.

## Code và kết quả

- Dòng `output` phải lặp lại được trên máy khác. Không trích chữ số sai số làm tròn (từ `1e-7` trở xuống, `validate_content.py` báo lỗi), không trích số mất mát hay độ chính xác sau khi huấn luyện bằng số thực; nêu những số đó trong lời với chữ "khoảng" và nói vì sao có thể lệch.
- Đoạn code dài quá 14 dòng tự thu gọn, người đọc bấm "Xem toàn bộ" để mở.

## Sau mỗi bài

1. Chạy `validate_content.py`, `lint_vietnamese.py`, `validate_math.mjs`.
2. Xem bài ở 390 px và 1440 px: không tràn ngang, không lỗi console, hình đọc được.
3. Ghi trạng thái vào `docs/audit/v3_status.json` (status, before, done, visual, quick, limits) rồi chạy `scripts/v3_review.py` để cập nhật `docs/audit/V3_CURRICULUM_REVIEW.md`.
