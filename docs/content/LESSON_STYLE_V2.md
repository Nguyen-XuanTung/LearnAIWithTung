# Cách viết bài cho lộ trình chính (AI căn bản, LLM, Ứng dụng LLM, AI Agent, Agent Harness)

Tài liệu ngắn để mọi bài mới viết cùng một giọng. Quy tắc chung về tiếng Việt, dấu gạch và công thức vẫn theo `AGENTS.md` và `VIETNAMESE_STYLE_GUIDE.md`.

## Giọng văn

- Như một anh chị khóa trên giải thích cho sinh viên năm hai: gọi người đọc là "bạn", câu ngắn, nói thẳng.
- Giả định người đọc chưa biết khái niệm đang học. Không giả định họ phải thành chuyên gia.
- Ví dụ trước, định nghĩa sau. Trực giác trước, công thức sau, và chỉ đưa công thức khi nó giúp hiểu.
- Ví dụ lấy từ thứ người đọc đã dùng: Claude Code, Codex, Antigravity, ChatGPT, một website học tập, bài tập trên lớp.
- Giữ thuật ngữ tiếng Anh cần để đọc tài liệu quốc tế, viết cạnh từ tiếng Việt ở lần đầu: cửa sổ ngữ cảnh (context window).
- Không văn quảng cáo, không khẩu hiệu, không khen sản phẩm. Nêu tên sản phẩm chỉ để làm ví dụ.
- Đơn giản hóa nhưng không được sai. Chỗ nào đang đơn giản hóa thì nói rõ.

## Một bài

- Một ý chính, đọc trong 3 đến 7 phút (khoảng 500 đến 1100 chữ phần chính).
- Sau bài, người đọc trả lời được: đây là gì, vì sao cần, hoạt động đại khái thế nào, gặp ở đâu, cần lưu ý gì. Không bắt buộc đặt năm câu đó thành năm tiêu đề.
- Ba mức nội dung:
  - Cốt lõi: phần văn chính.
  - Minh họa: sơ đồ (`sequence`, `pipeline`, `stack`), mô phỏng (`sim`), bảng so sánh.
  - Đào sâu: `> [!deep] Đào sâu: ...`, gập sẵn, đọc bỏ qua vẫn hiểu bài.
- Cuối bài: mục "Tự kiểm tra" với 2 đến 3 câu hỏi có ý nghĩa, lời giải gập trong `> [!solution]`.
- Nguồn đặt trong `> [!sources]` ở cuối cùng, chỉ những nguồn đã kiểm tra được.
- Nối bài khác bằng tên bài và đường dẫn `/#/lesson/<id>`, không viết "bài trước", "bài sau".

## Khối đặc biệt

    ```sequence
    actors: Bạn, Harness, Mô hình
    Bạn -> Harness: yêu cầu
    Harness -> Mô hình: prompt + công cụ
    Mô hình --> Harness: gọi `read_file`
    Harness: kiểm tra quyền
    caption: Một lượt gọi công cụ
    ```

- `->` mũi tên liền, `-->` mũi tên đứt (thường là trả lời), `Tên: ...` là ghi chú trên một bên. Tối đa 5 bên.
- `pipeline`: mỗi dòng `Tên hộp | ghi chú`, dấu `*` ở đầu để tô đậm, `loop:` cho mũi tên quay lại. Tối đa 7 hộp.
- `stack`: các lớp lồng nhau, lớp ngoài cùng viết trước. Tối đa 6 lớp.
- `> [!warn] Cần lưu ý` cho những bẫy hay gặp. `> [!note] Tiêu đề` cho ghi chú phụ.

## Thông tin chưa kiểm chứng

- Không bịa trích dẫn, benchmark, tính năng hay kết quả. Không có nguồn thì không viết như sự thật.
- Thông tin về cuộc thi (VNPT AI Hackathon) tách riêng khỏi kiến thức chung, ghi rõ nguồn và ngày kiểm tra. Thể lệ năm nay chưa công bố thì nói là chưa công bố.
- Tính năng sản phẩm thay đổi nhanh: viết về cơ chế chung, nêu sản phẩm như ví dụ và ghi thời điểm khi cần.

## Mô phỏng

- Mọi mô phỏng chạy cục bộ, không gọi API trả phí, và ghi rõ là mô phỏng.
- Logic tính toán nằm trong `src/sims/math/*.ts` và có unit test.
