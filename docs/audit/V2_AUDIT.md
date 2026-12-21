# Đánh giá nội dung cũ và việc đã làm trong đợt V2

Ngày 21/12/2026, nhánh `v2/llm-agent-harness`. Tài liệu này trả lời hai câu: nội dung có sẵn nên giữ, sửa hay gộp thế nào, và đợt V2 đã thêm gì.

## Cách đánh giá

Đánh giá dựa trên cấu trúc, độ dài, tiêu đề, định dạng bài và chỗ trùng với lộ trình mới. Chưa đọc lại từng câu của từng bài cũ để kiểm chứng nội dung; việc đó nằm trong mục "Việc còn lại". Không xóa bài nào, không đổi mã bài hay mã câu hỏi nào.

## Hiện trạng các học phần cũ

| Học phần | Số bài | Định dạng | Phân loại | Ghi chú |
|---|---|---|---|---|
| Xử lý ảnh (xla) | 14 | lecture | Giữ nguyên | Đúng giáo trình, có tính tay, mô phỏng được kiểm thử |
| Python thực dụng | 4 | classic | Giữ, thực hành có code | |
| Data Science | 8 | classic | Giữ, thực hành có code | ml-02 là bài đọc sâu của bài Data leakage |
| ML cơ bản | 14 | classic | Giữ; tách nhỏ dần | Bài mở đầu ngắn nay nằm ở AI căn bản, liên kết vào đây |
| ML nâng cao | 5 | classic | Giữ, đọc thêm | |
| Unsupervised | 5 | classic | Giữ, đọc thêm | |
| Đánh giá mô hình | 3 | classic | Tách nhỏ | ml-17, ml-18 mỗi bài gộp 3 tới 4 chủ đề lớn |
| Time Series và tài chính | 4 | classic | Giữ, đọc thêm | |
| Deep Learning | 20 | classic | Giữ; liên kết chéo | dl-18, dl-19 trùng ý với llm-05; giữ làm bản có code |
| Computer Vision | 17 | classic | Gộp phần trùng | 4 trong 6 bài "Chuyên sâu" trùng chủ đề với Xử lý ảnh: hệ màu, tích chập, tách cạnh, Otsu và hình thái học |
| NLP | 12 | classic | Giữ; liên kết chéo | nlp-09 trùng llm-03, nlp-05 và nlp-11 trùng llm-04 và app-07 |
| GenAI và LLM | 6 | classic | Đã tách thành 3 học phần mới | Mỗi bài cũ gộp nhiều chủ đề; giữ làm thực hành có code |
| Kaggle, MLOps, Paper | 11 | classic | Giữ, đọc thêm | Ngoài lộ trình chính |

Quan sát chung về các bài classic:

- Mỗi bài 2.000 tới 2.500 từ theo một khuôn cố định (bài toán thực tế, lý thuyết đủ dùng, thư viện, workflow, code mẫu, kết quả, AI coding practice, chuyên sâu). Khuôn này hợp để tra cứu và thực hành code, nặng với người mới bắt đầu.
- Nhiều tiêu đề gộp nhiều chủ đề trong một bài, ví dụ "Tool Calling, AI Agents và Agent Workflows". Đây là chỗ lộ trình mới tách thành nhiều bài một ý.
- Một số tiêu đề và tên mục dùng tiếng Anh kiểu Title Case ("Case Study Imbalanced Classification", "AI Coding Practice"). Có thể sửa dần, không đổi mã bài.
- Bài GenAI nhắc tới tính năng và giá của các dịch vụ API. Những chi tiết đó thay đổi nhanh, cần kiểm lại theo tài liệu hiện hành.

## Việc đã làm trong đợt V2

- Trang chủ theo lộ trình 5 bước, trang môn học có mục lục theo phần, phòng mô phỏng, sơ đồ dạng văn bản (sequence, pipeline, stack) chạy được trên điện thoại.
- 5 học phần lộ trình chính, 70 bài dạng lecture, mỗi bài một ý, 3 tới 7 phút:
  - AI căn bản: 8 bài, mỗi bài liên kết tới bài đọc sâu có code ở các học phần cũ.
  - Mô hình ngôn ngữ lớn: 15 bài.
  - Xây ứng dụng với LLM: 15 bài.
  - AI Agent: 11 bài.
  - Agent Harness: 21 bài, có một harness tối giản chạy được (`examples/harness/hns-20.py`) và một ví dụ xuyên suốt.
- 10 mô phỏng mới: tokenizer, đoán token (có chế độ chỉnh temperature và top-p), embedding, attention, cửa sổ ngữ cảnh, tool calling, RAG, vòng lặp agent, gỡ lỗi harness, chiến lược thử lại. Mọi con số trích trong bài được đọc từ mô phỏng đang chạy. Dữ liệu là dữ liệu giả lập, có ghi rõ, không gọi API trả phí.
- Nguồn tham khảo mới đều ghi trong `docs/research/SOURCE_REGISTRY.md`. Số liệu của nhà cung cấp được ghi rõ là do nhà cung cấp báo cáo, kèm ngày kiểm tra.
- Thông tin VNPT AI Hackathon chỉ dùng những gì đã kiểm chứng từ bài báo về mùa 2025. Chưa tìm thấy thể lệ 2026; bài hns-21 nói rõ điều đó.

## Việc còn lại

1. Đọc lại và kiểm chứng nội dung từng bài GenAI cũ (gen-01 tới gen-06), nhất là tên tính năng và giá.
2. Tách ml-17 và ml-18 thành các bài một ý, giữ bài cũ làm bài tổng hợp có code.
3. Với 4 bài "Chuyên sâu" của Computer Vision trùng Xử lý ảnh (cv về hệ màu, tích chập, Sobel và Canny, Otsu và hình thái học): thêm liên kết sang bài xla tương ứng, cân nhắc chuyển thành phần đọc thêm.
4. Thêm câu hỏi trắc nghiệm cho các bài lộ trình mới nếu chủ dự án muốn (hiện chỉ có câu tự kiểm tra kèm lời giải trong bài).
5. Sửa dần tiêu đề Title Case tiếng Anh ở các bài classic.
