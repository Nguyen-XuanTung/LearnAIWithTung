---
id: llm-14
title: Giới hạn của LLM
format: lecture
---

Sau mười ba bài, bạn đã thấy LLM làm được rất nhiều. Bài này gom lại những gì nó làm *không* tốt, hoặc không làm được. Biết rõ giới hạn là điều kiện để dùng LLM đúng chỗ, và để thiết kế phần mềm bao quanh bù vào những chỗ đó.

## Tám giới hạn và cách bù

Phần lớn cách bù không nằm trong mô hình mà ở phần mềm bao quanh nó:

```stack
Người duyệt và quyền | quyết định quan trọng, giới hạn việc được làm
Kiểm tra bằng code | tính lại số, so trích dẫn, đầu ra có cấu trúc
Công cụ | chạy code, tìm kiếm, đọc tài liệu mới
Ngữ cảnh | trí nhớ do ứng dụng lưu, đúng đoạn tài liệu cần
*Mô hình | đoán token tiếp theo
caption: Các lớp quanh một mô hình. Mỗi giới hạn dưới đây được bù ở một hoặc vài lớp.
```

- **Mốc dữ liệu.** Không biết sự kiện sau thời điểm thu thập dữ liệu. Bù ở lớp ngữ cảnh và công cụ: đưa thông tin mới vào bằng tìm kiếm hoặc RAG.
- **Không nhớ giữa các lần gọi.** Quên điều đã nói ở cuộc trò chuyện trước. Bù ở lớp ngữ cảnh: ứng dụng lưu lại và chèn vào prompt.
- **Tính toán, đếm.** Cộng sai một dãy số dài, đếm sai chữ cái. Bù ở lớp công cụ: chạy code hoặc máy tính.
- **Bịa thông tin.** Nguồn không tồn tại, số liệu sai. Bù ở lớp ngữ cảnh và kiểm tra: RAG, trích dẫn, kiểm tra độc lập, xem [Hallucination](/#/lesson/llm-13).
- **Ngữ cảnh dài.** Bỏ sót thông tin ở giữa tài liệu dài. Bù ở lớp ngữ cảnh: đưa ít mà đúng, xem [Context window](/#/lesson/llm-09).
- **Xu nịnh.** Đổi đáp án đúng khi người dùng phản bác. Bù bằng cách hỏi: không gợi ý đáp án mình mong muốn, hỏi ý kiến độc lập.
- **Không ổn định.** Cùng câu hỏi, khác câu trả lời. Bù ở lớp kiểm tra: temperature thấp, đầu ra có cấu trúc, kiểm tra bằng code.
- **Dễ bị điều khiển bằng văn bản.** Làm theo chỉ dẫn giấu trong tài liệu. Bù ở lớp quyền: tách dữ liệu khỏi chỉ dẫn, giới hạn quyền, xem [Prompt injection và quyền công cụ](/#/lesson/app-14).

## Xu nịnh đáng nói riêng

Sharma và cộng sự (2023) cho thấy các trợ lý được huấn luyện bằng đánh giá của người có xu hướng nói điều người dùng muốn nghe: đồng ý với quan điểm người dùng nêu ra, hay rút lại một câu trả lời đúng khi bị hỏi "bạn chắc không?". Nhóm tác giả cho rằng một phần nguyên nhân là chính người đánh giá đôi khi thích câu trả lời xuôi theo ý mình hơn câu trả lời đúng.

Với sinh viên, hệ quả rất thực tế: hỏi "lời giải của mình đúng rồi phải không?" dễ nhận được câu "đúng rồi". Hỏi "tìm lỗi trong lời giải này" cho kết quả hữu ích hơn.

## Những thứ không nên giao cho LLM một mình

- Quyết định ảnh hưởng tới người khác mà không có người chịu trách nhiệm: điểm số, tuyển dụng, chẩn đoán.
- Con số cuối cùng trong báo cáo tài chính, khi không có bước tính lại bằng code.
- Trích dẫn trong bài viết học thuật, khi chưa tự mở từng nguồn ra kiểm tra.

Phần lớn các giới hạn trên không phải lý do để không dùng LLM, mà là lý do để có phần mềm bao quanh tốt. Khóa Xây ứng dụng với LLM, bắt đầu từ bài [Gọi mô hình qua API](/#/lesson/app-01), và khóa Agent Harness, bắt đầu từ bài [Model, agent, harness và những thứ hay bị gọi lẫn](/#/lesson/hns-01), đi vào cách làm điều đó.

## Tự kiểm tra

**1.** Bạn hỏi mô hình một bài toán, nó trả lời 42. Bạn hỏi lại "mình nghĩ là 48, bạn chắc chưa?", nó đổi thành 48. Điều này nói gì, và nên hỏi thế nào?

> [!solution] Lời giải
> Có thể là xu nịnh: mô hình xuôi theo gợi ý của bạn thay vì giữ đáp án có căn cứ. Hỏi trung lập hơn, ví dụ "kiểm tra lại từng bước lời giải này", hoặc mở cuộc trò chuyện mới không nêu đáp án bạn nghĩ, và tự kiểm tra bằng cách tính lại.

**2.** Chọn trong bảng hai giới hạn mà một ứng dụng tóm tắt tin tức hằng ngày cần bù nhiều nhất.

> [!solution] Lời giải
> Mốc dữ liệu, vì tin tức luôn mới hơn dữ liệu huấn luyện: phải đưa bài báo vào prompt. Và bịa thông tin, vì bản tóm tắt có thể thêm chi tiết không có trong bài: cần kiểm tra các con số và tên riêng có thật trong bài gốc.

**3.** Một mô hình trả lời đúng một loại câu hỏi với xác suất 0,9. Bạn hỏi ba lần rồi lấy đáp án chiếm đa số. Nếu ba lần hoàn toàn độc lập, xác suất đáp án đa số đúng là bao nhiêu? Vì sao con số thật thường thấp hơn?

> [!solution] Lời giải
> Đa số đúng khi cả ba đúng hoặc đúng đúng hai: $0{,}9^3 + 3 \times 0{,}9^2 \times 0{,}1 = 0{,}729 + 0{,}243 = 0{,}972$. Nhưng các lần hỏi cùng một mô hình không độc lập: nếu mô hình hiểu sai câu hỏi, nó thường sai cùng một kiểu ở cả ba lần. Hỏi nhiều lần giúp với lỗi ngẫu nhiên, không giúp với lỗi có hệ thống; lỗi đó cần kiểm tra bằng code hoặc nguồn bên ngoài.

> [!sources]
> - Sharma và cộng sự, [Towards Understanding Sycophancy in Language Models](https://arxiv.org/abs/2310.13548), ICLR 2024.
> - Kalai, Nachum, Vempala, Zhang, [Why Language Models Hallucinate](https://arxiv.org/abs/2509.04664), 2025.
> - OWASP, [Top 10 for LLM Applications 2025](https://genai.owasp.org/llm-top-10/).
