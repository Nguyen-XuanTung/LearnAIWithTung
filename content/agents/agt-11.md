---
id: agt-11
title: Khi nào không nên dùng agent
format: lecture
---

Sau mười bài về agent, bài cuối nói điều ngược lại: rất nhiều việc không nên giao cho agent. Không phải vì agent kém, mà vì có công cụ khác rẻ hơn, nhanh hơn, đáng tin hơn cho những việc đó. Biết khi nào không dùng là một phần của việc dùng tốt.

## Sáu trường hợp nên chọn cách khác

**1. Việc làm được bằng một script.** Đổi tên 500 file theo một quy tắc, tính tổng một cột, chuyển định dạng ảnh. Một đoạn code vài dòng chạy đúng mọi lần, trong vài giây, không tốn token. Bạn có thể nhờ mô hình *viết* script đó, nhưng đừng để agent *làm thay* script đó mỗi lần.

Tính tay với số giả định: agent đổi tên từng file một và làm đúng mỗi file với xác suất 99,9%. Xác suất cả 500 file đều đúng là $0{,}999^{500} \approx 0{,}61$. Nghĩa là $1 - 0{,}61 = 0{,}39$: cứ khoảng 5 lần chạy thì 2 lần có ít nhất một file bị đặt sai tên, và bạn phải tìm xem đó là file nào.

![Đường xác suất cả lô đúng giảm khi số file tăng: 0,61 ở 500 file nếu mỗi file đúng 99,9%, chỉ 0,007 nếu mỗi file đúng 99%](/images/fig/harness/script-vs-agent.png "Xác suất agent làm đúng cả lô, coi mỗi file là một lần thử độc lập. Số liệu giả định.")

Script thì khác: cùng đầu vào cho cùng kết quả mọi lần. Kiểm script trên vài file mẫu là biết nó đúng hay sai với cả kiểu file đó, không phải trông vào may rủi ở mỗi lần chạy.

**2. Câu hỏi một lần là xong.** Giải thích một khái niệm, dịch một đoạn, tóm tắt một bài. Một lần gọi mô hình là đủ. Thêm vòng lặp chỉ thêm độ trễ và chi phí.

**3. Hành động không đảo ngược được mà không có người kiểm soát.** Chuyển tiền, xóa dữ liệu thật, gửi thông báo tới hàng nghìn người. Nếu không có bước duyệt của người hoặc không có cách hoàn tác, đừng để agent tự làm.

**4. Không có cách kiểm tra kết quả.** Nếu không ai và không gì kiểm tra được agent làm đúng hay sai, bạn sẽ không biết khi nào nó sai. Với việc quan trọng, đó là rủi ro không đáng chấp nhận.

**5. Cần nhanh và rẻ ở quy mô lớn.** Phân loại hàng triệu bình luận mỗi ngày cần một lần gọi mô hình nhỏ cho mỗi bình luận, hoặc một mô hình phân loại chuyên biệt, không cần agent nhiều vòng.

**6. Quyết định cần giải thích được và chịu trách nhiệm.** Xét học bổng, chấm điểm, quyết định tín dụng. Đường đi của agent khó lặp lại và khó giải thích. Những quyết định ảnh hưởng tới người khác cần quy trình rõ ràng và người chịu trách nhiệm.

## Thứ tự chọn nhanh

```pipeline
Script được không? | được thì viết script
Một lần gọi đủ không? | đủ thì gọi một lần
Biết trước các bước? | biết thì làm workflow
*Agent | khi các bước chỉ rõ ra lúc đang làm
caption: Hỏi lần lượt từ ô đầu. Dừng ở ô đầu tiên trả lời được.
```

Bài [Workflow hay agent](/#/lesson/agt-06) đi kỹ hơn vào ranh giới giữa hai ô cuối. Bài [Một lần gọi, RAG hay agent](/#/lesson/app-15) nhìn cùng câu hỏi từ phía người xây ứng dụng.

> [!warn] Cẩn thận với chữ "agent" trong quảng cáo
> Nhiều sản phẩm gắn chữ agent cho một chatbot bình thường hoặc một workflow cố định. Điều đó không sai về kỹ thuật, nhưng đừng để cái tên quyết định thiết kế của bạn. Hỏi: nhiệm vụ của mình có cần mô hình tự quyết bước tiếp theo không?

## Tự kiểm tra

**1.** Mỗi sáng bạn cần tải bảng điểm danh từ hệ thống của trường, lọc sinh viên vắng quá 3 buổi và gửi email nhắc. Có nên dùng agent không?

> [!solution] Lời giải
> Không cần. Các bước cố định, quy tắc rõ ràng: một script chạy theo lịch là đủ, đáng tin hơn và không tốn tiền. Mô hình có thể giúp viết script, hoặc viết mẫu email một lần.

**2.** Một startup muốn agent tự duyệt hoàn tiền cho khách dưới 500.000 đồng mà không có người xem. Bạn góp ý gì?

> [!solution] Lời giải
> Hoàn tiền là hành động có hậu quả tài chính và khó thu hồi. Nếu vẫn muốn tự động, nên có quy tắc cứng bằng code (giới hạn số tiền, số lần mỗi khách, điều kiện đơn hàng), agent chỉ đề xuất trong khung đó, có nhật ký đầy đủ, kiểm tra ngẫu nhiên định kỳ, và cảnh giác với khách cố tình viết yêu cầu để lừa agent.

**3.** Giả sử agent tốt hơn hẳn, đúng mỗi file với xác suất 99,99%. Xác suất một lô 500 file đều đúng là bao nhiêu? Nếu việc này chạy mỗi ngày trong 30 ngày, xác suất cả tháng không có lỗi nào là bao nhiêu?

> [!solution] Lời giải
> Một lô: $0{,}9999^{500} \approx 0{,}951$, tức khoảng 1 lần trong 20 lần chạy vẫn có file sai. Cả tháng: $0{,}951^{30} \approx 0{,}22$. Với việc lặp lại đều đặn, chỉ cần một xác suất lỗi nhỏ là cuối cùng sẽ gặp lỗi, nên script vẫn là lựa chọn đúng.

> [!sources]
> - Anthropic, [Building effective agents](https://www.anthropic.com/engineering/building-effective-agents), 12/2024.
> - OWASP, [Top 10 for LLM Applications 2025](https://genai.owasp.org/llm-top-10/), mục về quyền hạn quá mức (excessive agency).
