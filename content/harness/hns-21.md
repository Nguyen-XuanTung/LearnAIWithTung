---
id: hns-21
title: Đọc kiến trúc có sẵn và chuẩn bị cho hackathon
format: lecture
---

Khóa học tới đây đã đi qua từng bộ phận của một harness. Bài cuối làm hai việc. Thứ nhất, cho bạn một bộ câu hỏi để đọc bất kỳ harness nào có sẵn, từ Claude Code tới một dự án mã nguồn mở. Thứ hai, tách bạch những gì đã kiểm chứng được về VNPT AI Hackathon với những gì chưa biết, và cách chuẩn bị không phụ thuộc vào thể lệ.

## Đọc một harness có sẵn

Một số harness mã nguồn mở bạn có thể đọc trực tiếp: Codex CLI của OpenAI, Gemini CLI của Google, SWE-agent của nhóm Princeton. Kho mã của chúng lớn, đọc từ đầu tới cuối không hiệu quả. Hãy đọc có mục đích, với mười câu hỏi:

| Câu hỏi | Tìm gì trong mã | Bài liên quan |
|---|---|---|
| Vòng lặp nằm ở đâu, dừng khi nào? | vòng `while` quanh lời gọi mô hình, lý do dừng | [Vòng đời một lần chạy](/#/lesson/hns-03) |
| Công cụ khai báo thế nào? | danh sách công cụ, lược đồ tham số | [Tool registry, dispatcher và tool result](/#/lesson/hns-04) |
| Kết quả công cụ có được cắt gọn không? | giới hạn số dòng, số ký tự | [Tool registry, dispatcher và tool result](/#/lesson/hns-04) |
| Prompt được lắp từ những gì? | system prompt, file ghi chú dự án, thông tin môi trường | [Lắp prompt](/#/lesson/hns-05) |
| Context quá dài thì làm gì? | tóm tắt, xóa kết quả cũ | [Context và compaction](/#/lesson/hns-06) |
| Trạng thái lưu ở đâu, chạy tiếp được không? | file phiên làm việc, checkpoint | [Checkpoint và resume](/#/lesson/hns-13) |
| Ai quyết định được làm gì? | luật quyền, chế độ phê duyệt | [Quyền và phê duyệt](/#/lesson/hns-11) |
| Lệnh chạy ở đâu? | sandbox, container | [Sandbox và container](/#/lesson/hns-10) |
| Lỗi được xử lý ra sao? | thử lại, timeout | [Retry, timeout và khôi phục lỗi](/#/lesson/hns-14) |
| Có ghi log, có kiểm tra kết quả không? | nhật ký, trace, bước kiểm tra | [Logging, tracing và observability](/#/lesson/hns-17) |

Mẹo thực tế: tìm chỗ gọi API của mô hình trước, rồi lần ngược ra vòng lặp bao quanh nó. Tìm nơi xử lý phản hồi có yêu cầu gọi công cụ, từ đó lần tới bộ điều phối. Nhiều câu trả lời cũng có sẵn trong tài liệu sản phẩm: trang về quyền, về sandbox, về file cấu hình. Đọc tài liệu trước, đọc mã để kiểm chứng.

## VNPT AI Hackathon: những gì đã kiểm chứng

> [!note] Thông tin cuộc thi, kiểm tra ngày 21/12/2026
> **Mùa 2025.** Theo báo Đại biểu Nhân dân (31/12/2025), VNPT AI Hackathon 2025 có chủ đề "Age of AInicorns", khép lại ngày 29/12/2025 sau hơn một tháng thi đấu, với hơn 400 đội đăng ký trong 20 ngày. Cuộc thi có hai đường đua. Track 1 The Dreamer là không gian sáng tạo mở. Track 2 The Builder dành cho các đội am hiểu sâu về mô hình ngôn ngữ lớn: dựa trên mô hình ngôn ngữ lớn tiếng Việt của VNPT AI, các đội tối ưu để mô hình hiểu và trả lời những câu hỏi rất sâu trong nhiều lĩnh vực, qua hai vòng Public Test và Private Test. Quán quân The Builder là đội VNBrain2, tiếp theo là The Flash và Oversitting. Tổng giải thưởng 1,1 tỷ đồng.
>
> **Mùa 2026.** Tại ngày kiểm tra, mình chưa tìm thấy thể lệ chính thức của mùa 2026 trên các nguồn công khai. Bài này không đoán nội dung thể lệ. Khi thể lệ được công bố, hãy đọc bản chính thức của ban tổ chức.

Bài báo không mô tả chi tiết đề bài hay cách chấm của Track 2. Vì vậy đừng coi bất kỳ chi tiết nào khác, kể cả trong khóa học này, là thể lệ.

## Những câu cần hỏi khi thể lệ ra

Dù đề bài là gì, nếu nó yêu cầu xây một hệ thống quanh một mô hình được cấp sẵn, những câu hỏi sau quyết định cách bạn thiết kế harness:

- Mô hình nào được dùng, gọi qua đâu, có giới hạn số lần gọi, token, thời gian không?
- Có được dùng công cụ ngoài, Internet, dữ liệu ngoài, mô hình khác không?
- Đầu vào là gì, đầu ra phải ở định dạng nào, nằm ở đâu?
- Nộp mã nguồn để ban tổ chức chạy, hay nộp kết quả? Nếu họ chạy, môi trường chạy là gì?
- Chấm theo gì: đáp án đúng sai, trạng thái cuối, người chấm, hay kết hợp?
- Bộ test công khai và bộ test kín khác nhau thế nào?

Câu cuối quan trọng hơn vẻ ngoài của nó. Năm 2025, Track 2 có vòng Public Test và Private Test. Một hệ thống được tinh chỉnh quá sát bộ công khai có thể tụt hạng ở bộ kín, đúng như cảnh báo trong bài [Đánh giá agent bằng trạng thái cuối](/#/lesson/hns-19).

## Chuẩn bị mà không phụ thuộc thể lệ

Những việc dưới đây có ích với gần như mọi đề bài xây hệ thống quanh LLM, và không cần trả tiền API:

1. **Có sẵn một harness tối giản của riêng nhóm**, như bài [Một harness tối giản](/#/lesson/hns-20), và tập gắn một mô hình mở chạy trên máy qua Ollama.
2. **Dựng bộ đánh giá trước khi tối ưu.** Vài chục câu hỏi hoặc nhiệm vụ mẫu, kèm cách chấm tự động. Không có bộ này, mọi thay đổi chỉ là cảm tính.
3. **Ghi log từ ngày đầu.** Khi điểm giảm, bạn cần biết lượt nào, câu nào hỏng.
4. **Chú ý tiếng Việt.** Mã hóa ký tự khi đọc ghi file, số token của câu tiếng Việt, cách mô hình xử lý dấu. Xem [Token và tokenizer](/#/lesson/llm-03).
5. **Tính ngân sách.** Nếu mô hình được cấp có hạn mức, mỗi lần chạy bộ đánh giá tốn bao nhiêu lần gọi? Xem [Ngân sách bước, token và chi phí](/#/lesson/hns-15).
6. **Chia việc trong nhóm theo bộ phận harness.** Một người lo công cụ và dữ liệu, một người lo prompt và context, một người lo đánh giá và log. Mỗi người sở hữu một phần rõ ràng.

## Tự kiểm tra

**1.** Bạn mở kho mã của một harness mã nguồn mở lần đầu. Ba thứ bạn tìm trước tiên là gì, và vì sao?

> [!solution] Lời giải
> Một gợi ý: chỗ gọi API mô hình, vì từ đó lần ra vòng lặp; nơi xử lý yêu cầu gọi công cụ, vì đó là bộ điều phối và thường chứa luôn kiểm tra quyền; và điều kiện dừng, vì nó cho biết harness tin mô hình tới mức nào. Ba chỗ đó cho bạn bộ khung, các phần khác gắn vào quanh nó.

**2.** Vì sao việc cuộc thi có bộ test công khai và bộ test kín ảnh hưởng tới cách bạn tinh chỉnh hệ thống?

> [!solution] Lời giải
> Nếu chỉ nhìn điểm bộ công khai mà sửa prompt hay luật cho từng câu sai, hệ thống dễ khớp quá mức với đúng những câu đó. Bộ kín có câu khác, điểm có thể giảm. Nên giữ riêng một phần dữ liệu tự tạo không dùng khi tinh chỉnh, và ưu tiên những thay đổi cải thiện đều trên nhiều loại câu.

**3.** Câu nào dưới đây đã được kiểm chứng trong bài, câu nào chưa: (a) Track 2 mùa 2025 dựa trên mô hình ngôn ngữ lớn tiếng Việt của VNPT AI; (b) mùa 2026 bắt buộc dùng agent; (c) mùa 2025 có hơn 400 đội đăng ký.

> [!solution] Lời giải
> (a) và (c) có trong bài báo đã dẫn. (b) chưa được kiểm chứng: tại ngày kiểm tra chưa có thể lệ chính thức mùa 2026, nên không nói được gì về điều đó.

> [!sources]
> - Anh Đức, Báo Đại biểu Nhân dân, [Tìm ra quán quân đường đua AI tỷ đồng VNPT AI Hackathon 2025](https://daibieunhandan.vn/tim-ra-quan-quan-duong-dua-ai-ty-dong-vnpt-ai-hackathon-2025-10402372.html), 31/12/2025.
> - OpenAI, [Codex CLI](https://github.com/openai/codex), kho mã trên GitHub.
> - Google, [Gemini CLI](https://github.com/google-gemini/gemini-cli), kho mã trên GitHub.
> - Yang và cộng sự, [SWE-agent](https://arxiv.org/abs/2405.15793), NeurIPS 2024.
