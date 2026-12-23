---
id: hns-21
title: Đọc kiến trúc có sẵn và chuẩn bị cho hackathon
format: lecture
---

Khóa học tới đây đã đi qua từng bộ phận của một harness. Bài cuối làm hai việc. Thứ nhất, cho bạn một bộ câu hỏi để đọc bất kỳ harness nào có sẵn, từ Claude Code tới một dự án mã nguồn mở. Thứ hai, tách bạch những gì đã kiểm chứng được về VNPT AI Hackathon với những gì chưa biết, và cách chuẩn bị không phụ thuộc vào thể lệ.

## Đọc một harness có sẵn

Một số harness mã nguồn mở bạn có thể đọc trực tiếp: Codex CLI của OpenAI, Gemini CLI của Google, SWE-agent của nhóm Princeton. Kho mã của chúng lớn, đọc từ đầu tới cuối không hiệu quả. Hãy đọc có mục đích, với mười câu hỏi:

1. **Vòng lặp nằm ở đâu, dừng khi nào?** Tìm vòng `while` quanh lời gọi mô hình và các lý do dừng. Xem [Vòng đời một lần chạy](/#/lesson/hns-03).
2. **Công cụ khai báo thế nào?** Tìm danh sách công cụ và lược đồ tham số. Xem [Tool registry, dispatcher và tool result](/#/lesson/hns-04).
3. **Kết quả công cụ có được cắt gọn không?** Tìm giới hạn số dòng, số ký tự, cũng trong bài đó.
4. **Prompt được lắp từ những gì?** Tìm system prompt, file ghi chú dự án, thông tin môi trường. Xem [Lắp prompt](/#/lesson/hns-05).
5. **Context quá dài thì làm gì?** Tìm chỗ tóm tắt, xóa kết quả cũ. Xem [Context và compaction](/#/lesson/hns-06).
6. **Trạng thái lưu ở đâu, chạy tiếp được không?** Tìm file phiên làm việc, checkpoint. Xem [Checkpoint và resume](/#/lesson/hns-13).
7. **Ai quyết định được làm gì?** Tìm luật quyền, chế độ phê duyệt. Xem [Quyền và phê duyệt](/#/lesson/hns-11).
8. **Lệnh chạy ở đâu?** Tìm sandbox, container. Xem [Sandbox và container](/#/lesson/hns-10).
9. **Lỗi được xử lý ra sao?** Tìm thử lại, timeout. Xem [Retry, timeout và khôi phục lỗi](/#/lesson/hns-14).
10. **Có ghi log, có kiểm tra kết quả không?** Tìm nhật ký, trace, bước kiểm tra. Xem [Logging, tracing và observability](/#/lesson/hns-17).

Mẹo thực tế: đi theo đúng đường một lượt chạy đi qua mã.

```pipeline
Đọc tài liệu | trang về quyền, sandbox, file cấu hình
*Tìm chỗ gọi API mô hình | thường chỉ có một vài chỗ
Lần ngược ra vòng lặp | vòng bao quanh lời gọi đó
Tìm chỗ xử lý yêu cầu gọi công cụ | đó là bộ điều phối
Đọc kiểm tra quyền và thử lại | thường nằm trong bộ điều phối
Đọc điều kiện dừng | harness tin mô hình tới mức nào
caption: Thứ tự đọc một harness lạ. Tài liệu cho câu trả lời nhanh, mã nguồn để kiểm chứng.
```

## VNPT AI Hackathon: những gì đã kiểm chứng

> [!note] Thông tin cuộc thi, kiểm tra ngày 23/12/2026
> **Mùa 2025.** Theo báo Đại biểu Nhân dân (31/12/2025), VNPT AI Hackathon 2025 có chủ đề "Age of AInicorns", khép lại ngày 29/12/2025 sau hơn một tháng thi đấu, với hơn 400 đội đăng ký trong 20 ngày. Cuộc thi có hai đường đua. Track 1 The Dreamer là không gian sáng tạo mở. Track 2 The Builder dành cho các đội am hiểu sâu về mô hình ngôn ngữ lớn: dựa trên mô hình ngôn ngữ lớn tiếng Việt của VNPT AI, các đội tối ưu để mô hình hiểu và trả lời những câu hỏi rất sâu trong nhiều lĩnh vực, qua hai vòng Public Test và Private Test. Quán quân The Builder là đội VNBrain2, tiếp theo là The Flash và Oversitting. Tổng giải thưởng 1,1 tỷ đồng.
>
> **Mùa 2026.** Theo tin của Khoa CNTT 2, PTIT cơ sở TP.HCM (15/12/2026) và của Đại học Kinh tế Quốc dân (19/12/2026), VNPT đã phát động VNPT AI Hackathon 2026 với chủ đề "Sovereign Intelligence, NOW", có sự kiện phát động ngày 17/12/2026 tại PTIT TP.HCM và ngày 24/12/2026 tại Đại học Kinh tế Quốc dân. Vẫn hai đường đua. The Dreamer phát triển sản phẩm AI sáng tạo trên hệ sinh thái VNPT AI. The Builder hướng tới xây dựng và tối ưu các hệ thống AI Agent có khả năng tự chủ thực hiện những nhiệm vụ phức tạp, nhiều bước. Các đội được tiếp cận hạ tầng tính toán của VNPT AI và tranh giải tiền mặt cùng tài nguyên công nghệ, hai trang không nêu số tiền.
>
> Hai trang này không đăng thể lệ, vòng thi, cách chấm hay giới hạn về mô hình. Mỗi trang có một biểu mẫu đăng ký nhưng không nói rõ đó là đăng ký dự sự kiện phát động hay đăng ký đội thi. Bài này không đoán phần còn thiếu. Hãy đọc thể lệ chính thức khi ban tổ chức công bố.

Bài báo năm 2025 không mô tả chi tiết đề bài hay cách chấm của Track 2, và tin năm 2026 cũng chưa có. Vì vậy đừng coi bất kỳ chi tiết nào khác, kể cả trong khóa học này, là thể lệ. Mô tả của The Builder năm 2026 khớp với chủ đề của khóa học: một hệ thống agent tự làm nhiệm vụ nhiều bước gồm mô hình và harness quanh nó. Nhưng khớp chủ đề không có nghĩa là biết đề bài.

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
5. **Tính ngân sách.** Nếu mô hình được cấp có hạn mức, mỗi lần chạy bộ đánh giá tốn bao nhiêu lần gọi? Xem [Ngân sách bước, token và chi phí](/#/lesson/hns-15) và phép tính dưới đây.
6. **Chia việc trong nhóm theo bộ phận harness.** Một người lo công cụ và dữ liệu, một người lo prompt và context, một người lo đánh giá và log. Mỗi người sở hữu một phần rõ ràng.

## Tính thử ngân sách cho bộ đánh giá

Giả sử, chỉ để tính, đội được 1.000 lần gọi mô hình mỗi ngày. Đây không phải thể lệ, chỉ là một con số giả định.

- Bộ đánh giá 50 nhiệm vụ, mỗi nhiệm vụ chạy 3 lần để đo độ ổn định như pass^k trong bài [Đánh giá agent bằng trạng thái cuối](/#/lesson/hns-19), mỗi lần khoảng 10 lượt: 50 × 3 × 10 = 1.500 lần gọi. Vượt hạn mức của cả một ngày.
- Bộ rút gọn 30 nhiệm vụ, mỗi nhiệm vụ 2 lần: 30 × 2 × 10 = 600 lần gọi, còn 400 lần cho việc phát triển trong ngày.

Bài học: kích thước bộ đánh giá phải tính từ hạn mức, không phải ngược lại. Bộ lớn chạy trước khi chốt, bộ nhỏ chạy hằng ngày.

## Tự kiểm tra

**1.** Bạn mở kho mã của một harness mã nguồn mở lần đầu. Ba thứ bạn tìm trước tiên là gì, và vì sao?

> [!solution] Lời giải
> Một gợi ý: chỗ gọi API mô hình, vì từ đó lần ra vòng lặp; nơi xử lý yêu cầu gọi công cụ, vì đó là bộ điều phối và thường chứa luôn kiểm tra quyền; và điều kiện dừng, vì nó cho biết harness tin mô hình tới mức nào. Ba chỗ đó cho bạn bộ khung, các phần khác gắn vào quanh nó.

**2.** Vì sao việc cuộc thi có bộ test công khai và bộ test kín ảnh hưởng tới cách bạn tinh chỉnh hệ thống?

> [!solution] Lời giải
> Nếu chỉ nhìn điểm bộ công khai mà sửa prompt hay luật cho từng câu sai, hệ thống dễ khớp quá mức với đúng những câu đó. Bộ kín có câu khác, điểm có thể giảm. Nên giữ riêng một phần dữ liệu tự tạo không dùng khi tinh chỉnh, và ưu tiên những thay đổi cải thiện đều trên nhiều loại câu.

**3.** Câu nào dưới đây đã được kiểm chứng trong bài, câu nào chưa: (a) Track 2 mùa 2025 dựa trên mô hình ngôn ngữ lớn tiếng Việt của VNPT AI; (b) đường đua The Builder mùa 2026 hướng tới xây và tối ưu hệ thống AI Agent; (c) mùa 2026 mỗi đội được 1.000 lần gọi mô hình mỗi ngày.

> [!solution] Lời giải
> (a) có trong bài báo năm 2025. (b) có trong tin của hai trường đại học về mùa 2026. (c) chưa được kiểm chứng: đó chỉ là con số giả định trong phép tính ngân sách của bài này, và thể lệ mùa 2026 chưa được công bố tại ngày kiểm tra.

**4.** Hạn mức giả định vẫn là 1.000 lần gọi mỗi ngày, nhưng mỗi lần chạy của bạn mất 15 lượt. Muốn giữ 400 lần gọi cho phát triển và chạy mỗi nhiệm vụ 2 lần, bộ đánh giá hằng ngày có tối đa bao nhiêu nhiệm vụ?

> [!solution] Lời giải
> Còn 1.000 − 400 = 600 lần gọi cho đánh giá. Mỗi nhiệm vụ tốn 2 × 15 = 30 lần. 600 / 30 = 20 nhiệm vụ. Giảm số lượt mỗi lần chạy, ví dụ bằng công cụ gọn hơn, là cách tăng cỡ bộ đánh giá mà không cần thêm hạn mức.

> [!sources]
> - Anh Đức, Báo Đại biểu Nhân dân, [Tìm ra quán quân đường đua AI tỷ đồng VNPT AI Hackathon 2025](https://daibieunhandan.vn/tim-ra-quan-quan-duong-dua-ai-ty-dong-vnpt-ai-hackathon-2025-10402372.html), 31/12/2025.
> - Khoa CNTT 2, PTIT cơ sở TP.HCM, [VNPT AI Hackathon 2026: Sovereign Intelligence, NOW](https://fit.ptithcm.edu.vn/2026/12/vnpt-ai-hackathon-2026-sovereign-intelligence-now-khoi-dong-san-choi-cong-nghe-ai-quy-mo-lon-tai-tai-ptit-hcm.html), 15/12/2026, truy cập 23/12/2026.
> - Đại học Kinh tế Quốc dân, [VNPT AI Hackathon 2026 chính thức khởi động tại Đại học Kinh tế Quốc dân](https://nct.neu.edu.vn/post/vnpt-ai-hackathon-2026-chinh-thuc-khoi-dong-tai-dai-hoc-kinh-te-quoc-dan), 19/12/2026, truy cập 23/12/2026.
> - OpenAI, [Codex CLI](https://github.com/openai/codex), kho mã trên GitHub.
> - Google, [Gemini CLI](https://github.com/google-gemini/gemini-cli), kho mã trên GitHub.
> - Yang và cộng sự, [SWE-agent](https://arxiv.org/abs/2405.15793), NeurIPS 2024.
