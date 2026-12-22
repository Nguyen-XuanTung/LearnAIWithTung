---
id: hns-01
title: Model, agent, harness và những thứ hay bị gọi lẫn
format: lecture
---

Bạn gõ vào Claude Code: "Chạy test, tìm chỗ lỗi rồi sửa giúp mình". Vài phút sau nó đã đọc năm file, chạy test ba lần, sửa hai dòng và báo test đã qua. Nếu có ai hỏi cái gì đã làm việc đó, câu trả lời "mô hình Claude" chỉ đúng một phần.

Bản thân mô hình chỉ nhận một đoạn văn bản và viết tiếp. Nó không tự mở được file, không tự chạy được lệnh, và trả lời xong là quên. Đọc file, chạy test, nhớ đã thử gì, hỏi bạn trước khi xóa: tất cả do một phần mềm bao quanh mô hình làm. Phần mềm đó là **harness**.

Chữ *harness* trong tiếng Anh là bộ yên cương. Con ngựa khỏe là mô hình; yên cương giúp sức khỏe đó kéo xe đi đúng đường. Khóa học này nói về bộ yên cương ấy.

## Bốn lớp, từ trong ra ngoài

```stack
Môi trường thực thi | máy tính, thư mục dự án, terminal, mạng, container
*Agent | thứ bạn giao việc và nhận kết quả: harness cộng mô hình
Harness | vòng lặp, công cụ, context, quyền, log, kiểm tra kết quả
Mô hình | nhận văn bản, viết tiếp văn bản
caption: Mô hình nằm trong harness. Hai thứ đó cùng nhau thành agent, chạy trong một môi trường.
```

- **Mô hình (model)**: Claude, GPT, Gemini, Qwen hay Llama. Đầu vào là chuỗi token, đầu ra là token tiếp theo, lặp lại thành câu trả lời. Xem bài [Mô hình tạo câu trả lời như thế nào](/#/lesson/llm-02).
- **Harness**: phần mềm chạy vòng lặp quanh mô hình. Nó lắp prompt, đọc yêu cầu gọi công cụ, kiểm tra quyền, chạy công cụ, cắt gọn context, dừng khi xong hoặc hết lượt, và ghi lại mọi thứ. Claude Code hay Codex là harness kèm giao diện. Thư viện như LangGraph, gọi là agent framework, giúp bạn tự dựng harness nhanh hơn.
- **Agent**: cách nhìn từ bên ngoài, khi bạn thấy hệ thống tự chọn bước và tự làm cho tới khi xong. Bên trong, phần quyết định nằm ở mô hình, phần thực hiện và giới hạn nằm ở harness. Xem bài [AI Agent là gì](/#/lesson/agt-01).
- **Môi trường thực thi (execution environment)**: nơi hành động thật xảy ra, với file thật, lệnh thật, mạng thật. Có thể là máy của bạn, một container hay một máy ảo trên cloud.

> [!note] Ai làm gì
> Mô hình quyết định nên làm gì. Harness quyết định có được làm không, làm bằng cách nào và ghi lại ra sao. Môi trường là nơi việc đó thật sự xảy ra.

> [!deep] Đào sâu: framework và runtime
> **Agent framework** là thư viện giúp tự xây harness nhanh hơn, ví dụ LangGraph, OpenAI Agents SDK, Google ADK hay Claude Agent SDK. Framework cho sẵn các khối như khai báo công cụ, vòng lặp, chỗ lưu trạng thái; bạn vẫn tự quyết cách ghép. Ranh giới có lúc mờ: Anthropic mô tả Claude Agent SDK là đưa chính harness của Claude Code vào cho bạn lập trình.
>
> **Agent runtime** là hạ tầng giữ cho agent chạy lâu và chạy nhiều: tiến trình, hàng đợi việc, lưu trạng thái để chạy tiếp khi máy sập. Nhiều tài liệu dùng runtime và harness gần như thay cho nhau. Một cách phân biệt dễ nhớ: harness lo logic quanh mô hình, runtime lo chuyện chạy bền và chạy nhiều.
>
> Cùng là harness, môi trường có thể rất khác: Claude Code chạy ngay trong thư mục dự án trên máy bạn và hỏi trước những việc chưa được cho phép, còn Codex khi chạy trên cloud đặt mỗi nhiệm vụ vào một container riêng.

## Một nhiệm vụ, nhìn qua từng lớp

Cả khóa dùng chung một nhiệm vụ mẫu: *tổng hợp doanh thu tháng 11 của ba chi nhánh từ các file trong `data/`, viết báo cáo ngắn và lưu vào `reports/`*. Phiên bản thô nhất:

```sequence
actors: Bạn, Harness, Mô hình, Môi trường
Bạn -> Harness: Tổng hợp doanh thu tháng 11, lưu vào `reports/`
Harness -> Mô hình: yêu cầu, danh sách công cụ, hướng dẫn
Mô hình --> Harness: gọi `list_files("data/")`
Harness: được phép đọc `data/`, chạy
Harness -> Môi trường: liệt kê thư mục
Môi trường --> Harness: 4 file CSV
Harness -> Mô hình: kết quả công cụ
Mô hình --> Harness: gọi `read_csv`, rồi `write_file`
Harness -> Bạn: đã lưu báo cáo, kèm nhật ký các bước
caption: Mô hình chỉ viết ra yêu cầu gọi công cụ. Harness kiểm tra rồi mới để nó chạm vào môi trường.
```

Mô hình không tự liệt kê thư mục. Nó chỉ viết ra một yêu cầu có cấu trúc, đại ý "gọi `list_files` với tham số `data/`". Harness kiểm tra rồi mới chạy thật; nếu mô hình đòi đọc `~/.ssh/`, harness có quyền từ chối. Cơ chế này là [Tool calling](/#/lesson/app-05).

Đếm trong lần chạy đầy đủ của mô phỏng ở bài [Vì sao một mô hình mạnh vẫn chưa đủ](/#/lesson/hns-02): mô hình dùng 10 lượt, gồm 8 yêu cầu gọi công cụ và 2 lần báo xong. Môi trường trả 7 kết quả và 1 lỗi hết thời gian chờ. Harness tự thử lại 1 lần, chặn 1 lần ghi sai chỗ, và kiểm tra báo cáo 2 lần trước khi cho dừng.

Mười lượt của mô hình không chạm vào file nào. Mọi thứ chạm vào môi trường đều đi qua harness.

## Tách rõ để làm gì

**Để biết sửa ở đâu.** Agent đọc nhầm file tháng 10 có thể vì mô hình hiểu sai yêu cầu, cũng có thể vì harness chỉ đưa tên file mà không đưa ngày tháng. Hai nguyên nhân, hai cách sửa.

**Để hiểu vì sao cùng mô hình mà chênh xa.** Hai sản phẩm dùng cùng một mô hình có thể cho kết quả rất khác; phần khác nằm ở harness.

**Để biết phần việc của mình.** Trong một cuộc thi kiểu xây harness, mô hình thường do ban tổ chức cấp sẵn, phần các đội làm khác nhau chính là harness. Được làm gì và dùng mô hình nào thì đọc thể lệ chính thức.

> [!deep] Đào sâu: chữ harness được dùng theo nhiều nghĩa
> Thuật ngữ này không có một định nghĩa chung cho mọi tài liệu.
>
> - **Test harness** trong kiểm thử phần mềm: bộ khung tự động chạy test và thu kết quả.
> - **Evaluation harness** trong đánh giá mô hình: chương trình chạy mô hình qua hàng nghìn câu hỏi rồi chấm điểm, như lm-evaluation-harness của EleutherAI. Nghĩa này có trước nghĩa agent.
> - **Agent harness**: phần mềm bao quanh mô hình như trong bài này.
> - Các bài nghiên cứu về agent hay dùng chữ **scaffold** (giàn giáo) cho cùng ý.
>
> Gặp một tên gọi lạ, đừng dựa vào cái tên. Hỏi: ai quyết định gọi công cụ, ai thực thi, ai giữ trạng thái, ai dừng vòng lặp?

## Tự kiểm tra

**1.** Bạn viết một script Python gọi API của một mô hình, gửi câu hỏi "Thủ đô của Pháp là gì?" rồi in câu trả lời. Script này có phải agent không?

> [!solution] Lời giải
> Không. Script gọi mô hình đúng một lần, không có vòng lặp, không hành động gì trên môi trường và không tự chọn bước tiếp theo. Đây là một lần gọi mô hình thông thường, và với câu hỏi này thì như vậy là đủ.

**2.** Claude Code dừng lại hỏi bạn trước khi chạy `rm -rf build/`. Quyết định "phải hỏi" đến từ mô hình hay từ harness?

> [!solution] Lời giải
> Từ harness. Mô hình chỉ đề xuất lệnh. Harness so lệnh đó với cấu hình quyền: lệnh nào được chạy ngay, lệnh nào phải hỏi, lệnh nào bị chặn. Vì vậy cùng một mô hình, đổi cấu hình quyền là hành vi thay đổi.

**3.** Một bạn nói: "Nhóm mình dùng LangGraph nên không cần harness." Câu này sai ở đâu?

> [!solution] Lời giải
> LangGraph là framework dùng để xây harness. Nhóm vẫn có harness, chỉ là harness đó được dựng bằng LangGraph. Các câu hỏi về quyền, giới hạn bước, lưu trạng thái và kiểm tra kết quả vẫn phải do nhóm trả lời.

> [!sources]
> - Anthropic, [Building effective agents](https://www.anthropic.com/engineering/building-effective-agents), 12/2024.
> - Anthropic, [Claude Agent SDK overview](https://code.claude.com/docs/en/agent-sdk/overview), tài liệu trực tuyến, truy cập 21/12/2026.
> - Anthropic, [Effective harnesses for long-running agents](https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents), 11/2025.
> - EleutherAI, [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness), kho mã trên GitHub.
