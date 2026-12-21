---
id: hns-01
title: Model, agent, harness và những thứ hay bị gọi lẫn
format: lecture
---

Bạn gõ vào Claude Code: "Chạy test, tìm chỗ lỗi rồi sửa giúp mình". Vài phút sau nó đã đọc năm file, chạy test ba lần, sửa hai dòng và báo test đã qua. Nếu có ai hỏi cái gì đã làm việc đó, câu trả lời "mô hình Claude" chỉ đúng một phần.

Bản thân mô hình chỉ làm một việc: nhận một đoạn văn bản và viết tiếp. Nó không tự mở được file, không tự chạy được lệnh, và trả lời xong là quên. Việc đọc file, chạy test, nhớ đã thử gì, hỏi bạn trước khi xóa thứ gì đó, tất cả do một phần mềm bao quanh mô hình làm. Phần mềm đó là **harness**.

Chữ *harness* trong tiếng Anh là bộ yên cương. Con ngựa khỏe là mô hình. Yên cương giúp sức khỏe đó kéo được xe đi đúng đường, không lao ra ruộng. Khóa học này nói về bộ yên cương ấy.

## Sáu khái niệm, từ trong ra ngoài

```stack
Môi trường thực thi | máy tính, thư mục dự án, terminal, mạng, container
*Agent | thứ bạn giao việc và nhận kết quả: harness cộng mô hình
Harness | vòng lặp, công cụ, context, quyền, log, kiểm tra kết quả
Mô hình | nhận văn bản, viết tiếp văn bản
caption: Mô hình nằm trong harness. Hai thứ đó cùng nhau thành agent, chạy trong một môi trường.
```

**Mô hình (model).** Claude, GPT, Gemini, Qwen hay Llama đều là một khối tham số rất lớn cộng với chương trình tính toán. Đầu vào là một chuỗi token, đầu ra là token tiếp theo, lặp lại nhiều lần thành câu trả lời. Khi bạn gọi API của một mô hình, bạn đang làm việc với thứ gần sát mô hình nhất. Cách mô hình tạo câu trả lời được giải thích trong bài [Mô hình tạo câu trả lời như thế nào](/#/lesson/llm-02).

**Agent.** Một hệ thống nhận mục tiêu, tự chọn bước tiếp theo, hành động qua công cụ, xem kết quả rồi làm tiếp cho tới khi xong. "Agent" là cách nhìn từ bên ngoài: bạn thấy nó tự làm. Nhìn vào bên trong, phần quyết định nằm ở mô hình, phần thực hiện, ghi nhớ và giới hạn nằm ở harness. Bài [AI Agent là gì](/#/lesson/agt-01) nói kỹ khi nào một hệ thống đáng gọi là agent.

**Harness.** Phần mềm chạy vòng lặp quanh mô hình. Nó lắp prompt, gửi cho mô hình, đọc yêu cầu gọi công cụ, kiểm tra quyền, chạy công cụ, gửi kết quả lại, cắt gọn context khi quá dài, lưu trạng thái, dừng khi xong hoặc khi hết lượt, và ghi lại mọi thứ. Claude Code, Codex hay phần agent trong Antigravity là những harness, đi kèm giao diện để bạn dùng.

**Agent framework.** Thư viện giúp bạn tự xây harness nhanh hơn, ví dụ LangGraph, OpenAI Agents SDK, Google ADK hay Claude Agent SDK. Framework cho sẵn các khối: cách khai báo công cụ, vòng lặp, chỗ lưu trạng thái. Bạn vẫn phải tự quyết định ghép chúng thế nào cho nhiệm vụ của mình. Ranh giới giữa framework và harness có lúc mờ: Anthropic mô tả Claude Agent SDK là đưa chính harness của Claude Code vào cho bạn lập trình.

**Agent runtime.** Phần hạ tầng giữ cho agent chạy được lâu và chạy được nhiều: tiến trình, hàng đợi việc, lưu trạng thái để chạy tiếp khi máy sập, chạy nhiều phiên cùng lúc. Nhiều tài liệu dùng runtime và harness gần như thay cho nhau. Một cách phân biệt dễ nhớ: harness lo logic quanh mô hình, runtime lo chuyện chạy bền và chạy nhiều.

**Môi trường thực thi (execution environment).** Nơi hành động thật xảy ra: máy của bạn, một container Docker, một máy ảo trên cloud, một trình duyệt. Ở đó có file thật, lệnh thật, mạng thật. Claude Code chạy ngay trong thư mục dự án trên máy bạn và hỏi trước những việc chưa được cho phép. Codex khi chạy trên cloud thì mỗi nhiệm vụ nằm trong một container riêng. Cùng là harness, nhưng đặt agent vào hai môi trường rất khác nhau.

Một câu để nhớ cả bài:

> [!note] Ai làm gì
> Mô hình quyết định nên làm gì. Harness quyết định có được làm không, làm bằng cách nào và ghi lại ra sao. Môi trường là nơi việc đó thật sự xảy ra.

## Một nhiệm vụ, nhìn qua từng lớp

Cả khóa này dùng chung một nhiệm vụ mẫu: *tổng hợp doanh thu tháng 11 của ba chi nhánh từ các file trong `data/`, viết báo cáo ngắn và lưu vào `reports/`*. Đây là phiên bản thô nhất, chưa có gì phức tạp:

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

Để ý bước 3: mô hình không liệt kê thư mục. Nó chỉ viết ra một yêu cầu có cấu trúc, đại ý "tôi muốn gọi công cụ `list_files` với tham số `data/`". Harness đọc yêu cầu đó, kiểm tra, rồi mới chạy thật. Nếu mô hình đòi đọc `~/.ssh/`, harness có quyền từ chối. Cơ chế này có tên là tool calling, được giải thích ở bài [Tool calling](/#/lesson/app-05).

## Chữ harness được dùng theo nhiều nghĩa

Thuật ngữ này không có một định nghĩa chuẩn chung cho mọi tài liệu, nên khi đọc hãy để ý ngữ cảnh.

- **Test harness** trong kiểm thử phần mềm: bộ khung tự động chạy test và thu kết quả.
- **Evaluation harness** trong đánh giá mô hình: chương trình chạy một mô hình qua hàng nghìn câu hỏi và chấm điểm. lm-evaluation-harness của EleutherAI là ví dụ quen thuộc. Nghĩa này có trước nghĩa agent.
- **Agent harness**: phần mềm bao quanh mô hình như mô tả ở trên. Đây là nghĩa dùng trong khóa học.
- Các bài nghiên cứu về agent hay dùng chữ **scaffold** (giàn giáo) cho cùng ý: phần mã quanh mô hình để nó làm được nhiệm vụ.

Khi gặp một tên gọi lạ, đừng dựa vào cái tên. Hãy hỏi: phần mềm này làm những việc gì quanh mô hình? Ai quyết định gọi công cụ, ai thực thi, ai giữ trạng thái, ai dừng vòng lặp?

## Tách rõ để làm gì

Thứ nhất, để biết sửa ở đâu khi agent làm hỏng. Agent đọc nhầm file tháng 10 có thể vì mô hình hiểu sai yêu cầu, cũng có thể vì harness chỉ đưa cho nó tên file mà không đưa ngày tháng. Hai nguyên nhân, hai cách sửa khác nhau.

Thứ hai, để hiểu vì sao hai sản phẩm dùng cùng một mô hình lại chênh nhau rất xa. Phần khác nhau nằm ở harness. Bài [Vì sao một mô hình mạnh vẫn chưa đủ](/#/lesson/hns-02) đi vào chuyện này.

Thứ ba, nếu bạn tham gia một cuộc thi kiểu xây harness, mô hình thường do ban tổ chức cấp sẵn. Phần các đội làm khác nhau chính là harness. Muốn biết chính xác được làm gì, dùng mô hình nào, hãy đọc thể lệ chính thức của cuộc thi.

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
