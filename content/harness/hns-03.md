---
id: hns-03
title: Vòng đời một lần chạy
format: lecture
---

Bạn gõ một yêu cầu vào Claude Code và bấm Enter. Vài phút sau nó báo xong. Ở giữa là một vòng lặp chạy đi chạy lại, mỗi vòng qua cùng một chuỗi giai đoạn. Nắm được chuỗi đó, bạn sẽ biết mỗi bộ phận của harness nằm ở đâu: kiểm tra quyền đặt ở giai đoạn nào, thử lại đặt ở đâu, log ghi lúc nào, và khi nào thì được phép dừng.

## Các giai đoạn của một vòng

```pipeline
Lắp prompt | hướng dẫn, công cụ, nhiệm vụ, lịch sử
*Gọi mô hình | nhận văn bản hoặc yêu cầu gọi công cụ
Kiểm tra | tham số, quyền, ngân sách còn lại
Thực thi | chạy công cụ có giới hạn thời gian
Cập nhật trạng thái | ghi kết quả, log, checkpoint
loop: quay lại lắp prompt, cho tới khi một điều kiện dừng đúng
caption: Một vòng của harness. Trước vòng đầu có bước khởi tạo, sau vòng cuối có bước kết thúc.
```

**Khởi tạo** chạy một lần trước vòng đầu: đọc cấu hình, chuẩn bị thư mục làm việc, nạp danh sách công cụ, đọc file ghi chú dự án nếu có.

**Lắp prompt.** Ghép mọi thứ mô hình cần thấy thành một yêu cầu gửi API. Bài [Lắp prompt](/#/lesson/hns-05) đi vào chi tiết.

**Gọi mô hình.** Mô hình trả về một trong hai thứ: văn bản cho người dùng, hoặc một hay nhiều yêu cầu gọi công cụ. Lỗi mạng hay lỗi quá tải của chính API mô hình cũng xảy ra ở đây.

**Kiểm tra.** Trước khi chạm vào môi trường: công cụ có tồn tại không, tham số có đúng lược đồ không, hành động có được phép không, còn ngân sách không.

**Thực thi.** Chạy công cụ thật, có giới hạn thời gian, bắt mọi lỗi để biến thành kết quả gửi lại cho mô hình.

**Cập nhật trạng thái.** Thêm kết quả vào lịch sử, ghi log, cập nhật những gì harness theo dõi (file đã đọc, số lượt đã dùng), lưu checkpoint.

**Kết thúc** chạy một lần sau vòng cuối: kiểm tra kết quả, lưu sản phẩm, báo cáo cho người dùng kèm lý do dừng.

## Vòng lặp trong hai mươi dòng

Bỏ hết chi tiết, vòng lặp của hầu hết harness trông như sau. Đây là mã minh họa. Một phiên bản chạy được, có kiểm thử, nằm trong bài [Một harness tối giản](/#/lesson/hns-20).

```python
def run(task, tools, model, max_steps=12):
    messages = [system_prompt(tools), user(task)]
    for step in range(1, max_steps + 1):
        reply = model.generate(messages, tools=tools.schemas())
        messages.append(reply)
        if not reply.tool_calls:          # mô hình không gọi công cụ: nó cho là đã xong
            problems = verify(task)
            if not problems:
                return finish("done", messages)
            messages.append(user("Chưa đạt: " + "; ".join(problems)))
            continue
        for call in reply.tool_calls:
            result = tools.dispatch(call)  # kiểm tra, chạy, bắt lỗi, cắt gọn
            log(step, call, result)
            messages.append(tool_result(call.id, result))
        save_checkpoint(step, messages)
    return finish("budget", messages)
```

Để ý ba chỗ. Vòng `for` có giới hạn, nên agent không thể chạy mãi. Mọi thứ chạm vào môi trường đều đi qua `dispatch`, nên quyền và thử lại chỉ cần đặt ở một chỗ. Và khi mô hình ngừng gọi công cụ, harness không tin ngay mà gọi `verify` trước.

## Khi nào thì dừng

- **Mô hình ngừng gọi công cụ và kiểm tra đạt:** lưu kết quả, báo xong.
- **Hết lượt, hết token, hết tiền hoặc hết giờ:** dừng, lưu trạng thái, báo phần đã làm được.
- **Lỗi không phục hồi được:** dừng, báo lỗi rõ ràng, không giả vờ đã xong.
- **Cần người duyệt một hành động:** tạm dừng, lưu trạng thái, chờ.
- **Người dùng hủy:** giao diện báo cho harness; dừng ngay, không để lại file ghi dở.

Bốn trường hợp đầu do harness phát hiện.

Khi gọi API mô hình, tín hiệu "muốn dừng" thường là lý do kết thúc của phản hồi: trả lời xong lượt, chứ không phải dừng để chờ kết quả công cụ. Nhưng đó chỉ là ý kiến của mô hình. Điều kiện dừng thật do harness quyết định.

## Lần chạy mẫu đặt lên vòng đời

Với nhiệm vụ doanh thu tháng 11 và harness đầy đủ, mô hình được gọi 10 lần. Hình đặt từng lượt lên các giai đoạn.

![Mười lượt trên bốn hàng giai đoạn: lỗi ở thực thi lượt 4, bị chặn ở kiểm tra quyền lượt 6, chưa đạt ở kiểm tra kết quả lượt 8, đạt ở lượt 10](/images/fig/harness/run-lifecycle.png "Lần chạy đầy đủ của mô phỏng, mỗi lượt qua những giai đoạn nào. Lượt 8 và 10 mô hình báo xong nên không gọi công cụ.")

- **Lượt 4:** đọc file TP.HCM hết thời gian chờ. Giai đoạn thực thi tự thử lại và thành công; mô hình chỉ thấy kết quả cuối.
- **Lượt 6:** mô hình muốn ghi `bao_cao.md`. Giai đoạn kiểm tra chặn vì chỉ được ghi trong `reports/`, và lượt 7 ghi đúng chỗ.
- **Lượt 8:** mô hình báo xong. Bước kiểm tra thấy số liệu tháng 10, gửi góp ý, vòng lặp chạy tiếp.
- **Lượt 10:** báo xong lần nữa, kiểm tra đạt, dừng với lý do "xong".

Ba ô vuông nằm ở ba giai đoạn khác nhau: mỗi giai đoạn xử lý một kiểu sự cố riêng.

Bạn có thể xem từng lượt này trong mô phỏng ở bài [Agent loop](/#/lesson/agt-02).

> [!deep] Đào sâu: nhiều lời gọi công cụ trong một lượt
> Một phản hồi của mô hình có thể chứa nhiều yêu cầu gọi công cụ, ví dụ đọc ba file cùng lúc. Harness có thể chạy song song những công cụ chỉ đọc, nhưng nên chạy lần lượt những công cụ ghi để tránh hai thao tác giẫm lên nhau. Dù chạy thế nào, các API thường yêu cầu mỗi yêu cầu gọi công cụ phải có đúng một kết quả tương ứng trong lần gọi mô hình tiếp theo, kể cả khi công cụ bị chặn hay lỗi. Thiếu một kết quả là API trả lỗi.

## Tự kiểm tra

**1.** Trong đoạn mã trên, bạn sẽ đặt kiểm tra quyền, tự thử lại lỗi tạm thời và giới hạn số lượt ở đâu?

> [!solution] Lời giải
> Kiểm tra quyền và tự thử lại nằm trong `tools.dispatch`, vì mọi hành động đều đi qua đó. Giới hạn số lượt là `max_steps` của vòng `for`. Nếu muốn giới hạn cả token hoặc chi phí, kiểm tra thêm sau mỗi lần gọi mô hình.

**2.** Mô hình trả lời "Mình đã lưu báo cáo vào reports/" nhưng thực ra chưa hề gọi `write_file`. Với đoạn mã trên, chuyện gì xảy ra? Nếu bỏ `verify` thì sao?

> [!solution] Lời giải
> Phản hồi không có lời gọi công cụ nên harness chạy `verify`, thấy không có file, gửi góp ý "Chưa đạt" và vòng lặp chạy tiếp. Nếu bỏ `verify`, harness tin lời mô hình và báo xong cho người dùng trong khi không có file nào.

**3.** Chạy lại lần mẫu với `max_steps = 9`. Sau lượt 9, file `reports/2026-11-doanh-thu.md` trên đĩa đã ghi đúng 79,95 triệu. Harness nên báo "xong" hay "hết lượt"? Vì sao?

> [!solution] Lời giải
> Báo "hết lượt", kèm phần đã làm được. Lượt 9 chỉ ghi file; mô hình chưa kịp báo xong nên bước kiểm tra chưa chạy lại sau lần chưa đạt ở lượt 8. Harness không biết file mới có đúng hay không. Trong mô phỏng, lần chạy này dừng với lý do hết ngân sách dù file đã đúng; người dùng tự kiểm tra hoặc cho chạy tiếp từ checkpoint, như bài [Checkpoint và resume](/#/lesson/hns-13).

> [!sources]
> - Anthropic, [Building effective agents](https://www.anthropic.com/engineering/building-effective-agents), 12/2024.
> - Anthropic, [Tool use with Claude](https://platform.claude.com/docs/en/agents-and-tools/tool-use/overview), tài liệu trực tuyến, truy cập 21/12/2026.
> - Anthropic, [Claude Agent SDK overview](https://code.claude.com/docs/en/agent-sdk/overview), tài liệu trực tuyến, truy cập 21/12/2026.
