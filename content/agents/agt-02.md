---
id: agt-02
title: Agent loop
format: lecture
---

Nhìn Claude Code làm việc, bạn thấy từng dòng hiện ra: "Đọc `report.py`", "Chạy `pytest`", "Sửa dòng 42", "Chạy lại `pytest`". Mỗi dòng là một vòng của cùng một vòng lặp. Hiểu vòng lặp này là hiểu agent làm việc thế nào, và vì sao nó đôi khi làm hỏng.

## Bốn pha của một vòng

```pipeline
Quan sát | đọc nhiệm vụ và kết quả các bước trước
*Quyết định | mô hình chọn bước tiếp theo
Hành động | gọi một công cụ
Kết quả | công cụ trả về, thành quan sát của vòng sau
loop: lặp tới khi mô hình không gọi công cụ nữa, hoặc chạm giới hạn
caption: Một vòng của agent. Pha quyết định là phần duy nhất mô hình làm.
```

Ý tưởng xen kẽ suy nghĩ và hành động được nhóm của Yao đặt tên là ReAct (reason + act) năm 2023: mô hình viết ra một suy nghĩ ngắn, chọn một hành động, nhìn kết quả, rồi lại suy nghĩ. Các API hiện nay thực hiện ý này bằng tool calling: mô hình trả về yêu cầu gọi công cụ, ứng dụng chạy nó và gửi kết quả lại, như bài [Tool calling](/#/lesson/app-05) đã mô tả.

## Đi từng vòng trên một nhiệm vụ thật

Mô phỏng dưới đây chạy nhiệm vụ mẫu của khóa: tổng hợp doanh thu tháng 11 từ thư mục `data/` và lưu báo cáo. Bấm qua từng vòng và để ý ba ô: mô hình thấy gì, quyết định gì, và nhận lại gì.

```sim
agent-loop
```

Mấy chỗ đáng dừng lại:

- **Vòng 1**: mô hình chỉ có nhiệm vụ trong tay, nên việc hợp lý đầu tiên là nhìn xem thư mục có gì. Agent tốt bắt đầu bằng khám phá, không bằng đoán.
- **Vòng 4**: đọc file TP.HCM bị hết thời gian chờ, và phần mềm quanh mô hình tự thử lại. Ô kết quả hiện cả lỗi lẫn lần thử lại để bạn thấy, nhưng thứ được gửi cho mô hình chỉ là kết quả cuối cùng.
- **Vòng 6**: mô hình định ghi báo cáo vào `bao_cao.md` và bị chặn kèm lời giải thích. Vòng 7 nó ghi đúng chỗ.
- **Vòng 8**: mô hình báo xong. Một bước kiểm tra phát hiện tổng bị cộng cả file tháng 10 và gửi góp ý lại. Vòng lặp chạy thêm hai vòng nữa.

Mô hình trong mô phỏng là kịch bản viết sẵn, kể cả các lần làm sai. Nhưng các kiểu sai đó, đọc thừa dữ liệu, ghi nhầm chỗ, báo xong quá sớm, là những kiểu sai rất thật.

## Mô hình chỉ quyết định từ những gì nó thấy

Ở mỗi vòng, đầu vào của mô hình là toàn bộ những gì đã xảy ra: nhiệm vụ, các lời gọi công cụ trước, các kết quả. Nó không thấy màn hình của bạn, không biết thư mục có gì nếu chưa liệt kê, không biết công cụ đã lỗi nếu không ai báo. Hầu hết các lỗi của agent có thể truy về câu hỏi: *ở vòng đó, mô hình có đủ thông tin để quyết định đúng không?*

Vì đầu vào là toàn bộ lịch sử, nó dài dần qua từng vòng. Ở lần chạy trong mô phỏng trên:

![Mười cột token gửi vào mỗi vòng, tăng từ 1.620 ở vòng 1 lên 3.730 ở vòng 10; các vòng 5, 6 và 8 tô cam](/images/fig/harness/turn-tokens.png "Token gửi vào mỗi vòng của lần chạy trong mô phỏng, tổng 28.480. Cam là các vòng mô hình làm sai: đọc file tháng 10, ghi nhầm chỗ, báo xong quá sớm.")

Tính tay một bước: vòng 3 gửi 2.140 token. Mô hình viết lời gọi công cụ khoảng 60 token, file Đà Nẵng trả về khoảng 320 token, nên vòng 4 gửi $2.140 + 60 + 320 = 2.520$ token. Cộng cả 10 vòng được 28.480 token, trong khi mô hình chỉ viết khoảng 600.

## Ba kiểu vòng lặp hỏng

- **Kẹt.** Gọi đi gọi lại cùng một công cụ với cùng tham số. Thường do lỗi không rõ nghĩa, mô hình không biết thử cách khác.
- **Dừng sớm.** Báo xong khi việc chưa xong. Thường do không có bước kiểm tra, mô hình tin vào chính nó.
- **Lạc hướng.** Làm những việc không ai yêu cầu, quên mục tiêu ban đầu. Thường do lịch sử quá dài, mục tiêu bị chôn hoặc bị tóm tắt mất.

Cả ba đều có cách chữa ở phần mềm bao quanh: phát hiện lời gọi lặp lại, kiểm tra kết quả trước khi chấp nhận, nhắc lại mục tiêu. Khóa Agent Harness đi vào từng cách, bắt đầu từ bài [Vòng đời một lần chạy](/#/lesson/hns-03). Ở góc nhìn người dùng, biết ba kiểu này giúp bạn nhận ra sớm khi nào nên ngắt agent và chỉ lại hướng.

## Tự kiểm tra

**1.** Vì sao ở vòng 1 agent liệt kê thư mục thay vì đọc ngay `data/ban_hang_2026-11_hanoi.csv`?

> [!solution] Lời giải
> Ở vòng 1 mô hình chỉ biết nhiệm vụ, chưa biết trong `data/` có những file nào, tên ra sao. Đoán tên file có thể sai. Liệt kê trước là cách lấy thông tin rẻ nhất để quyết định các vòng sau.

**2.** Bạn thấy Claude Code chạy `npm test` năm lần liên tiếp, lần nào cũng cùng một lỗi. Đây là kiểu hỏng nào và bạn có thể làm gì?

> [!solution] Lời giải
> Kiểu kẹt. Ngắt agent và cho nó thêm thông tin: ví dụ chỉ ra file cấu hình đang thiếu, hoặc yêu cầu đọc kỹ thông báo lỗi trước khi chạy lại. Nếu bạn là người viết harness, có thể phát hiện lời gọi giống hệt nhau lặp lại và chèn nhắc nhở thay vì để nó tiếp tục.

**3.** Ở vòng 8 mô hình đã "báo xong". Vì sao vòng lặp vẫn chạy tiếp?

> [!solution] Lời giải
> Vì quyết định dừng thật không nằm ở mô hình. Phần mềm quanh nó chạy một bước kiểm tra, thấy tổng sai, gửi góp ý vào như một lượt mới. Mô hình đọc góp ý và sửa. Chỉ khi kiểm tra đạt, vòng lặp mới dừng.

> [!sources]
> - Yao và cộng sự, [ReAct: Synergizing Reasoning and Acting in Language Models](https://arxiv.org/abs/2210.03629), ICLR 2023.
> - Anthropic, [Building effective agents](https://www.anthropic.com/engineering/building-effective-agents), 12/2024.
