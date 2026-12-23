---
id: hns-05
title: Lắp prompt
format: lecture
---

Trước mỗi lần gọi mô hình, harness ghép một khối văn bản lớn. Trong nhiệm vụ mẫu, trước khi mô hình đọc tới câu "tổng hợp doanh thu tháng 11", nó đã phải đọc khoảng 900 token hướng dẫn và 600 token mô tả công cụ. Phần này gọi là lắp prompt (prompt assembly). Mô hình chỉ biết những gì nằm trong khối văn bản đó, nên lắp thế nào quyết định rất nhiều tới việc nó làm đúng hay sai.

## Một prompt được lắp từ những phần nào

Hình dung khối văn bản gửi đi ở lượt thứ năm của nhiệm vụ mẫu:

```text
[hệ thống]
  Vai trò và quy tắc làm việc              ổn định, ít khi đổi
  Mô tả bốn công cụ                        ổn định trong cả phiên
  Môi trường: hôm nay 21/12/2026, thư mục làm việc /work, Linux
  Ghi chú dự án: nội dung file AGENTS.md
[người dùng]  Nhiệm vụ: tổng hợp doanh thu tháng 11...
[trợ lý]      gọi list_files("data/")
[công cụ]     4 file CSV
[trợ lý]      gọi read_csv(".../hanoi.csv")
[công cụ]     4 dòng, 28,5 triệu đồng
...                                        dài thêm sau mỗi lượt
[nhắc nhở]    Còn 7 lượt. Báo cáo phải lưu ở reports/2026-11-doanh-thu.md
```

**Hướng dẫn hệ thống (system prompt).** Vai trò, quy tắc, định dạng đầu ra, cách dùng công cụ, khi nào thì dừng. Hướng dẫn tốt nói cả lý do: "chỉ ghi trong `reports/` vì thư mục `data/` là dữ liệu gốc" giúp mô hình xử lý được tình huống bạn chưa nghĩ tới tốt hơn câu "không được ghi vào `data/`".

**Mô tả công cụ.** Tên, mô tả, lược đồ tham số, lấy từ sổ đăng ký như trong bài [Tool registry, dispatcher và tool result](/#/lesson/hns-04).

**Thông tin môi trường.** Ngày hiện tại, thư mục làm việc, hệ điều hành, đôi khi trạng thái git. Mô hình không tự biết những thứ này. Claude Code chẳng hạn đưa ngày hiện tại, thư mục làm việc, nền tảng và trạng thái git vào prompt của nó.

**Ghi chú dự án.** Nhiều harness tự đọc một file quy ước trong thư mục dự án và chèn vào prompt: Claude Code đọc `CLAUDE.md`, Codex và một số công cụ khác đọc `AGENTS.md`. Đây là cách bạn dạy agent về dự án mà không phải nhắc lại mỗi lần.

**Nhiệm vụ và lịch sử.** Câu yêu cầu, rồi toàn bộ các lượt: mô hình gọi gì, công cụ trả gì. Phần này dài ra sau mỗi lượt.

**Nhắc nhở.** Harness có thể chèn thêm vào cuối những thông tin đang thay đổi: còn bao nhiêu lượt, danh sách việc đã làm, một quy tắc quan trọng dễ bị quên khi lịch sử đã dài.

## Thứ tự có ý nghĩa

Các nhà cung cấp API lớn có cơ chế lưu đệm prompt (prompt caching): nếu phần đầu của prompt giống hệt lần gọi trước, phần đó được xử lý lại nhanh hơn và tính tiền rẻ hơn nhiều. Cơ chế này so khớp theo tiền tố, tức là từ đầu prompt tới chỗ khác nhau đầu tiên. Vì vậy:

- Đặt phần ổn định lên trước: hướng dẫn, công cụ, ghi chú dự án.
- Đặt phần thay đổi ra sau: lịch sử, nhắc nhở.
- Đừng chèn thứ thay đổi liên tục, ví dụ giờ phút giây hiện tại, vào đầu prompt. Một ký tự khác ở đầu là cả phần đệm phía sau mất tác dụng.

Thứ tự còn ảnh hưởng tới việc mô hình có để ý không. Thông tin nằm lẫn giữa một prompt rất dài dễ bị bỏ qua hơn thông tin ở đầu hoặc cuối. Đó là lý do quy tắc quan trọng hay được nhắc lại ở cuối.

## Vì sao chi phí đầu vào tăng nhanh

Mỗi lần gọi, harness gửi lại *toàn bộ* prompt, kể cả lịch sử. Hình chia token gửi vào ở từng lượt của lần chạy đầy đủ trong mô phỏng ở bài [Vì sao một mô hình mạnh vẫn chưa đủ](/#/lesson/hns-02).

![Mười cột chồng: phần cố định 1.620 token giữ nguyên ở mọi lượt, phần lịch sử lớn dần tới lượt 10 tổng 3.730 token](/images/fig/harness/prompt-parts.png "Token gửi vào mỗi lượt của lần chạy đầy đủ, tách phần cố định (hướng dẫn 900, công cụ 600, nhiệm vụ 120) khỏi lịch sử.")

Tính tay: phần cố định là $900 + 600 + 120 = 1.620$ token, gửi lại ở cả 10 lượt nên tốn $16.200$ token, khoảng 57% trong tổng 28.480 token gửi vào. Mô hình chỉ viết ra 600 token. Với agent, tiền chủ yếu nằm ở đầu vào.

Phần cố định đứng đầu và giống hệt nhau, nên lưu đệm được. Theo bảng giá của Anthropic tại thời điểm viết, với bộ đệm 5 phút, lần ghi đầu tính 1,25 lần giá đầu vào thường và mỗi lần đọc lại tính 0,1 lần:

$$
1.620 \times 1{,}25 + 9 \times 1.620 \times 0{,}1 \approx 3.480
$$

token quy theo giá thường, thay cho 16.200: phần cố định rẻ đi khoảng 4,6 lần. Lịch sử cũng là tiền tố của lượt sau nên lưu đệm được phần lớn, tiết kiệm còn nhiều hơn.

Bộ đệm chỉ nhận tiền tố đủ dài. Tài liệu của Anthropic ghi mức tối thiểu từ 512 tới 4.096 token tùy mô hình; ngắn hơn thì API vẫn chạy nhưng không lưu đệm và không báo lỗi. Với tiền tố 1.620 token, vài mô hình đời cũ hơn sẽ không lưu đệm phần này, nên hãy xem trường `cache_read_input_tokens` trong phản hồi để biết bộ đệm có hoạt động.

> [!warn] Cần lưu ý
> - Nhiều hơn không phải lúc nào cũng tốt hơn. Nhét cả cuốn hướng dẫn 300 trang "cho chắc" làm tốn tiền ở mọi lượt và làm mô hình khó tìm đúng đoạn cần. Đưa thông tin vào khi cần thì tốt hơn, xem [Context và compaction](/#/lesson/hns-06).
> - Không đặt khóa API, mật khẩu hay dữ liệu cá nhân vào prompt. Prompt được ghi log, gửi qua mạng, và mô hình có thể lặp lại nó trong câu trả lời.
> - Hướng dẫn mâu thuẫn nhau ("luôn hỏi trước khi ghi file" và "đừng làm phiền người dùng") khiến hành vi khó đoán. Đọc lại toàn bộ prompt đã lắp, đừng chỉ đọc từng phần.

## Tự kiểm tra

**1.** Một nhóm đặt dòng `Thời gian hiện tại: 14:03:27` ở đầu system prompt, cập nhật mỗi lượt. Có vấn đề gì?

> [!solution] Lời giải
> Dòng đầu thay đổi mỗi lượt nên tiền tố của prompt không bao giờ giống lần trước, lưu đệm prompt mất tác dụng và mọi lượt đều tính giá đầy đủ. Nếu cần thời gian, đặt ở phần cuối, và thường chỉ cần ngày chứ không cần tới giây.

**2.** Agent cứ ghi báo cáo ra thư mục gốc dù system prompt có ghi "lưu vào `reports/`". Lịch sử đã dài 40 lượt. Bạn thử những cách nào ở phần lắp prompt?

> [!solution] Lời giải
> Nhắc lại quy tắc ở cuối prompt trong mỗi lượt hoặc khi sắp ghi file. Ghi thêm lý do của quy tắc. Rút gọn lịch sử để quy tắc ở đầu không bị chôn quá sâu. Và ngoài phần prompt, chặn bằng quyền ở bộ điều phối, vì prompt chỉ là lời đề nghị còn quyền thì không thương lượng được.

**3.** Một nhóm viết hướng dẫn hệ thống dài 3.000 token thay vì 900. Không có lưu đệm, tổng token gửi vào của lần chạy 10 lượt ở trên tăng bao nhiêu?

> [!solution] Lời giải
> Mỗi lượt gửi thêm $3.000 - 900 = 2.100$ token, mười lượt là $21.000$ token, nên tổng tăng từ 28.480 lên 49.480, khoảng 1,74 lần. Phần thêm vào bị trả tiền ở mọi lượt, nên mỗi câu trong hướng dẫn hệ thống nên đáng giá như vậy.

> [!sources]
> - Anthropic, [Effective context engineering for AI agents](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents), 9/2025.
> - Anthropic, [Prompt caching](https://platform.claude.com/docs/en/build-with-claude/prompt-caching), tài liệu trực tuyến, truy cập 23/12/2026.
> - Liu và cộng sự, [Lost in the Middle: How Language Models Use Long Contexts](https://arxiv.org/abs/2307.03172), TACL 2024.
> - Anthropic, [Claude Agent SDK overview](https://code.claude.com/docs/en/agent-sdk/overview), tài liệu trực tuyến, truy cập 21/12/2026.
