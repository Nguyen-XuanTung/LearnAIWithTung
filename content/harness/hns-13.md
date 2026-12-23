---
id: hns-13
title: Checkpoint và resume
format: lecture
---

Một agent đã chạy 80 lượt trong hai tiếng thì API mô hình báo quá tải, hoặc laptop sập nguồn, hoặc agent dừng chờ bạn duyệt một hành động và bạn đi ngủ. Không có checkpoint, cách duy nhất là chạy lại từ đầu: thêm hai tiếng, trả tiền lại cho 80 lượt, và tệ hơn, những việc đã làm có thể bị làm lại lần nữa.

## Mất bao nhiêu khi phải chạy lại

Lấy lần chạy đầy đủ của nhiệm vụ mẫu trong mô phỏng: 10 lượt, mỗi lượt gửi lại cả lịch sử nên lượt sau nặng hơn lượt trước. Giả sử máy sập giữa lượt 7.

- Không có checkpoint: gửi lại cả 7 lượt, 1.620 + 1.760 + 2.140 + 2.520 + 2.900 + 3.280 + 3.400 = 17.620 token.
- Có checkpoint sau mỗi lượt: đọc lại trạng thái sau lượt 6, chỉ gửi lại lượt 7, tức 3.400 token.

![Hai đường: không có checkpoint tăng dần tới 28.480 token ở lượt 10, lưu sau mỗi lượt chỉ từ 1.620 tới 3.730](/images/fig/harness/checkpoint-loss.png "Số token gửi vào phải trả lại nếu lần chạy đầy đủ của mô phỏng bị ngắt giữa một lượt. Không có checkpoint, phần mất là tổng mọi lượt trước đó và lớn dần; có checkpoint, phần mất chỉ là một lượt.")

Gọi $T_i$ là số token gửi vào ở lượt $i$. Ngắt giữa lượt $k$, không có checkpoint thì mất $T_1 + T_2 + \dots + T_k$; lưu sau mỗi lượt thì chỉ mất $T_k$. Vì $T_i$ lớn dần theo lịch sử, khoảng cách này càng xa khi lần chạy càng dài, như lần chạy 80 lượt ở trên.

## Lưu cái gì

Mô hình không có trạng thái để lưu: mỗi lần gọi, nó chỉ nhận văn bản và trả văn bản. Thứ cần lưu là mọi thứ *harness* biết:

- **Lịch sử hội thoại**: toàn bộ các lượt, để lần gọi tiếp theo gửi đúng như chưa từng bị ngắt.
- **Trạng thái của harness**: file đã đọc, file đã ghi, phê duyệt đã có, số lượt và token đã dùng, như bài [Working memory và persistent state](/#/lesson/hns-07).
- **Vị trí trong kế hoạch**: việc nào xong, việc nào đang làm.
- **Thay đổi trên môi trường**: file đã sửa, commit đã tạo. Thường không cần chép lại, chỉ cần ghi lại đã thay đổi gì.

## Ba cách lưu

**Ảnh chụp sau mỗi lượt.** Cuối mỗi vòng, ghi toàn bộ trạng thái ra một file JSON. Chạy tiếp thì đọc file mới nhất. Đơn giản, hợp với agent nhỏ.

**Nhật ký sự kiện chỉ ghi thêm (append-only).** Mỗi sự kiện, ví dụ "mô hình gọi `read_csv`", "công cụ trả về 4 dòng", "người dùng từ chối", là một dòng ghi thêm vào cuối file. Muốn biết trạng thái ở bất kỳ thời điểm nào thì đọc lại nhật ký từ đầu. Cách này cho cả checkpoint lẫn log gỡ lỗi trong một thứ, và là cách mô phỏng gỡ lỗi harness của khóa học lưu từng bước.

**Dùng chính môi trường làm checkpoint.** Commit git, cập nhật file tiến độ. Anthropic dùng cách này cho agent viết ứng dụng qua nhiều phiên: cuối phiên, agent commit git và ghi tiến độ vào file `claude-progress.txt`; phiên mới đọc lịch sử git và file đó để biết đang ở đâu. Claude Code tự tạo một điểm khôi phục cho các file nó sửa mỗi khi bạn gửi một prompt mới, và lệnh `/rewind` đưa file về điểm đó. Tài liệu của nó ghi rõ file chỉ bị lệnh Bash sửa thì không được theo dõi, và checkpoint không thay cho git.

## Chỗ khó: việc đã làm nửa chừng

Giả sử máy sập đúng lúc harness đang gửi email. Email đã đi chưa? Không ai biết chắc. Nếu chạy tiếp và gửi lại, người nhận có hai email. Với chuyển tiền, hậu quả nặng hơn nhiều.

Khái niệm then chốt là **lũy đẳng (idempotent)**: làm một lần hay làm nhiều lần cho cùng một kết quả.

- `list_files`, `read_csv`: lũy đẳng vì chỉ đọc, cứ chạy lại. Lần đọc file TP.HCM bị hết chờ ở lượt 4 của mô phỏng được harness thử lại ngay vì lý do này.
- `write_file` cùng nội dung, cùng đường dẫn: lũy đẳng, cứ chạy lại.
- `send_email`: không lũy đẳng. Kiểm tra đã gửi chưa, hoặc hỏi người.
- Tạo đơn hàng, chuyển tiền: không lũy đẳng. Dùng mã chống trùng, hoặc hỏi người.

Với công cụ không lũy đẳng, harness ghi nhật ký *hai lần*: một dòng "bắt đầu gọi `send_email`, mã 7" trước khi chạy, một dòng "xong mã 7" sau khi chạy. Khi chạy tiếp mà thấy dòng bắt đầu nhưng không thấy dòng xong, harness biết đây là việc dở dang và không tự làm lại. Nhiều API thanh toán còn nhận một mã chống trùng (idempotency key): gửi lại cùng mã thì phía máy chủ không thực hiện lần hai.

## Chạy tiếp như thế nào

```pipeline
Đọc checkpoint mới nhất | lịch sử, trạng thái, kế hoạch
Kiểm tra môi trường | file còn như lúc lưu không
*Xử lý việc dở dang | lũy đẳng thì làm lại, không thì kiểm tra hoặc hỏi
Báo cho mô hình | phiên được tiếp tục sau gián đoạn ở lượt 6
Tiếp tục vòng lặp | từ lượt kế tiếp
caption: Các bước chạy tiếp một lần chạy bị ngắt.
```

Bước kiểm tra môi trường hay bị quên. Trong lúc agent dừng, có thể bạn đã sửa tay một file, hoặc một người khác đã thêm file mới vào `data/`. Chạy tiếp mù quáng trên trạng thái cũ dễ sinh kết quả sai.

> [!warn] Cần lưu ý
> Quay lại một checkpoint chỉ quay lại những gì harness kiểm soát: lịch sử, trạng thái, file trong thư mục làm việc. Email đã gửi, lệnh đã đẩy lên máy chủ, bản ghi đã tạo trong một hệ thống khác thì không quay lại được. Đây là thêm một lý do để các hành động ra bên ngoài phải qua phê duyệt.

## Tự kiểm tra

**1.** Trong bốn công cụ của nhiệm vụ mẫu, công cụ nào an toàn để tự chạy lại khi tiếp tục sau sự cố?

> [!solution] Lời giải
> `list_files` và `read_csv` chỉ đọc nên luôn an toàn. `write_file` an toàn nếu ghi cùng nội dung vào cùng đường dẫn. `send_email` không an toàn vì có thể gửi hai lần.

**2.** Nhật ký có dòng "bắt đầu gọi `send_email`, mã 7" nhưng không có dòng "xong mã 7". Harness nên làm gì khi chạy tiếp?

> [!solution] Lời giải
> Không tự gửi lại. Nếu hệ thống email cho tra cứu thư đã gửi, kiểm tra xem thư mã 7 đã đi chưa. Nếu không tra được, dừng và hỏi người. Sau đó ghi kết quả vào nhật ký để lần sau không phải đoán.

**3.** Vì sao không cần, và cũng không thể, "lưu trạng thái của mô hình"?

> [!solution] Lời giải
> Mô hình không giữ gì giữa các lần gọi. Mọi thứ nó "biết" trong một lần chạy đều nằm trong văn bản harness gửi đi. Lưu lại lịch sử đó là đủ để lần gọi tiếp theo y như chưa từng bị ngắt. Vì vậy checkpoint của agent về bản chất là checkpoint của harness.

**4.** Lần chạy đầy đủ bị ngắt giữa lượt 10, lượt cuối. Theo số trong hình, không có checkpoint thì phải gửi lại bao nhiêu token, có checkpoint sau mỗi lượt thì bao nhiêu, và chênh nhau mấy lần?

> [!solution] Lời giải
> Không có checkpoint: cả 10 lượt, 28.480 token. Có checkpoint: chỉ lượt 10, 3.730 token. Chênh 28.480 / 3.730 ≈ 7,6 lần. Ngắt càng muộn, checkpoint càng đáng giá.

> [!sources]
> - Anthropic, [Effective harnesses for long-running agents](https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents), 26/11/2025.
> - Anthropic, [Claude Code checkpointing](https://code.claude.com/docs/en/checkpointing), tài liệu trực tuyến, truy cập 23/12/2026.
> - Anthropic, [Claude Agent SDK overview](https://code.claude.com/docs/en/agent-sdk/overview), tài liệu trực tuyến, truy cập 21/12/2026.
