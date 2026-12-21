---
id: hns-13
title: Checkpoint và resume
format: lecture
---

Một agent đã chạy 80 lượt trong hai tiếng thì API mô hình báo quá tải, hoặc laptop sập nguồn, hoặc agent dừng chờ bạn duyệt một hành động và bạn đi ngủ. Không có checkpoint, cách duy nhất là chạy lại từ đầu: thêm hai tiếng, trả tiền lại cho 80 lượt, và tệ hơn, những việc đã làm có thể bị làm lại lần nữa.

## Lưu cái gì

Mô hình không có trạng thái để lưu: mỗi lần gọi, nó chỉ nhận văn bản và trả văn bản. Thứ cần lưu là mọi thứ *harness* biết:

- **Lịch sử hội thoại**: toàn bộ các lượt, để lần gọi tiếp theo gửi đúng như chưa từng bị ngắt.
- **Trạng thái của harness**: file đã đọc, file đã ghi, phê duyệt đã có, số lượt và token đã dùng, như bài [Working memory và persistent state](/#/lesson/hns-07).
- **Vị trí trong kế hoạch**: việc nào xong, việc nào đang làm.
- **Thay đổi trên môi trường**: file đã sửa, commit đã tạo. Thường không cần chép lại, chỉ cần ghi lại đã thay đổi gì.

## Ba cách lưu

**Ảnh chụp sau mỗi lượt.** Cuối mỗi vòng, ghi toàn bộ trạng thái ra một file JSON. Chạy tiếp thì đọc file mới nhất. Đơn giản, hợp với agent nhỏ.

**Nhật ký sự kiện chỉ ghi thêm (append-only).** Mỗi sự kiện, ví dụ "mô hình gọi `read_csv`", "công cụ trả về 4 dòng", "người dùng từ chối", là một dòng ghi thêm vào cuối file. Muốn biết trạng thái ở bất kỳ thời điểm nào thì đọc lại nhật ký từ đầu. Cách này cho cả checkpoint lẫn log gỡ lỗi trong một thứ, và là cách mô phỏng gỡ lỗi harness của khóa học lưu từng bước.

**Dùng chính môi trường làm checkpoint.** Commit git sau mỗi bước, cập nhật file tiến độ. Anthropic dùng cách này cho agent viết ứng dụng qua nhiều phiên: phiên mới đọc lịch sử git và file tiến độ để biết đang ở đâu. Claude Code cũng tự lưu trạng thái file trước mỗi lần sửa để bạn quay lại được.

## Chỗ khó: việc đã làm nửa chừng

Giả sử máy sập đúng lúc harness đang gửi email. Email đã đi chưa? Không ai biết chắc. Nếu chạy tiếp và gửi lại, người nhận có hai email. Với chuyển tiền, hậu quả nặng hơn nhiều.

Khái niệm then chốt là **lũy đẳng (idempotent)**: làm một lần hay làm nhiều lần cho cùng một kết quả.

| Công cụ | Lũy đẳng? | Khi chạy tiếp |
|---|---|---|
| `list_files`, `read_csv` | có, chỉ đọc | cứ chạy lại |
| `write_file` cùng nội dung, cùng đường dẫn | có | cứ chạy lại |
| `send_email` | không | kiểm tra đã gửi chưa, hoặc hỏi người |
| tạo đơn hàng, chuyển tiền | không | dùng mã chống trùng, hoặc hỏi người |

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

> [!sources]
> - Anthropic, [Effective harnesses for long-running agents](https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents), 11/2025.
> - Anthropic, [Claude Agent SDK overview](https://code.claude.com/docs/en/agent-sdk/overview), tài liệu trực tuyến, truy cập 21/12/2026.
