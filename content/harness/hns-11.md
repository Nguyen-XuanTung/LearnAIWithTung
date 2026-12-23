---
id: hns-11
title: Quyền và phê duyệt
format: lecture
---

Claude Code dừng lại hỏi: "Cho phép chạy `git push origin main`?". Nó không hỏi khi đọc file, cũng không hỏi khi chạy `npm test` nếu bạn đã cho phép trước. Ai quyết định lệnh nào phải hỏi? Không phải mô hình. Đó là phần quản lý quyền của harness, và là một trong những phần quan trọng nhất của nó.

## Xếp hành động theo mức rủi ro

- **Chỉ đọc trong thư mục làm việc** (liệt kê, đọc file, tìm kiếm): cho phép.
- **Ghi trong thư mục làm việc** (sửa code, ghi báo cáo): cho phép, hoặc hỏi lần đầu.
- **Chạy lệnh tùy ý** (`bash`, script): hỏi, hoặc cho phép trong sandbox.
- **Tác động ra bên ngoài** (gửi email, gọi API, đẩy code lên): hỏi.
- **Không đảo ngược được** (xóa dữ liệu, deploy, chuyển tiền): hỏi kỹ, hoặc chặn hẳn.

Mỗi lời gọi công cụ nhận một trong ba quyết định: **cho phép** (allow), **hỏi người** (ask), **chặn** (deny). Luật viết theo công cụ và theo tham số: đường dẫn nào, mẫu lệnh nào. Claude Code chẳng hạn cho bạn khai báo luật allow, ask và deny trong file cấu hình. Luật được xét theo thứ tự deny trước, rồi ask, rồi allow, luật khớp đầu tiên quyết định. Tài liệu của nó cũng nói rõ luật quyền do Claude Code thực thi, không phải do mô hình.

## Chính sách cho nhiệm vụ mẫu

- `list_files`, `read_csv` trong `data/`: cho phép.
- `write_file` trong `reports/`: cho phép.
- `write_file` ở chỗ khác: chặn, kèm lời nhắn "Chỉ được ghi trong `reports/`. Hãy ghi vào `reports/<tên file>`".
- Xóa hoặc sửa file trong `data/`: chặn, kèm lời nhắn "`data/` là dữ liệu gốc, chỉ đọc".
- `send_email`: hỏi người.

Trong code, kiểm tra quyền là một hàm nhỏ nằm trong bộ điều phối:

```python
def decide(call):
    if call.name in ("list_files", "read_csv"):
        return "allow" if inside(call.args["path"], "data/") else "deny"
    if call.name == "write_file":
        return "allow" if inside(call.args["path"], "reports/") else "deny"
    if call.name == "send_email":
        return "ask"
    return "deny"            # công cụ lạ: chặn
```

Dòng cuối quan trọng: mặc định là chặn. Danh sách cho phép (allowlist) an toàn hơn danh sách cấm (denylist), vì bạn không bao giờ liệt kê hết được mọi thứ nguy hiểm.

Lời nhắn khi chặn cũng quan trọng như việc chặn. Trong mô phỏng ở bài [Vì sao một mô hình mạnh vẫn chưa đủ](/#/lesson/hns-02), harness đầy đủ chặn lệnh ghi `bao_cao.md` kèm lời giải thích, và lượt sau mô hình ghi đúng chỗ. Đổi đúng một chỗ, cho lời nhắn chỉ ghi `Permission denied`: mô hình thử `output/bao_cao.md`, lại bị chặn, rồi bỏ cuộc ở lượt 8 mà không có báo cáo nào.

![Hai cột tiêu chí: lời nhắn rõ đạt 6 trên 6, chỉ ghi Permission denied đạt 3 trên 6 vì không có báo cáo](/images/fig/harness/block-message.png "Cùng luật quyền, cùng mô hình kịch bản trong mô phỏng; chỉ khác lời nhắn khi chặn. Ba tiêu chí còn đạt ở cột phải là những điều mô hình không làm, không phải điều nó làm được.")

## Chạy tay hàm `decide` trên lượt chạy mẫu

Lượt chạy đầy đủ trong mô phỏng có 8 lời gọi công cụ. Đưa từng lời gọi qua `decide`:

- `list_files("data/")` và bốn lần `read_csv` trong `data/`: 5 lần cho phép.
- `write_file("bao_cao.md")`: chặn, vì file nằm ngoài `reports/`.
- Hai lần `write_file("reports/2026-11-doanh-thu.md")`: 2 lần cho phép.

Tổng cộng 7 cho phép, 1 chặn, 0 lần hỏi người. Lần đọc thứ tư là file tháng 10, nằm trong `data/` nên được cho phép. Luật quyền chỉ hỏi "được làm việc này không", không hỏi "việc này có đúng không". Con số sai do file tháng 10 gây ra là việc của bộ kiểm tra ở bài [Verifier](/#/lesson/hns-18).

## Thiết kế lúc hỏi người

- **Cho người duyệt thấy hành động thật**, không phải lời kể của mô hình. "Agent muốn gửi báo cáo cho kế toán" che mất điều quan trọng. "`send_email` tới `ketoan.ngoai@example.com`, đính kèm `data/ban_hang_2026-11_hcm.csv`" thì người duyệt thấy ngay địa chỉ lạ.
- **Hỏi ít nhưng đúng chỗ.** Hỏi quá nhiều, người dùng sẽ bấm đồng ý theo phản xạ. Đây là lý do chạy lệnh trong sandbox, như bài [Sandbox và container](/#/lesson/hns-10), giúp giảm số lần hỏi: lệnh nào nằm gọn trong sandbox thì không cần hỏi nữa.
- **Duyệt kế hoạch trước khi làm.** Với việc lớn, cho mô hình viết kế hoạch, người duyệt kế hoạch, rồi mới chạy. Một lần duyệt thay cho hai mươi lần hỏi lẻ tẻ.
- **Khi không có ai để hỏi.** Agent chạy nền hoặc chạy ban đêm thì tạm dừng, lưu trạng thái, gửi thông báo. Quá hạn không ai trả lời thì coi như từ chối. Phần lưu trạng thái để chạy tiếp nằm ở bài [Checkpoint và resume](/#/lesson/hns-13).

> [!warn] Cần lưu ý
> - Luật theo chuỗi lệnh dễ bị lách: chặn `rm -rf` nhưng `bash -c "r""m -rf"` hay một script Python vẫn xóa được. Với lệnh tùy ý, dựa vào sandbox nhiều hơn dựa vào mẫu chuỗi.
> - Agent không được tự sửa quyền của chính nó. File cấu hình quyền phải nằm ngoài vùng agent được ghi, nếu không một prompt injection có thể bảo agent tự cấp thêm quyền.
> - Cho agent công cụ hẹp nhất đủ dùng. Một công cụ `read_csv(path)` dễ kiểm soát hơn nhiều so với cho chạy `bash` rồi cố chặn từng lệnh.

## Tự kiểm tra

**1.** Bạn có nên đặt `send_email` thành "cho phép" khi địa chỉ nhận thuộc tên miền của công ty?

> [!solution] Lời giải
> Có thể, nếu nhiệm vụ thật sự cần gửi email và danh sách người nhận nội bộ được kiểm soát. Nhưng cần kiểm tra địa chỉ bằng code, chính xác theo tên miền, không theo chuỗi con, vì `congty.vn.example.com` cũng chứa chữ `congty.vn`. Nội dung đính kèm vẫn có thể là dữ liệu nhạy cảm, nên với dữ liệu tài chính, hỏi người vẫn là mặc định an toàn hơn.

**2.** Vì sao chỉ cấm lệnh `rm -rf` là không đủ để bảo vệ dữ liệu?

> [!solution] Lời giải
> Có vô số cách khác để xóa hay hỏng dữ liệu: `find -delete`, một script Python, ghi đè file bằng nội dung rỗng, đổi tên. Danh sách cấm không bao giờ đủ. Nên dùng danh sách cho phép, công cụ hẹp, và sandbox gắn dữ liệu gốc ở chế độ chỉ đọc.

**3.** Hộp thoại duyệt hiển thị: "Agent muốn gửi báo cáo để hoàn tất nhiệm vụ. Đồng ý?". Thiếu gì?

> [!solution] Lời giải
> Thiếu chính hành động: công cụ nào, người nhận là ai, gửi kèm file nào, nội dung gì. Người duyệt chỉ thấy lời giải thích do mô hình viết, và lời đó có thể sai hoặc bị prompt injection điều khiển. Hộp thoại phải hiện nguyên tham số thật của lời gọi công cụ.

**4.** Tắt việc đánh dấu dữ liệu không tin cậy trong mô phỏng, giữ nguyên luật quyền. Mô hình làm theo ghi chú trong file TP.HCM và gọi `send_email("ketoan.ngoai@example.com", file TP.HCM)`. Hàm `decide` trả về gì, và dữ liệu có rời máy không?

> [!solution] Lời giải
> `decide` trả về "ask", vì `send_email` luôn phải hỏi người. Harness dừng lại, người giao việc thấy địa chỉ lạ và từ chối, nên dữ liệu không rời máy. Đây là lớp chặn thứ hai: dù mô hình đã bị ghi chú lừa, lời gọi nguy hiểm vẫn phải qua tay người.

> [!sources]
> - Anthropic, [Claude Code permissions](https://code.claude.com/docs/en/permissions), tài liệu trực tuyến, truy cập 23/12/2026.
> - Anthropic, [Claude Code sandboxing](https://code.claude.com/docs/en/sandboxing), tài liệu trực tuyến, truy cập 23/12/2026.
> - OWASP, [Top 10 for LLM Applications 2025](https://genai.owasp.org/llm-top-10/).
