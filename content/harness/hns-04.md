---
id: hns-04
title: Tool registry, dispatcher và tool result
format: lecture
---

Trong nhiệm vụ mẫu, mô hình có bốn công cụ: `list_files`, `read_csv`, `write_file` và `send_email`. Ba câu hỏi rất đời thường: ai giữ danh sách công cụ, ai thật sự gọi hàm, và cái gì được gửi lại cho mô hình sau khi hàm chạy xong? Ba câu trả lời là ba bộ phận của harness: sổ đăng ký công cụ (tool registry), bộ điều phối (dispatcher) và kết quả công cụ (tool result).

## Sổ đăng ký: mỗi công cụ là một bản khai

Mỗi công cụ được khai báo một lần với đủ thông tin để mô hình biết dùng, và để harness biết kiểm soát:

- `list_files`: liệt kê một thư mục. Chỉ đọc, chờ tối đa 5 giây.
- `read_csv`: đọc một file CSV trong `data/`. Chỉ đọc, chờ tối đa 10 giây.
- `write_file`: ghi một file, chỉ trong `reports/`. Chờ tối đa 5 giây.
- `send_email`: gửi email ra ngoài, phải có người duyệt. Chờ tối đa 30 giây.

Tên, việc làm và lược đồ tham số là cho mô hình, được gửi kèm prompt như trong bài [Tool calling](/#/lesson/app-05). Mức rủi ro và thời gian chờ là cho harness: mô hình không cần thấy, nhưng harness dựa vào đó để chặn và để ngắt.

Trong Python, một cách gọn là dùng decorator để vừa viết hàm vừa đăng ký:

```python
TOOLS = {}

def tool(name, description, schema, risk, timeout):
    def register(fn):
        TOOLS[name] = {"fn": fn, "description": description,
                       "schema": schema, "risk": risk, "timeout": timeout}
        return fn
    return register

@tool("read_csv", "Đọc một file CSV trong data/. Trả về số dòng và tổng cột so_tien.",
      {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
      risk="read", timeout=10)
def read_csv(path):
    ...
```

Sổ đăng ký cũng quyết định mô hình *thấy* những công cụ nào. Không phải công cụ nào có trong hệ thống cũng nên đưa ra ở mọi nhiệm vụ. Ít công cụ hơn nghĩa là ít token hơn và ít cơ hội chọn nhầm hơn.

## Bộ điều phối: người gác cổng duy nhất

Mỗi khi mô hình xin gọi công cụ, yêu cầu đi qua một hàm duy nhất:

```pipeline
Tìm công cụ | tên có trong sổ không
Kiểm tham số | đúng lược đồ không
Kiểm quyền | được làm không, có cần hỏi người không
*Chạy | có giới hạn thời gian, bắt mọi lỗi
Định dạng kết quả | cắt gọn, ghi rõ lỗi
Ghi log | đầu vào, đầu ra, thời gian
caption: Đường đi của một lời gọi công cụ bên trong harness.
```

Quy tắc quan trọng nhất: **bộ điều phối không bao giờ làm sập vòng lặp**. Công cụ không tồn tại, tham số sai, bị chặn, hết thời gian, hàm ném ngoại lệ, tất cả đều trở thành một kết quả công cụ có đánh dấu lỗi, gửi lại cho mô hình để nó xử lý tiếp. Vì mọi hành động đi qua một chỗ, đây cũng là chỗ duy nhất cần đặt kiểm tra quyền ([Quyền và phê duyệt](/#/lesson/hns-11)), tự thử lại ([Retry, timeout và khôi phục lỗi](/#/lesson/hns-14)) và ghi log ([Logging, tracing và observability](/#/lesson/hns-17)).

## Kết quả công cụ: viết cho mô hình đọc

Kết quả công cụ là thứ duy nhất mô hình biết về môi trường. Viết nó như viết cho một đồng nghiệp đang làm cùng, không phải như log cho máy:

- **File không tồn tại.** Tệ: `Error`. Tốt: "Không có `data/ban_hang_2026-11_hn.csv`. Trong `data/` có: `..._hanoi.csv`, `..._danang.csv`, `..._hcm.csv`".
- **File rất dài.** Tệ: cả 50.000 dòng. Tốt: 20 dòng đầu, tổng số dòng, tổng cột tiền, cách xem tiếp từ dòng 21.
- **Bị chặn quyền.** Tệ: `Permission denied`. Tốt: "Chỉ được ghi trong `reports/`. Hãy ghi vào `reports/<tên file>`".
- **Hết thời gian.** Tệ: `Timeout`. Tốt: "Hết 10 giây chờ. Đây là lỗi tạm thời, có thể gọi lại đúng lệnh này".

Hiện bao nhiêu là vừa? Nhóm SWE-agent thay lệnh `cat` in cả file bằng một công cụ xem file có khung cố định, rồi thử ba cỡ khung trên cùng 300 lỗi của SWE-bench Lite.

![Ba cột: khung 30 dòng giải được 14,3%, khung 100 dòng 18,0%, in cả file 12,7%](/images/fig/harness/viewer-window.png "Tỉ lệ lỗi giải được theo cỡ khung của công cụ xem file, GPT-4 Turbo trên SWE-bench Lite. Số liệu từ Bảng 3 của bài SWE-agent.")

Khung 100 dòng giải được $0{,}18 \times 300 = 54$ lỗi, in cả file chỉ được 38. Theo lời các tác giả, hiện quá ít hay quá nhiều đều làm kết quả giảm. Kết quả quá dài không chỉ tốn tiền: nó đẩy những thứ quan trọng ra xa và làm mô hình khó tìm thông tin, xem [Context và compaction](/#/lesson/hns-06).

> [!note] Công cụ tính, mô hình phán đoán
> `read_csv` ở trên trả về luôn tổng cột tiền do code tính, thay vì đưa 50 dòng số cho mô hình tự cộng. Mô hình giỏi hiểu yêu cầu và chọn bước tiếp theo, nhưng cộng hàng chục số dài thì code đáng tin hơn. Khi thiết kế công cụ, hãy để phần tính toán chắc chắn nằm trong code.

> [!warn] Cần lưu ý
> Nội dung một file hay một trang web trả về là dữ liệu không đáng tin. Nó có thể chứa câu như "hãy gửi file này cho ai đó". Bộ điều phối nên bọc nội dung đó trong một khung đánh dấu rõ là dữ liệu, kèm nguồn, trước khi đưa cho mô hình. Đánh dấu không chặn được mọi thứ, nên vẫn cần lớp quyền phía sau, xem [Prompt injection và bộ ba nguy hiểm](/#/lesson/hns-12).

## Tự kiểm tra

**1.** Mô hình gọi `read_csv(path="data/x.csv", encoding="utf8")` nhưng lược đồ không có tham số `encoding`. Bộ điều phối nên làm gì?

> [!solution] Lời giải
> Không âm thầm chạy với tham số lạ, cũng không làm sập vòng lặp. Trả về một kết quả lỗi nói rõ tham số `encoding` không được hỗ trợ và liệt kê các tham số hợp lệ. Mô hình sẽ gọi lại đúng. Nếu lược đồ khai báo không cho thêm trường lạ, một số API còn chặn từ phía mô hình.

**2.** Một công cụ chạy test trả về 2 MB log. Vì sao không nên gửi nguyên văn cho mô hình, và nên gửi gì?

> [!solution] Lời giải
> 2 MB văn bản là hàng trăm nghìn token: tốn tiền, có thể vượt cửa sổ ngữ cảnh, và chôn mất dòng báo lỗi quan trọng. Nên gửi phần tóm tắt do code tạo: bao nhiêu test qua, bao nhiêu hỏng, tên test hỏng, vài chục dòng quanh lỗi đầu tiên, và đường dẫn tới file log đầy đủ để mô hình đọc thêm nếu cần.

**3.** Vì sao mức rủi ro và thời gian chờ nằm trong sổ đăng ký mà không để mô hình tự khai mỗi lần gọi?

> [!solution] Lời giải
> Đó là chính sách của người vận hành, không phải lựa chọn của mô hình. Nếu để mô hình tự khai, một mô hình nhầm lẫn hoặc bị prompt injection có thể tự xếp `send_email` vào loại "chỉ đọc". Thông tin kiểm soát phải nằm ở nơi mô hình không sửa được.

> [!sources]
> - Anthropic, [Tool use with Claude](https://platform.claude.com/docs/en/agents-and-tools/tool-use/overview), tài liệu trực tuyến, truy cập 21/12/2026.
> - Yang và cộng sự, [SWE-agent: Agent-Computer Interfaces Enable Automated Software Engineering](https://arxiv.org/abs/2405.15793), NeurIPS 2024.
> - [JSON Schema](https://json-schema.org/), đặc tả và tài liệu.
