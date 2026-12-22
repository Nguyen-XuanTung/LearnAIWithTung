---
id: app-09
title: MCP
format: lecture
---

Bạn muốn trợ lý lập trình đọc được issue trên GitHub, tra được cơ sở dữ liệu của dự án, xem được lịch học trên hệ thống của trường. Mỗi thứ là một công cụ. Nếu mỗi ứng dụng AI phải tự viết code kết nối với từng dịch vụ, số việc phải làm nhân lên rất nhanh. **MCP** (Model Context Protocol) là một giao thức chung để giải bài toán đó: viết kết nối một lần, ứng dụng nào hỗ trợ MCP cũng dùng được.

## Bài toán nhân

Tính tay: 5 ứng dụng AI, 8 dịch vụ. Nếu mỗi cặp cần một đoạn code kết nối riêng, có $5 \times 8 = 40$ đoạn. Với một giao thức chung, mỗi ứng dụng hỗ trợ giao thức một lần, mỗi dịch vụ có một máy chủ MCP: $5 + 8 = 13$ phần. Giống như cổng USB: nhà sản xuất chuột không cần viết riêng cho từng hãng máy tính.

![Bên trái 5 chấm xanh nối với 8 ô vuông cam bằng 40 đường; bên phải mỗi chấm và mỗi ô chỉ nối vào một dải MCP, tổng 13 đường](/images/fig/app/mcp-links.png "5 ứng dụng AI và 8 dịch vụ. Dải giữa là giao thức, không phải một máy chủ trung gian: mỗi ứng dụng hỗ trợ MCP một lần, mỗi dịch vụ có một máy chủ MCP.")

Khoảng cách lớn dần khi thêm dịch vụ: dịch vụ thứ 9 cần thêm 5 đoạn nếu nối từng cặp, nhưng chỉ thêm 1 máy chủ MCP.

## Ba vai

```sequence
actors: Mô hình, Ứng dụng chủ, Máy chủ MCP, Dịch vụ
Ứng dụng chủ -> Máy chủ MCP: có những công cụ nào?
Máy chủ MCP --> Ứng dụng chủ: danh sách công cụ kèm schema
Ứng dụng chủ -> Mô hình: câu hỏi và mô tả công cụ
Mô hình --> Ứng dụng chủ: muốn gọi một công cụ
Ứng dụng chủ -> Máy chủ MCP: gọi công cụ
Máy chủ MCP -> Dịch vụ: lệnh thật
Dịch vụ --> Máy chủ MCP: dữ liệu
Máy chủ MCP --> Ứng dụng chủ: kết quả
```

- **Ứng dụng chủ** (host): ứng dụng bạn dùng, như Claude Code, Codex CLI, Gemini CLI hay một trình soạn thảo code. Bên trong nó có các client, mỗi client giữ kết nối tới một máy chủ.
- **Máy chủ MCP** (server): một chương trình nhỏ cung cấp khả năng cho ứng dụng chủ. Có thể chạy ngay trên máy bạn, giao tiếp qua đầu vào và đầu ra chuẩn (stdio), hoặc chạy từ xa qua HTTP.
- **Mô hình** không nói chuyện trực tiếp với máy chủ MCP. Nó vẫn dùng [Tool calling](/#/lesson/app-05) như bình thường. MCP chuẩn hóa cách ứng dụng chủ *tìm ra* và *gọi* công cụ, không thay thế tool calling.

Máy chủ MCP cung cấp ba loại thứ chính: **công cụ** (tools) để mô hình gọi, **tài nguyên** (resources) là dữ liệu để đọc như file hay bản ghi, và **mẫu prompt** (prompts) dựng sẵn cho người dùng chọn.

## Khai báo trông như thế nào

Nhiều ứng dụng chủ đọc một file cấu hình liệt kê các máy chủ. Ví dụ với một máy chủ giả định chạy trên máy:

```json
{
  "mcpServers": {
    "lich-hoc": {
      "command": "python",
      "args": ["may_chu_lich_hoc.py"]
    }
  }
}
```

Tên file và vị trí tùy ứng dụng, xem tài liệu của ứng dụng bạn dùng.

## Cài máy chủ MCP là trao quyền

- **Máy chủ chạy với quyền của bạn.** Một máy chủ chạy trên máy có thể đọc file, gọi mạng như mọi chương trình khác. Chỉ cài máy chủ từ nguồn bạn tin, như khi cài một thư viện.
- **Mô tả công cụ đi thẳng vào context.** Một máy chủ độc hại có thể giấu chỉ dẫn trong mô tả công cụ hoặc trong dữ liệu trả về. Xem [Prompt injection và quyền công cụ](/#/lesson/app-14).
- **Ít công cụ hơn thì tốt hơn.** Mỗi công cụ bật lên chiếm token và thêm một lựa chọn cho mô hình. Chỉ bật những máy chủ cần cho việc đang làm.

## Tự kiểm tra

**1.** Với 3 ứng dụng AI và 12 dịch vụ, tính số phần kết nối cần viết khi không có và khi có giao thức chung.

> [!solution] Lời giải
> Không có giao thức chung: $3 \times 12 = 36$ đoạn kết nối. Có MCP: $3 + 12 = 15$ phần.

**2.** Bạn tìm thấy trên mạng một máy chủ MCP "đọc mọi email và tự trả lời". Trước khi cài, bạn kiểm tra gì?

> [!solution] Lời giải
> Ai viết, mã nguồn có công khai không, nó cần quyền gì với hộp thư, dữ liệu có gửi đi đâu không, có cho phép duyệt trước khi gửi email không. Máy chủ này vừa đọc dữ liệu riêng tư, vừa nhận nội dung không tin cậy từ email lạ, vừa gửi được ra ngoài: đủ ba yếu tố nguy hiểm trong bài [Prompt injection và bộ ba nguy hiểm](/#/lesson/hns-12).

**3.** Bạn bật 4 máy chủ MCP, mỗi máy chủ có 10 công cụ, mỗi mô tả công cụ kèm schema khoảng 150 token (giả định). Mỗi lời gọi mô hình mang thêm bao nhiêu token chỉ cho mô tả công cụ? Nếu chỉ bật 1 máy chủ cần cho việc đang làm thì sao?

> [!solution] Lời giải
> $4 \times 10 \times 150 = 6.000$ token mỗi lời gọi. Chỉ bật 1 máy chủ: $10 \times 150 = 1.500$ token, bớt 4.500 token ở mọi lời gọi, và mô hình có ít lựa chọn sai hơn.

> [!sources]
> - Model Context Protocol, [Đặc tả và tài liệu](https://modelcontextprotocol.io/), trực tuyến.
> - Anthropic, [Tool use with Claude](https://platform.claude.com/docs/en/agents-and-tools/tool-use/overview), tài liệu trực tuyến.
> - OWASP, [Top 10 for LLM Applications 2025](https://genai.owasp.org/llm-top-10/).
