---
id: gen-04
slug: tool-calling-ai-agents
course: genai-llm
order: 4
title: Tool Calling, AI Agents và Agent Workflows
englishTitle: Tool Calling & Agent Workflows
difficulty: intermediate
estimatedMinutes: 15
prerequisites:
  - gen-01
  - gen-03
tags:
  - tool-calling
  - ai-agents
  - workflows
sources:
  - hf-nlp
  - fastapi-docs
libraries:
  - python
  - pydantic
objectives:
  - Thiết kế danh mục công cụ an toàn bằng Pydantic Schema, Allow-list Registry và cô lập quyền thực thi.
  - Xây dựng Safe Tool Dispatcher kèm vòng lặp sửa lỗi tham số (Schema Error Feedback) và giới hạn bước tối đa (max_steps).
  - Phân biệt rõ khi nào dùng Agent Workflow cố định và khi nào cần Autonomous Agent Loop trong thực tế sản xuất.
playground: null
isSupplementary: false
---

<!-- tier:quick -->

## Bài toán thực tế

Khi trợ lý AI không chỉ trả lời câu hỏi tĩnh từ RAG mà cần tra cứu đơn hàng `ORD-1024`, tính số tiền hoàn trả theo quy định 7 ngày và đối chiếu chính sách vận chuyển, LLM tự nó không thể truy cập trực tiếp vào cơ sở dữ liệu nội bộ hay thực hiện phép tính tài chính chính xác tuyệt đối.

Đưa công cụ cho LLM giải quyết vấn đề trên, nhưng nếu triển khai cẩu thả sẽ phát sinh 3 rủi ro nghiêm trọng:
1. LLM gọi sai tên hàm không tồn tại hoặc truyền sai định dạng tham số (ví dụ truyền `"1024"` thay vì `"ORD-1024"`).
2. Mô hình rơi vào vòng lặp vô hạn (infinite loop) khi tự gọi đi gọi lại một công cụ thất bại, làm cháy ngân sách API.
3. Gắn nhầm `eval()` hoặc cho LLM tùy ý sinh lệnh SQL/Shell không qua Allow-list Registry gây lỗ hổng thực thi mã tùy ý.

## Lý thuyết đủ dùng

![So sánh Fixed Agent Workflow và Autonomous Tool-Calling Loop an toàn](/diagrams/gen-04.svg)

**Quan sát hình:** Hình bên trái là **Fixed Agent Workflow** với chuỗi bước xác định sẵn (tra đơn -> tính tiền hoàn -> trả lời), chi phí và độ trễ ổn định. Hình bên phải là **Autonomous Agent Loop** hoạt động theo chu kỳ `Plan -> Validate Schema -> Safe Dispatch -> Observe`: mỗi lời gọi hàm đi qua Pydantic validation; nếu sai, lỗi cấu trúc được gửi lại như một `observation` để LLM tự sửa tham số, đồng thời bộ đếm `max_steps` luôn đóng vai trò cầu chì ngắt mạch.

Ba nguyên tắc vàng khi thiết kế hệ thống gọi công cụ:
1. **Allow-list Registry thay vì thực thi động**: LLM chỉ chọn tên hàm từ danh sách đăng ký tĩnh (`TOOL_REGISTRY`). Không bao giờ truyền chuỗi từ LLM vào `eval`, `exec`, hay câu SQL ghép chuỗi.
2. **Validation Error là tín hiệu học tại thời điểm chạy**: khi `OrderLookupArgs` từ chối `"1024"`, việc trả về chuỗi `"Sai tham số tại ('order_id',): String should match pattern '^ORD-\\d{4}$'"` giúp mô hình tự điều chỉnh thành `"ORD-1024"` ngay ở bước kế tiếp.
3. **Ưu tiên Workflow trước, Agent sau**: nếu quy trình nghiệp vụ đã biết trước thứ tự bước (ví dụ 90% ca hỗ trợ hoàn tiền chỉ gồm 2 bước tuần tự), hãy dùng **Fixed Workflow** (rẻ, nhanh, dễ test) thay vì nhường quyền điều phối hoàn toàn cho vòng lặp Agent tự trị.

**Khi nào nên dùng và không nên dùng:**

| Kiến trúc | Nên dùng khi | Không nên dùng khi |
| --- | --- | --- |
| Fixed Agent Workflow | Quy trình nghiệp vụ ổn định, số bước cố định (như tra cứu -> tính toán -> phản hồi), cần độ tin cậy và độ trễ thấp | Bài toán có đường đi phụ thuộc nhiều vào dữ liệu trả về không đoán trước được |
| Autonomous Agent Loop (có `max_steps`) | Tác vụ nghiên cứu, gỡ lỗi hoặc xử lý yêu cầu đa nhánh phức tạp cần phản ứng linh hoạt với kết quả quan sát trung gian | Các nghiệp vụ đơn giản 1-2 bước (gây dư thừa lượt gọi LLM, tốn chi phí và khó tái lập) |

## Thư viện sử dụng

| Thư viện | Công dụng trong bài toán | API chính | Input / Output | Tham số & lỗi phổ biến | Thay thế khi cần |
| --- | --- | --- | --- | --- | --- |
| Pydantic v2 | Kiểm định chặt chẽ tham số từng tool trước khi chạm backend | `BaseModel`, `Field(pattern=...)`, `model_validate()` | Input: `dict` args từ LLM; Output: object tham số hợp lệ hoặc lỗi | Quên `Field(ge=0)` cho số tiền/số ngày hoặc thiếu regex khóa định dạng ID | JSON Schema Validator thuần |
| FastAPI (Sản xuất) | Công bố tool nội bộ thành microservice REST API có sẵn OpenAPI schema cho Agent gọi | `FastAPI()`, `@app.post(...)`, `Depends()` | Input: Pydantic request model; Output: JSON observation có cấu trúc | Chưa tách biệt tool chỉ đọc (`GET`) và tool ghi dữ liệu có tác dụng phụ (`POST/DELETE`) cần xác nhận người dùng | MCP (Model Context Protocol) server |
| Python `dataclasses` + `time` | Lưu vết thực thi `TraceStep` để kiểm toán từng bước gọi hàm | `perf_counter()`, `ToolSpec` | Input: kết quả từng tool; Output: log cấu trúc `step`, `tool`, `ok`, `latency_ms` | Không ghi lại `Trace Log` làm đội ngũ không thể gỡ lỗi khi Agent trả sai | OpenTelemetry, LangSmith |
| OpenAI / Gemini / Anthropic SDK (Sản xuất) | Cung cấp danh sách `tools` JSON Schema cho LLM và nhận về `tool_calls` | `tools=[...]`, `tool_choice="auto"` | Input: lịch sử hội thoại + schema; Output: lời gọi tool hoặc câu trả lời cuối | Không truyền kết quả tool kèm đúng `tool_call_id` trong lịch sử tin nhắn | `LangGraph`, `SmolAgents` |

## Workflow thực tế

1. **Liệt kê và phân quyền Tool**: tách riêng tool chỉ đọc an toàn (`lookup_order`, `search_policy`) khỏi hành động nhạy cảm (chuyển khoản, xóa dữ liệu - vốn luôn cần Human-in-the-Loop).
2. **Định nghĩa Pydantic Schema cho từng Tool**: đặt `pattern`, phạm vi số (`ge`, `le`) và `description` rõ ràng để LLM hiểu đúng định dạng ngay từ đầu.
3. **Cài đặt `dispatch_tool` an toàn**: kiểm tra tên tool trong `TOOL_REGISTRY`, xác thực tham số bằng `model_validate`, bắt ngoại lệ trả về JSON `{"ok": False, "error": ...}` kèm thời gian thực thi `latency_ms`.
4. **Giới hạn `max_steps` và theo dõi `TraceStep`**: chạy vòng lặp phản hồi lỗi Schema nếu có, nhưng ngắt ngay với trạng thái `STOPPED_MAX_STEPS` nếu chạm trần bước.
5. **Tối ưu kiến trúc**: trích các nhánh thường gặp nhất ra thành **Fixed Workflow** thuần túy để giảm số lượt gọi LLM từ 4-5 lần xuống còn 1-2 lần gọi hoặc thậm chí 0 lần LLM ở phần điều phối.

## Tổng kết nhanh

- Không bao giờ để LLM thực thi mã tùy ý; mọi công cụ phải nằm trong Allow-list Registry và đi qua Pydantic validation.
- Trả thông báo `ValidationError` có cấu trúc cho LLM ở bước tiếp theo giúp Agent tự sửa lỗi định dạng tham số một cách đáng tin cậy.
- Luôn đặt cầu chì `max_steps` để chặn đứng vòng lặp vô hạn và bảo vệ chi phí hệ thống.
- Trong phần lớn bài toán doanh nghiệp, **Fixed Workflow** đơn giản luôn nhanh, rẻ và dễ kiểm soát hơn **Autonomous Agent Loop**.

<!-- tier:practice -->

## Giải thích code mẫu theo khối

File [gen-04.py](file:///examples/genai-llm/gen-04.py) cài đặt hoàn chỉnh hai mô hình điều phối công cụ chạy offline 100%:

- **Khối `tool_schemas`**: định nghĩa 3 Pydantic model chuẩn hóa tham số (`OrderLookupArgs` với regex `^ORD-\d{4}$`, `RefundCalcArgs` với số tiền dương và số ngày `0..365`, `PolicySearchArgs`), cùng `TOOL_REGISTRY` chỉ cho phép 3 hàm Python thuần tương ứng.
- **Khối `safe_dispatcher`**: hàm `dispatch_tool` kiểm tra tính hợp lệ của tên tool, xác thực tham số qua `spec.args_model.model_validate(raw_args)`, gọi hàm thực thi và đo thời gian `latency_ms` ở mức sub-millisecond.
- **Khối `agent_loop`**: xây dựng cả `run_agent_loop` (kèm planner mô phỏng kịch bản sai mã đơn ở bước 1 rồi tự sửa ở bước 2, và kịch bản kẹt vòng lặp vượt `max_steps=3`) lẫn `run_fixed_workflow` (thực thi tuần tự cố định chỉ trong 2 bước).

## Đọc kết quả thực tế

Khi chạy `examples/genai-llm/gen-04.py`, toàn bộ log thực thi ghi lại các bước như sau:

```text
=== 1. Chạy Agent Loop với phục hồi lỗi Pydantic Schema và Trace Log ===
Trạng thái: COMPLETED | Số bước: 4
Câu trả lời cuối: Đơn ORD-1024 đủ điều kiện hoàn 1,200,000 đồng (phí 0 đồng).
  Step 1 | tool=lookup_order | ok=False | obs={'ok': False, 'error': "Sai tham số tại ('order_id',): String should match pattern '^ORD-\\d{4}$'", 'latency_ms': 0.665}
  Step 2 | tool=lookup_order | ok=True | obs={'ok': True, 'data': {'found': True, 'order_id': 'ORD-1024', 'item': 'Bàn phím cơ', 'amount_vnd': 1200000, 'days_since_delivery': 5, 'status': 'delivered'}, 'latency_ms': 0.423}
  Step 3 | tool=calculate_refund | ok=True | obs={'ok': True, 'data': {'eligible': True, 'refund_vnd': 1200000, 'fee_vnd': 0}, 'latency_ms': 0.016}
```

Các kết quả đối chiếu còn lại cho thấy rõ hai cơ chế an toàn:
- Khi cho planner cố tình lặp truy vấn hỏng trong kịch bản vòng lặp vô hạn với `max_steps = 3`, hàm ngắt đúng hạn tại bước thứ 3: `Trạng thái chặn vòng lặp: STOPPED_MAX_STEPS | Steps=3`.
- Khi chuyển bài toán cố định trên sang `run_fixed_workflow`, hệ thống hoàn thành chính xác trong đúng 2 bước xác định không qua vòng lặp thử sai: `Fixed Workflow: status=COMPLETED | steps=2 | Đơn ORD-1024 hoàn 1,200,000 đồng.`

## AI Coding Practice

Dùng prompt dưới đây để nhờ AI dựng bộ khung Tool Dispatcher an toàn:

```text
Viết bộ khung Tool Calling bằng Python và Pydantic v2 gồm: (1) Registry ánh xạ tên tool sang Pydantic args model và hàm thực thi, tuyệt đối không dùng eval/exec; (2) hàm dispatch_tool kiểm tra tên tool trong Registry, validate tham số, trả về dictionary chuẩn {ok, data, error, latency_ms}; (3) vòng lặp run_agent_loop có giới hạn max_steps, ghi lại TraceStep từng bước và dừng an toàn với trạng thái STOPPED_MAX_STEPS nếu vượt ngân sách.
```

**Checklist kiểm chứng code AI tạo ra trước khi tin tưởng:**
- [ ] Có chắc chắn code không dùng `eval()`, `getattr()` không kiểm soát hay chạy câu lệnh shell từ chuỗi LLM sinh ra không?
- [ ] Khi tham số tool không hợp lệ, `dispatch_tool` có trả thông báo lỗi có ích cho LLM tự sửa thay vì làm sập chương trình không?
- [ ] Tham số `max_steps` có phải điều kiện dừng cứng trong vòng lặp `for/while` không?
- [ ] Các hành động có tác dụng phụ ghi dữ liệu hoặc tài chính có được tách riêng khỏi nhóm công cụ tự động chạy không?

<!-- tier:deep -->

## Kiến thức chuyên sâu (Tùy chọn)

### Chuyển đổi từ ReAct tự do sang Typed Graph Workflow

Mẫu ReAct cổ điển (`Thought -> Action -> Observation`) rất linh hoạt ở giai đoạn thử nghiệm (PoC), nhưng trong sản xuất thường gặp ba vấn đề: khó dự đoán chi phí token, nhạy cảm với thay đổi nhỏ trong prompt, và dễ lặp bước thừa khi một tool trả về rỗng. Khi đã tích lũy đủ log thực tế từ giai đoạn PoC, đội ngũ kỹ thuật thường chuyển luồng chạy thành **Stateful Directed Graph** (như máy trạng thái hoặc mô hình LangGraph), trong đó LLM chỉ đảm nhận đúng các nút phân nhánh hoặc trích xuất dữ liệu đầu cuối, còn toàn bộ phần chuyển trạng thái, kiểm tra điều kiện số tiền và gọi API thanh toán nằm trong code Python có unit test 100%.

### Thiết kế Idempotency cho các Tool có tác dụng phụ

Nếu Agent phải thực hiện thao tác thay đổi dữ liệu (ví dụ tạo phiếu hoàn tiền `create_refund_ticket`), mạng chập chờn hoặc vòng lặp retry có thể làm Agent gọi hàm đó 2 lần cho cùng một đơn hàng. Do đó mọi công cụ ghi dữ liệu cần nhận thêm trường `idempotency_key` (ví dụ ghép từ `conversation_id` + `order_id` + `action`) để backend đảm bảo gọi lặp 2 lần vẫn chỉ thực thi giao dịch đúng 1 lần.

## Tài liệu chính thức và tham khảo

- `hf-nlp`: Hugging Face NLP Course và Agents Course, giới thiệu Tool Calling, Function Calling và vòng lặp ReAct an toàn.
- `fastapi-docs`: Tài liệu FastAPI về tích hợp Pydantic v2 validation cho API công cụ phục vụ Agent và sinh OpenAPI Schema tự động.
