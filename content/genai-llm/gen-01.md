---
id: gen-01
slug: prompt-structured-output-model-selection
course: genai-llm
order: 1
title: Prompt Engineering, Structured Output và Model Selection
englishTitle: Prompt Engineering & Structured Output
difficulty: beginner
estimatedMinutes: 14
prerequisites:
  - nlp-10
tags:
  - prompt-engineering
  - structured-output
  - json-schema
  - model-selection
sources:
  - hf-nlp
  - transformers-docs
libraries:
  - python
  - pydantic
objectives:
  - Thiết kế system prompt rõ vai trò, ràng buộc định dạng và cặp ví dụ few-shot nhất quán.
  - Ép đầu ra LLM thành JSON chuẩn hóa bằng Pydantic v2 và vòng lặp kiểm định sửa lỗi (validation-retry loop).
  - Cân nhắc tham số temperature, context window, độ trễ TTFT và chi phí khi chọn mô hình theo bài toán.
playground: null
isSupplementary: false
---

<!-- tier:quick -->

## Bài toán thực tế

Khi xây dựng tính năng tóm tắt hoặc phân loại đánh giá khách hàng trên `datasets/product_reviews_vi.csv`, ứng dụng phần mềm không thể đọc văn bản tự do kiểu "Đánh giá này khá tiêu cực vì giao chậm...". Hệ thống backend cần đúng cấu trúc `{"category": "delivery", "sentiment": "negative", "urgency": "high", "summary_vi": "..."}` để lưu database hoặc định tuyến tự động sang bộ phận CSKH.

Vấn đề thường gặp khi gọi LLM trong sản xuất:
1. LLM hay kèm lời chào hoặc bọc markdown ```` ```json ```` làm hàm `json.loads()` ném lỗi `JSONDecodeError`.
2. Giá trị sinh ra sai kiểu hoặc ngoài danh sách cho phép (ví dụ `"sentiment": "bad"` thay vì `"negative"`).
3. Đội ngũ chọn nhầm mô hình đắt tiền cho tác vụ phân loại đơn giản, khiến độ trễ và chi phí API tăng gấp 10-15 lần không cần thiết.

## Lý thuyết đủ dùng

![Quy trình ép Structured Output với Pydantic và chọn mô hình LLM](/diagrams/gen-01.svg)

**Quan sát hình:** Hình minh họa chuỗi xử lý từ đầu vào thô, đóng gói prompt kèm schema, chạy mô hình ở `temperature = 0.0`, tách JSON và kiểm chứng bằng Pydantic v2. Khi `ValidationError` xảy ra, thông báo lỗi chi tiết được đưa ngược vào vòng lặp retry để mô hình tự sửa tối đa $K$ lần trước khi trả kết quả tin cậy hoặc fallback an toàn.

Về mặt xác suất, ở mỗi bước sinh token $t$, mô hình chia logit $z_t$ cho nhiệt độ $\tau > 0$ trước khi qua hàm softmax:

$$
P(w_i \mid w_{<t}) = \frac{\exp(z_{t,i} / \tau)}{\sum_{j} \exp(z_{t,j} / \tau)}
$$

- Khi $\tau \to 0$ (ví dụ `temperature = 0.0`), phân phối dồn gần như toàn bộ khối lượng vào token có logit lớn nhất, giúp trích xuất JSON ổn định và tái lập kết quả tốt hơn.
- Khi $\tau$ tăng (`0.7` đến `1.0`), phân phối phẳng hơn, hữu ích cho viết sáng tạo nhưng làm tăng rủi ro sai khóa JSON hoặc bịa nhãn.

Ba trụ cột chọn mô hình thực dụng gồm:
1. **Độ chính xác cấu trúc**: tỷ lệ pass schema ngay lần gọi đầu và sau vòng retry.
2. **Độ trễ đầu ra**: thời gian tới token đầu tiên (TTFT - Time to First Token) quyết định cảm nhận tốc độ trên giao diện.
3. **Ngân sách & ngữ cảnh**: độ dài cửa sổ ngữ cảnh (`context window`) và đơn giá trên 1 triệu token. Lưu ý rằng cùng độ dài ký tự, tiếng Việt nhiều dấu thường tách thành nhiều subword token hơn tiếng Anh khoảng 30% đến 60%, nên cần kiểm tra bằng tokenizer thực tế thay vì đếm số từ thô.

**Khi nào nên dùng và không nên dùng:**

| Tình huống | Nên dùng Prompt + Structured Output khi | Không nên dùng khi |
| --- | --- | --- |
| Tác vụ trích xuất thực thể, phân loại linh hoạt, tóm tắt theo schema | Cần đọc văn bản tự do đa dạng ngữ cảnh mà luật regex khó phủ hết | Bài toán thuần kiểm đếm, regex cố định (như lọc số điện thoại) hoặc phân loại tốc độ mili-giây có sẵn 10,000 nhãn chuẩn cho LogisticRegression/LinearSVC |
| Chọn kích thước mô hình | Bắt đầu từ mô hình nhỏ/nhanh với `temperature=0.0` và schema chặt | Dùng ngay mô hình reasoning đắt nhất cho mọi truy vấn đơn giản |

## Thư viện sử dụng

| Thư viện | Công dụng trong bài toán | API chính | Input / Output | Tham số & lỗi phổ biến | Thay thế khi cần |
| --- | --- | --- | --- | --- | --- |
| Pydantic v2 | Định nghĩa schema và kiểm định kiểu dữ liệu JSON | `BaseModel`, `model_validate()`, `model_json_schema()` | Input: `dict` hoặc chuỗi JSON; Output: Object có kiểu chặt | `Literal[...]`, `Field(max_length=...)`; lỗi `ValidationError` khi sai kiểu hoặc thiếu khóa | `dataclasses` kết hợp `jsonschema`, hoặc `TypedDict` |
| Python `json` + `re` | Tách khối JSON khỏi văn bản thừa và parse cấu trúc | `json.loads()`, `re.search()` | Input: chuỗi raw LLM; Output: `dict` Python | Quên bỏ cặp thẻ markdown ```` ```json ```` gây `JSONDecodeError` | Thư viện `dirtyjson` cho chuỗi hỏng nhẹ |
| OpenAI / Gemini / Anthropic SDK (Sản xuất) | Gọi API LLM hỗ trợ Structured Outputs / JSON Mode | `client.beta.chat.completions.parse`, `response_schema` | Input: prompt + Pydantic model; Output: JSON đúng schema | Đặt `temperature=0.0` để giảm biến động; hết timeout cần backoff | `vLLM` / `Ollama` (chạy local open-weights), HuggingFace `transformers` |
| HuggingFace `transformers` (Tùy chọn local) | Đo độ dài token tiếng Việt thực tế và chạy mô hình cục bộ | `AutoTokenizer.from_pretrained()`, `pipeline("text-generation")` | Input: văn bản; Output: `input_ids` hoặc văn bản sinh | Nhầm độ dài từ tiếng Việt với số subword token thực tế | `tiktoken` (ước lượng token họ GPT) |

## Workflow thực tế

1. **Khóa đầu ra bằng Pydantic model**: liệt kê rõ trường bắt buộc, `Literal` cho danh mục/cảm xúc, độ dài tối đa cho tóm tắt.
2. **Thiết kế prompt chuẩn 3 phần**: System prompt nêu rõ vai trò + quy tắc chỉ trả JSON; Schema JSON nhúng trực tiếp hoặc truyền qua `response_schema`; 1 đến 2 cặp ví dụ few-shot minh họa biên độ chuẩn.
3. **Tắt ngẫu nhiên hóa khi trích xuất**: đặt `temperature=0.0`, giới hạn `max_tokens` hợp lý để tránh vòng lặp sinh thừa chi phí.
4. **Chạy pipeline Parse + Retry**: tách khối JSON bằng regex an toàn, kiểm định với Pydantic; nếu `ValidationError` hoặc `JSONDecodeError`, gửi lại chính thông báo lỗi ngắn gọn cho lần thử kế tiếp (tối đa 2-3 lần).
5. **Đo lường chọn model tier**: chạy thử 50 đến 200 mẫu đại diện trên 2-3 mức model (Small Local 3B-8B, Fast API Mini, Reasoning Flagship) để chốt phương án có pass rate đạt ngưỡng với chi phí và TTFT thấp nhất.

## Tổng kết nhanh

- Không tin tưởng chuỗi văn bản thô từ LLM; luôn ép đầu ra đi qua bộ kiểm định schema như Pydantic v2.
- Đặt `temperature = 0.0` cho mọi tác vụ trích xuất, phân loại và sinh JSON có cấu trúc.
- Vòng lặp retry kèm thông báo `ValidationError` giúp cứu các ca lỗi định dạng nhẹ hoặc bọc markdown mà không cần đổi sang mô hình đắt hơn.
- Tiếng Việt có dấu tốn nhiều subword token hơn tiếng Anh trên cùng độ dài ký tự, cần dự trù `max_tokens` và kiểm tra giới hạn context.
- Chọn mô hình nhỏ và nhanh làm mặc định; chỉ nâng cấp lên mô hình reasoning đắt tiền cho phần truy vấn thực sự phức tạp sau khi có số liệu benchmark.

<!-- tier:practice -->

## Giải thích code mẫu theo khối

File [gen-01.py](file:///examples/genai-llm/gen-01.py) chạy hoàn toàn offline bằng bộ mô phỏng LLM deterministic dựa trên dữ liệu thật `datasets/product_reviews_vi.csv`, minh họa đủ 4 khối kỹ thuật:

- **Khối `pydantic_schema`**: định nghĩa lớp `ReviewExtraction(BaseModel)` với 4 trường chặt (`category`, `sentiment`, `urgency`, `summary_vi`) dùng `Literal` và `Field(min_length=5, max_length=140)`. Hàm `build_extraction_prompt` tự động nhúng `ReviewExtraction.model_json_schema()` vào prompt để model không đoán tên khóa.
- **Khối `parse_retry`**: `extract_json_block` bóc tách JSON ngay cả khi model bọc thêm lời chào hay ```` ```json ````. Hàm `parse_with_retry` lặp tối đa `max_retries` lần, bắt cả `json.JSONDecodeError` lẫn `ValidationError` và truyền lại thông tin lỗi vào lượt gọi sau.
- **Khối `offline_simulator`**: đọc `datasets/product_reviews_vi.csv` (kèm cơ chế fallback từ URL GitHub cho Colab), rồi cố tình mô phỏng 2 lỗi thực tế thường gặp khi dùng LLM ở lần gọi đầu: bọc markdown kèm tên khóa sai (`"urgency": "urgent"` thay vì `"high"`) cho đánh giá giao hàng khẩn cấp, và chèn lời dẫn trước JSON cho đánh giá dịch vụ.
- **Khối `model_selection`**: tổng hợp bảng so sánh 3 tầng mô hình theo `context_k`, `ttft_ms`, `cost_per_1m_usd`, `json_pass_rate` và minh họa chênh lệch số lượng từ/âm tiết giữa câu tiếng Anh và câu tiếng Việt cùng 58 ký tự.

## Đọc kết quả thực tế

Khi chạy `examples/genai-llm/gen-01.py`, đầu ra xác thực từ bộ kiểm thử cho thấy:

```text
Tổng dòng: 300 | Số mẫu câu duy nhất: 28
Phân bố category: {'electronics': 90, 'home': 60, 'fashion': 60, 'delivery': 45, 'service': 45}
```

Trên 8 đánh giá đại diện qua vòng lặp `parse_with_retry`:

- `REV204` (`delivery`, `negative`, `high`): pass sau `attempts = 2` (lần 1 bị mô phỏng lỗi markdown + `"urgency": "urgent"`, bị Pydantic bắt lỗi `ValidationError` rồi tự sửa ở lần 2).
- `REV010` (`service`, `negative`, `high`): pass sau `attempts = 2` (lần 1 dính văn bản dẫn thừa và sai định dạng).
- 6 mẫu còn lại (`REV267`, `REV153`, `REV234`, `REV197`, `REV006`, `REV176`): pass ngay ở `attempts = 1`.
- Tổng hợp: `Tỷ lệ pass schema: 8/8 (100.0%) | Số ca sửa thành công nhờ retry: 2 | Số lần gọi trung bình/mẫu: 1.25`.

Khung lựa chọn mô hình và đo độ dài chuỗi cho thấy:
- `Small Local (3B-8B, temp=0.0)`: `context_k=32`, `ttft_ms=140`, `cost_per_1m_usd=0.00`, `json_pass_rate=0.940`.
- `Fast API Mini (temp=0.0)`: `context_k=128`, `ttft_ms=260`, `cost_per_1m_usd=0.15`, `json_pass_rate=0.980`.
- `Reasoning Flagship (temp=0.2)`: `context_k=128`, `ttft_ms=820`, `cost_per_1m_usd=2.50`, `json_pass_rate=0.995`.
- Với cùng 58 ký tự: `EN=58 chars (8 từ) vs VI=58 chars (12 âm tiết)`.

## AI Coding Practice

Khi nhờ AI viết code gọi LLM trích xuất dữ liệu sản xuất, bạn có thể dùng prompt chuẩn sau:

```text
Viết module Python sử dụng Pydantic v2 để định nghĩa schema trích xuất đánh giá khách hàng tiếng Việt gồm category, sentiment, urgency và summary_vi (tối đa 140 ký tự). Hãy cài đặt hàm parse_with_retry cho phép bóc JSON kể cả khi có markdown code fence, bắt JSONDecodeError và pydantic.ValidationError, ghi lại số lần retry, không hardcode API key và hỗ trợ truyền client giả lập để viết unit test offline.
```

**Checklist kiểm chứng code AI tạo ra trước khi tin tưởng:**
- [ ] Schema có khóa cứng danh sách nhãn hợp lệ bằng `Literal` hoặc `Enum` thay vì `str` tự do không?
- [ ] Vòng lặp retry có chặn cứng số lần tối đa (`max_retries`) để tránh kẹt chi phí API vô hạn không?
- [ ] Bẫy lỗi có tách biệt rõ lỗi cú pháp JSON (`JSONDecodeError`) và lỗi sai quy tắc schema (`ValidationError`) không?
- [ ] Có kiểm thử chạy offline với dữ liệu giả lập tình huống lỗi thật trước khi gắn API thật không?

<!-- tier:deep -->

## Kiến thức chuyên sâu (Tùy chọn)

### Structured Outputs ở tầng Decoding (Constrained Decoding)

Retry ở tầng ứng dụng rất hữu ích khi gọi API thông thường, nhưng vẫn tốn thêm độ trễ khi phải gọi lại lần 2. Các engine suy luận hiện đại (như `vLLM`, `Outlines`, `llama.cpp` GBNF grammar hay tính năng Strict Structured Outputs của API thương mại) áp dụng kỹ thuật **Constrained Decoding** dùng máy trạng thái hữu hạn (FSM - Finite State Machine) chuyển từ JSON Schema:

1. Ở từng bước sinh token $t$, engine đối chiếu tiền tố hiện tại với trạng thái hợp lệ tiếp theo trong JSON Schema (ví dụ sau dấu `:` bắt buộc phải là dấu ngoặc kép `"` hoặc chữ số).
2. Mọi token vi phạm ngữ pháp schema được gán logit bằng $-\infty$ trước bước softmax, khiến xác suất chọn các token đó bằng đúng $0$.
3. Nhờ vậy, xác suất đúng cú pháp JSON đạt 100% ngay trong một lần gọi, đồng thời có thể giảm chi phí prompt vài trăm token hướng dẫn định dạng.

### Vì sao không được xem nhẹ chi phí Context Caching và Batching

Khi gửi lặp lại cùng một System Prompt + JSON Schema dài 1,000 token cho 10,000 dòng đánh giá trong `product_reviews_vi.csv`, nếu không tách phần tiền tố bất biến (`system prompt + schema`) lên đầu chuỗi hoặc bật Batch API, bạn phải trả tiền đọc lại phần prompt tĩnh đó 10,000 lần. Luôn đặt nội dung tĩnh ở đầu prompt và đưa biến động (`review_text`) xuống cuối để tận dụng cơ chế Prefix Cache (KV Cache reuse).

## Tài liệu chính thức và tham khảo

- `hf-nlp`: Hugging Face NLP Course, chương về Prompting và sử dụng mô hình ngôn ngữ trong ứng dụng thực tế.
- `transformers-docs`: Hugging Face Transformers Documentation (Generation Strategies, `temperature`, `do_sample`, AutoTokenizer và cấu hình chat templates).
- Tài liệu chính thức Pydantic v2 (`docs.pydantic.dev`): `BaseModel`, `model_validate`, `model_json_schema` và `ValidationError`.
