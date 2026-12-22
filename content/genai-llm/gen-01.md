---
id: gen-01
title: Prompt Engineering, Structured Output và Model Selection
format: lecture
---

## Mười câu trả lời, bốn câu dùng được

Ứng dụng muốn mô hình đọc một phản hồi khách hàng và trả về JSON: loại sản phẩm, khen hay chê, độ gấp, điểm ước lượng, vài vấn đề chính. Code phía sau chỉ đọc được JSON đúng khuôn. Đây là mười câu trả lời kiểu mô hình hay trả về, chạy qua ba lớp kiểm tra:

```figure
/images/fig/gen/gen-output-checks.png | Mười đầu ra mẫu qua json.loads trên chuỗi thô, json.loads sau khi tách khối JSON, và Pydantic
caption: Ô xanh là đạt, ô cam là lỗi; cột Pydantic ghi loại lỗi đầu tiên. Mười đầu ra do bài tự viết để mô phỏng lỗi hay gặp; phần kiểm tra là hành vi thật của json và Pydantic, tính bằng hàm check_output của ví dụ.
```

Tách khối JSON cứu được câu có lời dẫn và rào markdown. Nhưng chỉ Pydantic bắt được điểm 0, nhãn lạ, danh sách rỗng và trường bị thiếu, vì đó là JSON hợp lệ mà sai khuôn.

## Prompt có schema, phần cố định đứng trước

Prompt của ví dụ gồm vai trò, quy tắc "chỉ trả về một đối tượng JSON", schema sinh từ lớp Pydantic, hai ví dụ mẫu, và cuối cùng là câu cần xử lý.

```output
Schema: 731 ký tự, cả prompt: 1341 ký tự
Câu cần xử lý nằm ở cuối: True
```

Hơn một nửa prompt là schema, lặp lại ở mọi lần gọi. Để phần cố định lên đầu thì cơ chế cache theo tiền tố của nhiều API dùng lại được, xem bài [Caching](/#/lesson/app-10).

## Kiểm bằng Pydantic, sai thì gửi lỗi lại

Một lớp `BaseModel` vừa sinh ra schema để đưa vào prompt, vừa kiểm câu trả lời. Khi kiểm không đạt, chương trình gửi thông báo lỗi kèm lần gọi sau để mô hình tự sửa, tối đa vài lần:

```output
Lần 1 lỗi, gửi lại: rating_estimate: Input should be greater than or equal to 1
Lần 2 đạt: rating_estimate = 1
```

Mô hình ở đây là kịch bản viết sẵn, chỉ để chạy vòng lặp. Với mô hình thật, mỗi lần thử lại là thêm một lần gọi: nếu trung bình mỗi câu cần $a$ lần gọi thì chi phí và độ trễ nhân lên khoảng $a$ lần.

Hai đầu ra "đạt" cần để ý. Pydantic mặc định tự đổi chuỗi "4" thành số 4 và bỏ qua trường lạ. Muốn chặt hơn thì bật hai tùy chọn:

```output
Bật extra='forbid' và strict=True:
  rating "4": int_type
  thừa trường: extra_forbidden
```

## Nhiệt độ và chặn nhãn ngoài schema

Giả sử sau `"sentiment": "` mô hình có logit 2, 1, 0 cho negative, positive, neutral. Nhiệt độ $\tau$ chia logit trước softmax:

$$
P(w_i) = \frac{\exp(z_i/\tau)}{\sum_j \exp(z_j/\tau)}
$$

Tính tay với $\tau = 1$: $e^2 = 7{,}389$, $e^1 = 2{,}718$, $e^0 = 1$, tổng 11,107, nên negative nhận $7{,}389/11{,}107 = 0{,}665$. Với $\tau = 0{,}2$, logit thành 10, 5, 0 và negative nhận 0,993.

```output
tau 1.0: 0.665 0.245 0.090
tau 0.2: 0.993 0.007 0.000
chặn neutral, tau 1.0: 0.731 0.269 0.000
```

Nhiệt độ thấp làm đầu ra ổn định hơn, nhưng "neutral" vẫn có xác suất trên 0. Giải mã có ràng buộc (constrained decoding) đặt logit của token ngoài schema thành $-\infty$, nên nhãn đó không thể xuất hiện. Xem thêm [Temperature và sampling](/#/lesson/llm-10).

## Khi nào dùng

- Luôn kiểm đầu ra bằng code, kể cả khi API có chế độ đầu ra có cấu trúc: schema đúng khuôn chưa chắc đúng nội dung. Bài [Structured output và JSON Schema](/#/lesson/app-04) nói kỹ phần này.
- Chọn mô hình bằng chính bộ ca kiểm thử của mình: chạy cùng các câu trên vài mô hình, đo tỉ lệ đạt, số lần thử lại, độ trễ và chi phí. Xem [Chi phí và độ trễ](/#/lesson/app-11) và [Model routing](/#/lesson/app-12).
- Việc có luật cố định, như lọc số điện thoại, thì dùng biểu thức chính quy, không cần mô hình.

## Tự kiểm tra

**1.** Câu "lời dẫn và rào" hỏng ở `json.loads` trên chuỗi thô nhưng đạt sau khi tách. Hàm `extract_json_block` làm gì?

> [!solution] Lời giải
> Nó tìm khối nằm giữa rào ```` ```json ```` và ```` ``` ````; không có rào thì lấy từ dấu `{` đầu tiên tới dấu `}` cuối cùng. Phần lời dẫn "Dưới đây là kết quả:" bị bỏ, còn lại đúng đối tượng JSON.

**2.** Tính xác suất của positive khi chặn neutral, với $\tau = 1$.

> [!solution] Lời giải
> Chỉ còn hai logit 2 và 1: $e^1/(e^2 + e^1) = 2{,}718/10{,}107 = 0{,}269$. Negative nhận phần còn lại, 0,731.

**3.** Một lô 1.000 phản hồi, trung bình mỗi câu cần 1,3 lần gọi. Chi phí so với khi mọi câu đạt ngay lần đầu là bao nhiêu?

> [!solution] Lời giải
> 1.300 lần gọi thay vì 1.000, tức khoảng 1,3 lần, còn hơn thế nếu lần thử lại gửi kèm cả câu trả lời sai và thông báo lỗi. Vì vậy cần đo số lần thử lại khi chọn mô hình, không chỉ đơn giá.

## Thực hành với code

Ví dụ: `examples/genai-llm/gen-01.py`, không gọi API nào. Schema và prompt:

```snippet
pydantic_schema
```

Tách khối JSON và ba lớp kiểm tra:

```snippet
parse_check
```

Vòng sửa lỗi:

```snippet
retry_loop
```

```snippet
main_run
```

> [!deep] Đào sâu: vì sao không chỉ dùng biểu thức chính quy
> Một biểu thức chính quy có thể bỏ rào markdown, nhưng không biết `rating_estimate` phải là số từ 1 đến 5, hay `category` chỉ được là năm giá trị. Bốn trong mười câu mẫu (điểm 0, nhãn lạ, danh sách rỗng, thiếu trường) là JSON hợp lệ, `json.loads` nhận hết, chỉ một lớp kiểm theo schema mới bắt được. Ngược lại, câu có dấu phẩy thừa hay nháy đơn hỏng ngay từ cú pháp, nên lỗi Pydantic báo là `json_invalid`.

> [!sources]
> - Pydantic Documentation: `BaseModel`, `Field`, `model_validate_json`, `model_json_schema`, `ConfigDict`, chế độ lax và strict.
> - JSON Schema, đặc tả bản 2020-12.
