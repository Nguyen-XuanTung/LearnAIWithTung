---
id: app-04
title: Structured output và JSON Schema
format: lecture
---

Phòng đào tạo nhận 300 email mỗi ngày. Bạn muốn mô hình đọc từng email và điền vào hệ thống: mã sinh viên, loại yêu cầu, có cần xử lý gấp không. Nếu mô hình trả lời "Dạ, em xin tóm tắt như sau: bạn sinh viên này muốn...", code của bạn không đọc được. Code cần dữ liệu có cấu trúc, như JSON, theo đúng một khuôn đã định. Khuôn đó được mô tả bằng **JSON Schema**.

## Một schema đơn giản

```json
{
  "type": "object",
  "properties": {
    "ma_sinh_vien": { "type": "string", "pattern": "^[0-9]{8}$" },
    "loai_yeu_cau": {
      "type": "string",
      "enum": ["phuc_khao", "hoan_thi", "xin_bang_diem", "khac"]
    },
    "hoc_phan": { "type": "string" },
    "can_gap": { "type": "boolean" }
  },
  "required": ["ma_sinh_vien", "loai_yeu_cau", "can_gap"],
  "additionalProperties": false
}
```

Đọc từng dòng:

- `type: object`: kết quả là một đối tượng JSON.
- `properties`: các trường được phép, mỗi trường có kiểu riêng.
- `pattern`: mã sinh viên phải là đúng 8 chữ số.
- `enum`: loại yêu cầu chỉ được là một trong bốn giá trị. Có giá trị `khac` để mô hình không bị ép chọn sai.
- `required`: ba trường bắt buộc phải có. `hoc_phan` có thể vắng.
- `additionalProperties: false`: không được thêm trường lạ.

## Ba cách lấy được JSON

1. **Dặn trong prompt, rồi kiểm tra.** Yêu cầu trả về JSON theo schema, dùng thư viện kiểm tra kết quả, sai thì gọi lại kèm thông báo lỗi. Cách này chạy với mọi mô hình nhưng có thể phải gọi lại vài lần.
2. **Qua tool calling.** Khai báo một công cụ có `input_schema` là schema trên. Tham số mô hình đưa ra chính là dữ liệu bạn cần. Xem [Tool calling](/#/lesson/app-05).
3. **Chế độ đầu ra có cấu trúc của API.** Nhiều API cho phép truyền schema và ép mô hình chỉ sinh ra token hợp lệ với schema đó. Chế độ nghiêm ngặt thường chỉ hỗ trợ một phần JSON Schema, xem tài liệu của nhà cung cấp.

## Tính tay: kiểm tra rồi gọi lại

Với cách thứ nhất, code chạy một vòng: gọi mô hình, kiểm tra theo schema, sai thì gọi lại kèm thông báo lỗi.

```pipeline
Gọi mô hình | email và schema trong prompt
*Kiểm tra theo schema | thư viện, không cần mô hình
Sai thì gọi lại một lần | kèm thông báo lỗi cụ thể
Vẫn sai thì chuyển người | không đoán thay mô hình
caption: Vòng kiểm tra cho cách dặn trong prompt; số lần gọi lại nên có giới hạn.
```

Giả định để tính: 5% câu trả lời đầu sai khuôn, và lần gọi lại sửa được 4 trên 5 trường hợp. Với 300 email:

- Lần đầu sai: $300 \times 0{,}05 = 15$ email.
- Gọi lại sửa được $15 \times 4/5 = 12$, còn 3 email chuyển cho người.
- Tổng số lời gọi: $300 + 15 = 315$, tức tốn thêm 5%.

Chế độ đầu ra có cấu trúc bỏ được phần gọi lại vì sai khuôn, nhưng không bỏ được tầng kiểm tra giá trị ở mục dưới.

## Đúng khuôn chưa chắc đúng nội dung

```stack
Bộ email có đáp án | đo tỉ lệ đúng trên nhiều email
Kiểm tra bằng code | mã sinh viên tồn tại, học phần có trong danh sách
*JSON Schema | trường, kiểu, pattern, enum
caption: Mỗi tầng bắt một loại lỗi mà tầng dưới không thấy.
```

Schema bảo đảm **hình dạng**, không bảo đảm **giá trị**. Mô hình có thể trả về một mã sinh viên 8 chữ số hợp lệ nhưng chép sai một chữ số, hoặc xếp email xin bảng điểm vào `phuc_khao`. Vẫn cần kiểm tra thêm bằng code: mã sinh viên có tồn tại không, học phần có trong danh sách không. Và vẫn cần một bộ email mẫu có đáp án để đo tỉ lệ đúng, xem [Đánh giá ứng dụng LLM](/#/lesson/app-13).

## Tự kiểm tra

**1.** Với schema trên, kết quả nào hợp lệ?

(a) `{"ma_sinh_vien": "22021234", "loai_yeu_cau": "phuc_khao"}`

(b) `{"ma_sinh_vien": "22021234", "loai_yeu_cau": "phúc khảo", "can_gap": false}`

(c) `{"ma_sinh_vien": "22021234", "loai_yeu_cau": "khac", "can_gap": true}`

> [!solution] Lời giải
> Chỉ (c) hợp lệ. (a) thiếu trường bắt buộc `can_gap`. (b) có `loai_yeu_cau` là "phúc khảo", không nằm trong danh sách `enum`, vì `enum` so sánh từng ký tự.

**2.** Vì sao nên có giá trị `khac` trong `enum`?

> [!solution] Lời giải
> Nếu chỉ có ba loại, một email hỏi về học bổng buộc phải bị xếp vào một trong ba loại sai. Có `khac`, mô hình có lối ra hợp lệ, và bạn có thể chuyển các email đó cho người xử lý.

**3.** Đổi giả định: 20% câu trả lời đầu sai khuôn, lần gọi lại vẫn sửa được 4 trên 5. Với 300 email, bao nhiêu email phải chuyển cho người, và tổng cộng bao nhiêu lời gọi?

> [!solution] Lời giải
> Lần đầu sai $300 \times 0{,}2 = 60$ email. Gọi lại sửa được 48, còn 12 email chuyển cho người. Tổng lời gọi $300 + 60 = 360$, tốn thêm 20%. Tỉ lệ sai khuôn cao như vậy là dấu hiệu nên sửa prompt hoặc chuyển sang chế độ đầu ra có cấu trúc.

> [!sources]
> - JSON Schema, [Đặc tả JSON Schema](https://json-schema.org/), bản 2020-12.
> - Anthropic, [Tool use with Claude](https://platform.claude.com/docs/en/agents-and-tools/tool-use/overview), tài liệu trực tuyến.
> - OpenAI, [Function calling guide](https://developers.openai.com/api/docs/guides/function-calling), tài liệu trực tuyến.
