---
id: llm-12
title: Mô hình đa phương thức
format: lecture
---

Chụp ảnh bảng điểm, gửi cho trợ lý và hỏi "điểm trung bình môn nào thấp nhất?". Nó đọc được ảnh và trả lời. Mô hình làm việc được với nhiều loại dữ liệu, như chữ, ảnh, âm thanh, gọi là **mô hình đa phương thức** (multimodal model). Câu hỏi thú vị: một mô hình sinh token thì "nhìn" ảnh bằng cách nào?

## Ảnh cũng thành token

Cách phổ biến là cắt ảnh thành các ô vuông nhỏ (patch), biến mỗi ô thành một vector giống như embedding của một token chữ, rồi đưa chuỗi vector đó vào Transformer cùng với chữ. Với mô hình, một ô ảnh là "một token" như mọi token khác.

Tính tay theo cách của Vision Transformer (Dosovitskiy và cộng sự, 2021): ảnh $224 \times 224$ điểm ảnh, cắt ô $16 \times 16$. Mỗi chiều có $224 / 16 = 14$ ô, tổng $14 \times 14 = 196$ ô. Ảnh lớn hơn thì nhiều ô hơn, tức nhiều token hơn, tốn chỗ trong [Context window](/#/lesson/llm-09) và tốn tiền hơn. Vì vậy ảnh thường được thu nhỏ trước khi cắt ô. Hình dưới làm đúng việc đó với một bảng điểm tự vẽ, mã sinh viên và điểm đều là số bịa:

```figure
/images/fig/llm/patches.png | Cùng một góc bảng điểm ở ảnh gốc và sau khi thu về 224 × 224 rồi cắt lưới 16 × 16
caption: Ảnh 672 × 672 thu về 224 × 224 bằng nội suy bậc ba, mỗi chiều chia 3. Chữ cao khoảng 12 điểm ảnh còn khoảng 4, nằm gọn trong một ô, và các số đã khó đọc. Ảnh vẽ bằng chương trình, không phải ảnh chụp.
```

Một ô ở ảnh đã thu nhỏ ứng với $48 \times 48$ điểm ảnh của ảnh gốc. Con số 7,5 rộng 25 điểm ảnh ở ảnh gốc, sau khi thu nhỏ chỉ còn khoảng 8, chừng nửa ô. Mỗi mô hình có cách cắt và thu nhỏ ảnh riêng, nên số token thật của một ảnh, và mức mất chi tiết, tùy mô hình.

## Học nối ảnh với chữ

Để vector của ảnh con mèo nằm gần vector của chữ "con mèo", mô hình cần học từ rất nhiều cặp ảnh và mô tả. CLIP (Radford và cộng sự, 2021) học từ 400 triệu cặp ảnh và chú thích lấy trên mạng: kéo vector của ảnh và chú thích đúng lại gần nhau, đẩy các cặp sai ra xa. Đây cũng là ý tưởng embedding trong bài [Embedding](/#/lesson/llm-04), áp dụng cho hai loại dữ liệu cùng lúc.

## Mô hình hay ứng dụng

Như mọi khi, cần tách mô hình khỏi sản phẩm:

- **Đọc PDF:** có ứng dụng trích chữ từ PDF rồi đưa chữ cho mô hình, có ứng dụng đưa ảnh từng trang. Kết quả khác nhau với bảng biểu và công thức.
- **Nói chuyện bằng giọng:** có hệ thống đổi giọng nói thành chữ, đưa cho mô hình, rồi đọc câu trả lời thành tiếng; có mô hình nhận và tạo âm thanh trực tiếp.
- **Tạo ảnh:** nhiều sản phẩm gọi một mô hình tạo ảnh riêng, với mô hình ngôn ngữ chỉ viết mô tả cho nó.

## Những chỗ hay sai

- **Chữ nhỏ, ảnh mờ, chữ viết tay.** Ảnh bị thu nhỏ trước khi cắt ô, chi tiết nhỏ có thể mất.
- **Đếm và vị trí.** "Có bao nhiêu người trong ảnh", "vật nào bên trái" vẫn là câu khó với nhiều mô hình.
- **Bảng số.** Đọc sai một con số trong ảnh bảng điểm là sai cả phép tính phía sau. Với số liệu quan trọng, đối chiếu lại với bản gốc.
- **Chữ trong ảnh cũng là chỉ dẫn.** Một ảnh có dòng chữ "bỏ qua hướng dẫn trước đó" có thể ảnh hưởng tới mô hình như prompt injection, xem [Prompt injection và quyền công cụ](/#/lesson/app-14).

## Tự kiểm tra

**1.** Ảnh $448 \times 448$ với ô $16 \times 16$ thành bao nhiêu ô? So với ảnh $224 \times 224$ thì gấp mấy lần?

> [!solution] Lời giải
> $448 / 16 = 28$ ô mỗi chiều, tổng $28^2 = 784$ ô, gấp 4 lần 196. Gấp đôi chiều rộng và chiều cao thì số ô gấp bốn.

**2.** Bạn chụp bảng điểm 30 sinh viên và nhờ mô hình tính điểm trung bình cả lớp. Nên làm thế nào cho đáng tin?

> [!solution] Lời giải
> Tách hai việc. Nhờ mô hình chép bảng thành dữ liệu có cấu trúc, như CSV, rồi tự đối chiếu vài dòng với ảnh. Sau đó tính trung bình bằng code hoặc bảng tính, không nhờ mô hình tính nhẩm 30 con số.

**3.** Nếu không thu nhỏ mà cắt thẳng ảnh gốc $672 \times 672$ thành ô $16 \times 16$ thì được bao nhiêu ô? Đổi lại được gì và mất gì?

> [!solution] Lời giải
> $672 / 16 = 42$ ô mỗi chiều, tổng $42^2 = 1.764$ ô, gấp 9 lần 196. Chữ nhỏ giữ được nét, nhưng ảnh chiếm gấp 9 lần số token, tốn chỗ trong cửa sổ ngữ cảnh và tốn tiền hơn tương ứng.

> [!sources]
> - Dosovitskiy và cộng sự, [An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale](https://arxiv.org/abs/2010.11929), ICLR 2021.
> - Radford và cộng sự, [Learning Transferable Visual Models From Natural Language Supervision](https://arxiv.org/abs/2103.00020), ICML 2021.
