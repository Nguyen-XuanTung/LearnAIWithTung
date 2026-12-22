---
id: gen-02
title: Embeddings, Document Chunking và Vector Search với FAISS
format: lecture
---

## Câu trả lời bị cắt đôi

Một trợ lý trả lời theo tài liệu của cửa hàng phải tìm đúng đoạn văn trước khi trả lời. Tài liệu được chia thành đoạn (chunk), mỗi đoạn thành một vector. Cách chia quyết định đoạn tìm được có chứa trọn câu trả lời hay không.

```figure
/images/fig/gen/gen-chunk-cuts.png | Ba cách chia tài liệu Giao hàng, đoạn được lấy cho câu hỏi về cước hỏa tốc, và vị trí câu trả lời
caption: Ô xanh đậm là đoạn đứng đầu kết quả tìm kiếm; ngoặc cam là câu trả lời, từ ký tự 270 tới 342. Cắt cứng mỗi 150 ký tự thì ranh giới 300 rơi giữa câu trả lời. Tính bằng hàm chunk_document và evaluate_strategy của ví dụ.
```

Hỏi "Cước giao hỏa tốc cho đơn 300 nghìn đồng là bao nhiêu?", đoạn tìm được là:

```output
150 ký tự: «ày là 35000 đồng cho đơn dưới 500000 đồng.»
câu kèm tên: «Giao hàng. Phí giao hàng hỏa tốc trong ngày là 35000 đồng cho đơn dưới 500000 đồng.»
```

Đoạn đầu bắt đầu giữa chữ "ngày" và mất phần "Phí giao hàng hỏa tốc". Mô hình đọc nó không biết 35000 đồng là phí gì.

## Bốn cách chia đoạn

Ví dụ tự viết 4 tài liệu và 12 câu hỏi, mỗi câu hỏi có một câu trả lời nằm trong tài liệu. Với mỗi cách chia, đếm số câu hỏi mà đoạn đứng đầu chứa trọn câu trả lời:

```output
              đoạn  ký tự/đoạn  chứa trọn
cả tài liệu      4         329      12/12
150 ký tự       11         120       6/12
từng câu        15          87      11/12
câu kèm tên     15         106      12/12
```

Cắt cứng theo ký tự chỉ được 6/12. Chia theo câu tốt hơn nhiều, nhưng có câu mất chủ ngữ: câu "khử mùi nhựa" không nhắc tới nồi chiên, nên câu hỏi về nồi chiên kéo về câu đầu tài liệu.

```output
từng câu: «Nồi chiên không dầu dung tích 6 lít sử dụng công nghệ luân chuyển khí nóng 360 độ ở dải nhiệt 80 đến 200 độ C.»
câu kèm tên: «Nồi chiên không dầu. Trước khi sử dụng lần đầu, cần rửa khay chống dính bằng nước ấm và chạy không tải 10 phút để khử mùi nhựa mới.»
```

Ghép tên tài liệu vào đầu mỗi câu trả lại ngữ cảnh đó. Lấy cả tài liệu cũng đúng 12/12, nhưng mỗi đoạn dài gấp 3 lần, và chỉ đúng vì tài liệu ở đây ngắn; tài liệu hàng chục trang thì không đưa nguyên vào prompt được.

## Vector và tìm kiếm chính xác

Mỗi đoạn và câu hỏi thành một vector dài 1. Điểm là tích vô hướng, bằng cosine. Tìm chính xác là so câu hỏi với mọi vector rồi lấy $k$ điểm cao nhất; `faiss.IndexFlatIP` của thư viện FAISS làm đúng phép tính này. Ví dụ dùng NumPy, không cần cài FAISS.

Vector ở đây là TF-IDF, đứng thay cho embedding của một mô hình, nên chỉ khớp được từ chung. Embedding thật đặt các câu cùng nghĩa gần nhau dù khác từ, xem [Embedding và tìm kiếm vector](/#/lesson/app-07) và [Sentence Transformers và tìm kiếm ngữ nghĩa](/#/lesson/nlp-11).

Với vector dài 1, khoảng cách L2 và tích vô hướng cho cùng một thứ tự:

$$
\lVert u - v \rVert^2 = \lVert u \rVert^2 + \lVert v \rVert^2 - 2\,u \cdot v
$$

$$
= 2(1 - u \cdot v)
$$

Tính tay với $u = (0{,}6;\ 0{,}8)$ và $v = (1;\ 0)$: $u \cdot v = 0{,}6$, còn $\lVert u - v \rVert^2 = 0{,}16 + 0{,}64 = 0{,}8 = 2(1 - 0{,}6)$.

```output
u.v = 0.60, |u - v|^2 = 0.80, 2(1 - u.v) = 0.80
```

## Lọc theo loại: trước hay sau

Mỗi đoạn mang thêm thông tin đi kèm (metadata) như loại tài liệu. Hỏi "Pin bị lỗi thì đổi được không?" khi người dùng đang xem mục điện tử:

```output
Không lọc, đầu bảng: POL-01 (policy)
Lọc sau, electronics: 0 kết quả
Lọc trước, electronics: 1 kết quả, TECH-01
```

Lọc sau lấy $k$ đoạn chung rồi mới bỏ đoạn sai loại, nên có thể không còn gì. Lọc trước chỉ xếp hạng các đoạn đúng loại.

## Khi nào dùng

- Chia theo ranh giới câu hoặc đoạn văn, và gắn tên tài liệu hay tên mục vào mỗi đoạn.
- Đo cách chia bằng một bộ câu hỏi có câu trả lời, như ví dụ, trước khi chọn kích thước đoạn.
- Kho nhỏ thì tìm chính xác là đủ. Kho rất lớn thì FAISS có chỉ mục xấp xỉ như IVF hay HNSW, đổi một ít độ chính xác lấy tốc độ.

## Tự kiểm tra

**1.** Tài liệu Giao hàng dài 342 ký tự, câu trả lời nằm từ ký tự 270 tới 342. Cắt mỗi 150 ký tự thì câu trả lời nằm trong mấy đoạn?

> [!solution] Lời giải
> Ranh giới ở 150 và 300. Câu trả lời trải qua đoạn thứ hai (150 tới 300) và đoạn thứ ba (300 tới 342), tức 30 ký tự đầu ở đoạn này, 42 ký tự sau ở đoạn kia. Không đoạn nào chứa trọn.

**2.** Vì sao chia từng câu lại hỏng ở câu hỏi về mùi nhựa, còn chia cả tài liệu thì không?

> [!solution] Lời giải
> Câu trả lời "Trước khi sử dụng lần đầu, cần rửa khay chống dính..." không có chữ "nồi chiên". Câu hỏi có "nồi chiên không dầu", trùng nhiều với câu đầu tài liệu, nên câu đầu thắng. Khi cả tài liệu là một đoạn, chữ "nồi chiên" và "mùi nhựa" nằm chung một đoạn.

**3.** Hai vector dài 1 có $u \cdot v = 0{,}9$. Bình phương khoảng cách L2 giữa chúng là bao nhiêu?

> [!solution] Lời giải
> $2(1 - 0{,}9) = 0{,}2$.

## Thực hành với code

Ví dụ: `examples/genai-llm/gen-02.py`. Bốn cách chia đoạn:

```snippet
chunking
```

Vector chuẩn hóa và chỉ mục tìm chính xác, có lọc trước và lọc sau:

```snippet
vector_index
```

```snippet
main_run
```

> [!deep] Đào sâu: chồng lấn giữa các đoạn
> Nhiều thư viện cho các đoạn chồng lên nhau một phần (overlap), để câu nằm ở ranh giới xuất hiện trọn trong ít nhất một đoạn. Chồng theo số ký tự thì đoạn sau lại bắt đầu giữa câu, như "ày là 35000 đồng". Chồng theo câu trọn vẹn tránh được điều đó.
>
> Hệ thống thật đo kích thước đoạn theo token chứ không theo ký tự, vì giới hạn ngữ cảnh và giá tiền tính theo token. Con số 150 ký tự ở đây chỉ để thấy ranh giới rơi vào đâu.

> [!sources]
> - FAISS Documentation: `IndexFlatIP`, `IndexFlatL2`, chuẩn hóa L2 để tìm theo cosine, các chỉ mục xấp xỉ.
> - scikit-learn User Guide: `TfidfVectorizer`.
