---
id: gen-02
slug: embeddings-chunking-faiss
course: genai-llm
order: 2
title: Embeddings, Document Chunking và Vector Search với FAISS
englishTitle: Chunking, Embeddings & FAISS Vector Search
difficulty: intermediate
estimatedMinutes: 15
prerequisites:
  - nlp-11
  - gen-01
tags:
  - chunking
  - embeddings
  - faiss
  - vector-search
sources:
  - faiss-docs
  - sentence-transformers-docs
libraries:
  - numpy
  - scikit-learn
  - faiss
objectives:
  - Phân tích tác động của chiến lược cắt đoạn (fixed-size vs recursive overlap) tới ngữ cảnh và độ nguyên vẹn câu.
  - Chuẩn hóa vector L2 và liên kết toán học giữa tích vô hướng trong FAISS IndexFlatIP với khoảng cách Euclidean IndexFlatL2.
  - Kết hợp Metadata Pre-filtering với tìm kiếm lân cận gần nhất để giảm nhiễu khi truy vấn theo danh mục.
playground: null
isSupplementary: false
---

<!-- tier:quick -->

## Bài toán thực tế

Doanh nghiệp có hàng nghìn trang tài liệu bảo hành, quy định giao hàng, hướng dẫn kỹ thuật thiết bị điện tử và thiết bị gia dụng. LLM không thể đọc trọn bộ tài liệu trong một lần gọi vì vượt giới hạn ngữ cảnh, tăng chi phí và làm giảm độ tập trung ở giữa văn bản dài (hiện tượng Lost in the Middle).

Nếu cắt văn bản quá thô (ví dụ cắt cứng mỗi 150 ký tự không chồng lấn), các câu quan trọng như *"Phí giao hỏa tốc là 35000 đồng"* bị chẻ làm hai mảnh, khiến hệ thống tìm kiếm không bắt đúng đoạn chứa câu trả lời. Ngược lại, nếu tìm kiếm vector toàn cục mà không lọc trước theo siêu dữ liệu (`category`), truy vấn về *"nồi chiên không dầu"* có thể kéo nhầm quy định bảo hành chung chung.

## Lý thuyết đủ dùng

![Quy trình Document Chunking, L2 Normalization và tìm kiếm vector với FAISS](/diagrams/gen-02.svg)

**Quan sát hình:** Tài liệu gốc đi qua bộ cắt đoạn ưu tiên ranh giới câu (`Recursive Sentence Overlap`) kèm metadata (`category`, `doc_id`). Sau bước mã hóa và chuẩn hóa L2, các vector nằm trên mặt cầu đơn vị được nạp vào chỉ mục FAISS để tính điểm tương đồng siêu nhanh và lọc theo metadata trước khi trả về Top-k đoạn liên quan nhất.

Hai chiến lược cắt đoạn phổ biến gồm:
1. **Fixed-size Chunking**: cắt theo cửa sổ ký tự/token cố định; dễ triển khai nhưng thường xuyên cắt ngang từ hoặc giữa mệnh đề.
2. **Recursive Overlap Chunking**: chia ưu tiên từ phân cấp lớn tới nhỏ (đoạn văn `\n\n` -> câu `.` -> khoảng trắng) dưới ngưỡng `chunk_size`, đồng thời giữ lại `chunk_overlap` ký tự/token ở biên để ý nghĩa không bị đứt gãy giữa hai đoạn kề nhau.

Về mặt hình học, sau khi chuẩn hóa L2 mọi vector tài liệu $u$ và truy vấn $v$ sao cho $\|u\|_2 = \|v\|_2 = 1$, ta có đồng nhất thức cốt lõi nối liền hai chỉ mục phổ biến nhất trong FAISS:

$$
\|u - v\|_2^2 = \|u\|_2^2 + \|v\|_2^2 - 2 u^\top v = 2(1 - u^\top v)
$$

Hệ quả thực tiễn:
- Khi vector đã chuẩn hóa L2, tối đa hóa tích vô hướng `IndexFlatIP` cho thứ tự xếp hạng giống hệt tối thiểu hóa bình phương khoảng cách Euclidean `IndexFlatL2`, đồng thời chính bằng Cosine Similarity.
- Khi số vector tăng lên hàng triệu, `IndexFlatIP` (brute-force chính xác 100%) có thể chậm; khi đó ta chuyển sang các chỉ mục gần đúng như `IndexIVFFlat` (chia cụm Voronoi) hoặc `IndexHNSWFlat` (đồ thị đa tầng) để đổi lấy tốc độ truy vấn dưới 10 mili-giây.

**Khi nào nên dùng và không nên dùng:**

| Phương pháp | Nên dùng khi | Không nên dùng khi |
| --- | --- | --- |
| Recursive Chunking + Overlap | Tài liệu chính sách, hướng dẫn, FAQ có cấu trúc câu và đoạn rõ ràng | Bảng tính CSV nhiều cột rời rạc hoặc mã nguồn có cú pháp lồng nhau (nên tách theo dòng hoặc AST) |
| FAISS `IndexFlatIP` | Corpus dưới ~100,000 chunk, cần độ chính xác tìm kiếm láng giềng tuyệt đối 100% | Kho dữ liệu hàng chục triệu vector đòi hỏi cân bằng RAM và độ trễ bằng ANN (`IVF`/`HNSW`) hoặc cần truy vấn SQL phức tạp (nên dùng Vector DB chuyên dụng) |

## Thư viện sử dụng

| Thư viện | Công dụng trong bài toán | API chính | Input / Output | Tham số & lỗi phổ biến | Thay thế khi cần |
| --- | --- | --- | --- | --- | --- |
| FAISS (`faiss-cpu`) | Lập chỉ mục và tìm kiếm vector láng giềng nhanh | `faiss.IndexFlatIP(d)`, `faiss.normalize_L2(X)`, `index.search(q, k)` | Input: `np.float32` shape `(n, d)`; Output: `(scores, indices)` | Bắt buộc ép kiểu `np.float32` và `normalize_L2` trước khi add nếu dùng Cosine | `scikit-learn` `NearestNeighbors`, `hnswlib`, `Qdrant`, `Chroma` |
| Sentence Transformers (Sản xuất) | Mã hóa câu và đoạn văn bản thành dense vector ngữ nghĩa | `SentenceTransformer(...).encode(..., normalize_embeddings=True)` | Input: `list[str]`; Output: `np.ndarray` `(n, d)` | Quên `normalize_embeddings=True` làm lệch điểm IP về vector dài | `OpenAI` / `Gemini` Embedding API, BGE-M3 |
| `scikit-learn` (Offline / Baseline) | Tạo vector TF-IDF subword và tìm kiếm lân cận bằng phép nhân ma trận hoặc `NearestNeighbors` | `TfidfVectorizer(analyzer="char_wb")`, `NearestNeighbors(metric="cosine")` | Input: corpus `list[str]`; Output: vector chuẩn hóa L2 | Không đặt `sublinear_tf=True` dễ làm từ lặp nhiều áp đảo | `scipy.spatial.distance` |
| `numpy` | Tính trực tiếp điểm tương đồng `X @ q`, kiểm chứng chuẩn L2 | `np.linalg.norm`, phép nhân `@`, `np.argsort` | Input: mảng `float32`; Output: điểm và thứ tự Top-k | Chia cho `0.0` khi gặp chunk rỗng chưa làm sạch (cần `np.clip(..., 1e-12, None)`) | `torch.nn.functional.normalize` |

## Workflow thực tế

1. **Làm sạch và gắn Metadata**: giữ lại `doc_id`, tiêu đề mục và `category` cho mỗi tài liệu trước khi tách đoạn.
2. **Chọn tham số Chunking**: đặt `chunk_size` vừa tầm 180-500 ký tự (hoặc 256-512 token cho mô hình nhúng) cùng `overlap` khoảng 15%-25% và tách theo ranh giới câu để tránh đứt câu.
3. **Mã hóa và chuẩn hóa L2**: sinh ma trận `float32` kích thước `(N, D)` và kiểm tra chuẩn mọi vector đều xấp xỉ `1.0`.
4. **Nạp chỉ mục và lọc Metadata**: khi nhận truy vấn có `category` (ví dụ `delivery` hoặc `electronics`), lọc trước tập ứng viên phù hợp hoặc oversample Top-$K$ trong FAISS rồi mới lọc.
5. **Đo Recall@k định kỳ**: lập bộ truy vấn chuẩn có nhãn đoạn đúng để kiểm chứng kích thước chunk và ngưỡng overlap trước khi kết nối sang bước sinh câu trả lời LLM.

## Tổng kết nhanh

- Recursive Sentence Chunking có chồng lấn (`overlap`) bảo toàn ranh giới câu và giảm mạnh lỗi mất ngữ cảnh ở đầu hoặc cuối đoạn.
- Chuẩn hóa vector L2 biến `IndexFlatIP` thành phép đo Cosine Similarity, thỏa mãn $\|u-v\|_2^2 = 2(1 - u^\top v)$.
- Metadata Pre-filtering giúp khoanh vùng đúng nhóm tài liệu (`delivery`, `electronics`, `home`), tránh nhiễu từ các chính sách trùng từ vựng nhưng khác ngữ cảnh.
- Với tập dữ liệu dưới vài chục nghìn chunk, `VectorIndexFlatIP` bằng NumPy hoặc `faiss.IndexFlatIP` đủ nhanh trong vài mili-giây và đạt độ chính xác truy xuất tuyệt đối.
- Luôn kiểm định bằng Recall@k trên tập câu hỏi thật thay vì chọn bừa kích thước `chunk_size`.

<!-- tier:practice -->

## Giải thích code mẫu theo khối

File [gen-02.py](file:///examples/genai-llm/gen-02.py) chạy độc lập offline, mô phỏng bộ mã hóa ký tự con (`char_wb` 2-4 gram kết hợp `TruncatedSVD` từ `scikit-learn`) và chỉ mục `VectorIndexFlatIP` tương đương API `faiss.IndexFlatIP`:

- **Khối `chunking`**: so sánh trực tiếp `fixed_size_chunking` (cắt cứng mỗi `chunk_size` ký tự) với `recursive_sentence_chunking` (tách câu trước khi ghép chunk và giữ chồng lấn câu biên theo `overlap`). Có hàm đếm số chunk bị cắt ngang giữa câu để đo tổn thất cấu trúc.
- **Khối `faiss_sim`**: xây dựng `DenseTextEncoder` để tạo vector chuẩn hóa L2 và `VectorIndexFlatIP` mô phỏng chuẩn `faiss.IndexFlatIP` kèm tính năng `metadata_filter` trên trường `category`. Hàm `main()` chạy đồng thời kiểm chứng Recall@1 trên 4 truy vấn thực tế và kiểm chứng số học đẳng thức Euclidean vs Inner Product.

## Đọc kết quả thực tế

Khi chạy `examples/genai-llm/gen-02.py`, kết quả thực nghiệm đo được như sau:

```text
Fixed (size=150, overlap=0): 11 chunks | Số chunk bị cắt ngang câu: 7
Recursive Overlap (size=180, overlap=45): 12 chunks | Số chunk cắt ngang câu: 0
```

Nhờ ưu tiên tách theo ranh giới câu, `Recursive Overlap` giảm tỷ lệ cắt ngang câu từ 7/11 chunk xuống còn `0` chunk.

Kết quả truy xuất trên 4 câu hỏi thử nghiệm chính sách và kỹ thuật bằng `VectorIndexFlatIP`:
- `POL-01` (`filter=None`): điểm `0.2472`, khớp đúng chính sách đổi trả và hoàn tiền ví điện tử trong 24 giờ.
- `POL-02` (`filter=delivery`): điểm `0.4436`, khớp đúng phí giao hỏa tốc `35000` đồng.
- `TECH-01` (`filter=electronics`): điểm `0.3955`, khớp đúng cảnh báo pin yếu dưới 10 phần trăm cạnh phím CapsLock.
- `TECH-02` (`filter=home`): điểm `0.3035`, khớp đúng tài liệu nồi chiên không dầu 6 lít.
- Tổng hợp: `Recall@1 trên 4 truy vấn: 4/4 (100.00%) | Thời gian truy vấn: 2.82 ms`.
- Kiểm chứng đẳng thức toán học chuẩn L2 trên hai vector đầu tiên: `||u-v||_2^2 = 1.478432 vs 2*(1 - u^T v) = 1.478432` (khớp tuyệt đối đến 6 chữ số thập phân).

## AI Coding Practice

Khi yêu cầu AI viết pipeline chuẩn bị dữ liệu và tìm kiếm vector với FAISS, hãy dùng prompt cụ thể sau:

```text
Viết module Python chunking văn bản tiếng Việt theo ranh giới câu có tham số max_chars và overlap_chars, gắn kèm metadata (doc_id, category) cho mỗi chunk. Hãy viết wrapper VectorIndex hỗ trợ chuẩn hóa L2, truy vấn top_k kèm metadata pre-filtering, mặc định dùng faiss.IndexFlatIP nếu có thư viện faiss và fallback sang phép nhân ma trận NumPy để test được ở môi trường không có GPU/FAISS.
```

**Checklist kiểm chứng code AI tạo ra trước khi tin tưởng:**
- [ ] Chunk có bị cắt đứt giữa từ hoặc giữa câu ở biên nối không?
- [ ] Vector có được chuẩn hóa L2 và ép kiểu `float32` trước khi nạp vào chỉ mục không?
- [ ] Khi bật `metadata_filter` làm số ứng viên ít hơn `top_k`, code có xử lý an toàn mà không bị lỗi index out-of-bounds hoặc trả về giá trị `-1` của FAISS không?
- [ ] Có tách biệt tài liệu đánh giá kiểm thử khỏi logic chunking để đo Recall@k khách quan không?

<!-- tier:deep -->

## Kiến thức chuyên sâu (Tùy chọn)

### Trade-off giữa Chunk nhỏ và Chunk lớn (Parent Document Retrieval)

- **Chunk quá nhỏ** (dưới 100 ký tự): vector rất sắc nét về một ý hẹp nhưng thiếu ngữ cảnh bao quanh để LLM trả lời đầy đủ (ví dụ mất chủ ngữ hoặc điều kiện áp dụng ở câu đầu đoạn).
- **Chunk quá lớn** (trên 1,500 ký tự): chứa nhiều chủ đề khác nhau trong cùng một đoạn, làm vector trung bình bị loãng ("nhòe ngữ nghĩa") khiến điểm Cosine giảm khi truy vấn chi tiết.

Giải pháp thực tế được dùng nhiều trong sản xuất là **Small-to-Big (Parent Document Retrieval)**: lập chỉ mục FAISS bằng các chunk nhỏ 150-300 ký tự để đạt độ chính xác tìm kiếm cao nhất, nhưng sau khi tìm được Top-$k$ chunk, ta ánh xạ ngược qua `parent_id` để đưa toàn bộ đoạn cha (khoảng 600-1,000 ký tự) vào prompt cho LLM đọc.

### Khi nào nên nâng cấp từ IndexFlatIP sang IndexIVFFlat hoặc IndexHNSWFlat

Với $N = 100{,}000$ vector 768 chiều (`float32`), bộ nhớ thô chỉ khoảng $100{,}000 \times 768 \times 4 \approx 307\text{ MB}$ và phép quét `IndexFlatIP` trên CPU vẫn hoàn thành trong vài chục mili-giây. Chỉ khi $N$ vượt mức hàng triệu vector hoặc yêu cầu tải cao đồng thời (QPS lớn), bạn mới cần `IndexHNSWFlat` (nhanh nhưng tốn thêm RAM lưu đồ thị liên kết) hoặc `IndexIVFFlat` kết hợp quantization `PQ` (tiết kiệm RAM nhưng cần bước `index.train()` trên tập mẫu đại diện trước khi add).

## Tài liệu chính thức và tham khảo

- `faiss-docs`: Tài liệu chính thức FAISS (Meta AI Research), hướng dẫn chọn `IndexFlatIP`, `IndexFlatL2`, `IVF`, `HNSW` và lưu ý ép kiểu `float32`.
- `sentence-transformers-docs`: Tài liệu chính thức Sentence Transformers (Retrieve & Re-rank, L2 normalization và asymmetric search).
