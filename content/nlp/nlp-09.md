---
id: nlp-09
slug: modern-tokenization
course: nlp
order: 6
title: "Tokenization hiện đại: BPE và WordPiece"
englishTitle: "Modern Tokenization: BPE & WordPiece"
difficulty: intermediate
estimatedMinutes: 13
prerequisites:
  - nlp-01
tags:
  - bpe
  - wordpiece
  - subword
  - tokenizer
sources:
  - slp3
  - hf-nlp
  - transformers-docs
libraries:
  - python
playground: bpe-tokenizer-explorer
objectives:
  - Hiểu cách thuật toán BPE (Byte-Pair Encoding) và WordPiece giải quyết vấn đề từ lạ (OOV) và bùng nổ kích thước từ điển.
  - Tự cài đặt quy trình huấn luyện bảng gộp BPE từ đầu và thuật toán tách từ tham lam WordPiece MaxMatch kèm tiền tố ##.
  - Nhận diện bẫy Unicode NFD làm vỡ chuỗi token tiếng Việt và chênh lệch độ dài token (fertility) giữa tiếng Việt và tiếng Anh khi giới hạn max_length.
isSupplementary: false
---

<!-- tier:quick -->

## Bài toán thực tế

Nếu chỉ tách từ theo từ điển cố định (Word-level) như ở `nlp-01`, mọi biến thể từ mới (`coder`, `coding`, `đặt_lại`, `tuyệt_vời_quá`) không xuất hiện trong tập Train sẽ lập tức biến thành `<UNK>`, làm mất hoàn toàn thông tin (trong thực nghiệm song ngữ của bài, tỷ lệ OOV ở mức từ lên tới `65.00%`). Ngược lại, tách từng ký tự rời rạc lại kéo dài chuỗi quá mức khiến Transformer chạy chậm theo độ phức tạp $O(T^2)$.

**Subword Tokenization (BPE và WordPiece)** là chuẩn công nghiệp hiện nay của BERT, PhoBERT, GPT, Qwen và Llama: giữ nguyên các từ phổ biến thành 1 token, đồng thời chia các từ hiếm thành những mảnh có nghĩa (như `code` + `r` hoặc `học` + `##tập`) để vừa nén từ điển vừa hạn chế tối đa `<UNK>`.

## Lý thuyết đủ dùng

![So sánh Word-level vs BPE merge table vs WordPiece MaxMatch và đóng gói Transformer](/diagrams/nlp-09.svg)

**Quan sát hình:** Subword Tokenization đứng đúng điểm cân bằng giữa mức từ và mức ký tự. **BPE** học bảng quy tắc gộp (`merges`) từ các ký tự đơn lẻ bằng cách liên tục gộp cặp liền kề xuất hiện nhiều nhất trên ngữ liệu; trong khi **WordPiece** chọn cặp tối đa hóa khả năng hợp thành từ điển chung và đánh dấu các mảnh nối tiếp bằng tiền tố `##`. Cuối cùng chuỗi token được đóng gói cùng `[CLS]`, `[SEP]`, `attention_mask` và `token_type_ids`.

Hai khái niệm định lượng không thể thiếu khi làm việc với Tokenizer hiện đại:
1. **Fertility (Tỷ lệ phân mảnh token/từ)**:

$$
\text{Fertility} = \frac{\text{Tổng số subword token sau mã hóa}}{\text{Tổng số từ gốc}}
$$

   - Fertility lý tưởng gần `1.0 - 2.0`. Với các tokenizer đa ngôn ngữ thiên về tiếng Anh, tiếng Việt có dấu thường có fertility cao hơn rõ rệt, khiến cùng một nội dung nhưng câu tiếng Việt nhanh chạm trần `max_length` và tốn chi phí API hơn.
2. **Bẫy Unicode NFD trước khi chạy BPE/WordPiece**:
   - Nếu đưa chuỗi NFD tách dấu vào tokenizer BPE chuẩn hóa theo NFC, mỗi dấu thanh tổ hợp không nằm trong bảng chữ cái cơ bản bị tách rời hoặc biến thành `[UNK]`, làm số token tăng vọt gấp 3-4 lần và phá hỏng hoàn toàn ngữ nghĩa.

**Khi nào nên dùng và không nên dùng:**

| Thuật toán | Nên dùng khi | Không nên dùng khi |
| --- | --- | --- |
| BPE / Byte-level BPE (GPT, Qwen, Llama, RoBERTa) | Cần mô hình hóa văn bản đa dạng ký tự đặc biệt, code hoặc đa ngôn ngữ không muốn rơi `[UNK]` (Byte-level BPE phủ hết 256 byte) | Muốn tự viết luật tách đơn giản chỉ vài dòng mà quên đồng bộ với tokenizer của pretrained model |
| WordPiece (BERT, DistilBERT) | Huấn luyện hoặc dùng mô hình họ BERT có sẵn từ điển chuẩn `vocab.txt` | Tự ý thay đổi tokenizer gốc của checkpoint pretrained (sẽ lệch toàn bộ bảng Embedding!) |

## Thư viện sử dụng

| Thư viện | Công dụng trong bài toán | API chính | Input / Output | Tham số & lỗi phổ biến | Thay thế khi cần |
| --- | --- | --- | --- | --- | --- |
| Python thuần (`collections.Counter`) | Tự cài đặt vòng lặp đếm cặp và gộp quy tắc BPE, WordPiece MaxMatch | `Counter`, quy tắc gộp tuple `(a, b)` | Input: ngữ liệu từ; Output: bảng `merges`, danh sách subword | Không thêm ký hiệu kết thúc từ `</w>` làm lẫn biên giữa cuối từ và giữa từ | Thư viện `tokenizers` (Hugging Face Rust) |
| HuggingFace `transformers` / `tokenizers` (Sản xuất) | Chạy bộ tách từ BPE/WordPiece/SentencePiece tốc độ cao đồng bộ với checkpoint | `AutoTokenizer.from_pretrained(...)`, `tokenizer(texts, padding=True, truncation=True)` | Input: câu hoặc cặp câu `(s1, s2)`; Output: `input_ids`, `attention_mask`, `token_type_ids` | Quên `truncation=True` khi gặp câu dài vượt 512 token làm lỗi runtime mô hình | `tiktoken`, `sentencepiece` |

## Workflow thực tế

1. **Chuẩn hóa NFC toàn bộ văn bản trước bước tách token**: triệt tiêu hoàn toàn nguy cơ NFD làm vỡ token tiếng Việt thành hàng chục mảnh `[UNK]`.
2. **Kiểm tra Tokenizer tương ứng với mô hình mục tiêu**: luôn tải đúng `AutoTokenizer.from_pretrained(model_name)` của checkpoint dùng để fine-tune; tuyệt đối không lấy tokenizer của model này ghép vào model khác.
3. **Đo OOV Rate và Fertility trên dữ liệu tiếng Việt thực tế**: thử nghiệm 100-500 câu từ `product_reviews_vi.csv` để xem độ dài token p95 và đặt `max_length` vừa đủ (tránh cắt cụt ý cuối câu hoặc pad thừa gây chậm).
4. **Đóng gói chuẩn cặp câu hoặc câu đơn**: sinh đúng `[CLS] A [SEP] B [SEP]`, `attention_mask` (`1` cho token thật, `0` cho `[PAD]`) và `token_type_ids` (`0` cho câu A và `[PAD]`, `1` cho câu B).

## Tổng kết nhanh

- Subword Tokenization (BPE và WordPiece) giảm mạnh tỷ lệ OOV từ `65.00%` (ở Word-level) xuống mức quanh `8.7% - 11.1%` ngay cả trên ngữ liệu nhỏ song ngữ.
- BPE học các quy tắc gộp (`merges`) ưu tiên cặp ký tự liền kề xuất hiện nhiều nhất, giúp giải mã được từ mới chưa thấy (như `'coder' -> ['code', 'r', '</w>']`, `'node' -> ['n', 'ode', '</w>']`).
- WordPiece MaxMatch quét phần tiền tố dài nhất có trong từ điển và gắn `##` vào các mảnh nối sau (`'họctập' -> ['học', '##tập']`).
- Chuỗi tiếng Việt NFD không chuẩn hóa trước có thể bị vỡ từ `12` token (NFC) lên tới `43` token (NFD), làm tăng chi phí và phá vỡ nghĩa.

<!-- tier:practice -->

## Giải thích code mẫu theo khối

File [nlp-09.py](file:///examples/nlp/nlp-09.py) cài đặt hoàn toàn bằng Python chuẩn để bạn nhìn thấy tường minh từng bước bên trong tokenizer hiện đại:

- **Khối `bpe_trainer`**: `build_word_freqs` tách từ kèm ký hiệu kết thúc `</w>`, `learn_bpe` lặp tìm cặp ký tự liền kề phổ biến nhất để gộp theo thứ tự ưu tiên, và `encode_word_bpe` áp dụng đúng danh sách quy tắc gộp đó lên từ mới chưa từng thấy khi huấn luyện.
- **Khối `wordpiece_and_pack`**: cài đặt `tokenize_word_wordpiece` (thuật toán tham lam MaxMatch từ đầu xuống) với tiền tố `##`, cùng `pack_transformer_pair` đóng gói hai câu thành `input_ids`, `attention_mask` và `token_type_ids` kèm đệm `[PAD]` chuẩn kiến trúc BERT.

## Đọc kết quả thực tế

Kết quả chạy `examples/nlp/nlp-09.py` xác nhận trực quan 3 hiện tượng quan trọng:

```text
=== 1. Kiểm chứng tay BPE trên ngữ liệu code/coder/coding/mode ===
4 phép gộp đầu: [('o', 'd'), ('od', 'e'), ('c', 'ode'), ('code', '</w>')]
Tách 'coder': ['code', 'r', '</w>']
Tách 'node' (chưa thấy lúc train): ['n', 'ode', '</w>']
```

Trên ngữ liệu thử nghiệm song ngữ Việt-Anh:
- Mô hình Word-level (`|V|=68`): `OOV rate = 65.00%`, `fertility = 1.00`.
- BPE với `20`, `60`, `120` phép gộp:
  - `BPE-20` (`|V|=77`): `OOV = 8.70%`, `fertility = 3.45 tokens/từ`.
  - `BPE-60` (`|V|=117`): `OOV = 9.52%`, `fertility = 3.15 tokens/từ`.
  - `BPE-120` (`|V|=177`): `OOV = 11.11%`, `fertility = 2.70 tokens/từ`.
  (Số phép gộp tăng làm độ dài biểu diễn gọn lại từ 3.45 xuống 2.70 token/từ, giảm áp lực cho `max_length`).

Phép thử Unicode NFC vs NFD trên cùng cụm *"tiếng việt chuẩn hóa đồng nhất"* (`30` ký tự):
- Bản chuẩn NFC: vỡ thành `12` token.
- Bản NFD tách dấu: bị vỡ vụn lên tới `43` token kèm nhiều `[UNK]`!
- WordPiece MaxMatch tách `'họctập'` thành `['học', '##tập']`, và `pack_transformer_pair` xuất đầy đủ tensor `input_ids = [2, 1, 1, 3, 1, 1, 3, 0, 0, 0]`, `attention_mask = [1, 1, 1, 1, 1, 1, 1, 0, 0, 0]`, `token_type_ids = [0, 0, 0, 0, 1, 1, 1, 0, 0, 0]`.

## AI Coding Practice

Dùng prompt dưới đây khi muốn AI viết script phân tích độ dài token và kiểm tra bẫy NFD trước khi train/infer:

```text
Viết công cụ Python thuần cài đặt thuật toán huấn luyện bảng gộp BPE (learn_bpe và encode_word_bpe với ký hiệu kết thúc </w>), thuật toán WordPiece MaxMatch với tiền tố ##, và hàm pack_transformer_pair trả về input_ids, attention_mask, token_type_ids. Bổ sung unit test đo tỷ lệ vỡ token giữa cùng một câu tiếng Việt ở dạng NFC vs NFD.
```

**Checklist kiểm chứng code AI tạo ra trước khi tin tưởng:**
- [ ] Khi áp dụng `encode_word_bpe` lên từ kiểm thử, các phép gộp có được áp dụng đúng **thứ tự đã học lúc train** thay vì gộp tùy tiện theo tần suất trong một câu đơn lẻ không?
- [ ] Khi chạy WordPiece MaxMatch gặp phần giữa không khớp bất kỳ token nào, hàm có thoát an toàn bằng `["[UNK]"]` thay vì lặp vô hạn không?
- [ ] `token_type_ids` cho vị trí đệm `[PAD]` có được giữ bằng `0` và `attention_mask` bằng `0` không?
- [ ] Chuỗi tiếng Việt đầu vào có đi qua `unicodedata.normalize("NFC", text)` trước khi tách ký tự không?

<!-- tier:deep -->

## Kiến thức chuyên sâu (Tùy chọn)

### Byte-level BPE (BBPE) vs Character BPE

BPE cổ điển dùng các ký tự Unicode làm từ vựng cơ sở. Nếu gặp chữ hiếm, emoji hay ký tự ngoại lai, thuật toán vẫn phải rơi về `[UNK]`. GPT-2, RoBERTa và hầu hết LLM hiện đại khắc phục hoàn toàn `[UNK]` bằng **Byte-level BPE**: coi mỗi chuỗi UTF-8 là dãy 256 byte khả dĩ (`0..255`). Vì mọi ký tự trên máy tính đều mã hóa được bằng chuỗi byte, bộ từ điển cơ bản 256 byte bảo đảm **tỷ lệ OOV bằng 0%** tuyệt đối cho mọi ngôn ngữ. Đổi lại, 1 chữ tiếng Việt có dấu UTF-8 chiếm 2 đến 3 byte nên cần từ điển đủ lớn (ví dụ 64k - 150k token như Qwen hay Gemma) mới đạt fertility thấp cho tiếng Việt.

### Vì sao WordPiece khác BPE ở tiêu chí chọn cặp gộp

Trong khi BPE chọn cặp $(x, y)$ có tần suất $\text{count}(x, y)$ lớn nhất, WordPiece chọn cặp tối đa hóa tỷ lệ hợp lý (likelihood score):

$$
\text{score}(x, y) = \frac{\text{freq}(xy)}{\text{freq}(x) \times \text{freq}(y)}
$$

Nhờ chia cho $\text{freq}(x) \cdot \text{freq}(y)$, WordPiece ưu tiên gộp hai mảnh **rất hay đi kèm riêng với nhau** (như `thất` + `vọng`) thay vì hai mảnh phổ biến nhưng chỉ tình cờ đứng cạnh nhau.

## Tài liệu chính thức và tham khảo

- `slp3`: Daniel Jurafsky & James H. Martin, *Speech and Language Processing* (3rd ed.), Chapter 2: Subword Tokenization (Byte-Pair Encoding).
- `hf-nlp`: Hugging Face NLP Course, Chapter 6: The Tokenizers Library (BPE, WordPiece, Unigram và Fast Tokenizers).
- `transformers-docs`: Tài liệu Hugging Face Transformers về `PreTrainedTokenizer`, `padding`, `truncation` và đặc tả `input_ids`/`attention_mask`/`token_type_ids`.
