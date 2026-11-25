---
id: nlp-09
slug: modern-tokenization
course: natural-language-processing
order: 9
title: "Tokenization hiện đại: BPE và WordPiece"
englishTitle: Modern Tokenization
difficulty: intermediate
estimatedMinutes: 30
prerequisites: [nlp-01, nlp-04]
tags: [bpe, wordpiece, subword, special-tokens]
sources: [slp3, hf-nlp]
playground: bpe-tokenizer-explorer
isSupplementary: false
---

## Mục tiêu bài học

Sau bài học này, bạn sẽ hiểu rõ vì sao các mô hình ngôn ngữ hiện đại chuyển sang tách từ mức đơn vị con (subword) và nắm vững cách cài đặt lẫn vận hành bộ tách token chuẩn công nghiệp:

1. Phân tích được sự đánh đổi giữa tách cấp từ và tách cấp ký tự, từ đó hiểu nguyên lý cốt lõi của **tách subword** (subword tokenization).
2. Tự cài đặt hoàn chỉnh thuật toán **Byte Pair Encoding (BPE)** từ đầu gồm hai giai đoạn: học bảng quy tắc gộp (merge rules) trên ngữ liệu huấn luyện và mã hóa, giải mã không mất thông tin với dấu biên từ `</w>`.
3. Hiểu rõ cách **WordPiece** khác biệt với BPE ở tiêu chuẩn chọn cặp ghép dựa trên xác suất liên kết, tiền tố nối tiếp `##` và thuật toán tách tham lam khớp dài nhất (MaxMatch).
4. Sử dụng thành thạo các **token đặc biệt** (`[PAD]`, `[UNK]`, `[CLS]`, `[SEP]`, `[MASK]`) cùng `attention_mask` và `token_type_ids` để đóng gói chuỗi đầu vào cho mô hình Transformer, đồng thời tránh được bẫy mã hóa Unicode NFD với tiếng Việt.

## Kiến thức cần biết

Bài học này kế thừa trực tiếp hai bài trước đó trong lộ trình NLP:

- Từ `nlp-01`: Cách chuẩn hóa Unicode `NFC` so với `NFD` cho dấu thanh tiếng Việt, khái niệm từ điển `token_to_id`, tỷ lệ từ ngoài từ điển (OOV rate) và các ký hiệu `[PAD]`, `[UNK]`.
- Từ `nlp-04`: Khái niệm xác suất đồng thời, xác suất biên từ vựng, hàm hợp lý log (log-likelihood) và sự đánh đổi giữa kích thước từ điển $\lvert V \rvert$ với hiện tượng thưa dữ liệu khi gặp từ mới.

## Bài toán cần giải quyết

Ở bài `nlp-01` và `nlp-04`, bộ tách từ điển hình giữ một từ vựng cố định thu được từ tập huấn luyện. Cách tiếp cận **cấp từ (word-level)** này vấp phải hai rào cản nghiêm trọng ngay khi đưa vào bài toán thực tế với tập văn bản lớn hoặc đa miền:

- **Bùng nổ kích thước từ vựng và ma trận Embedding**: Để phủ hết các biến thể từ vựng, từ ghép tiếng Việt, tên riêng, thuật ngữ công nghệ như `tokenization`, `transformers`, `fine-tuning` hay các từ viết sai chính tả, $\lvert V \rvert$ dễ dàng vượt quá vài trăm nghìn mục. Ma trận embedding $E \in \mathbb{R}^{\lvert V \rvert \times d}$ khi đó chiếm phần lớn tham số mô hình, còn những từ hiếm chỉ xuất hiện vài lần sẽ học được biểu diễn kém chất lượng.
- **Mất thông tin do `[UNK]`**: Nếu giới hạn $\lvert V \rvert$ ở mức vài chục nghìn từ phổ biến nhất, mọi từ mới trên tập kiểm thử đều bị thay thế bằng một mã `[UNK]` duy nhất. Mô hình sẽ hoàn toàn không phân biệt được `"transformers"` với `"subwording"` hay tên riêng mới xuất hiện.

Ngược lại, nếu đi sang cực còn lại là **tách cấp ký tự (character-level)**, từ vựng $\lvert V \rvert$ chỉ còn vài chục đến hơn trăm ký tự nên hầu như không còn OOV. Tuy nhiên, mỗi câu ngắn lại bị kéo dài gấp bốn đến năm lần thành dãy các chữ cái rời rạc, làm tăng mạnh chi phí tính toán bậc hai $O(T^2)$ của cơ chế Self-Attention ở các bài sau và buộc mô hình phải học lại từ đầu cách ghép chữ cái thành tiếng có nghĩa. Câu hỏi đặt ra là làm sao thiết kế được một bộ từ vựng gọn nhẹ ở khoảng vài chục nghìn token, vừa giữ nguyên các từ phổ biến thành một đơn vị, vừa phân rã được các từ mới thành những mảnh quen thuộc thay vì rơi về `[UNK]`?

## Ý tưởng cốt lõi

Lời giải chuẩn trong NLP hiện đại là **tách subword (subword tokenization)**: các từ xuất hiện thường xuyên được giữ nguyên thành một token hoàn chỉnh, còn những từ hiếm hoặc từ mới được chia nhỏ thành các mảnh con có tần suất cao hơn. Chẳng hạn, từ `"tokenization"` khi chưa từng xuất hiện nguyên vẹn vẫn có thể tách gọn thành `"token"` và `"ization"`, hay `"coders"` tách thành `"code"`, `"r"`, `"s"`.

### 1. Thuật toán Byte Pair Encoding (BPE)

**Byte Pair Encoding**, viết tắt là BPE, xuất phát từ một thuật toán nén dữ liệu cổ điển và được Sennrich cùng cộng sự đưa vào dịch máy thần kinh. Thuật toán gồm hai pha tách biệt hoàn toàn:

1. **Pha huấn luyện (học quy tắc gộp)**: Bắt đầu từ bảng chữ cái ở mức ký tự (kèm một ký hiệu đánh dấu kết thúc từ như `</w>` hoặc ký hiệu đầu từ `Ġ`), ta tách mọi từ trong ngữ liệu huấn luyện thành chuỗi ký tự và giữ nguyên tần suất xuất hiện của từ đó. Ở mỗi vòng lặp, thuật toán đếm tần suất mọi cặp ký hiệu đứng liền kề nhau trên toàn ngữ liệu, chọn cặp xuất hiện nhiều nhất rồi gộp mọi lần xuất hiện của cặp đó thành một ký hiệu mới. Quá trình lặp lại đúng $M$ lần tương ứng số lượng phép gộp mong muốn, tạo ra một danh sách **có thứ tự** gồm $M$ quy tắc gộp (merge rules).
2. **Pha suy luận (tách từ mới)**: Khi gặp một từ bất kỳ, ta tách nó thành các ký tự cơ sở kèm `</w>`, sau đó rà tìm cặp liền kề nào xuất hiện sớm nhất trong bảng quy tắc gộp đã học (có thứ hạng ưu tiên nhỏ nhất) để gộp trước. Lặp lại cho tới khi không còn cặp nào nằm trong bảng quy tắc. Nhờ giữ ký hiệu biên từ `</w>`, phép giải mã ghép ngược chuỗi token về câu văn gốc diễn ra chính xác tuyệt đối không mất thông tin.

Bạn có thể thử thao tác từng bước gộp trên thanh trượt trong phần **Mô phỏng gộp cặp Subword (BPE)** ngay bên dưới bài học để quan sát một từ thay đổi cách phân mảnh theo số lượng phép gộp. Lưu ý rằng ở mô phỏng đơn giản trên một từ, phép đếm chỉ xét trong phạm vi từ đó, còn BPE thực thụ học thứ tự gộp dựa trên tổng tần suất trên toàn bộ ngữ liệu.

### 2. Tổng quan WordPiece: tiêu chuẩn điểm ghép đôi và MaxMatch

**WordPiece** là thuật toán tách subword gắn liền với họ mô hình BERT và các biến thể như DistilBERT hay Electra. Về cấu trúc từ vựng, thay vì gắn `</w>` ở cuối từ, WordPiece giữ nguyên hình thức cho mảnh đứng đầu từ và gắn tiền tố **`##`** vào trước mọi mảnh nối tiếp phía sau. Chẳng hạn từ `"coding"` có thể tách thành `["c", "##o", "##d", "##ing"]` hoặc `["cod", "##ing"]`.

Điểm khác biệt quan trọng nhất giữa WordPiece và BPE nằm ở cả hai pha:

- **Ở pha huấn luyện**: Nếu BPE đơn thuần chọn cặp có tần suất thô lớn nhất, một cặp gồm hai ký tự rất phổ biến đứng cạnh nhau ngẫu nhiên dễ được ưu tiên hơn cặp gồm hai mảnh ít gặp nhưng luôn đi cùng nhau. WordPiece khắc phục bằng cách chuẩn hóa theo tích tần suất thành phần nhằm ưu tiên các cặp đi cùng nhau chặt chẽ theo tinh thần tối đa hóa khả năng sinh ra ngữ liệu của mô hình ngôn ngữ Unigram; trong cài đặt chuẩn, điểm gộp được tính bằng tỷ số:

  $$\text{score}(A, B) = \frac{\text{freq}(AB)}{\text{freq}(A) \cdot \text{freq}(B)}$$

- **Ở pha suy luận**: WordPiece không cần lưu thứ tự các quy tắc gộp. Chỉ từ tập từ vựng cuối cùng, thuật toán dùng chiến lược **MaxMatch** (khớp dài nhất từ trái sang phải): tại vị trí bắt đầu hiện tại của từ, tìm tiền tố dài nhất có mặt trong từ vựng; nếu là phần nối tiếp bên trong từ thì kiểm tra với tiền tố `##`. Nếu ngay cả ký tự đơn lẻ tại vị trí đó cũng không tồn tại trong từ vựng, toàn bộ từ sẽ được quy về `[UNK]`.

![Sơ đồ thuật toán BPE, WordPiece và đóng gói Special Tokens cho Transformer](/diagrams/nlp-09.svg)

### 3. Các token đặc biệt: `[PAD]`, `[UNK]`, `[CLS]`, `[SEP]`

Một bộ tách từ hiện đại không chỉ chia nhỏ văn bản mà còn đóng vai trò cầu nối định dạng đầu vào thành các tensor cố định kích thước `(N, T)` cho kiến trúc Transformer (sẽ học chi tiết ở bài `nlp-10`). Bốn token đặc biệt nền tảng gồm:

| Token | Ý nghĩa và vai trò trong mô hình Transformer | Ảnh hưởng lên `attention_mask` và `token_type_ids` |
| --- | --- | --- |
| `[PAD]` | Đệm các câu ngắn trong cùng mini-batch về cùng độ dài tối đa $T$ | `attention_mask = 0` để cơ chế Self-Attention bỏ qua hoàn toàn vị trí đệm; `token_type_ids = 0` |
| `[UNK]` | Đại diện cho ký tự hoặc từ nằm ngoài từ điển khi không tách nhỏ hơn được nữa | `attention_mask = 1`; vẫn tham gia tính biểu diễn như một token hợp lệ |
| `[CLS]` | Đặt tại vị trí đầu tiên (`t = 0`) của chuỗi trong kiến trúc Encoder kiểu BERT; vector ẩn ở đầu ra của vị trí này dùng làm đại diện toàn câu cho bài toán phân loại | `attention_mask = 1`; `token_type_ids = 0` |
| `[SEP]` | Đánh dấu điểm kết thúc một câu hoặc ngăn cách hai đoạn văn bản $A$ và $B$ trong các tác vụ so khớp cặp câu (hỏi đáp, suy luận ngôn ngữ tự nhiên) | `attention_mask = 1`; `[SEP]` sau đoạn $A$ mang `token_type_ids = 0`, `[SEP]` sau đoạn $B$ mang `token_type_ids = 1` |

Ngoài bốn token trên, mô hình tiền huấn luyện kiểu Masked Language Model còn dùng `[MASK]` để che ngẫu nhiên một số token khi huấn luyện, trong khi mô hình sinh văn bản kiểu GPT thường dùng cặp `<s>`, `</s>` hoặc `<|endoftext|>` để đánh dấu biên văn bản.

### 4. Lưu ý với tiếng Việt và Byte-level BPE

Với tiếng Việt, việc chuẩn hóa Unicode về **`NFC`** trước khi tách subword có ý nghĩa sống còn. Nếu dữ liệu đầu vào bị trộn lẫn ở dạng phân rã **`NFD`**, mỗi chữ cái có dấu như `"ế"` bị tách thành 3 code point rời (`'e'`, dấu mũ `U+0302`, dấu sắc `U+0301`). Khi đó, dấu tổ hợp vừa có thể phá vỡ biểu thức chính quy tách từ `\w+`, vừa làm số lượng token phình to gấp ba lần hoặc sinh hàng loạt `[UNK]` nếu tập ký tự huấn luyện chỉ chứa chữ cái NFC.

Bên cạnh đó, BPE cấp ký tự vẫn sẽ phát sinh `[UNK]` nếu tập kiểm thử xuất hiện một chữ cái có dấu hiếm chưa từng có trong tập huấn luyện, ví dụ `'ỹ'` hoặc `'ẳ'`. Để xóa bỏ hoàn toàn `[UNK]`, các mô hình như GPT-2 và RoBERTa áp dụng **Byte-level BPE**: thay vì lấy ký tự Unicode làm đơn vị gốc, mọi chuỗi được mã hóa thành dãy byte UTF-8 nằm gọn trong không gian cố định $256$ byte cơ sở. Nhờ vậy, từ điển gốc luôn nhỏ gọn và mã hóa được mọi ngôn ngữ lẫn ký hiệu đặc biệt mà không bao giờ gặp lỗi ngoài từ điển.

## Công thức toán học

### 1. Tiêu chuẩn chọn cặp gộp của BPE

Gọi $\mathcal{D} = \{(w^{(i)}, f^{(i)})\}_{i=1}^{K}$ là tập từ vựng tiền xử lý kèm tần suất xuất hiện $f^{(i)} \in \mathbb{Z}_{> 0}$ của từng từ trong ngữ liệu huấn luyện. Tại vòng lặp thứ $t$, mỗi từ $w^{(i)}$ đang được biểu diễn thành dãy ký hiệu $s^{(i)} = (s^{(i)}_1, \dots, s^{(i)}_{L_i})$. Tần suất của một cặp ký hiệu kề nhau $(a, b)$ là:

$$
\text{freq}_t(a, b) = \sum_{i=1}^{K} f^{(i)} \sum_{j=1}^{L_i - 1} \mathbb{I}\!\big(s^{(i)}_j = a \;\land\; s^{(i)}_{j+1} = b\big)
$$

BPE chọn cặp gộp tiếp theo tại bước $t$ bằng phép tối đa hóa tần suất thô:

$$
(a^*_t, b^*_t) = \arg\max_{(a, b)} \; \text{freq}_t(a, b)
$$

Sau $M$ bước gộp không dừng sớm, kích thước từ vựng BPE tăng tuyến tính từ bảng ký hiệu gốc $\mathcal{V}_0$ thành:

$$
\lvert \mathcal{V}_M \rvert = \lvert \mathcal{V}_0 \rvert + M
$$

### 2. Tiêu chuẩn chọn cặp gộp của WordPiece

Gọi $\text{freq}_t(a)$ là tổng số lần ký hiệu $a$ xuất hiện trong trạng thái tách từ tại bước $t$ (có nhân trọng số tần suất từ $f^{(i)}$). Xuất phát từ ý tưởng tối đa hóa hàm hợp lý log của mô hình Unigram trên tập dữ liệu, WordPiece ưu tiên gộp hai token $a$ và $b$ khi tần suất đồng xuất hiện của chúng vượt trội so với tích tần suất xuất hiện riêng lẻ. Tiêu chuẩn chấm điểm cặp gộp của WordPiece được chuẩn hóa thành:

$$
\text{score}_t(a, b) = \frac{\text{freq}_t(a, b)}{\text{freq}_t(a) \cdot \text{freq}_t(b)}, \qquad (a^*_t, b^*_t) = \arg\max_{(a, b)} \; \text{score}_t(a, b)
$$

Trong đó:
- $\text{freq}_t(a, b) \ge 1$ là tần suất cặp liền kề $(a, b)$ trên toàn ngữ liệu tại bước $t$.
- $\text{freq}_t(a), \text{freq}_t(b) \ge 1$ là tần suất đơn lẻ của ký hiệu $a$ và ký hiệu $b$ (phân biệt rõ giữa token đầu từ như `c` và token nối tiếp như `##c`).
- Giả định ngầm định là hai ký hiệu đứng cạnh nhau càng ít phụ thuộc vào độ phổ biến riêng lẻ của chúng (tương đồng với khái niệm thông tin tương hỗ PMI) thì càng xứng đáng trở thành một đơn vị subword độc lập.

### 3. Định dạng tensor đóng gói với Special Tokens

Với một cặp câu $(A, B)$ sau khi tách subword cho ra độ dài lần lượt $L_A$ và $L_B$, và ngân sách độ dài tối đa $T$ thỏa $L_A + L_B + 3 \le T$ (sau khi cắt bớt nếu vượt ngưỡng), chuỗi token sau đóng gói có độ dài cố định $T$:

$$
X_{\text{tokens}} = \big(\text{[CLS]},\, a_1, \dots, a_{L_A},\, \text{[SEP]},\, b_1, \dots, b_{L_B},\, \text{[SEP]},\, \underbrace{\text{[PAD]}, \dots, \text{[PAD]}}_{P \text{ vị trí}}\big)
$$

trong đó $P = T - (L_A + L_B + 3) \ge 0$. Ma trận mặt nạ chú ý `attention_mask` $M \in \{0, 1\}^{N \times T}$ và mã phân đoạn `token_type_ids` $S \in \{0, 1\}^{N \times T}$ cho mẫu thứ $n$ tại vị trí $t \in \{0, \dots, T-1\}$ thỏa:

$$
M_{n, t} = \begin{cases} 1 & \text{nếu } t < T - P \\ 0 & \text{nếu } t \ge T - P \text{ (vị trí [PAD])} \end{cases}, \qquad S_{n, t} = \begin{cases} 1 & \text{nếu } L_A + 2 \le t \le L_A + L_B + 2 \\ 0 & \text{ở các vị trí còn lại} \end{cases}
$$

## Ví dụ tính bằng tay

Xét ngữ liệu huấn luyện nhỏ gồm 4 từ kèm tần suất xuất hiện:

$$
\text{word\_freqs} = \{\text{"code"}: 5,\; \text{"coder"}: 4,\; \text{"coding"}: 2,\; \text{"mode"}: 3\}
$$

### Phần A: Chạy tay 4 bước học BPE

Khởi tạo bằng cách tách từng từ thành ký tự kèm `</w>`:
- `c o d e </w>` (tần suất `5`)
- `c o d e r </w>` (tần suất `4`)
- `c o d i n g </w>` (tần suất `2`)
- `m o d e </w>` (tần suất `3`)

Tập ký hiệu ban đầu gồm 10 phần tử: `{'</w>', 'c', 'd', 'e', 'g', 'i', 'm', 'n', 'o', 'r'}` nên $\lvert \mathcal{V}_0 \rvert = 10$.

1. **Bước 1**: Đếm các cặp kề nhau nổi bật:
   - `('o', 'd')`: xuất hiện trong cả 4 từ với tổng tần suất $5 + 4 + 2 + 3 = 14$.
   - `('d', 'e')`: xuất hiện trong `"code"`, `"coder"`, `"mode"` với tổng $5 + 4 + 3 = 12$.
   - `('c', 'o')`: xuất hiện trong `"code"`, `"coder"`, `"coding"` với tổng $5 + 4 + 2 = 11$.
   - Gộp cặp lớn nhất `('o', 'd')` thành `'od'` ($\lvert \mathcal{V}_1 \rvert = 11$). Trạng thái mới: `c od e </w> (5)`, `c od e r </w> (4)`, `c od i n g </w> (2)`, `m od e </w> (3)`.
2. **Bước 2**: Cặp `('od', 'e')` xuất hiện ở `"code"`, `"coder"`, `"mode"` với tần suất $5 + 4 + 3 = 12$, vượt `('c', 'od')` ($11$). Gộp thành `'ode'` ($\lvert \mathcal{V}_2 \rvert = 12$).
3. **Bước 3**: Lúc này còn `c ode </w> (5)`, `c ode r </w> (4)`, `c od i n g </w> (2)`, `m ode </w> (3)`. Cặp `('c', 'ode')` có tần suất $5 + 4 = 9$, cao hơn `('ode', '</w>')` ($5 + 3 = 8$). Gộp thành `'code'` ($\lvert \mathcal{V}_3 \rvert = 13$).
4. **Bước 4**: Cặp `('code', '</w>')` đạt tần suất $5$ (lớn hơn `('code', 'r')` là $4$ và `('m', 'ode')` là $3$). Gộp thành `'code</w>'` ($\lvert \mathcal{V}_4 \rvert = 14$).

**Áp dụng bảng 4 quy tắc vừa học lên từ mới**:
- `"coder"` $\to$ `['c', 'o', 'd', 'e', 'r', '</w>']` $\xrightarrow{1}$ `['c', 'od', 'e', 'r', '</w>']` $\xrightarrow{2}$ `['c', 'ode', 'r', '</w>']` $\xrightarrow{3}$ `['code', 'r', '</w>']`. Quy tắc 4 không khớp vì sau `'code'` là `'r'`.
- `"node"` (chưa từng thấy nguyên vẹn) $\to$ `['n', 'o', 'd', 'e', '</w>']` $\xrightarrow{1, 2}$ `['n', 'ode', '</w>']`. Không phát sinh `[UNK]` vì `'n'` đã có trong từ vựng gốc từ `"coding"`.

### Phần B: So sánh bước đầu tiên của WordPiece trên cùng ngữ liệu

Với WordPiece, bốn từ khởi tạo thành `['c', '##o', '##d', '##e'] (5)`, `['c', '##o', '##d', '##e', '##r'] (4)`, `['c', '##o', '##d', '##i', '##n', '##g'] (2)`, `['m', '##o', '##d', '##e'] (3)`.

- Tần suất đơn lẻ: $\text{freq}(\text{'\#\#o'}) = 14$, $\text{freq}(\text{'\#\#d'}) = 14$, $\text{freq}(\text{'\#\#i'}) = 2$, $\text{freq}(\text{'\#\#n'}) = 2$.
- Điểm cặp `('##o', '##d')` (cặp có tần suất thô cao nhất là $14$):
  $$\text{score}(\text{'\#\#o'}, \text{'\#\#d'}) = \frac{14}{14 \times 14} = \frac{1}{14} \approx 0.0714$$
- Điểm cặp `('##i', '##n')` (chỉ xuất hiện 2 lần trong `"coding"` nhưng luôn đi cùng nhau):
  $$\text{score}(\text{'\#\#i'}, \text{'\#\#n'}) = \frac{2}{2 \times 2} = 0.5000$$

Vì $0.5000 > 0.0714$, WordPiece gộp ngay `('##i', '##n')` thành `'##in'` ở bước 1 và `('##in', '##g')` thành `'##ing'` ở bước 2, hoàn toàn trái ngược với BPE vốn ưu tiên `'od'` trước. Đồng thời, khi tách `"node"` bằng từ vựng WordPiece này, ký tự đầu `'n'` chưa từng đứng đầu từ trong tập huấn luyện (chỉ có `'##n'`), nên MaxMatch trả về `['[UNK]']`.

## Các bước hoạt động

Quy trình xây dựng và tích hợp một subword tokenizer chuẩn vào hệ thống NLP gồm 5 bước:

1. **Chuẩn hóa văn bản**: Ép toàn bộ văn bản về dạng Unicode `NFC` (đối với tiếng Việt), xử lý khoảng trắng thừa và thống nhất chữ hoa thường tùy thuộc bài toán có phân biệt thực thể hay không.
2. **Tiền tách từ (Pre-tokenization)**: Tách sơ bộ theo khoảng trắng và dấu câu (hoặc thêm tiền tố dấu cách như `Ġ` trong Byte-level BPE) để ngăn không cho thuật toán gộp bừa bãi hai chữ cái nằm ở ranh giới hai từ khác nhau qua khoảng trắng.
3. **Học từ điển subword trên tập huấn luyện**: Chỉ dùng tập huấn luyện để đếm `word_freqs` và chạy BPE (hoặc WordPiece) đến khi đạt số phép gộp $M$ hoặc kích thước từ điển $\lvert V \rvert$ mong muốn, tuyệt đối không cho dữ liệu kiểm thử tham gia bước học này.
4. **Ánh xạ sang ID với Special Tokens**: Đưa các token đặc biệt `[PAD]`, `[UNK]`, `[CLS]`, `[SEP]`, `[MASK]` vào các chỉ số đầu bảng ánh xạ `token_to_id`, sau đó mới gán ID cho toàn bộ từ vựng subword đã học.
5. **Đóng gói mini-batch**: Tách câu đơn hoặc cặp câu thành subword, chèn `[CLS]` và `[SEP]`, cắt cân đối nếu vượt `max_len`, đệm `[PAD]` về cùng chiều dài $T$ và xuất đồng thời ba tensor `input_ids`, `attention_mask`, `token_type_ids`.

## Đọc hiểu code mẫu

File `examples/natural-language-processing/nlp-09.py` cài đặt bằng Python thuần và chạy hoàn toàn trên CPU với `SEED = 42`, chia làm ba phần rõ ràng:

- **Đoạn `bpe_from_scratch`**: Cài đặt `learn_bpe`, `encode_word_bpe`, `encode_text_bpe` và `decode_bpe_tokens`. Khi chạy trên ví dụ đồ chơi `{'code': 5, 'coder': 4, 'coding': 2, 'mode': 3}` với `num_merges=4`, kết quả khớp từng bước với phần tính tay: lần lượt gộp `('o', 'd')`, `('od', 'e')`, `('c', 'ode')`, `('code', '</w>')`, mã hóa `'coder'` thành `['code', 'r', '</w>']`, `'node'` thành `['n', 'ode', '</w>']`, và giải mã khôi phục chính xác nguyên chuỗi ban đầu.
- **Đoạn `wordpiece_from_scratch`**: Cài đặt `learn_wordpiece` theo điểm chuẩn hóa $\text{freq}(AB) / (\text{freq}(A)\,\text{freq}(B))$ và `tokenize_word_wordpiece` dùng MaxMatch. Trên cùng dữ liệu 4 từ, WordPiece ưu tiên gộp `'##in'` (`score=0.5000`), `'##ing'` (`score=0.5000`), `'##er'` (`score=0.0833`) và `'##de'` (`score=0.0714`), tách `'coding'` thành `['c', '##o', '##d', '##ing']` và trả về `['[UNK]']` cho `'node'` do thiếu token đầu từ `'n'`.
- **Đoạn `special_tokens_and_batching`**: Thử nghiệm trên ngữ liệu tiếng Việt kết hợp thuật ngữ CNTT (`15` câu huấn luyện, `4` câu kiểm thử gồm các từ mới như `tokenization`, `transformers`, `subwording`, `wordpiece`):
  - **Word-level** ($\lvert V \rvert = 138$) gặp `20.00%` OOV (`8/40` từ bị biến thành `[UNK]`).
  - **BPE** đạt `0.00%` OOV và `roundtrip_ok=True` ở cả ba ngưỡng: `BPE-20` ($\lvert V \rvert = 94$, trung bình `4.30` token mỗi từ), `BPE-60` ($\lvert V \rvert = 134$, `3.42` token mỗi từ), và `BPE-120` ($\lvert V \rvert = 194$, `2.58` token mỗi từ). **WordPiece-120** ($\lvert V \rvert = 211$) cũng đạt `0.00%` OOV với mật độ `3.65` token mỗi từ.
  - **Thử nghiệm NFC so với NFD** trên cụm `"tiếng việt chuẩn hóa đồng nhất"`: chuỗi `NFC` (30 code point) chỉ cần `9` token BPE, trong khi chuỗi `NFD` (41 code point) bị vỡ thành `30` token với hàng loạt `[UNK]` tại vị trí dấu tổ hợp.
  - **Thử nghiệm ký tự chưa thấy** trên `"kỹ năng phẳng"`: BPE cấp ký tự vẫn sinh `[UNK]` tại `'ỹ'` và `'ẳ'`, còn biểu diễn byte UTF-8 mã hóa nguyên vẹn bằng 18 byte trong bảng 256 byte cố định và giải mã lại chính xác tuyệt đối.
  - **Đóng gói cặp câu** `("học bpe", "tiếng việt")` với `max_len=12` tạo ra `tokens`, `input_ids`, `attention_mask` (`9` số `1` rồi `3` số `0` cho `[PAD]`) và `token_type_ids` (`6` số `0` cho đoạn đầu, `3` số `1` cho đoạn sau, `3` số `0` cho đệm).

## Khi nào nên sử dụng?

| Phương pháp tách token | Khi nào phù hợp | Ưu điểm và giới hạn cần lưu ý |
| --- | --- | --- |
| Cấp từ (Word-level, `nlp-01`) | Mô hình thống kê cổ điển (TF-IDF, Naive Bayes, N-gram nhỏ) trên miền hẹp | Đơn giản, dễ diễn giải trực tiếp từng từ; nhưng dễ bùng nổ $\lvert V \rvert$ và mất thông tin khi gặp từ mới (`[UNK]`) |
| BPE cấp ký tự | Dữ liệu cùng bảng chữ cái sạch đã chuẩn hóa NFC, muốn kiểm soát chính xác quy mô từ điển | Tự động cân bằng từ phổ biến và từ hiếm; vẫn gặp `[UNK]` nếu xuất hiện ký tự Unicode chưa từng thấy trong tập huấn luyện |
| Byte-level BPE (họ GPT, RoBERTa) | Mô hình ngôn ngữ đa ngôn ngữ, mã nguồn, văn bản mạng xã hội nhiều ký tự lạ | Không bao giờ sinh `[UNK]` nhờ không gian nền $256$ byte UTF-8; một chữ tiếng Việt có dấu có thể tốn 2 đến 3 byte nếu chưa gộp đủ quy tắc |
| WordPiece (họ BERT) | Tác vụ hiểu văn bản (phân loại, NER, hỏi đáp) dùng kiến trúc Encoder tiền huấn luyện | Tách có xu hướng giữ hình vị rõ ràng hơn nhờ điểm ghép đôi chuẩn hóa và suy luận MaxMatch nhanh; cần giữ bộ ký tự đầu từ đủ rộng để tránh `[UNK]` |

## Lỗi thường gặp

- **Quên chuẩn hóa Unicode NFC trước khi tách subword tiếng Việt**: Văn bản NFD làm dấu thanh tách rời khỏi nguyên âm, khiến chuỗi token dài gấp ba lần bình thường hoặc biến dấu thanh thành `[UNK]`.
- **Áp dụng quy tắc gộp BPE sai thứ tự khi suy luận**: Khi mã hóa một từ mới, luôn phải ưu tiên quy tắc có chỉ số thứ tự (rank) nhỏ nhất đã học ở pha huấn luyện, chứ không phải gộp tùy ý theo thứ tự từ trái sang phải của từ.
- **Lệch căn chỉnh nhãn khi dùng subword cho gán nhãn chuỗi (NER/POS)**: Như đã lưu ý ở `nlp-06`, một từ ghép như `"Hà_Nội"` có thể bị BPE hoặc WordPiece cắt thành nhiều mảnh con. Khi huấn luyện NER trên mô hình subword, cần thống nhất gán nhãn cho subword đầu tiên của từ và đặt `-100` (`ignore_index`) cho các subword nối tiếp (`##...`) để hàm mất mát không đếm trùng lặp cùng một thực thể.
- **Quên truyền `attention_mask` vào Transformer khi đã đệm `[PAD]`**: Nếu không che vị trí `[PAD]` bằng `attention_mask = 0`, cơ chế Self-Attention vẫn cho các token thật phân bổ trọng số chú ý vào token đệm vô nghĩa, làm nhiễu biểu diễn toàn câu.
- **Dùng bộ tách của mô hình này cho trọng số của mô hình khác**: Mỗi mô hình tiền huấn luyện gắn chặt với đúng bảng ánh xạ `token_to_id` và quy ước special tokens riêng (chẳng hạn `[CLS]`/`[SEP]` của BERT khác `<s>`/`</s>` của RoBERTa). Thay nhầm tokenizer sẽ khiến chỉ số ID trỏ vào sai hoàn toàn hàng của ma trận embedding.

## Bài tập

Hoàn thành bốn câu hỏi trắc nghiệm kiểm tra nguyên lý tách subword, thuật toán WordPiece MaxMatch, tiêu chuẩn điểm ghép đôi BPE so với WordPiece, cách đóng gói `[CLS]`/`[SEP]`/`[PAD]`, và hoàn thiện bài tập lập trình `nlp-09-ex1` cài đặt hai hàm `learn_bpe_merges` và `encode_word_bpe`.

## Tóm tắt

- **Subword tokenization** giải quyết điểm mù của tách cấp từ (OOV cao, từ điển phình to) lẫn tách cấp ký tự (chuỗi quá dài), giữ nguyên từ phổ biến và chia nhỏ từ hiếm thành các mảnh quen thuộc.
- **BPE** học tuần tự các quy tắc gộp dựa trên cặp liền kề có tần suất thô lớn nhất và áp dụng lại theo đúng thứ hạng ở pha suy luận; dùng dấu biên `</w>` (hoặc tiền tố `Ġ`) để giải mã khôi phục chính xác văn bản gốc.
- **WordPiece** chuẩn hóa điểm ghép theo công thức $\text{freq}(AB) / (\text{freq}(A)\,\text{freq}(B))$, đánh dấu mảnh nối tiếp bằng `##` và tách từ khi suy luận bằng thuật toán tham lam MaxMatch.
- Chuẩn hóa **Unicode NFC** (hoặc dùng **Byte-level BPE** trên $256$ byte UTF-8) là điều kiện cần thiết để xử lý trọn vẹn văn bản tiếng Việt có dấu.
- Các token đặc biệt **`[PAD]`**, **`[UNK]`**, **`[CLS]`**, **`[SEP]`** cùng `attention_mask` và `token_type_ids` chuẩn hóa chuỗi token có độ dài biến thiên thành tensor đầu vào hợp lệ cho Transformer.

## Tài liệu tham khảo

- Giáo trình *Speech and Language Processing* (nguồn `slp3`, Daniel Jurafsky và James H. Martin, bản nháp web ấn bản thứ 3), Chương 2 (*Regular Expressions, Tokenization, Edit Distance*, mục *Byte-Pair Encoding*) tại https://web.stanford.edu/~jurafsky/slp3/.
- Khóa học *Hugging Face NLP Course* (nguồn `hf-nlp`), Chương 6 (*The Tokenizers library*: *Byte-Pair Encoding tokenization* và *WordPiece tokenization*) tại https://huggingface.co/learn/nlp-course/.
