---
id: nlp-09
slug: modern-tokenization
course: natural-language-processing
order: 9
title: "Tokenization hiện đại: BPE và WordPiece"
englishTitle: Modern Tokenization
difficulty: intermediate
estimatedMinutes: 14
prerequisites: [nlp-01, nlp-04]
tags: [bpe, wordpiece, subword, special-tokens]
sources: [slp3, hf-nlp]
playground: bpe-tokenizer-explorer
isSupplementary: false
---

<!-- tier:quick -->
## Hiểu nhanh

**Subword Tokenization** là chiến lược tách từ lai giữa cấp từ và cấp ký tự: giữ nguyên từ phổ biến thành một token và chia từ hiếm hoặc từ mới thành những mảnh con có nghĩa (như `"coder"` tách thành `"code"` + `"r"`).

Kỹ thuật này xóa bỏ bùng nổ từ điển và lỗi `[UNK]` của tách cấp từ, đồng thời tránh kéo dài chuỗi gấp 4-5 lần làm tăng chi phí $O(T^2)$ của Self-Attention khi tách cấp ký tự, đặc biệt quan trọng khi xử lý dấu thanh tiếng Việt.

![Sơ đồ thuật toán BPE, WordPiece và đóng gói Special Tokens cho Transformer](/diagrams/nlp-09.svg)

**Quan sát hình:** **BPE** gộp dần cặp ký tự có tần suất cao nhất (`o + d -> od`, rồi `od + e -> ode`) kèm biên `</w>`; **WordPiece** chọn cặp có tỷ số liên kết cao nhất và dùng thuật toán tham lam MaxMatch với tiền tố `##`; sau cùng chuỗi được bọc `[CLS]`, `[SEP]`, `[PAD]` cùng `attention_mask` và `token_type_ids`.

**Công thức quan trọng nhất:** Điểm gộp của **WordPiece** chuẩn hóa tần suất đồng xuất hiện theo tích tần suất riêng lẻ:

$$\text{score}_{\text{WP}}(a, b) = \frac{\text{freq}(a, b)}{\text{freq}(a) \cdot \text{freq}(b)}$$

Nhờ chia mẫu số, WordPiece ưu tiên gộp những mảnh thực sự gắn bó với nhau thay vì cặp chứa ký tự quá phổ biến.

**Khi nào nên sử dụng:** Bắt buộc chuẩn hóa `NFC` trước khi tách subword tiếng Việt nếu dùng bảng ký tự, hoặc dùng Byte-level BPE (256 byte UTF-8) để không bao giờ gặp `[UNK]`.

| Chiến lược | Đơn vị token | Khả năng chống OOV | Độ dài chuỗi $T$ |
| --- | --- | --- | --- |
| **Word-level** | Từ hoàn chỉnh | Kém (nhiều `[UNK]`) | Ngắn nhất |
| **Char-level** | Từng ký tự | Tốt | Rất dài (tốn $O(T^2)$) |
| **BPE / Byte-BPE** | Mảnh gộp theo tần suất | Tốt (0 `[UNK]` với Byte-BPE) | Cân bằng |
| **WordPiece** | Mảnh theo điểm liên kết + MaxMatch | Tốt (chỉ `[UNK]` nếu ký tự lạ) | Cân bằng |

**Ví dụ đơn giản:** Trên tập test tiếng Việt, `Word-level` gặp `20.00%` OOV (`8/40`), trong khi `BPE-120` giảm OOV về `0.00%` với `fertility = 2.58` (`roundtrip_ok = True`). Chuỗi `"tiếng việt chuẩn hóa đồng nhất"` ở dạng `NFC` chỉ tách thành `9` token, còn dạng `NFD` bị xé vụn thành `30` token đầy `[UNK]`.

<!-- tier:core -->
## Đánh đổi giữa cấp từ, cấp ký tự và Subword

Kế thừa chuẩn hóa Unicode `NFC` và `[PAD]`/`[UNK]` từ `nlp-01` cùng bài toán kích thước từ điển với thưa dữ liệu từ `nlp-04`, bảng sau đối chiếu trực tiếp ba cấp độ tách token (chú ý trong phân tích dưới đây không lẫn thuật ngữ với tách từ ghép tiếng Việt):

| Tiêu chí so sánh | Cấp từ | Cấp ký tự | Subword BPE / WordPiece |
| --- | --- | --- | --- |
| Kích thước từ điển $\lvert V \rvert$ | Rất lớn, $100\text{K}$ đến $>500\text{K}$ | Rất nhỏ, vài chục đến vài trăm | Vừa phải, $30\text{K}$ đến $100\text{K}$ |
| Độ dài chuỗi token $T$ | Ngắn nhất | Rất dài (gấp 4 đến 5 lần) | Cân bằng (gần cấp từ với từ quen) |
| Tỷ lệ từ ngoài từ điển `[UNK]` | Cao trên từ hiếm, tên riêng, lỗi gõ | Gần bằng `0` (trừ ký tự lạ) | Rất thấp (`0%` với Byte-level BPE) |
| Khả năng giữ hình vị có nghĩa | Giữ trọn từ đã biết, mất hẳn OOV | Mất hoàn toàn đơn vị hình vị | Giữ trọn từ phổ biến, chia nhỏ từ hiếm |
| Phù hợp cho | Mô hình thống kê cổ điển (TF-IDF, MNB) | Tác vụ cấp ký tự rất hẹp | Mọi mô hình Transformer (BERT, GPT) |

Bạn có thể thử thao tác từng phép gộp trong phần **Mô phỏng gộp cặp Subword (BPE)** (`bpe-tokenizer-explorer`) ngay trong bài học.

## Cơ chế học và suy luận của BPE, WordPiece và Byte-level BPE

**1. Byte Pair Encoding (BPE):** Bắt đầu từ tập ký tự kèm dấu biên `</w>`, tại mỗi bước $t$, BPE đếm tần suất cặp kề nhau $(a, b)$ có nhân trọng số tần suất từ $f^{(i)}$ trong ngữ liệu và chọn cặp lớn nhất:

$$
\text{freq}_t(a, b) = \sum_{i=1}^{K} f^{(i)} \sum_{j=1}^{L_i - 1} \mathbb{I}\!\big(s^{(i)}_j = a \;\land\; s^{(i)}_{j+1} = b\big), \qquad (a^*_t, b^*_t) = \arg\max_{(a, b)} \; \text{freq}_t(a, b)
$$

Sau $M$ bước gộp, kích thước từ điển tăng tuyến tính $\lvert \mathcal{V}_M \rvert = \lvert \mathcal{V}_0 \rvert + M$. Khi suy luận, từ mới tách về ký tự kèm `</w>` và áp dụng các quy tắc theo **thứ hạng ưu tiên nhỏ nhất** (rank đã học), giúp giải mã khôi phục chính xác 100% văn bản gốc.

**2. WordPiece:** Thay `</w>` bằng tiền tố `##` gắn trước các mảnh không nằm đầu từ. Ở pha huấn luyện, WordPiece tối đa hóa tỷ số liên kết chuẩn hóa nhằm ưu tiên các cặp đi cùng nhau chặt chẽ:

$$
\text{score}_t(a, b) = \frac{\text{freq}_t(a, b)}{\text{freq}_t(a) \cdot \text{freq}_t(b)}, \qquad (a^*_t, b^*_t) = \arg\max_{(a, b)} \; \text{score}_t(a, b)
$$

Ở pha suy luận, WordPiece bỏ bảng quy tắc gộp và chỉ cần từ điển cuối để chạy thuật toán tham lam **MaxMatch** (khớp tiền tố dài nhất từ trái sang phải); nếu ngay cả ký tự đơn không có trong từ điển, cả từ chuyển thành `[UNK]`.

**3. Tiếng Việt `NFC` và Byte-level BPE:** Nếu đầu vào tiếng Việt bị trộn dạng phân rã `NFD`, mỗi chữ có dấu tách thành 3 code point làm vỡ regex `\w+` và phình chuỗi token hoặc sinh hàng loạt `[UNK]`. Ngoài ra, BPE cấp ký tự vẫn gặp `[UNK]` nếu xuất hiện ký tự dấu hiếm chưa thấy trong tập train (như `'ỹ'`, `'ẳ'`). Các mô hình như GPT-2 và RoBERTa dùng **Byte-level BPE** trên đúng `256` byte UTF-8 cơ sở, bảo đảm không bao giờ sinh `[UNK]` trên mọi ngôn ngữ.

**Ví dụ tính bằng tay:** Với ngữ liệu `{"code": 5, "coder": 4, "coding": 2, "mode": 3}` ($\lvert \mathcal{V}_0 \rvert = 10$):
- **BPE (4 bước):** Bước 1 đếm `('o', 'd') = 5 + 4 + 2 + 3 = 14`, thắng `('d', 'e') = 12` và `('c', 'o') = 11`, gộp thành `'od'`. Bước 2 gộp `('od', 'e') -> 'ode'` (`12`). Bước 3 gộp `('c', 'ode') -> 'code'` (`9`). Bước 4 gộp `('code', '</w>') -> 'code</w>'` (`5`). Khi tách `"coder"` cho `['code', 'r', '</w>']`; tách từ mới `"node"` cho `['n', 'ode', '</w>']` (không `[UNK]` vì `'n'` đã có từ `"coding"`).
- **WordPiece (cùng dữ liệu):** Tần suất đơn $\text{freq}(\text{'\#\#o'}) = \text{freq}(\text{'\#\#d'}) = 14$, còn $\text{freq}(\text{'\#\#i'}) = \text{freq}(\text{'\#\#n'}) = 2$. Điểm của `('##o', '##d')` chỉ là $\frac{14}{14 \times 14} \approx 0.0714$, còn `('##i', '##n')` đạt $\frac{2}{2 \times 2} = 0.5000$, nên WordPiece gộp `'##in'` và `'##ing'` ngay đầu. Khi tách `"node"`, do thiếu token đầu từ `'n'` (chỉ có `'##n'`), MaxMatch trả về `['[UNK]']`.

## Special Tokens và đóng gói tensor Transformer

Một bộ tách từ hiện đại đóng gói chuỗi đơn hoặc cặp câu $(A, B)$ độ dài $L_A, L_B$ về kích thước cố định $T$ bằng bốn token điều khiển chính (cùng `[MASK]` cho MLM):

| Token | Vai trò trong Transformer | `attention_mask` và `token_type_ids` |
| --- | --- | --- |
| `[PAD]` | Đệm các câu ngắn về cùng độ dài $T$ | `attention_mask = 0` để Self-Attention bỏ qua; `token_type_ids = 0` |
| `[UNK]` | Đại diện ký tự/từ ngoài từ điển | `attention_mask = 1`, vẫn tham gia tính toán |
| `[CLS]` | Đặt đầu chuỗi (`t = 0`), đại diện cả câu cho phân loại | `attention_mask = 1`; `token_type_ids = 0` |
| `[SEP]` | Ngăn cách hai đoạn $A$ và $B$ hoặc kết thúc câu | `attention_mask = 1`; sau $A$ mang `0`, sau $B$ mang `1` |

Chuỗi đóng gói cặp câu thỏa $L_A + L_B + 3 \le T$ có dạng `([CLS], a_1..a_{L_A}, [SEP], b_1..b_{L_B}, [SEP], [PAD]...)`, trong đó `attention_mask` bằng `1` trên $L_A + L_B + 3$ vị trí đầu và `0` trên $P$ vị trí đệm cuối, còn `token_type_ids` bằng `1` trên đoạn $[L_A + 2, L_A + L_B + 2]$ và `0` ở phần còn lại.

## Code mẫu: Thuật toán MaxMatch của WordPiece

Đoạn trích từ `examples/natural-language-processing/nlp-09.py` cài đặt hàm `tokenize_word_wordpiece` và phép tách chuỗi theo độ dài giảm dần:

```python
def tokenize_word_wordpiece(
    word: str,
    vocab_set: set[str],
    unk_token: str = "[UNK]",
) -> list[str]:
    tokens: list[str] = []
    start, n = 0, len(word)
    while start < n:
        end, matched = n, None
        while start < end:
            sub = word[start:end] if start == 0 else f"##{word[start:end]}"
            if sub in vocab_set:
                matched = sub
                break
            end -= 1
        if matched is None:
            return [unk_token]
        tokens.append(matched)
        start = end
    return tokens
```

- **Tiền tố `##` tại `start > 0`:** Phân biệt rành mạch mảnh đứng đầu từ với mảnh nối tiếp bên trong từ (nhờ đó tránh gộp nhầm ranh giới hình vị).
- **Trả về `[unk_token]` khi kẹt ký tự đầu:** Nếu ngay cả tiền tố 1 ký tự không nằm trong `vocab_set`, toàn bộ từ bị quy về `[UNK]` thay vì bỏ qua phần còn lại.
- **Thực nghiệm tiếng Việt từ `nlp-09.py` (`15` câu train, `4` câu test có `tokenization`, `transformers`, `subwording`):** Word-level ($\lvert V \rvert = 138$) gặp `20.00%` OOV (`8/40` từ), còn `BPE-20/60/120` và `WP-120` đều đạt `0.00%` OOV (ví dụ `BPE-120` có $\lvert V \rvert = 194$, `2.58` token/từ, `roundtrip_ok=True`). Trên `"tiếng việt chuẩn hóa đồng nhất"`, bản `NFC` (30 code point) chỉ cần `9` token BPE, còn bản `NFD` (41 code point) bị vỡ thành `30` token kèm nhiều `[UNK]`. Trên `"kỹ năng phẳng"`, Byte-level UTF-8 mã hóa nguyên vẹn 18 byte trong bảng 256 byte không mất thông tin.

## Quy trình thực hành, lựa chọn phương pháp và lỗi thường gặp

Quy trình tích hợp subword tokenizer chuẩn gồm năm bước: (1) chuẩn hóa `NFC` và xử lý khoảng trắng; (2) tiền tách từ theo khoảng trắng và dấu câu (hoặc tiền tố `Ġ`) để tránh gộp xuyên ranh giới từ; (3) học từ điển subword **chỉ trên tập train** cho tới ngưỡng $M$ hoặc $\lvert V \rvert$; (4) xếp các special tokens lên đầu bảng `token_to_id`; (5) đóng gói câu đơn hoặc cặp câu thành `input_ids`, `attention_mask` và `token_type_ids`.

| Phương pháp | Phù hợp cho | Ưu điểm và giới hạn |
| --- | --- | --- |
| Cấp từ (`nlp-01`) | Mô hình thống kê miền hẹp | Dễ diễn giải nhưng dễ phình $\lvert V \rvert$ và gặp `[UNK]` |
| BPE cấp ký tự | Ngữ liệu sạch chuẩn `NFC` | Kiểm soát $\lvert V \rvert$; vẫn gặp `[UNK]` nếu thiếu ký tự |
| Byte-level BPE | Đa ngôn ngữ, code, mạng xã hội | Không sinh `[UNK]` nhờ nền `256` byte UTF-8 |
| WordPiece (BERT) | Phân loại, NER, hỏi đáp | Giữ hình vị gọn; cần đủ ký tự đầu từ |

Năm lỗi cần tránh: quên chuẩn hóa `NFC` cho tiếng Việt; áp dụng quy tắc BPE sai `rank`; gán nhãn NER lên mọi subword thay vì đặt `-100` cho subword nối tiếp (`##...`); quên `attention_mask`; và dùng nhầm tokenizer của mô hình khác.

## Kiến thức cần nhớ

- **Subword tokenization** cân bằng giữa kích thước từ điển gọn, tỷ lệ `[UNK]` gần `0` và độ dài chuỗi hợp lý hơn hẳn tách cấp từ hoặc cấp ký tự.
- **BPE** học quy tắc gộp theo tần suất thô lớn nhất và suy luận theo đúng thứ tự `rank` với dấu biên `</w>` (hoặc 256 byte UTF-8 ở Byte-level BPE).
- **WordPiece** chuẩn hóa điểm gộp theo $\text{freq}(AB) / (\text{freq}(A)\text{freq}(B))$, gắn `##` cho mảnh nối tiếp và suy luận bằng **MaxMatch**.
- Chuẩn hóa **Unicode NFC** là bắt buộc với tiếng Việt để tránh vỡ dấu tổ hợp, còn `[PAD]`, `[UNK]`, `[CLS]`, `[SEP]` đi kèm `attention_mask` và `token_type_ids` chuẩn hóa đầu vào cho Transformer (`nlp-10`).

<!-- tier:deep -->
## Đào sâu: Tiêu chuẩn thông tin tương hỗ của WordPiece, Byte-level BPE và căn chỉnh nhãn NER

Sự khác biệt giữa tiêu chuẩn gộp của BPE và WordPiece bắt nguồn từ mục tiêu tối ưu xác suất của mô hình ngôn ngữ Unigram trên ngữ liệu. Khi xét giả thuyết gộp hai mảnh $A$ và $B$ thành một token mới $AB$, độ tăng hàm hợp lý log $\Delta \mathcal{L}$ tỷ lệ với đại lượng:

$$
\Delta \mathcal{L} \propto \text{freq}(AB) \ln \frac{\text{freq}(AB)}{\text{freq}(A) \cdot \text{freq}(B)} = \text{freq}(AB) \cdot \text{PMI}(A, B) + \text{const}
$$

Trong thực hành, thuật toán WordPiece của Google xấp xỉ tiêu chuẩn tối ưu hóa này bằng tỷ số $\frac{\text{freq}(AB)}{\text{freq}(A) \cdot \text{freq}(B)}$. Nhờ chia cho tích tần suất đơn lẻ ở mẫu số, WordPiece tránh được việc ghép hai ký tự chỉ tình cờ xuất hiện nhiều và ưu tiên các cặp có mức gắn kết cao (như `'##in'` và `'##ing'`).

Ở góc độ phủ từ vựng, **Byte-level BPE** coi mỗi chuỗi là mảng byte UTF-8 thay vì code point Unicode. Với chữ tiếng Việt như `'ế'` (`U+1EBF`), mã UTF-8 gồm 3 byte `0xE1 0xBA 0xBF` đều nằm gọn trong bảng 256 byte nền tảng. Dù từ điển gốc luôn cố định 256 ký hiệu (cộng special tokens) và miễn nhiễm hoàn toàn với `[UNK]`, một âm tiết tiếng Việt hiếm có thể bị tách thành 2 đến 3 mảnh byte nếu chưa xuất hiện đủ nhiều trong tập train để được gộp lại thành một ký tự hoàn chỉnh.

Cuối cùng, khi đưa văn bản đã tách subword vào bài toán gán nhãn chuỗi như NER (`nlp-06`), một từ gốc (ví dụ `"Hà_Nội"`) có thể vỡ thành `["Hà", "##_", "##N", "##ội"]`. Để không làm sai lệch hàm mất mát và tính Span-level F1, quy ước chuẩn là chỉ gán nhãn BIO thật (`B-LOC`) cho **subword đầu tiên** của từ, còn toàn bộ subword nối tiếp phía sau nhận nhãn `-100` (`ignore_index`) trong lúc huấn luyện và bị bỏ qua khi giải mã span.

## Tài liệu tham khảo

- Giáo trình *Speech and Language Processing* (nguồn `slp3`, Daniel Jurafsky và James H. Martin, bản nháp web ấn bản thứ 3), Chương 2 (*Regular Expressions, Tokenization, Edit Distance*, mục *Byte-Pair Encoding*) tại https://web.stanford.edu/~jurafsky/slp3/.
- Khóa học *Hugging Face NLP Course* (nguồn `hf-nlp`), Chương 6 (*The Tokenizers library*: *Byte-Pair Encoding tokenization* và *WordPiece tokenization*) tại https://huggingface.co/learn/nlp-course/.
