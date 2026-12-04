---
id: nlp-06
slug: sequence-labeling
course: natural-language-processing
order: 6
title: "Gán nhãn chuỗi: POS Tagging và NER"
englishTitle: Sequence Labeling
difficulty: intermediate
estimatedMinutes: 13
prerequisites: [nlp-01, dl-16]
tags: [pos, ner, bio-tagging]
sources: [slp3]
playground: null
isSupplementary: false
---

<!-- tier:quick -->
## Hiểu nhanh

**Gán nhãn chuỗi (Sequence Labeling)** là bài toán gán nhãn 1-đối-1 cho từng token trong câu, tiêu biểu là **gán nhãn từ loại (POS Tagging)** và **nhận diện thực thể có tên (NER)** theo lược đồ **BIO**.

Bài toán này giúp trích xuất thông tin có cấu trúc từ văn bản tiếng Việt, nơi thực thể thường kéo dài nhiều token (như `"FPT Software"`, `"Đại_học Bách_khoa Hà_Nội"`) và từ đồng âm phụ thuộc mạnh vào ngữ cảnh đứng sau (như `"bàn"` trong `"bàn gỗ"` khác với `"bàn kế_hoạch"`, hay `"Nam"` trong `"Nam Bộ"` khác với `"Nam hôm_qua"`).

![Sơ đồ gán nhãn chuỗi BIO bằng BiRNN và đánh giá mức thực thể Span F1](/diagrams/nlp-06.svg)

**Quan sát hình:** **BiRNN** chạy đồng thời nhánh xuôi (trái sang phải) và nhánh ngược (phải sang trái), ghép hai trạng thái ẩn tại mỗi bước để chiếu ra nhãn `B-TYPE` (bắt đầu), `I-TYPE` (bên trong) và `O` (ngoài thực thể), sau đó chấm điểm ở mức trọn cụm thực thể (**Span-level F1**).

**Công thức quan trọng nhất:** Trạng thái hai chiều tại token $t$ và thước đo chuẩn cho NER là:

$$h_t = [\overrightarrow{h}_t \,;\, \overleftarrow{h}_t] \in \mathbb{R}^{2d_h}, \qquad F_1^{\text{span}} = \frac{2 \cdot \text{Precision}_{\text{span}} \cdot \text{Recall}_{\text{span}}}{\text{Precision}_{\text{span}} + \text{Recall}_{\text{span}}}$$

Ghép $[\overrightarrow{h}_t; \overleftarrow{h}_t]$ cho phép mô hình nhìn cả tương lai bên phải, còn Span-level F1 chỉ tính đúng khi cả ranh giới đầu, cuối và loại thực thể đều khớp hoàn toàn.

**Khi nào nên sử dụng:** Chọn BiRNN/BiLSTM (kèm mặt nạ `ignore_index=-100` bỏ qua padding) khi cần mô hình gán nhãn chuỗi gọn trên CPU; tuyệt đối không dùng Token Accuracy để đánh giá NER vì nhãn `O` chiếm đa số dễ gây ảo giác điểm cao, và nâng cấp lên Pretrained Encoder (`nlp-10`) nếu cần nhận diện thực thể đa dạng trên tập nhãn nhỏ.

**Ví dụ đơn giản:** Với câu `['Minh', 'làm_việc', 'tại', 'FPT', 'Software', 'ở', 'Hà_Nội']`, nếu dự đoán nhầm `Software` thành `O` và `Hà_Nội` thành `B-ORG`, Token Accuracy vẫn đạt `5/7 = 0.7143`, nhưng **Span-level F1** tụt xuống `0.3333` (`TP = 1, FP = 2, FN = 2`). Trên tập NER tiếng Việt, `BiRNN` đạt `span_F1 = 1.0000` (`0` lỗi chuyển nhãn BIO) so với `0.6300` của `UniRNN` (`65` lỗi BIO bất hợp lệ).

<!-- tier:core -->
## Lược đồ BIO và kiến trúc BiRNN hai chiều

Kế thừa bước tách từ ghép tiếng Việt giữ nguyên cụm như `làm_việc`, `Hà_Nội` ở `nlp-01` và cơ chế mạng hồi quy trên chuỗi `(N, T, d_in)` ở `dl-16`, gán nhãn chuỗi khai thác đầu ra tại **mọi bước thời gian** thay vì chỉ lấy trạng thái ẩn cuối cùng.

**1. Lược đồ gán nhãn BIO:** Khi có $K$ loại thực thể (ví dụ `PER`, `ORG`, `LOC`), tổng số lớp đầu ra là $C = 2K + 1$ gồm $K$ nhãn `B-TYPE`, $K$ nhãn `I-TYPE` và `O`. Nhờ tách rành mạch hai tiền tố `B-` và `I-`, lược đồ phân biệt được một thực thể gồm 2 token (`B-PER I-PER` cho `"Minh An"`) với hai thực thể cùng loại đứng sát nhau (`B-PER B-PER`). Quy tắc chuyển tiếp cấu trúc bắt buộc là nhãn `I-TYPE` chỉ được đứng sau `B-TYPE` hoặc `I-TYPE` của **cùng loại `TYPE`**; mọi chuyển tiếp như `O -> I-ORG` hay `B-PER -> I-LOC` đều bất hợp lệ.

**2. Mạng BiRNN hai chiều và quy ước tensor PyTorch:** Với RNN đơn hướng đọc từ trái sang phải (`dl-16`), tại bước $t$ ứng với từ `"bàn"` trong `"Minh cần bàn..."` hay `"Nam"` trong `"Minh nhắc đến Nam..."`, mạng chưa thấy phần ngữ cảnh phía sau nên không thể khử nhập nhằng. BiRNN khắc phục bằng cách chạy song song nhánh xuôi (tạo $\overrightarrow{h}_t \in \mathbb{R}^{d_h}$) và nhánh ngược (tạo $\overleftarrow{h}_t \in \mathbb{R}^{d_h}$), sau đó ghép nối tại mọi bước thời gian và chiếu qua lớp tuyến tính cho $C$ nhãn:

$$
h_t = [\overrightarrow{h}_t \,;\, \overleftarrow{h}_t] \in \mathbb{R}^{2d_h}, \qquad z_t = h_t W_o + b_o \in \mathbb{R}^{C}, \qquad \hat{p}_{t, c} = \frac{\exp(z_{t, c})}{\sum_{k=1}^{C} \exp(z_{t, k})}
$$

Khi đóng gói batch các câu có độ dài khác nhau (`batch_first=True`), quy ước kích thước tensor và mặt nạ mất mát như sau:

| Thành phần | Kích thước tensor | Kiểu dữ liệu và ý nghĩa |
| --- | --- | --- |
| `input_ids` | `(N, T)` | `int64`, chỉ số từ vựng, vị trí đệm nhận `pad_id = 0` |
| `embeddings` | `(N, T, d_e)` | `float32`, đầu ra từ `nn.Embedding(V, d_e, padding_idx=0)` |
| `birnn_out` | `(N, T, 2 * d_h)` | `float32`, ghép $[\overrightarrow{h}_t; \overleftarrow{h}_t]$ tại mọi bước $t$ |
| `logits` | `(N, T, C)` | `float32`, điểm thô cho $C$ nhãn trước Softmax |
| `targets` | `(N, T)` | `int64`, nhãn lớp trong $[0, C-1]$ với token thật và `-100` tại `[PAD]` |

Khi dùng `nn.CrossEntropyLoss(ignore_index=-100)`, mặt nạ $m_{n, t} \in \{0, 1\}$ (`1` với token thật, `0` với `[PAD]`) tự động loại bỏ hoàn toàn phần đệm khỏi cả tử số lẫn mẫu số:

$$
L_{\text{seq}} = -\frac{1}{\sum_{n=1}^{N} \sum_{t=1}^{T} m_{n, t}} \sum_{n=1}^{N} \sum_{t=1}^{T} m_{n, t} \sum_{c=1}^{C} \mathbb{I}(y_{n, t} = c) \log \hat{p}_{n, t, c}
$$

## Đánh giá Span-level F1 thay vì Token Accuracy

Trong văn bản tự nhiên, nhãn `O` thường chiếm 80% đến 90% tổng số token. Do đó **Token Accuracy** dễ gây ngộ nhận: đoán toàn bộ là `O` vẫn đạt hơn 85%, hoặc cắt cụt tên thực thể `"Nam Á Bank"` (`B-ORG I-ORG I-ORG`) thành `B-ORG I-ORG O` vẫn được chấm đúng 2/3 token dù hỏng toàn bộ thực thể.

Chuẩn đánh giá bắt buộc cho NER là **Span-level Exact Match**: giải mã chuỗi nhãn BIO từng câu thành tập bộ bốn `(sent_idx, start, end, type)`, đối chiếu tập chuẩn $\mathcal{G}$ với tập dự đoán $\mathcal{P}$ để tính $\text{TP} = \lvert \mathcal{P} \cap \mathcal{G} \rvert$, $\text{FP} = \lvert \mathcal{P} \setminus \mathcal{G} \rvert$, $\text{FN} = \lvert \mathcal{G} \setminus \mathcal{P} \rvert$:

$$
\text{Precision}_{\text{span}} = \frac{\text{TP}}{\text{TP} + \text{FP}}, \qquad \text{Recall}_{\text{span}} = \frac{\text{TP}}{\text{TP} + \text{FN}}, \qquad F_{1,\text{span}} = \frac{2 \cdot \text{Precision}_{\text{span}} \cdot \text{Recall}_{\text{span}}}{\text{Precision}_{\text{span}} + \text{Recall}_{\text{span}}}
$$

**Ví dụ tính bằng tay:** Xét câu `["Minh", "làm_việc", "tại", "FPT", "Software", "ở", "Hà_Nội"]` (chỉ số $t = 0 \dots 6$). Chuẩn BIO là `["B-PER", "O", "O", "B-ORG", "I-ORG", "O", "B-LOC"]`, còn dự đoán giả định là `["B-PER", "O", "O", "B-ORG", "O", "O", "B-ORG"]` (cắt cụt `Software` tại $t = 4$ và nhầm `Hà_Nội` sang `B-ORG` tại $t = 6$).
- **Token Accuracy:** Khớp `5/7` vị trí (`0, 1, 2, 3, 5`), nên đạt $\frac{5}{7} \approx 0.7143$ (`71.43%`).
- **Span-level Exact Match:** Tập chuẩn $\mathcal{G} = \{(0, 0, \text{PER}), (3, 4, \text{ORG}), (6, 6, \text{LOC})\}$ ($\lvert \mathcal{G} \rvert = 3$), tập dự đoán $\mathcal{P} = \{(0, 0, \text{PER}), (3, 3, \text{ORG}), (6, 6, \text{ORG})\}$ ($\lvert \mathcal{P} \rvert = 3$). Giao $\mathcal{P} \cap \mathcal{G} = \{(0, 0, \text{PER})\}$ cho `TP = 1`, còn 2 thực thể kia lệch ranh giới hoặc sai loại nên đồng thời tạo `FP = 2` và `FN = 2`. Suy ra $\text{Precision}_{\text{span}} = \text{Recall}_{\text{span}} = F_{1,\text{span}} = \frac{1}{3} \approx 0.3333$ (`33.33%`), thấp hơn rất nhiều so với `71.43%` Token Accuracy.
- **Masked Cross-Entropy:** Với 1 token thật (`FPT`, nhãn `1`, $m_0 = 1$, logits `[0.0, 2.0, 0.0]`) và 1 `[PAD]` (nhãn `-100`, $m_1 = 0$, logits `[5.0, 0.0, 0.0]`), ta có $\hat{p}_{0,1} = \frac{e^2}{1 + e^2 + 1} = \frac{7.3891}{9.3891} \approx 0.7870$. Mất mát tại `[PAD]` bị triệt tiêu hoàn toàn bởi $m_1 = 0$ và không nằm trong mẫu số, cho $L_{\text{seq}} = -\ln(0.7870) \approx 0.2395$.

## Code mẫu: Mô hình BiRNN với `pack_padded_sequence`

Đoạn trích từ `examples/natural-language-processing/nlp-06.py` cài đặt lớp `SequenceLabeler` xử lý chuỗi có đệm padding bằng `pack_padded_sequence` và `pad_packed_sequence`:

```python
class SequenceLabeler(nn.Module):
    def __init__(self, vocab_size: int, num_tags: int, emb_dim: int = 24, hidden_dim: int = 32, mode: str = "bi_rnn") -> None:
        super().__init__()
        self.pad_id = 0
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        if mode == "token_only":
            self.rnn, feat_dim = None, emb_dim
        else:
            bidir = mode == "bi_rnn"
            self.rnn = nn.RNN(emb_dim, hidden_dim, batch_first=True, bidirectional=bidir)
            feat_dim = (2 if bidir else 1) * hidden_dim
        self.classifier = nn.Linear(feat_dim, num_tags)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        emb = self.embedding(input_ids)
        if self.rnn is None:
            return self.classifier(emb)
        lengths = (input_ids != self.pad_id).sum(dim=1).clamp(min=1).cpu()
        packed = pack_padded_sequence(emb, lengths, batch_first=True, enforce_sorted=False)
        packed_out, _ = self.rnn(packed)
        feats, _ = pad_packed_sequence(packed_out, batch_first=True, total_length=input_ids.size(1))
        return self.classifier(feats)  # (N, T, num_tags)
```

- **Đóng gói chuỗi đệm (`pack_padded_sequence`):** Ngăn nhánh ngược của BiRNN đọc qua các vị trí `[PAD]` ở cuối câu ngắn làm nhiễm trạng thái ẩn $\overleftarrow{h}_t$, còn `total_length=input_ids.size(1)` đảm bảo đầu ra khớp kích thước `targets` khi tính loss.
- **Thực nghiệm POS khử nhập nhằng (`240` train / `80` val):** `token_only` và `uni_rnn` chỉ đạt lần lượt `0.4500 (36/80)` và `0.3875 (31/80)` trên nhóm từ đa nghĩa (`bàn`, `đá`, `câu`, `sáng`) do chưa nhìn được từ bên phải, trong khi `bi_rnn` đạt `1.0000 (80/80)`.
- **Thực nghiệm NER BIO (`360` train / `120` val):** `token_only` đạt `token_acc = 0.8833` nhưng `span_F1` chỉ là `0.5904` kèm `74` lỗi chuyển nhãn BIO bất hợp lệ; `uni_rnn` đạt `token_acc = 0.9118`, `span_F1 = 0.6300` với `65` lỗi BIO; chỉ `bi_rnn` đạt `span_F1 = 1.0000` và `0` lỗi chuyển nhãn.

## Quy trình triển khai, lựa chọn phương pháp và lỗi thường gặp

Quy trình dựng bộ gán nhãn chuỗi chuẩn gồm năm bước: (1) chuẩn hóa NFC và tách từ nhất quán giữ nguyên ranh giới token; (2) chuyển `(start, end, type)` sang chuỗi BIO, lập `word2id` (`[PAD]=0, [UNK]=1`) và `tag2id`; (3) đóng gói batch gán `pad_id = 0` cho đầu vào và `-100` cho nhãn padding; (4) huấn luyện `SequenceLabeler` kèm `clip_grad_norm_` để ổn định BPTT; (5) cắt phần padding theo `seq_len` thực khi đánh giá, đếm số chuyển nhãn BIO bất hợp lệ và chấm **Span-level F1**.

| Phương pháp | Phù hợp cho | Lưu ý triển khai |
| --- | --- | --- |
| Regex / Từ điển | Số điện thoại, email, mã đơn hàng cố định | Chính xác 100% mẫu định sẵn, không khử được đa nghĩa |
| BiRNN / BiLSTM (+ CRF) | Gán nhãn dữ liệu vừa, suy luận nhẹ CPU | Học tốt ngữ cảnh hai chiều; không có CRF vẫn có thể lỗi chuyển `I-` |
| Transformer Encoder (`nlp-10`) | Dữ liệu phức tạp, nhiều từ OOV | Self-Attention toàn câu mạnh hơn BiRNN nhưng tốn tài nguyên hơn |

Năm lỗi thường gặp cần tránh: đo NER bằng Token Accuracy; quên `ignore_index=-100` (hoặc gán nhãn padding bằng `0` trùng nhãn `O`); dùng RNN đơn hướng khi manh mối nằm ở phía sau; giải mã `argmax` độc lập mà không kiểm tra chuyển tiếp BIO bất hợp lệ; và làm lệch căn chỉnh nhãn khi đổi bộ tách từ sang subword (`nlp-09`).

## Kiến thức cần nhớ

- Gán nhãn chuỗi (POS, NER) dự đoán một nhãn cho mỗi token và cần ngữ cảnh hai phía qua **BiRNN** ($[\overrightarrow{h}_t; \overleftarrow{h}_t] \in \mathbb{R}^{2d_h}$).
- Lược đồ **BIO** mã hóa ranh giới thực thể nhiều token bằng `B-TYPE`, `I-TYPE`, `O` (tổng $2K + 1$ lớp cho $K$ loại thực thể).
- Đóng gói chuỗi với `pack_padded_sequence` ở đầu vào và gán `-100` tại `[PAD]` kết hợp `nn.CrossEntropyLoss(ignore_index=-100)` để tránh nhiễu padding.
- Bắt buộc đánh giá NER bằng **Span-level Exact Match (Precision, Recall, F1)** thay vì Token Accuracy bị chi phối bởi lớp đa số `O`.

<!-- tier:deep -->
## Đào sâu: Ràng buộc chuyển tiếp BIO và giải mã toàn cục BiLSTM-CRF

Trong mô hình BiRNN + Softmax độc lập từng bước, xác suất của chuỗi nhãn $y_{1:T}$ bị phân rã thành tích các phân phối rời rạc tại từng vị trí:

$$
P(y_{1:T} \mid x_{1:T}) = \prod_{t=1}^{T} P(y_t \mid h_t)
$$

Vì quyết định tại bước $t$ không biết trực tiếp nhãn vừa chọn ở bước $t - 1$, ở những câu nhập nhằng hoặc thiếu dữ liệu, phép lấy `argmax` độc lập hoàn toàn có thể sinh ra các chuỗi bất hợp lệ về mặt ngữ pháp BIO như `O -> I-ORG` hoặc `B-PER -> I-LOC`. Một cách sửa tạm là hậu xử lý bằng quy tắc (ví dụ ép `I-X` đứng sau `O` thành `B-X`), nhưng cách làm này không tối ưu hóa xác suất trên toàn câu.

Giải pháp chuẩn mực trong hệ thống NER chuỗi là đặt thêm một tầng **Conditional Random Field (CRF)** tuyến tính lên trên đầu ra $z_t \in \mathbb{R}^C$ (điểm phát xạ, *emission score*) của BiRNN/BiLSTM. Lớp CRF bổ sung một ma trận tham số học được $T \in \mathbb{R}^{C \times C}$ ghi nhận điểm chuyển tiếp $T_{y_{t-1}, y_t}$ giữa hai nhãn liên tiếp. Tổng điểm của cả chuỗi nhãn $y_{1:T}$ trở thành:

$$
\text{score}(x, y) = \sum_{t=1}^{T} z_{t, y_t} + \sum_{t=1}^{T} T_{y_{t-1}, y_t}
$$

Trong quá trình huấn luyện, các chuyển tiếp bất hợp lệ như `O -> I-ORG` tự động học được trọng số $T_{i, j} \ll 0$ (hoặc bị gán thẳng $-\infty$). Khi suy luận, thay vì `argmax` từng bước, **thuật toán Viterbi** dùng quy hoạch động tìm chuỗi nhãn hợp lệ có tổng điểm $\text{score}(x, y)$ lớn nhất toàn cục chỉ trong độ phức tạp $O(T \cdot C^2)$, triệt tiêu hoàn toàn lỗi ranh giới BIO bất hợp lệ.

## Tài liệu tham khảo

- Giáo trình *Speech and Language Processing* (nguồn `slp3`, Daniel Jurafsky và James H. Martin, bản nháp web ấn bản thứ 3), Chương về *Sequence Labeling for Parts of Speech and Named Entities* tại https://web.stanford.edu/~jurafsky/slp3/.
