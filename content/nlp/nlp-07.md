---
id: nlp-07
slug: sequence-to-sequence
course: nlp
order: 11
title: "Chuyên sâu: Seq2Seq Encoder-Decoder RNN"
englishTitle: "Optional Deep Dive: Classical Seq2Seq"
difficulty: intermediate
estimatedMinutes: 13
prerequisites:
  - dl-17
tags:
  - seq2seq
  - teacher-forcing
  - beam-search
sources:
  - slp3
  - d2l
libraries:
  - torch
objectives:
  - Hiểu cơ chế nút thắt context vector cố định, Teacher Forcing và Beam Search.
playground: null
isSupplementary: true
---

<!-- tier:quick -->

## Bài toán thực tế

**Sequence-to-Sequence (Seq2Seq)** là kiến trúc gồm hai mạng hồi quy phối hợp (**Encoder** và **Decoder**) dùng để ánh xạ một chuỗi đầu vào sang chuỗi đầu ra có độ dài và trật tự từ khác nhau.

Kiến trúc này giải quyết các bài toán sinh chuỗi như dịch máy Việt-Anh (nơi cụm 2 token `"cô_giáo chăm_chỉ"` đổi trật tự thành 3 token `"the diligent teacher"`), tóm tắt văn bản hoặc sửa lỗi chính tả mà gán nhãn 1-đối-1 không thực hiện được.

## Lý thuyết đủ dùng

![Kiến trúc Sequence-to-Sequence Encoder-Decoder, nút thắt vector ngữ cảnh và Teacher Forcing](/diagrams/nlp-07.svg)

**Quan sát hình:** Encoder GRU dùng `pack_padded_sequence` bỏ qua `<pad>` để nén cả câu nguồn thành một **vector ngữ cảnh** cố định $c = h_T$. Decoder GRU khởi tạo từ `<bos>` và ghép $c$ ở mỗi bước để sinh tuần tự tới `<eos>`; lúc train nhận nhãn thật $y_{t-1}$ (**Teacher Forcing**), còn lúc suy luận tự đưa lại $\hat{y}_{t-1}$.

Xác suất sinh chuỗi đích dài $T_y$ có điều kiện trên vector ngữ cảnh duy nhất $c$ là:

$$
P(y_1, \dots, y_{T_y} \mid x_1, \dots, x_{T_x}) = \prod_{t=1}^{T_y} P(y_t \mid y_{<t}, c)
$$

Ép toàn bộ câu nguồn đi qua một vector $c$ kích thước cố định tạo nên **nút thắt cổ chai thông tin**, khiến mô hình dễ quên đầu câu khi chuỗi dài.

**Khi nào nên dùng và không nên dùng:**

| Tình huống | Nên dùng Seq2Seq RNN khi | Không nên dùng khi |
| --- | --- | --- |
| Sinh chuỗi ngắn / hiểu nền tảng Encoder-Decoder | Chuỗi ngắn (< 8 token), bài tập nắm vững `pack_padded_sequence`, `ignore_index=PAD_ID`, Teacher Forcing và Beam Search | Câu dài hoặc đảo trật tự nhiều (cần chuyển sang Cross-Attention ở `nlp-08` hoặc Transformer ở `nlp-10`) |
| Ánh xạ 1-đối-1 cùng độ dài | Không dùng Seq2Seq cho gán nhãn từng từ vì gây dư thừa Exposure Bias | Tác vụ NER hoặc POS tagging (dùng BiLSTM ở `nlp-06`) |

## Thư viện sử dụng

| Thư viện | Công dụng trong bài toán | API chính | Input / Output | Tham số & lỗi phổ biến | Thay thế khi cần |
| --- | --- | --- | --- | --- | --- |
| `torch` (`nn.GRU`, `pack_padded_sequence`) | Xây dựng Encoder/Decoder GRU và tránh cập nhật trạng thái ẩn trên `<pad>` | `pack_padded_sequence`, `pad_packed_sequence`, `nn.CrossEntropyLoss(ignore_index=0)` | Input: `src_ids`, `src_lens`, `tgt_in`; Output: logits `(N, T_y, V_tgt)` | Quên `enforce_sorted=False` hoặc quên `ignore_index=0` làm lệch loss và hidden state | `nn.Transformer` (`nlp-10`) |
| `numpy` | Kiểm chứng ví dụ tính tay Masked Cross-Entropy và cài Beam Search chuẩn hóa độ dài | `np.log`, `np.exp`, `np.argsort` | Input: mảng logits `(N, T_y, V)`; Output: chuỗi dịch và BLEU-4 | Quên trừ `max` trước khi `exp` gây overflow hoặc thiên vị câu ngắn trong Beam Search ($\alpha = 0$) | Thư viện `sacrebleu` đánh giá BLEU chuẩn |

## Workflow thực tế

1. **Khóa 4 token đặc biệt cố định**: `<pad>=0`, `<bos>=1`, `<eos>=2`, `<unk>=3` cho cả từ điển nguồn và từ điển đích.
2. **Dịch pha `tgt_in` và `tgt_out`**: `tgt_in = [<bos>] + y` và `tgt_out = y + [<eos>]` để khớp từng bước dự đoán.
3. **Chặn `<pad>` ở cả hai đầu**: Encoder dùng `pack_padded_sequence` theo `src_lens`; Decoder dùng `CrossEntropyLoss(ignore_index=PAD_ID)`.
4. **Huấn luyện Teacher Forcing (có thể kèm Scheduled Sampling)**: ổn định hội tụ nhanh, kèm `clip_grad_norm_` chống bùng nổ gradient.
5. **Đánh giá suy luận tự hồi quy (Greedy / Beam Search)**: tuyệt đối không dùng Teacher-Forcing Accuracy để kết luận chất lượng dịch máy thật.

## Tổng kết nhanh

- **Seq2Seq (Encoder-Decoder)** ánh xạ hai chuỗi khác độ dài qua vector ngữ cảnh cố định $c \in \mathbb{R}^{d_h}$ và 4 token đặc biệt (`<pad>`, `<bos>`, `<eos>`, `<unk>`).
- **Padding Mask** bắt buộc ở cả Encoder (`pack_padded_sequence` giúp sai lệch hidden bằng `0.00e+00`) lẫn Decoder (`ignore_index=PAD_ID`).
- **Teacher Forcing** giúp hội tụ nhanh nhưng sinh ra **Exposure Bias** lúc tự hồi quy (`TF_tok_acc = 0.8821` tụt xuống `Free_tok_acc = 0.7988`).
- Nút thắt vector $c$ cố định khiến `Exact Match` rớt từ `1.0000` (câu ngắn) xuống `0.0000` trên câu dài 13 token dù đã chạy Beam Search `B = 3`.

<!-- tier:practice -->

## Kiến trúc Encoder-Decoder, bốn token đặc biệt và Padding Mask

Kết hợp bảng tra cứu `nn.Embedding(..., padding_idx=0)` từ `nlp-05` và tế bào hồi quy có cổng GRU từ `dl-17`, mô hình Seq2Seq phân rã xác suất có điều kiện của chuỗi đích $y = (y_1, \dots, y_{T_y})$ (kết thúc bởi `<eos>`) khi biết chuỗi nguồn $x = (x_1, \dots, x_{T_x})$:

$$
P(y_1, \dots, y_{T_y} \mid x_1, \dots, x_{T_x}) = \prod_{t=1}^{T_y} P(y_t \mid y_1, \dots, y_{t-1}, c)
$$

Bộ từ điển luôn cố định 4 token đặc biệt: `<pad>` (`0`) đệm cuối chuỗi ngắn; `<bos>` (`1`) đặt đầu `tgt_in` kích hoạt giải mã; `<eos>` (`2`) đặt cuối `tgt_out` báo dừng; `<unk>` (`3`) đại diện từ mới. Tại mỗi bước giải mã $t$, embedding đầu vào $e(u_t) \in \mathbb{R}^{d_e}$ được ghép với vector ngữ cảnh $c \in \mathbb{R}^{d_h}$ để cập nhật GRU và chiếu ra từ điển đích $V_{\text{tgt}}$:

$$
\tilde{u}_t = [e(u_t) \,;\, c] \in \mathbb{R}^{d_e + d_h}, \qquad s_t = \text{GRU}_{\text{dec}}(\tilde{u}_t, s_{t-1}), \qquad \hat{p}_t = \text{softmax}(s_t W_o + b_o)
$$

| Thành phần | Kích thước tensor (`batch_first=True`) | Ý nghĩa và ghi chú |
| --- | --- | --- |
| `src_ids` / `src_lens` | `(N, T_x)` / `(N,)` | Chỉ số nguồn đệm `PAD_ID = 0` và độ dài thực của từng câu |
| `context` ($c$) | `(N, d_h)` | Trạng thái ẩn hợp lệ cuối cùng của Encoder |
| `tgt_in` / `tgt_out` | `(N, T_y)` | `tgt_in` mở đầu `<bos>`, `tgt_out` dịch trái 1 bước kết thúc `<eos>` |
| `logits` | `(N, T_y, V_tgt)` | Điểm thô trước Softmax dùng cho `CrossEntropyLoss(ignore_index=0)` |

Xử lý `<pad>` bắt buộc phải chặn ở cả hai đầu: phía Encoder dùng `pack_padded_sequence` theo độ dài thực `src_lens` để GRU dừng tại token thật cuối cùng; phía Decoder dùng `CrossEntropyLoss(ignore_index=PAD_ID)` tương ứng mặt nạ $m_{n, t} = \mathbb{I}(y_{n, t} \neq \text{<pad>})$:

$$
L_{\text{seq2seq}} = -\frac{1}{\sum_{n=1}^{N} \sum_{t=1}^{T_y} m_{n, t}} \sum_{n=1}^{N} \sum_{t=1}^{T_y} m_{n, t} \log \hat{p}_{n, t}(y_{n, t})
$$

**Ví dụ tính bằng tay:** Xét mini-batch $N = 2, T_y = 3$ trên 4 lớp `{0: <pad>, 1: <bos>, 2: <eos>, 3: cat}`. Mẫu `0` có câu chuẩn `["cat"]` nên `tgt_out[0] = [3, 2, 0]` (`m_0 = [1, 1, 0]`); mẫu `1` có `["cat", "cat"]` nên `tgt_out[1] = [3, 3, 2]` (`m_1 = [1, 1, 1]`). Giả sử logits tại các vị trí hợp lệ cho:
- Ba vị trí dạng $[0, 0, 0, 2.0]$ (nhãn đích `3`): $\hat{p} = \frac{e^{2.0}}{3 + e^{2.0}} = \frac{7.389056}{10.389056} \approx 0.711235 \implies -\log \hat{p} \approx 0.340753$.
- Vị trí $(0, 1)$ có $[0, 0, 1.5, 0]$ (nhãn `2`): $\hat{p} = \frac{e^{1.5}}{3 + e^{1.5}} \approx 0.599021 \implies -\log \hat{p} \approx 0.512459$.
- Vị trí $(1, 0)$ có $[0, 0, 0, 1.0]$ (nhãn `3`): $\hat{p} = \frac{e^{1.0}}{3 + e^{1.0}} \approx 0.475367 \implies -\log \hat{p} \approx 0.743668$.
- Vị trí $(0, 2)$ là `<pad>` ($m_{0, 2} = 0$, logits $[4.0, 0, 0, 0]$) bị loại khỏi cả tử số lẫn mẫu số (`2 + 3 = 5` token hợp lệ), cho $L_{\text{masked}} = \frac{3 \times 0.340753 + 0.512459 + 0.743668}{5} = \frac{2.278386}{5} \approx 0.455677$. Nếu quên `ignore_index=0`, PyTorch cộng thêm mất mát ở vị trí đệm ($\approx 0.0535$) và chia cho `6`, kéo loss tụt giả tạo xuống `0.388646`.

## Giải thích code mẫu theo khối

File [nlp-07.py](file:///examples/nlp/nlp-07.py) cài đặt trọn vẹn kiến trúc Seq2Seq GRU chạy CPU qua 5 khối mã:

- **Khối `seq2seq_padding_and_masks`**: chuẩn hóa 4 token đặc biệt, dựng batch `tgt_in`/`tgt_out`, tính tay Masked Cross-Entropy so khớp với PyTorch (`chênh lệch 2.98e-08`) và đo sai lệch hidden state (`0.573029` khi không mask vs `0.00e+00` khi dùng `pack_padded_sequence`).
- **Khối `encoder_decoder_gru`**: cài đặt `Seq2SeqGRU.forward` hỗ trợ cả vector hóa khi `teacher_forcing_ratio >= 1.0` lẫn Scheduled Sampling từng bước, cùng hàm giải mã Greedy và Beam Search (`alpha = 0.6`).
- **Khối `dataset_and_bleu`**: sinh bộ dữ liệu dịch cụm câu Việt-Anh (`400` Train / `80` Val / `80` Test gồm Short `5-7` token và Long `13` token) và thước đo `BLEU-4`.
- **Khối `teacher_forcing_and_exposure_bias`**: so sánh `pure_tf` và `scheduled_sampling` dưới tác động nhiễu bước đầu tiên (`Perturb_tok_acc`).
- **Khối `bottleneck_and_beam_eval`**: chứng minh sự sụp đổ từ `Short` sang `Long` ở `hidden_dim = 16` và `64` dù bật Beam Search `B = 3`.

## Đọc kết quả thực tế

Khi chạy `examples/nlp/nlp-07.py`, toàn bộ số liệu thực nghiệm ghi nhận như sau:

```text
=== Kiểm chứng ví dụ tính tay (NLP-07) ===
Masked CE (tính tay):  0.455677
Masked CE (PyTorch):   0.455677
Chênh lệch tuyệt đối:  2.98e-08
Unmasked CE (sai lệch): 0.388646
Sai lệch trạng thái ẩn nếu KHÔNG mask <pad>: 0.573029
Sai lệch trạng thái ẩn khi DÙNG pack_padded: 0.00e+00
```

Trên thực nghiệm Exposure Bias và Nút thắt độ dài (`hidden_dim = 64`):
- `pure_tf`: `TF_tok_acc = 0.8821`, tự hồi quy giảm còn `Free_tok_acc = 0.7988`, `Exact = 0.5000`, `BLEU4 = 0.6778`; khi bị nhiễu đầu câu tụt xuống `Perturb_tok_acc = 0.4332`.
- `scheduled_sampling`: giữ vững hơn dưới nhiễu bước đầu (`Perturb_tok_acc = 0.4841`).
- So sánh Short vs Long ở `hidden_dim = 64`: 40 câu ngắn đạt `Short Exact = 1.0000` (`BLEU4 = 1.0000`), nhưng 40 câu dài `13` token rớt xuống `Long Greedy Exact = 0.0000` (`BLEU4 = 0.5266`) và `Long Beam(B=3)` cũng chỉ đạt `Exact = 0.0000`, `BLEU4 = 0.5194` (mô hình quên vế sau câu dài trong câu mẫu).

## AI Coding Practice

Dùng prompt sau để yêu cầu AI viết khung `Seq2SeqGRU` an toàn chống rò rỉ padding:

```text
Viết mô hình PyTorch Seq2SeqGRU gồm Encoder dùng nn.GRU + pack_padded_sequence(enforce_sorted=False) và Decoder GRU dùng nn.Embedding(padding_idx=0). Hãy viết kèm hàm tạo batch tgt_in (<bos> + y) và tgt_out (y + <eos>), tính mất mát bằng CrossEntropyLoss(ignore_index=0), và cài đặt hàm giải mã Beam Search có chuẩn hóa độ dài alpha=0.6 kèm kiểm tra lỗi lệch hidden state do <pad>.
```

**Checklist kiểm chứng code AI tạo ra trước khi tin tưởng:**
- [ ] Encoder có dùng `pack_padded_sequence(..., enforce_sorted=False)` thay vì cho GRU đọc thẳng các token `<pad>` không?
- [ ] `tgt_in` (`<bos> + y`) và `tgt_out` (`y + <eos>`) có lệch pha nhau đúng 1 bước thời gian không?
- [ ] Hàm mất mát có bật `ignore_index=0` (bỏ qua `<pad>`) và lúc đánh giá có chạy giải mã tự hồi quy thay vì đo Teacher Forcing không?
- [ ] Beam Search có chặn sinh `<pad>` và chặn độ dài tối đa `max_len` để tránh lặp vô hạn không?

<!-- tier:deep -->

## Kiến thức chuyên sâu (Tùy chọn)

### Teacher Forcing, phân kỳ Exposure Bias và cơ chế Beam Search

Về mặt lý thuyết tối ưu, Teacher Forcing cực tiểu hóa trực tiếp hàm mất mát KL-divergence trên từng bước dưới phân phối dữ liệu chuẩn $p_{\text{data}}$:

$$
\mathcal{L}_{\text{TF}}(\theta) = -\mathbb{E}_{(x, y) \sim p_{\text{data}}} \left[ \sum_{t=1}^{T_y} \log P_\theta(y_t \mid y_{<t}, x) \right]
$$

Điều này tạo ra lợi thế tính toán lớn (không phải lan truyền ngược qua phép lấy mẫu rời rạc không khả vi ở bước $t - 1$), nhưng đồng thời tạo ra sự bất nhất về phân phối trạng thái ẩn (**Exposure Bias**): khi huấn luyện, lịch sử $y_{<t}$ luôn nằm trên đa tạp các câu hợp lệ; khi suy luận tự hồi quy, một sai lầm đơn lẻ tạo ra $\hat{y}_t \neq y_t$ với xác suất $\epsilon$, làm trạng thái ẩn $s_{t+1}$ đi vào vùng chưa từng gặp trong lúc train và kéo xác suất sai ở các bước kế tiếp tăng tích lũy theo độ dài chuỗi $O(T_y^2 \epsilon)$ thay vì $O(T_y \epsilon)$. Scheduled Sampling trộn ngẫu nhiên đầu vào $\hat{y}_{t-1}$ và $y_{t-1}$ để Decoder học cách tự phục hồi sau lỗi, dù về mặt lý thuyết không còn là ước lượng hợp lý cực đại thuần nhất.

Ở pha suy luận, giải mã tham lam (`argmax` từng bước) có thể bỏ lỡ chuỗi có xác suất đồng thời cao hơn vì chọn tối ưu cục bộ ở bước sớm. **Beam Search** giữ lại $B$ chuỗi ứng viên tốt nhất ở mỗi bước, mở rộng $B \times V_{\text{tgt}}$ nhánh (che `<pad>` bằng $-\infty$), tách riêng các nhánh đã gặp `<eos>` và xếp hạng theo:

$$
\text{Score}(y) = \frac{1}{\max(1, L)^{\alpha}} \sum_{t=1}^{L} \log P(y_t \mid y_1, \dots, y_{t-1}, c)
$$

Hệ số $\alpha \in (0, 1]$ bù lại việc mọi $\log P \le 0$ luôn làm câu dài bị trừ điểm nhiều hơn câu ngắn. Tuy nhiên, nếu $c$ đã đánh mất thông tin đầu vào của câu nguồn dài, ngay cả Beam Search cũng không thể khôi phục nội dung đã mất (như thực nghiệm `nlp-07` cho thấy `Beam BLEU4 = 0.5194` không vượt được `Greedy BLEU4 = 0.5266`).

## Tài liệu chính thức và tham khảo

- `slp3`: Daniel Jurafsky & James H. Martin, *Speech and Language Processing* (3rd ed.), Chương *Encoder-Decoder Models, Attention, and Contextual Embeddings*.
- `d2l`: Aston Zhang, Zachary C. Lipton, Mu Li, Alexander J. Smola, *Dive into Deep Learning*, Chương 10: *Sequence-to-Sequence Learning* và *Beam Search*.
