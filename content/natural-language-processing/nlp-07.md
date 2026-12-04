---
id: nlp-07
slug: sequence-to-sequence
course: natural-language-processing
order: 7
title: "Mô hình Sequence-to-Sequence"
englishTitle: Sequence-to-Sequence
difficulty: intermediate
estimatedMinutes: 13
prerequisites: [dl-17, nlp-05]
tags: [seq2seq, encoder-decoder, teacher-forcing]
sources: [slp3, d2l]
playground: null
isSupplementary: false
---

<!-- tier:quick -->
## Hiểu nhanh

**Sequence-to-Sequence (Seq2Seq)** là kiến trúc gồm hai mạng hồi quy phối hợp (**Encoder** và **Decoder**) dùng để ánh xạ một chuỗi đầu vào sang chuỗi đầu ra có độ dài và trật tự từ khác nhau.

Kiến trúc này giải quyết các bài toán sinh chuỗi như dịch máy Việt-Anh (nơi cụm 2 token `"cô_giáo chăm_chỉ"` đổi trật tự thành 3 token `"the diligent teacher"`), tóm tắt văn bản hoặc sửa lỗi chính tả mà gán nhãn 1-đối-1 không thực hiện được.

![Kiến trúc Sequence-to-Sequence Encoder-Decoder, nút thắt vector ngữ cảnh và Teacher Forcing](/diagrams/nlp-07.svg)

**Quan sát hình:** Encoder GRU dùng `pack_padded_sequence` bỏ qua `<pad>` để nén cả câu nguồn thành một **vector ngữ cảnh** cố định $c = h_T$. Decoder GRU khởi tạo từ `<bos>` và ghép $c$ ở mỗi bước để sinh tuần tự tới `<eos>`; lúc train nhận nhãn thật $y_{t-1}$ (**Teacher Forcing**), còn lúc suy luận tự đưa lại $\hat{y}_{t-1}$.

**Công thức quan trọng nhất:** Xác suất sinh chuỗi đích dài $T_y$ có điều kiện trên vector ngữ cảnh duy nhất $c$ là:

$$P(y_1, \dots, y_{T_y} \mid x_1, \dots, x_{T_x}) = \prod_{t=1}^{T_y} P(y_t \mid y_{<t}, c)$$

Ép toàn bộ câu nguồn đi qua một vector $c$ kích thước cố định tạo nên **nút thắt cổ chai thông tin**, khiến mô hình dễ quên đầu câu khi chuỗi dài.

**Khi nào nên sử dụng:** Phù hợp cho bài toán sinh chuỗi ngắn và nắm vững cơ chế Encoder-Decoder nền tảng (kèm `ignore_index=PAD_ID`). Với câu dài, độ lệch giữa train và suy luận (**Exposure Bias**) cùng nút thắt cổ chai làm giảm chất lượng, cần bổ sung Cross-Attention (`nlp-08`) hoặc Transformer (`nlp-10`).

**Ví dụ đơn giản:** Trên tập dịch Việt-Anh (`hidden_dim = 64`), `Seq2Seq` thuần đạt `Exact = 1.0000` (`BLEU-4 = 1.0000`) cho câu ngắn `5-7` token như `"cô_giáo chăm_chỉ đọc từ_điển hay ở lớp_học"`, nhưng tụt xuống `Exact = 0.0000` (`BLEU-4 = 0.5266`) trên câu dài `13` token dù đã dùng `Beam Search (B = 3)`.

<!-- tier:core -->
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

Xử lý `<pad>` bắt buộc phải chặn ở cả hai đầu: phía Encoder dùng `pack_padded_sequence` theo độ dài thực `src_lens` để GRU dừng tại token thật cuối cùng (nếu chạy qua `<pad>`, phép nhân $W_{hh}$ và bias $b_h$ vẫn làm trôi trạng thái ẩn cuối); phía Decoder dùng `CrossEntropyLoss(ignore_index=PAD_ID)` tương ứng mặt nạ $m_{n, t} = \mathbb{I}(y_{n, t} \neq \text{<pad>})$:

$$
L_{\text{seq2seq}} = -\frac{1}{\sum_{n=1}^{N} \sum_{t=1}^{T_y} m_{n, t}} \sum_{n=1}^{N} \sum_{t=1}^{T_y} m_{n, t} \log \hat{p}_{n, t}(y_{n, t})
$$

## Teacher Forcing, Exposure Bias, Beam Search và Nút thắt độ dài

Khi huấn luyện, **Teacher Forcing** cấp luôn nhãn chuẩn $y_{t-1}$ từ `tgt_in = [<bos>, y_1, ..., y_{T_y-1}]` cho bước $t$, giúp hội tụ nhanh và tính song song toàn chuỗi đích một lượt. Khi suy luận tự hồi quy, mô hình buộc phải dùng lại chính dự đoán $\hat{y}_{t-1}$ của mình; chỉ một lỗi sớm có thể đẩy trạng thái ẩn $s_t$ lệch khỏi quỹ đạo từng học, gọi là **Exposure Bias**. Hai cách giảm nhẹ là **Scheduled Sampling** (giảm dần tỷ lệ dùng nhãn chuẩn ở cuối quá trình train) và **Beam Search** (duy trì song song $B$ giả thuyết có điểm chuẩn hóa độ dài cao nhất với $\alpha \in [0, 1]$, thường $\alpha \approx 0.6$):

$$
\text{Score}(y) = \frac{1}{\max(1, L)^{\alpha}} \sum_{t=1}^{L} \log P(y_t \mid y_1, \dots, y_{t-1}, c)
$$

Tuy nhiên, trên câu nguồn dài, vector ngữ cảnh cố định $c \in \mathbb{R}^{d_h}$ tạo ra **nút thắt cổ chai thông tin**: chi tiết ở đầu câu dễ bị ghi đè trước khi Encoder đọc tới cuối câu.

**Ví dụ tính bằng tay:** Xét mini-batch $N = 2, T_y = 3$ trên 4 lớp `{0: <pad>, 1: <bos>, 2: <eos>, 3: cat}`. Mẫu `0` có câu chuẩn `["cat"]` nên `tgt_out[0] = [3, 2, 0]` (`m_0 = [1, 1, 0]`); mẫu `1` có `["cat", "cat"]` nên `tgt_out[1] = [3, 3, 2]` (`m_1 = [1, 1, 1]`). Giả sử logits tại các vị trí hợp lệ cho:
- Ba vị trí dạng $[0, 0, 0, 2.0]$ (nhãn đích `3`): $\hat{p} = \frac{e^{2.0}}{3 + e^{2.0}} = \frac{7.389056}{10.389056} \approx 0.711235 \implies -\log \hat{p} \approx 0.340753$.
- Vị trí $(0, 1)$ có $[0, 0, 1.5, 0]$ (nhãn `2`): $\hat{p} = \frac{e^{1.5}}{3 + e^{1.5}} \approx 0.599021 \implies -\log \hat{p} \approx 0.512459$.
- Vị trí $(1, 0)$ có $[0, 0, 0, 1.0]$ (nhãn `3`): $\hat{p} = \frac{e^{1.0}}{3 + e^{1.0}} \approx 0.475367 \implies -\log \hat{p} \approx 0.743668$.
- Vị trí $(0, 2)$ là `<pad>` ($m_{0, 2} = 0$, logits $[4.0, 0, 0, 0]$) bị loại khỏi cả tử số lẫn mẫu số (`2 + 3 = 5` token hợp lệ), cho $L_{\text{masked}} = \frac{3 \times 0.340753 + 0.512459 + 0.743668}{5} = \frac{2.278386}{5} \approx 0.455677$. Nếu quên `ignore_index=0`, PyTorch cộng thêm mất mát ở vị trí đệm ($\approx 0.0535$) và chia cho `6`, kéo loss tụt giả tạo xuống `0.388646`.

## Code mẫu: Huấn luyện Teacher Forcing và Scheduled Sampling

Đoạn trích từ `examples/natural-language-processing/nlp-07.py` cài đặt phương thức `Seq2SeqGRU.forward` hỗ trợ cả đường chạy song song khi `teacher_forcing_ratio >= 1.0` lẫn Scheduled Sampling từng bước:

```python
    def forward(
        self, src_ids: torch.Tensor, src_lens: torch.Tensor, tgt_in: torch.Tensor,
        teacher_forcing_ratio: float = 1.0, rng: np.random.Generator | None = None,
    ) -> torch.Tensor:
        _, hidden = self.encoder(src_ids, src_lens)
        context = hidden[-1]  # (N, d_h) nút thắt vector ngữ cảnh cố định
        n, t_y = tgt_in.shape
        if teacher_forcing_ratio >= 1.0:
            emb = self.decoder.dropout(self.decoder.embedding(tgt_in))
            ctx_rep = context.unsqueeze(1).expand(n, t_y, -1)
            dec_out, _ = self.decoder.gru(torch.cat([emb, ctx_rep], dim=-1), hidden)
            return self.decoder.proj(dec_out)
        logits_list, dec_input = [], tgt_in[:, 0]
        for t in range(t_y):
            step_logits, hidden = self.decoder.forward_step(dec_input, hidden, context)
            logits_list.append(step_logits)
            if t + 1 < t_y:
                r = float(rng.random()) if rng is not None else float(torch.rand(1).item())
                dec_input = tgt_in[:, t + 1] if r < teacher_forcing_ratio else step_logits.argmax(dim=-1)
        return torch.stack(logits_list, dim=1)
```

- **Nhánh vector hóa (`teacher_forcing_ratio >= 1.0`):** Vì toàn bộ `tgt_in` đã biết sẵn, Decoder chạy qua `self.decoder.gru` một lần cho cả $T_y$ bước; ngược lại khi Scheduled Sampling phải lặp từng bước để lấy `argmax` làm đầu vào kế tiếp.
- **Kiểm chứng Padding Mask (`seq2seq_padding_and_masks`):** Kết quả khớp ví dụ tính tay (`Masked CE = 0.455677`), còn bỏ qua `pack_padded_sequence` ở Encoder làm trạng thái ẩn lệch `0.573029` (so với `0.00e+00` khi đóng gói).
- **Thực nghiệm Exposure Bias và Nút thắt độ dài (`400` train / `80` val / `80` test dịch Việt-Anh):** Với `hidden_dim = 64`, `pure_tf` đạt `TF_tok_acc = 0.8821` nhưng tự hồi quy giảm còn `0.7988`; khi ép sai từ đầu tiên, `pure_tf` tụt xuống `0.4332` trong khi `scheduled_sampling` giữ được `0.4841`. Trên 40 câu ngắn, mô hình đạt `Short Exact = 1.0000` (`BLEU4 = 1.0000`), nhưng trên 40 câu ghép dài 13 token lại rớt xuống `Long Greedy Exact = 0.0000` với `Greedy BLEU4=0.5266`, và ngay cả Beam Search (`B=3`) cũng chỉ đạt `Exact = 0.0000`, `Beam BLEU4=0.5194` do nút thắt vector $c$ quên mất vế sau câu dài.

## Quy trình thực hành, lựa chọn kiến trúc và lỗi thường gặp

Quy trình dựng Seq2Seq chuẩn gồm năm bước: (1) xây từ điển riêng từ tập train với 4 token đặc biệt cố định (`<pad>=0, <bos>=1, <eos>=2, <unk>=3`); (2) đóng gói batch tạo `src_lens`, dịch pha `tgt_in = [<bos>] + y` và `tgt_out = y + [<eos>]`; (3) chạy `EncoderGRU` qua `pack_padded_sequence` để lấy $c$; (4) giải mã bằng Teacher Forcing với `CrossEntropyLoss(ignore_index=PAD_ID)` và `clip_grad_norm_` (bật Scheduled Sampling ở cuối train nếu cần giảm Exposure Bias); (5) suy luận tự hồi quy (Greedy hoặc Beam Search) từ `<bos>` tới `<eos>` (chặn bởi `max_len`) và đánh giá bằng Exact Match cùng BLEU-4.

| Tình huống | Kiến trúc gợi ý | Lý do thực tế |
| --- | --- | --- |
| Chuỗi ngắn/vừa trên CPU | Seq2Seq GRU + `pack_padded_sequence` | Nhẹ tham số, giải mã tự hồi quy nhanh |
| Chuỗi dài hoặc đảo trật tự nhiều | Seq2Seq + Attention (`nlp-08`) hoặc Transformer | Giải phóng nút thắt một vector $c$ cố định |
| Ánh xạ 1-đối-1 cùng độ dài | BiRNN / BiLSTM (`nlp-06`) | Không cần giải mã tự hồi quy hay Exposure Bias |

Năm lỗi thường gặp: quên `pack_padded_sequence` ở Encoder làm trạng thái ẩn trôi theo lượng `<pad>`; lệch pha giữa `tgt_in` (`<bos> + y`) và `tgt_out` (`y + <eos>`) khiến mô hình học chép lại đầu vào; quên `ignore_index=PAD_ID`; chỉ đo Teacher-Forcing Accuracy thay vì giải mã tự hồi quy; và thiếu chặn `max_len` khi suy luận.

## Kiến thức cần nhớ

- **Seq2Seq (Encoder-Decoder)** ánh xạ hai chuỗi khác độ dài qua vector ngữ cảnh $c$ và 4 token đặc biệt (`<pad>`, `<bos>`, `<eos>`, `<unk>`).
- **Padding Mask** bắt buộc ở cả Encoder (`pack_padded_sequence`) lẫn Decoder (`ignore_index=PAD_ID`).
- **Teacher Forcing** giúp hội tụ nhanh nhưng gây **Exposure Bias** lúc tự hồi quy; Scheduled Sampling và Beam Search chuẩn hóa độ dài giúp cải thiện nhưng không xóa bỏ **nút thắt cổ chai** của vector $c$ cố định trên câu dài.

<!-- tier:deep -->
## Đào sâu: Teacher Forcing, phân kỳ Exposure Bias và cơ chế Beam Search

Về mặt lý thuyết tối ưu, Teacher Forcing cực tiểu hóa trực tiếp hàm mất mát KL-divergence trên từng bước dưới phân phối dữ liệu chuẩn $p_{\text{data}}$:

$$
\mathcal{L}_{\text{TF}}(\theta) = -\mathbb{E}_{(x, y) \sim p_{\text{data}}} \left[ \sum_{t=1}^{T_y} \log P_\theta(y_t \mid y_{<t}, x) \right]
$$

Điều này tạo ra lợi thế tính toán lớn (không phải lan truyền ngược qua phép lấy mẫu rời rạc không khả vi ở bước $t - 1$), nhưng đồng thời tạo ra sự bất nhất về phân phối trạng thái ẩn (**Exposure Bias**): khi huấn luyện, lịch sử $y_{<t}$ luôn nằm trên đa tạp các câu hợp lệ; khi suy luận tự hồi quy, một sai lầm đơn lẻ tạo ra $\hat{y}_t \neq y_t$ với xác suất $\epsilon$, làm trạng thái ẩn $s_{t+1}$ đi vào vùng chưa từng gặp trong lúc train và kéo xác suất sai ở các bước kế tiếp tăng tích lũy theo độ dài chuỗi $O(T_y^2 \epsilon)$ thay vì $O(T_y \epsilon)$. Scheduled Sampling trộn ngẫu nhiên đầu vào $\hat{y}_{t-1}$ và $y_{t-1}$ để Decoder học cách tự phục hồi sau lỗi, dù về mặt lý thuyết không còn là ước lượng hợp lý cực đại thuần nhất.

Ở pha suy luận, giải mã tham lam (`argmax` từng bước) có thể bỏ lỡ chuỗi có xác suất đồng thời cao hơn vì chọn tối ưu cục bộ ở bước sớm. **Beam Search** giữ lại $B$ chuỗi ứng viên tốt nhất ở mỗi bước, mở rộng $B \times V_{\text{tgt}}$ nhánh (che `<pad>` bằng $-\infty$), tách riêng các nhánh đã gặp `<eos>` và xếp hạng theo $\text{Score}(y) = \frac{1}{\max(1, L)^\alpha} \sum \log P$. Hệ số $\alpha \in (0, 1]$ bù lại việc mọi $\log P \le 0$ luôn làm câu dài bị trừ điểm nhiều hơn câu ngắn. Tuy nhiên, nếu $c$ đã đánh mất thông tin đầu vào của câu nguồn dài, ngay cả Beam Search cũng không thể khôi phục nội dung đã mất (như thực nghiệm `nlp-07` cho thấy `Beam BLEU4=0.5194` không vượt được `Greedy BLEU4=0.5266`).

## Tài liệu tham khảo

- Giáo trình *Speech and Language Processing* (nguồn `slp3`, Daniel Jurafsky và James H. Martin, bản nháp web ấn bản thứ 3), Chương về *Encoder-Decoder Models, Attention, and Contextual Embeddings* tại https://web.stanford.edu/~jurafsky/slp3/.
- Giáo trình *Dive into Deep Learning* (nguồn `d2l`, Aston Zhang, Zachary C. Lipton, Mu Li, Alexander J. Smola), Chương 10 *Modern Recurrent Neural Networks* (mục *Sequence-to-Sequence Learning* và *Beam Search*) tại https://d2l.ai/.
