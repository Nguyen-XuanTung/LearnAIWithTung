---
id: nlp-07
slug: sequence-to-sequence
course: natural-language-processing
order: 7
title: "Mô hình Sequence-to-Sequence"
englishTitle: Sequence-to-Sequence
difficulty: intermediate
estimatedMinutes: 30
prerequisites: [dl-17, nlp-05]
tags: [seq2seq, encoder-decoder, teacher-forcing]
sources: [slp3, d2l]
playground: null
isSupplementary: false
---

## Mục tiêu bài học

Sau bài học này, bạn sẽ nắm vững kiến trúc nền tảng cho các bài toán biến đổi chuỗi sang chuỗi có độ dài khác nhau trong xử lý ngôn ngữ tự nhiên:

1. Hiểu rõ kiến trúc **Encoder-Decoder** (Sequence-to-Sequence, viết tắt là Seq2Seq) sử dụng mạng hồi quy có cổng như GRU hoặc LSTM để ánh xạ chuỗi nguồn độ dài $T_x$ sang chuỗi đích độ dài $T_y \neq T_x$.
2. Thiết kế chuẩn xác các token đặc biệt (`<pad>`, `<bos>`, `<eos>`, `<unk>`) và áp dụng **Padding Mask** ở cả hai phía: tránh làm nhiễu trạng thái ẩn Encoder bằng `pack_padded_sequence` và loại bỏ token đệm khỏi hàm mất mát Decoder qua `ignore_index`.
3. Phân biệt cơ chế **Teacher Forcing** khi huấn luyện với suy luận tự hồi quy (Autoregressive Decoding), giải thích được nguyên nhân của hiện tượng **Exposure Bias** và vai trò của Scheduled Sampling cũng như **Beam Search**.
4. Nhận diện được giới hạn **nút thắt cổ chai thông tin** (information bottleneck) của vector ngữ cảnh cố định $c \in \mathbb{R}^{d_h}$ khi câu dài lên, làm cầu nối trực tiếp sang cơ chế Attention và ma trận căn chỉnh (alignment matrix) ở bài `nlp-08`.

## Kiến thức cần biết

Bài học này kết hợp trực tiếp hai mảnh ghép từ `nlp-05` (Word Embeddings) và `dl-17` (LSTM và GRU):

- **Biểu diễn embedding từ (`nlp-05`)**: Mỗi token rời rạc được ánh xạ qua bảng tra cứu `nn.Embedding` thành vector đặc $e_t \in \mathbb{R}^{d_e}$ có chiều thấp, đồng thời tham số `padding_idx` giữ vector của `<pad>` bằng không.
- **Mạng hồi quy có cổng (`dl-17`)**: GRU và LSTM sử dụng các cổng điều khiển để lưu giữ thông tin qua nhiều bước thời gian tốt hơn RNN thuần túy. Trong bài này, ta dùng GRU cho cả bộ mã hóa và bộ giải mã vì số tham số gọn nhẹ hơn LSTM trong khi vẫn duy trì đường truyền cộng ổn định gradient.

## Bài toán cần giải quyết

Ở bài `nlp-06`, bài toán gán nhãn chuỗi ánh xạ một-đối-một từng token đầu vào $x_t$ sang nhãn $y_t$, nên độ dài đầu vào và đầu ra luôn bằng nhau ($T_x = T_y$). Tuy nhiên, hàng loạt tác vụ ngôn ngữ quan trọng lại đòi hỏi chuyển đổi giữa hai chuỗi **có độ dài khác nhau và trật tự từ khác nhau**.

Chẳng hạn trong dịch máy Việt sang Anh, câu `"cô_giáo chăm_chỉ đọc từ_điển hay"` gồm `5` token tiếng Việt, nhưng bản dịch tiếng Anh `"the diligent teacher reads a good dictionary"` lại gồm `7` token. Hơn nữa, cụm danh từ tiếng Việt đặt tính từ sau danh từ (`"cô_giáo chăm_chỉ"`, `"từ_điển hay"`), còn tiếng Anh đảo ngược tính từ lên trước (`"diligent teacher"`, `"good dictionary"`). Do không thể ánh xạ từng từ một cách đồng bộ, mô hình cần đọc trọn vẹn cấu trúc ngữ nghĩa của chuỗi nguồn trước khi tự quyết định từng bước sinh chuỗi đích cho đến khi phát tín hiệu dừng.

## Ý tưởng cốt lõi

### Kiến trúc Encoder-Decoder và bốn token đặc biệt

Kiến trúc **Encoder-Decoder** (Cho et al., 2014; Sutskever et al., 2014) tách bài toán dịch chuỗi thành hai mạng nơ-ron phối hợp nhịp nhàng:

1. **Encoder (bộ mã hóa)**: Đọc lần lượt từng vector embedding của chuỗi nguồn $x_1, x_2, \dots, x_{T_x}$ bằng một mạng GRU và tóm tắt toàn bộ ý nghĩa câu nguồn vào trạng thái ẩn cuối cùng, gọi là **vector ngữ cảnh** $c = h_{T_x} \in \mathbb{R}^{d_h}$.
2. **Decoder (bộ giải mã)**: Khởi tạo trạng thái ẩn ban đầu từ $s_0 = c$ và sinh từng token đầu ra $y_1, y_2, \dots, y_{T_y}$ theo mô hình ngôn ngữ có điều kiện. Ở mỗi bước $t$, Decoder nhận embedding của token trước đó, trạng thái ẩn $s_{t-1}$ và thường ghép thêm chính vector $c$ vào đầu vào để không quên ngữ cảnh nguồn trong suốt quá trình sinh.

Để xử lý chuỗi có độ dài bất kỳ theo mini-batch, bộ từ điển bắt buộc phải dành sẵn 4 token đặc biệt:
- `<pad>` (thường gán ID `0`): đệm vào cuối các câu ngắn để ghép thành tensor chữ nhật `(N, T)`.
- `<bos>` (Beginning of Sequence, ID `1`): ký hiệu khởi động đặt ở đầu `tgt_in` để kích hoạt Decoder sinh từ đầu tiên $y_1$.
- `<eos>` (End of Sequence, ID `2`): ký hiệu kết thúc đặt ở cuối `tgt_out` để mô hình biết lúc nào phải dừng sinh chuỗi khi suy luận.
- `<unk>` (Unknown, ID `3`): thay thế các từ hiếm chưa từng xuất hiện trong từ điển huấn luyện.

![Kiến trúc Sequence-to-Sequence Encoder-Decoder, nút thắt vector ngữ cảnh và Teacher Forcing](/diagrams/nlp-07.svg)

### Padding Mask trên cả Encoder và Decoder

Khi gộp các câu có độ dài khác nhau vào cùng một batch, token `<pad>` không mang thông tin ngôn ngữ học nào nhưng lại có thể âm thầm phá hỏng cả hai đầu mô hình nếu lập trình thiếu mặt nạ:

- **Ở phía Encoder**: Nếu cho GRU chạy thẳng qua các vị trí `<pad>` ở cuối câu ngắn, trạng thái ẩn cuối cùng tại cột $T_{\max}$ sẽ bị biến đổi liên tục qua hàm cập nhật GRU (kể cả khi `embedding(<pad>) = 0`, phép nhân với $W_{hh}$ và hệ số chặn $b_h$ vẫn làm lệch vector ẩn). Trong PyTorch, ta dùng `pack_padded_sequence` theo độ dài thực `src_lens` để GRU dừng cập nhật ngay tại token thật cuối cùng của từng câu.
- **Ở phía Decoder**: Các vị trí đệm `<pad>` trong `tgt_out` không được phép đóng góp vào hàm mất mát hay gradient. Ta dùng mặt nạ $m_{n, t} \in \{0, 1\}$ thông qua `F.cross_entropy(..., ignore_index=PAD_ID)` để loại bỏ hoàn toàn phần đệm khỏi cả tử số lẫn mẫu số trung bình.

### Teacher Forcing, Exposure Bias và Beam Search

Trong quá trình huấn luyện, tại bước giải mã $t$, ta đã có sẵn toàn bộ câu dịch chuẩn $y_1, \dots, y_{T_y}$. Thay vì lấy dự đoán thô sơ $\hat{y}_{t-1}$ của chính mô hình đang còn yếu ở các epoch đầu đưa lại vào bước $t$, kỹ thuật **Teacher Forcing** luôn cấp **từ chuẩn** $y_{t-1}$ (nằm trong `tgt_in = [<bos>, y_1, ..., y_{T_y-1}]`) làm đầu vào cho bước $t$. Cách làm này vừa giúp mô hình hội tụ nhanh và ổn định, vừa cho phép tính song song toàn bộ $T_y$ bước trên chuỗi `tgt_in` bằng một lệnh `gru(input_seq, h0)` duy nhất.

Tuy nhiên, Teacher Forcing tạo ra một lỗ hổng gọi là **Exposure Bias** (sai lệch phơi nhiễm): lúc huấn luyện, Decoder chỉ quen nhìn các tiền tố chuẩn xác; nhưng khi **suy luận tự hồi quy** (autoregressive inference) ngoài thực tế, mô hình không có đáp án chuẩn và buộc phải đưa chính dự đoán $\hat{y}_{t-1}$ của mình vào bước tiếp theo. Nếu chỉ một token ở bước sớm bị đoán sai, trạng thái ẩn $s_t$ sẽ lệch khỏi vùng phân phối từng thấy khi huấn luyện, kéo theo hàng loạt lỗi dây chuyền ở phần còn lại của câu. Hai hướng khắc phục kinh điển ngay trong họ Seq2Seq là **Scheduled Sampling** (giảm dần xác suất dùng từ chuẩn theo tiến độ huấn luyện) và **Beam Search** (duy trì song song $B$ giả thuyết có tổng log-xác suất chuẩn hóa cao nhất thay vì chọn tham lam từng bước).

### Nút thắt cổ chai thông tin và cầu nối sang Attention

Ngay cả khi có Teacher Forcing và Beam Search, mô hình Seq2Seq cơ bản vẫn mắc một giới hạn cấu trúc: toàn bộ nội dung của câu nguồn, bất kể dài `5` từ hay `50` từ, đều phải đi qua **một vector $c = h_{T_x}$ có kích thước cố định $d_h$**. Khi câu nguồn chứa nhiều mệnh đề dài, các chi tiết nằm ở nửa đầu hoặc các từ khóa đặc thù rất dễ bị bão hòa hoặc quên lãng. Đây chính là động lực trực tiếp dẫn tới cơ chế **Attention** và **ma trận căn chỉnh (alignment matrix)** ở bài `nlp-08`, nơi Decoder có thể truy xuất động toàn bộ chuỗi trạng thái ẩn `(N, T_x, d_h)` của Encoder tại mỗi bước sinh từ.

## Công thức toán học

### Phân rã xác suất có điều kiện chuỗi sang chuỗi

Cho chuỗi nguồn $x = (x_1, \dots, x_{T_x})$ và chuỗi đích $y = (y_1, \dots, y_{T_y})$ kết thúc bởi token `<eos>`. Mô hình Seq2Seq ước lượng xác suất có điều kiện của toàn chuỗi đích bằng quy tắc dây chuyền:

$$
P(y_1, \dots, y_{T_y} \mid x_1, \dots, x_{T_x}) = \prod_{t=1}^{T_y} P(y_t \mid y_1, \dots, y_{t-1}, c)
$$

Trong đó $c = h_{T_x} \in \mathbb{R}^{d_h}$ là trạng thái ẩn hợp lệ cuối cùng của Encoder sau khi đọc hết $T_x$ token nguồn thật (đã bỏ qua `<pad>`).

### Cập nhật trạng thái Decoder có ghép vector ngữ cảnh

Tại bước giải mã $t \in \{1, \dots, T_y\}$, đặt $u_t$ là token đầu vào bước $t$ ($u_1 = \text{<bos>}$; với $t \ge 2$, $u_t = y_{t-1}$ khi dùng Teacher Forcing hoặc $u_t = \hat{y}_{t-1}$ khi suy luận tự hồi quy). Vector nhúng $e(u_t) \in \mathbb{R}^{d_e}$ được ghép nối với vector ngữ cảnh $c \in \mathbb{R}^{d_h}$ trước khi đi qua tế bào GRU (quy ước hàng cho một mẫu):

$$
\tilde{u}_t = [e(u_t) \,;\, c] \in \mathbb{R}^{d_e + d_h}, \qquad s_t = \text{GRU}_{\text{dec}}(\tilde{u}_t, s_{t-1}) \in \mathbb{R}^{d_h}
$$

Với $s_0 = c$. Sau đó, lớp tuyến tính chiếu $s_t$ sang không gian từ điển đích kích thước $V_{\text{tgt}}$ để tính logits và phân phối Softmax:

$$
z_t = s_t W_o + b_o \in \mathbb{R}^{V_{\text{tgt}}}, \qquad \hat{p}_t(w) = \frac{\exp(z_{t, w})}{\sum_{k=1}^{V_{\text{tgt}}} \exp(z_{t, k})}
$$

Trong đó:
- $d_e$ là số chiều vector embedding, $d_h$ là kích thước trạng thái ẩn của Encoder và Decoder, $V_{\text{tgt}}$ là kích thước từ điển đích.
- $W_o \in \mathbb{R}^{d_h \times V_{\text{tgt}}}$ và $b_o \in \mathbb{R}^{V_{\text{tgt}}}$ là trọng số và hệ số chặn của lớp chiếu đầu ra.
- Việc ghép $c$ vào mọi bước $\tilde{u}_t$ (theo thiết kế của Cho et al., 2014 và giáo trình `d2l`) giúp tín hiệu nguồn tác động trực tiếp tới từng bước giải mã thay vì chỉ tồn tại ở $s_0$.

### Hàm mất mát Masked Cross-Entropy và điểm chuẩn hóa Beam Search

Trên một mini-batch gồm $N$ cặp chuỗi có độ dài đích sau đệm là $T_y$, đặt $m_{n, t} = \mathbb{I}(y_{n, t} \neq \text{<pad>}) \in \{0, 1\}$ (giả định mỗi batch có ít nhất một token hợp lệ $\sum_{n=1}^{N} \sum_{t=1}^{T_y} m_{n, t} > 0$). Hàm mất mát trung bình trên các token hợp lệ là:

$$
L_{\text{seq2seq}} = -\frac{1}{\sum_{n=1}^{N} \sum_{t=1}^{T_y} m_{n, t}} \sum_{n=1}^{N} \sum_{t=1}^{T_y} m_{n, t} \log \hat{p}_{n, t}(y_{n, t})
$$

Khi giải mã bằng Beam Search, vì log-xác suất $\log \hat{p}_t(y_t) \le 0$ ở mọi bước, tổng điểm thô sẽ bị kéo xuống khi chuỗi dài hơn. Để tránh thiên vị các câu quá ngắn, giả thuyết có độ dài $L = \lvert y \rvert$ được xếp hạng theo điểm chuẩn hóa độ dài với siêu tham số $\alpha \in [0, 1]$ (thường $\alpha \approx 0.6$; nếu không tính `<eos>` vào $L$ thì thay $L$ bằng $\max(1, L)$ để tránh chia cho `0` khi dừng ngay bước đầu):

$$
\text{Score}(y) = \frac{1}{L^{\alpha}} \sum_{t=1}^{L} \log P(y_t \mid y_1, \dots, y_{t-1}, c)
$$

### Quy ước kích thước tensor

| Thành phần | Kích thước tensor (`batch_first=True`) | Ý nghĩa và ghi chú |
| --- | --- | --- |
| `src_ids` | `(N, T_x)` | `int64`, chỉ số token nguồn, đệm cuối bằng `PAD_ID = 0` |
| `src_lens` | `(N,)` | `int64`, độ dài thực của từng câu nguồn trước khi đệm |
| `context` (`c`) | `(N, d_h)` | `float32`, trạng thái ẩn hợp lệ cuối cùng của Encoder |
| `tgt_in` | `(N, T_y)` | `int64`, bắt đầu bằng `BOS_ID = 1`, theo sau là nội dung đích và đệm |
| `tgt_out` | `(N, T_y)` | `int64`, dịch trái 1 bước so với `tgt_in`, kết thúc nội dung bằng `EOS_ID = 2` |
| `logits` | `(N, T_y, V_tgt)` | `float32`, đầu ra thô trước Softmax dùng cho `CrossEntropyLoss(ignore_index=0)` |

## Ví dụ tính bằng tay

Xét một mini-batch gồm $N = 2$ câu đích, độ dài $T_y = 3$, từ điển đích có $4$ lớp `{0: <pad>, 1: <bos>, 2: <eos>, 3: cat}`:

- Mẫu `0`: câu chuẩn có 1 từ `["cat"]`, nên `tgt_out[0] = [3, 2, 0]` (`cat, <eos>, <pad>`), mặt nạ $m_0 = [1, 1, 0]$.
- Mẫu `1`: câu chuẩn có 2 từ `["cat", "cat"]`, nên `tgt_out[1] = [3, 3, 2]` (`cat, cat, <eos>`), mặt nạ $m_1 = [1, 1, 1]$.

Giả sử logits đầu ra của Decoder tại từng vị trí là:
- Mẫu `0`: $z_{0,0} = [0, 0, 0, 2.0]$ (đích `3`), $z_{0,1} = [0, 0, 1.5, 0]$ (đích `2`), $z_{0,2} = [4.0, 0, 0, 0]$ (đích `0`, tức `<pad>`).
- Mẫu `1`: $z_{1,0} = [0, 0, 0, 1.0]$ (đích `3`), $z_{1,1} = [0, 0, 0, 2.0]$ (đích `3`), $z_{1,2} = [0, 0, 2.0, 0]$ (đích `2`).

**Bước 1: Tính xác suất và `-log p` tại các vị trí hợp lệ ($m_{n, t} = 1$).**

- Với logit dạng $[0, 0, 0, 2.0]$ (mẫu `(0, 0)`, `(1, 1)`, `(1, 2)`):
  $$
  \hat{p} = \frac{e^{2.0}}{3 + e^{2.0}} = \frac{7.389056}{10.389056} \approx 0.711235 \implies -\log \hat{p} \approx 0.340753
  $$
- Với logit $[0, 0, 1.5, 0]$ (mẫu `(0, 1)`):
  $$
  \hat{p} = \frac{e^{1.5}}{3 + e^{1.5}} = \frac{4.481689}{7.481689} \approx 0.599021 \implies -\log \hat{p} \approx 0.512459
  $$
- Với logit $[0, 0, 0, 1.0]$ (mẫu `(1, 0)`):
  $$
  \hat{p} = \frac{e^{1.0}}{3 + e^{1.0}} = \frac{2.718282}{5.718282} \approx 0.475367 \implies -\log \hat{p} \approx 0.743668
  $$

**Bước 2: Tính Masked Cross-Entropy trung bình trên `5` token hợp lệ.**

Vị trí `(0, 2)` có $m_{0, 2} = 0$ nên bị loại khỏi cả tử số lẫn mẫu số (`2 + 3 = 5`):

$$
L_{\text{masked}} = \frac{0.340753 + 0.512459 + 0.743668 + 0.340753 + 0.340753}{5} = \frac{2.278386}{5} \approx 0.455677
$$

Ngược lại, nếu quên `ignore_index=0`, PyTorch sẽ tính cả mất mát tại vị trí đệm `(0, 2)` (vốn có $-\log \hat{p} \approx 0.0535$) rồi chia cho `6` vị trí, làm giá trị mất mát bị kéo tụt giả tạo xuống `0.388646`. Với câu có nhiều `<pad>`, sai lệch này còn nghiêm trọng hơn nữa và ép Decoder lãng phí dung lượng học đoán `<pad>`.

## Các bước hoạt động

Quy trình cài đặt và huấn luyện một mô hình Seq2Seq GRU chuẩn bằng PyTorch gồm 5 bước:

1. **Xây dựng từ điển có 4 token đặc biệt**: Cấp cố định `<pad>=0`, `<bos>=1`, `<eos>=2`, `<unk>=3` trên tập huấn luyện cho cả hai ngôn ngữ nguồn và đích, tránh rò rỉ từ vựng từ tập kiểm thử.
2. **Đóng gói batch với dịch pha `tgt_in` và `tgt_out`**: Đệm chuỗi nguồn tới $T_x$, lưu `src_lens`, tạo `tgt_in = [<bos>] + y` và `tgt_out = y + [<eos>]` đệm cùng độ dài $T_y$.
3. **Mã hóa nguồn qua `pack_padded_sequence`**: Đưa embedding nguồn đã đóng gói vào `EncoderGRU` để thu trạng thái ẩn cuối hợp lệ $c \in \mathbb{R}^{d_h}$ mà không bị `<pad>` làm nhiễu.
4. **Giải mã với Teacher Forcing và Masked Loss**: Trong lúc huấn luyện, đưa `tgt_in` ghép với $c$ qua `DecoderGRU`, tối ưu `CrossEntropyLoss(ignore_index=PAD_ID)` kết hợp `clip_grad_norm_` để tránh bùng nổ gradient. Có thể bật Scheduled Sampling ở các epoch cuối để giảm Exposure Bias.
5. **Suy luận tự hồi quy và đánh giá**: Khởi đầu bằng `<bos>`, lặp từng bước tự cấp $\hat{y}_{t-1}$ (bằng Greedy hoặc Beam Search có chuẩn hóa độ dài) cho tới khi gặp `<eos>` hoặc đạt `max_len`, rồi đánh giá bằng Exact Match và BLEU-4.

## Đọc hiểu code mẫu

File `examples/natural-language-processing/nlp-07.py` cài đặt hoàn chỉnh hệ thống Seq2Seq chạy thuần trên CPU với `SEED = 42` và chia thành các đoạn trích rõ ràng:

- **Đoạn `seq2seq_padding_and_masks`**: Cài đặt `build_vocab`, `encode_seq2seq_batch`, `masked_cross_entropy` và hàm `verify_hand_example()`. Kết quả chạy thực tế khớp tuyệt đối với phần tính tay: `Masked CE (tính tay) = 0.455677`, `Masked CE (PyTorch) = 0.455677` (chênh lệch `2.98e-08`), còn `Unmasked CE` bị lệch xuống `0.388646`. Đồng thời, việc bỏ qua padding mask ở Encoder gây sai lệch trạng thái ẩn lên tới `0.573029`, trong khi `pack_padded_sequence` cho sai lệch `0.00e+00`.
- **Đoạn `encoder_decoder_gru`**: Xây dựng `EncoderGRU`, `DecoderGRU` (ghép `[embedding; c]`) và lớp `Seq2SeqGRU` hỗ trợ cả Teacher Forcing vector hóa song song, Scheduled Sampling từng bước, `greedy_decode` và `beam_search_decode` có chuẩn hóa độ dài `alpha = 0.6` (che `<pad>` bằng `-inf` trước `topk`).
- **Các đoạn `dataset_and_bleu`, `teacher_forcing_and_exposure_bias`, `bottleneck_and_beam_eval`**: Tạo bộ dữ liệu dịch cụm câu Việt sang Anh (`400` train, `80` validation, `80` test gồm `40` câu ngắn `5-7` token và `40` câu ghép dài `13` token) có đảo trật tự tính từ và danh từ:
  - **Thực nghiệm 1 (Teacher Forcing và Exposure Bias, `hidden_dim = 64`, `45` epochs, cùng `batch_size = 100`)**: Ở mô hình `pure_tf`, độ chính xác từng token khi có Teacher Forcing đạt `0.8821`, nhưng khi tự giải mã tự hồi quy giảm xuống `0.7988` (`Exact = 0.5000`, `BLEU4 = 0.6778`). Khi cố tình ép sai token đầu tiên (`"a"` thay vì `"the"`), độ chính xác tự hồi quy của `pure_tf` tụt xuống `0.4332`, trong khi `scheduled_sampling` giữ được mức ổn định hơn (`0.4841`).
  - **Thực nghiệm 2 (Nút thắt cổ chai độ dài và Beam Search)**: Với `hidden_dim = 16`, mô hình quá chật nên ngay cả câu ngắn cũng chỉ đạt `Short Exact = 0.0250` (`BLEU4 = 0.2150`). Khi tăng lên `hidden_dim = 64`, mô hình dịch hoàn hảo `100%` toàn bộ `40` câu ngắn (`Short Exact = 1.0000`, `BLEU4 = 1.0000`), nhưng trên toàn bộ `40` câu ghép dài `13` token lại rớt xuống `Long Greedy Exact = 0.0000` (`FreeAcc = 0.7014`, `BLEU4 = 0.5266`), và ngay cả Beam Search (`B = 3` trên đủ `40` câu dài) cũng chỉ đạt `Exact = 0.0000`, `BLEU4 = 0.5194`. Ví dụ định tính minh họa rất rõ nguyên nhân: câu nguồn `"cô_giáo nhỏ xem bài_báo hay và sinh_viên trẻ đọc sách lớn ở thư_viện"` được dịch đúng vế đầu (`"the small teacher watches a good article and"`), nhưng sang vế sau vector $c$ kích thước cố định đã quên mất chủ ngữ và động từ nên sinh nhầm thành `"the diligent teacher watches a good book at library"`.

## Khi nào nên sử dụng?

| Tình huống bài toán | Kiến trúc gợi ý | Lý do thực tế |
| --- | --- | --- |
| Chuỗi ngắn đến trung bình, hệ thống nhẹ trên CPU hoặc nhúng | Seq2Seq GRU / LSTM có `pack_padded_sequence` | Ít tham số, suy luận tự hồi quy nhanh với kích thước ẩn vừa phải |
| Chuỗi nguồn dài hoặc nhiều mệnh đề phức tạp | Seq2Seq kết hợp Attention (bài `nlp-08`) hoặc Transformer | Giải phóng nút thắt cổ chai vector $c$ cố định, cho phép căn chỉnh trực tiếp từng vị trí nguồn |
| Dữ liệu rất lớn cần tốc độ huấn luyện cao trên GPU | Transformer Encoder-Decoder | Loại bỏ phụ thuộc tuần tự trong Encoder, huấn luyện song song toàn bộ chuỗi |
| Ánh xạ 1-đối-1 cùng độ dài giữa đầu vào và đầu ra | BiRNN / BiLSTM (+ CRF) như bài `nlp-06` | Không cần sinh tự hồi quy hay tích lũy Exposure Bias |

## Lỗi thường gặp

- **Quên `pack_padded_sequence` (hoặc không cắt tại `src_lens - 1`) ở Encoder**: Nếu để GRU đọc qua cả các token `<pad>`, trạng thái ẩn cuối cùng của câu ngắn bị trôi dần theo số lượng `<pad>` trong batch, làm kết quả phụ thuộc vào kích thước batch và câu dài nhất đi kèm.
- **Lệch pha `tgt_in` và `tgt_out` khi chuẩn bị dữ liệu**: Đặt `<eos>` vào `tgt_in` hoặc quên `<bos>` ở đầu `tgt_in` khiến Decoder học ánh xạ đồng nhất $y_t \mapsto y_t$ (chép lại đầu vào) thay vì dự đoán token kế tiếp $y_{t-1} \mapsto y_t$.
- **Quên `ignore_index=PAD_ID` trong hàm mất mát Decoder**: Làm sai lệch giá trị loss trung bình và lãng phí năng lực mô hình vào việc dự đoán `<pad>`.
- **Đánh giá mô hình Seq2Seq chỉ bằng Teacher-Forcing Token Accuracy**: Chỉ số này thường cao giả tạo vì mỗi bước đều được chỉnh về đáp án đúng; luôn phải đo bằng giải mã tự hồi quy hoàn chỉnh (Exact Match, BLEU, hoặc chrF/ROUGE).
- **Thiếu điều kiện dừng `max_len` khi suy luận**: Nếu mô hình chưa học chắc cách sinh `<eos>`, vòng lặp giải mã tự hồi quy sẽ lặp vô tận các cụm từ quen thuộc nếu không chặn bởi `max_len`.

## Bài tập

Hoàn thành bốn câu hỏi trắc nghiệm kiểm tra quy tắc dịch pha `tgt_in`/`tgt_out`, tính tay Masked Cross-Entropy, bản chất của Exposure Bias và chuẩn hóa độ dài Beam Search; sau đó hoàn thiện bài tập lập trình `nlp-07-ex1` cài đặt ba hàm `build_seq2seq_batch_masks`, `masked_seq_cross_entropy` và `beam_search_decode` bằng NumPy thuần.

## Tóm tắt

- **Seq2Seq (Encoder-Decoder)** ánh xạ chuỗi nguồn $x_{1:T_x}$ sang chuỗi đích $y_{1:T_y}$ có độ dài và trật tự khác nhau thông qua vector ngữ cảnh $c$ và 4 token đặc biệt (`<pad>`, `<bos>`, `<eos>`, `<unk>`).
- **Padding Mask** cần thiết ở cả Encoder (`pack_padded_sequence`) để bảo toàn trạng thái ẩn lẫn Decoder (`ignore_index=PAD_ID`) để tính đúng mất mát.
- **Teacher Forcing** tăng tốc hội tụ lúc huấn luyện nhưng gây ra **Exposure Bias** khi tự hồi quy; Scheduled Sampling và Beam Search giúp giảm thiểu phần nào sai lệch này.
- Việc nén toàn bộ câu nguồn vào một vector $c$ cố định tạo ra **nút thắt cổ chai thông tin** trên câu dài, là lý do trực tiếp ta cần cơ chế Attention ở bài `nlp-08`.

## Tài liệu tham khảo

- Giáo trình *Speech and Language Processing* (nguồn `slp3`, Daniel Jurafsky và James H. Martin, bản nháp web ấn bản thứ 3), Chương về *Encoder-Decoder Models, Attention, and Contextual Embeddings* tại https://web.stanford.edu/~jurafsky/slp3/.
- Giáo trình *Dive into Deep Learning* (nguồn `d2l`, Aston Zhang, Zachary C. Lipton, Mu Li, Alexander J. Smola), Chương 10 *Modern Recurrent Neural Networks* (mục *Sequence-to-Sequence Learning* và *Beam Search*) tại https://d2l.ai/.
