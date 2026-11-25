---
id: nlp-08
slug: attention-for-nlp
course: natural-language-processing
order: 8
title: Attention trong bài toán NLP
englishTitle: Attention for NLP
difficulty: intermediate
estimatedMinutes: 30
prerequisites: [dl-18, nlp-07]
tags: [attention, alignment, padding-mask]
sources: [slp3, d2l]
playground: null
isSupplementary: false
---

## Mục tiêu bài học

Sau bài học này, bạn sẽ hiểu cách gắn cơ chế Attention từ `dl-18` trực tiếp vào kiến trúc Encoder-Decoder (`nlp-07`) để giải quyết các bài toán xử lý ngôn ngữ tự nhiên thực tế:

1. Phân tích được cách **Cross-Attention** thay thế vector ngữ cảnh cố định của Seq2Seq bằng một vector ngữ cảnh động $c_t$ riêng cho từng bước giải mã $t$.
2. Thiết lập và giải thích được **ma trận Alignment** $A \in \mathbb{R}^{T_y \times T_x}$, đọc ra được các mẫu căn chỉnh thẳng hàng lẫn đảo trật tự từ giữa hai ngôn ngữ (như Việt sang Anh).
3. Cài đặt chính xác **Padding Mask** trước hàm Softmax cho bài toán chuỗi có độ dài biến thiên, đồng thời chứng minh vì sao che sau Softmax làm sai lệch phân phối trọng số.
4. Phân biệt được vai trò của **Teacher Forcing** và hiện tượng **Exposure Bias** trong mô hình Seq2Seq có tích hợp Attention, từ đó huấn luyện và đánh giá thành công mô hình dịch cụm câu Việt-Anh trên CPU.

## Kiến thức cần biết

Bài học này nối liền hai nền tảng bạn vừa hoàn thành ở `dl-18` và `nlp-07`:

- **Truy vấn, Khóa, Giá trị và Scaled Dot-Product Attention (`dl-18`)**: Mỗi truy vấn $q$ đối chiếu với tập khóa $K$ qua điểm tương đồng, chuẩn hóa bằng Softmax có kèm mặt nạ mask để tính tổng có trọng số trên tập giá trị $V$.
- **Kiến trúc Sequence-to-Sequence và Teacher Forcing (`nlp-07`)**: Bộ mã hóa (Encoder) đọc chuỗi nguồn $x_1, \dots, x_{T_x}$ và bộ giải mã (Decoder) sinh từng token $y_t$ tự hồi quy theo phân phối $P(y_t \mid y_{<t}, x_{1:T_x})$. Khi huấn luyện bằng Teacher Forcing, đầu vào bước $t$ của Decoder nhận nhãn chuẩn $y_{t-1}$ thay vì token tự dự đoán $\hat{y}_{t-1}$.

## Bài toán cần giải quyết

Ở bài `nlp-07`, mô hình Seq2Seq cơ bản nén toàn bộ câu nguồn độ dài $T_x$ vào đúng một vector trạng thái ẩn cuối cùng của Encoder để truyền sang Decoder. Cách nén này gặp hai trở ngại rất rõ khi áp dụng vào bài toán NLP như dịch máy hay tóm tắt văn bản:

Thứ nhất, thông tin đầu câu dễ bị ghi đè hoặc phai mờ dần khi câu nguồn dài ra, khiến chất lượng dịch tụt mạnh ở phần cuối câu hoặc ở các câu nhiều mệnh đề. Thứ hai, hai ngôn ngữ thường có **trật tự từ khác nhau**. Chẳng hạn cụm tiếng Việt `"mèo đen nhỏ"` đặt danh từ `"mèo"` đứng trước các tính từ `"đen"`, `"nhỏ"`, nhưng khi dịch sang tiếng Anh lại phải đảo thành `"small black cat"`. Nếu Decoder chỉ nhận một vector tóm tắt bất biến cho mọi bước sinh từ, mô hình rất khó lần ngược lại đúng vị trí tính từ hay danh từ ở đầu vào tại từng thời điểm sinh từ.

Bên cạnh đó, trong thực tế huấn luyện theo mini-batch, các câu nguồn có độ dài khác nhau nên buộc phải đệm thêm token `<pad>` cho bằng độ dài lớn nhất $T_x$. Nếu tầng Attention không loại bỏ các vị trí `<pad>`, bộ giải mã có thể chia bớt trọng số chú ý cho phần đệm vô nghĩa, làm nhiễu vector ngữ cảnh.

## Ý tưởng cốt lõi

### Vector ngữ cảnh động và ma trận Alignment

Thay vì ép Encoder tóm tắt cả câu thành một vector tĩnh duy nhất, cơ chế **Cross-Attention** giữ lại toàn bộ dãy trạng thái ẩn của Encoder $H^{\text{enc}} = [h_1, h_2, \dots, h_{T_x}]$. Khi dùng bộ mã hóa hai chiều như BiGRU hoặc BiLSTM, mỗi vector $h_j = [\overrightarrow{h}_j ; \overleftarrow{h}_j]$ mang trọn vẹn ngữ cảnh cả bên trái lẫn bên phải của token nguồn $x_j$.

Tại mỗi bước giải mã $t$, trạng thái trước đó của Decoder đóng vai trò **Query**, còn toàn bộ dãy $H^{\text{enc}}$ đóng vai trò cả **Key** lẫn **Value**. Decoder tự tính một bộ trọng số chú ý $\alpha_{t, 1}, \dots, \alpha_{t, T_x}$ để trả lời câu hỏi: *"Để sinh từ đích thứ $t$, tôi cần tập trung vào những token nguồn nào?"*. Tổng có trọng số $c_t = \sum_{j=1}^{T_x} \alpha_{t,j} h_j$ tạo ra một **vector ngữ cảnh động** riêng cho bước $t$.

Khi ghép các hàng $\alpha_t$ qua đủ $T_y$ bước giải mã, ta thu được **ma trận Alignment** $A \in \mathbb{R}^{T_y \times T_x}$. Mỗi ô $\alpha_{t,j}$ cho biết mức độ liên kết mềm giữa token đích $y_t$ và token nguồn $x_j$. Trên các cặp ngôn ngữ có cấu trúc tương đồng, các ô sáng nhất thường nằm gần đường chéo chính; còn ở cặp từ có đảo trật tự như `"mèo đen nhỏ"` sang `"small black cat"`, các trọng số cao tạo thành đường chéo phụ hướng từ phải sang trái.

![Sơ đồ Cross-Attention, Padding Mask và Ma trận Alignment trong Seq2Seq](/diagrams/nlp-08.svg)

### Padding Mask, Teacher Forcing và Exposure Bias

Khi ghép nhiều câu dài ngắn khác nhau vào cùng batch, ta dùng một mặt nạ nhị phân đánh dấu vị trí nào là token thật (`True`) và vị trí nào là `<pad>` (`False`). Quy tắc bắt buộc là phải gán điểm Alignment tại mọi cột `<pad>` bằng $-\infty$ **trước** khi đưa qua hàm Softmax. Nhờ $\exp(-\infty) = 0$, toàn bộ trọng số trên `<pad>` triệt tiêu về đúng `0`, đồng thời tổng trọng số trên các token thật vẫn giữ nguyên bằng `1`.

Cuối cùng, Attention không tự động xóa bỏ hiện tượng **Exposure Bias** bắt nguồn từ Teacher Forcing (`nlp-07`). Trong lúc huấn luyện bằng Teacher Forcing, Decoder nhận từ chuẩn $y_{t-1}$ nên trạng thái truy vấn $s_{t-1}$ luôn đi đúng quỹ đạo, giúp ma trận Alignment hội tụ rất nhanh. Tuy nhiên, khi suy luận tự hồi quy trên câu mới, nếu bước trước sinh nhầm một token $\hat{y}_{t-1} \ne y_{t-1}$, vector truy vấn $s_{t-1}$ bị lệch có thể kéo trọng số Attention chú ý nhầm chỗ ở bước tiếp theo, dẫn đến lỗi lặp từ hoặc bỏ sót cụm từ.

## Công thức toán học

### Điểm Alignment trong Bahdanau và Luong Attention

Cho dãy trạng thái ẩn của Encoder $h_1, \dots, h_{T_x} \in \mathbb{R}^{d_{\text{enc}}}$ (với BiGRU có kích thước ẩn mỗi chiều là $d_h$ thì $d_{\text{enc}} = 2d_h$) và trạng thái Decoder trước bước cập nhật $t$ là $s_{t-1} \in \mathbb{R}^{d_{\text{dec}}}$. Có hai cách phổ biến để tính điểm tương đồng thô $e_{t, j} \in \mathbb{R}$ giữa truy vấn $s_{t-1}$ và khóa $h_j$:

1. **Bahdanau Attention (Additive Attention)**: dùng mạng một tầng ẩn với hàm kích hoạt $\tanh$:

$$
e_{t, j} = v_a^\top \tanh\!\big(W_s s_{t-1} + W_h h_j\big)
$$

Trong đó $W_s \in \mathbb{R}^{d_a \times d_{\text{dec}}}$, $W_h \in \mathbb{R}^{d_a \times d_{\text{enc}}}$ và $v_a \in \mathbb{R}^{d_a}$ là các tham số học được, $d_a$ là kích thước không gian chú ý trung gian.

2. **Luong General và Scaled Dot-Product Cross-Attention**: dùng phép nhân song tuyến tính hoặc tích vô hướng sau phép chiếu như trong `dl-18`:

$$
e_{t, j} = s_t^\top W_a h_j \qquad \text{hoặc} \qquad e_{t, j} = \frac{(W_Q^\top s_t)^\top (W_K^\top h_j)}{\sqrt{d_k}}
$$

Trong đó $W_a \in \mathbb{R}^{d_{\text{dec}} \times d_{\text{enc}}}$, hoặc $W_Q \in \mathbb{R}^{d_{\text{dec}} \times d_k}$ và $W_K \in \mathbb{R}^{d_{\text{enc}} \times d_k}$ chiếu hai chuỗi về cùng chiều $d_k$ (với $s_t \in \mathbb{R}^{d_{\text{dec}}}, h_j \in \mathbb{R}^{d_{\text{enc}}}$ là vector cột; khi cài đặt dạng vector hàng theo batch trên PyTorch thì tương ứng $(s_t W_Q)(h_j W_K)^\top / \sqrt{d_k}$). Lưu ý khác biệt nhỏ về thứ tự tính: Bahdanau dùng $s_{t-1}$ trước khi cập nhật GRU ở bước $t$, còn Luong cập nhật $s_t$ trước rồi mới tính Attention.

### Chuẩn hóa trọng số có Padding Mask và sinh từ

Gọi $m_j \in \{0, 1\}$ là mặt nạ nguồn ($m_j = 1$ nếu $x_j \ne \text{\texttt{<pad>}}$ và $m_j = 0$ nếu $x_j = \text{\texttt{<pad>}}$), với giả định mỗi câu có ít nhất một token thật ($\sum_{k=1}^{T_x} m_k \ge 1$) để mẫu số Softmax luôn dương. Điểm thô có mặt nạ $\tilde{e}_{t, j}$ và phân phối trọng số Alignment $\alpha_{t, j}$ được tính như sau:

$$
\tilde{e}_{t, j} = \begin{cases} e_{t, j} & \text{nếu } m_j = 1 \\ -\infty & \text{nếu } m_j = 0 \end{cases}, \qquad \alpha_{t, j} = \frac{\exp(\tilde{e}_{t, j})}{\sum_{k=1}^{T_x} \exp(\tilde{e}_{t, k})}
$$

Vector ngữ cảnh động $c_t \in \mathbb{R}^{d_{\text{enc}}}$ là trung bình có trọng số của các trạng thái Encoder:

$$
c_t = \sum_{j=1}^{T_x} \alpha_{t, j} h_j
$$

Khi kết hợp với GRU Decoder trong bài thực hành, bước cập nhật trạng thái và dự đoán phân phối từ vựng đích $P(y_t \mid y_{<t}, x_{1:T_x})$ tại bước $t$ viết dưới dạng vector hàng như sau:

$$
s_t = \text{GRU}\!\big([e(y_{t-1}) \,;\, c_t],\, s_{t-1}\big), \qquad P(y_t \mid y_{<t}, x_{1:T_x}) = \text{softmax}\!\big([s_t \,;\, c_t \,;\, e(y_{t-1})] W_o + b_o\big)
$$

Trong đó $e(y_{t-1}) \in \mathbb{R}^{d_e}$ là embedding của token đầu vào bước $t$ (dùng token thật khi Teacher Forcing hoặc $\hat{y}_{t-1}$ khi suy luận tự hồi quy), $[a \,;\, b]$ ký hiệu phép ghép nối vector theo chiều đặc trưng, $W_o \in \mathbb{R}^{(d_{\text{dec}} + d_{\text{enc}} + d_e) \times \lvert V_{\text{tgt}} \rvert}$ và $b_o \in \mathbb{R}^{\lvert V_{\text{tgt}} \rvert}$. Hàm mất mát trong lúc huấn luyện là Masked Cross-Entropy (`ignore_index=PAD_ID`) bỏ qua toàn bộ vị trí đệm ở chuỗi đích.

### Quy ước tensor trong PyTorch

| Tensor | Kích thước chuẩn | Ý nghĩa và giả định |
| --- | --- | --- |
| `src_ids` | `(N, T_x)` | Chỉ số token nguồn, vị trí dư được đệm bằng `PAD_ID = 0` |
| `src_valid_mask` | `(N, T_x)` | Mặt nạ boolean (`src_ids != PAD_ID`), đảm bảo mỗi câu có ít nhất một token thật |
| `enc_outputs` | `(N, T_x, 2 * d_h)` | Đầu ra BiGRU ở mọi bước thời gian, đóng vai trò cả Key và Value |
| `attn_weights` | `(N, T_y, T_x)` | Ma trận Alignment của cả batch; hàng $t$ có tổng bằng `1` trên các cột thật |
| `context_t` | `(N, 2 * d_h)` | Vector ngữ cảnh động tại bước $t$, tách riêng cho từng mẫu trong batch |
| `logits` | `(N, T_y, V_tgt)` | Điểm thô chưa qua Softmax cho toàn bộ từ vựng đích |

## Ví dụ tính bằng tay

Xét một câu nguồn ngắn có `T_x = 4` gồm 3 từ thật và 1 vị trí đệm cuối câu: `["mèo", "đen", "nhỏ", "<pad>"]`. Mặt nạ hợp lệ là $m = [1, 1, 1, 0]$.

Giả sử tại bước sinh từ `"black"`, bộ giải mã tính ra dãy điểm tương đồng thô $e_t = [1.0,\; 3.0,\; 0.5,\; 4.0]$ (vị trí `<pad>` ngẫu nhiên có điểm thô cao `4.0` do bias của lớp chiếu), và các vector giá trị Encoder tương ứng là:

$$
h_1 = [1,\; 0], \qquad h_2 = [0,\; 2], \qquad h_3 = [2,\; 1], \qquad h_4 = [10,\; 10]
$$

Biết $e^{1.0} \approx 2.7183$, $e^{3.0} \approx 20.0855$, $e^{0.5} \approx 1.6487$ và $e^{4.0} \approx 54.5982$. Ta so sánh ba cách xử lý sau:

**Trường hợp 1: Không dùng Padding Mask.**

Tổng hàm mũ cả 4 vị trí là $2.7183 + 20.0855 + 1.6487 + 54.5982 = 79.0507$. Khi chia cho tổng này:

$$
\alpha^{\text{no\_mask}} \approx [0.0344,\; 0.2541,\; 0.0209,\; 0.6907]
$$

Phần tử `<pad>` hút tới `69.07%` trọng số, kéo vector ngữ cảnh lệch hẳn sang $h_4$:

$$
c^{\text{no\_mask}} \approx 0.0344[1, 0] + 0.2541[0, 2] + 0.0209[2, 1] + 0.6907[10, 10] \approx [6.9828,\; 7.4358]
$$

**Trường hợp 2: Che sai cách bằng cách gán `0` sau Softmax.**

Nếu lấy $\alpha^{\text{no\_mask}}$ rồi nhân `[1, 1, 1, 0]` mà không chuẩn hóa lại, ta thu được:

$$
\alpha^{\text{after}} \approx [0.0344,\; 0.2541,\; 0.0209,\; 0.0]
$$

Tổng các trọng số chỉ còn $0.3093 \ne 1$, làm vector ngữ cảnh bị co nhỏ bất thường:

$$
c^{\text{after}} \approx [0.0761,\; 0.5290]
$$

**Trường hợp 3: Che đúng chuẩn bằng Padding Mask (`-inf` trước Softmax).**

Đặt $\tilde{e}_{t, 4} = -\infty$ nên $\exp(-\infty) = 0$. Tổng hàm mũ chỉ tính trên 3 token thật: $2.7183 + 20.0855 + 1.6487 = 24.4525$. Ta có:

$$
\alpha^{\text{masked}} = \left[\frac{2.7183}{24.4525},\; \frac{20.0855}{24.4525},\; \frac{1.6487}{24.4525},\; 0\right] \approx [0.1112,\; 0.8214,\; 0.0674,\; 0.0]
$$

Tổng trọng số giữ đúng bằng `1.0000`, `82.14%` sự chú ý tập trung chuẩn xác vào từ `"đen"`, và vector ngữ cảnh thu được là:

$$
c^{\text{masked}} \approx 0.1112[1, 0] + 0.8214[0, 2] + 0.0674[2, 1] \approx [0.2460,\; 1.7102]
$$

## Các bước hoạt động

Một chu trình đầy đủ của mô hình Seq2Seq tích hợp Cross-Attention và Padding Mask diễn ra qua năm bước:

1. **Mã hóa nguồn hai chiều**: Đưa `src_ids` qua `nn.Embedding` và `nn.GRU(..., bidirectional=True)` (kết hợp `pack_padded_sequence` theo độ dài thực `src_lens`) để tạo tensor trạng thái `enc_outputs` dạng `(N, T_x, 2 * d_h)` và trạng thái khởi tạo $s_0$ cho Decoder.
2. **Tạo Padding Mask nguồn**: Xây dựng mặt nạ boolean `valid_mask = (src_ids != PAD_ID)` kích thước `(N, T_x)`. Với những thành phần chỉ phụ thuộc Encoder như `W_h(enc_outputs)`, có thể tính trước một lần ngoài vòng lặp giải mã để tiết kiệm phép nhân ma trận.
3. **Tính điểm Alignment và trọng số tại bước $t$**: Dùng trạng thái Decoder $s_{t-1}$ chiếu qua `W_s`, cộng phát sóng với `W_h(enc_outputs)`, đi qua $\tanh$ và `v_a` để lấy điểm thô `(N, T_x)`. Gán `-inf` tại các cột có `~valid_mask` rồi chạy Softmax để thu vector $\alpha_t$.
4. **Tổng hợp ngữ cảnh và cập nhật Decoder**: Tính $c_t = \sum_j \alpha_{t,j} h_j$ bằng `torch.bmm`, ghép `[emb(y_{t-1}), c_t]` đưa vào `GRUCell` để cập nhật $s_t$, sau đó chiếu qua lớp tuyến tính để dự đoán logits bước $t$.
5. **Huấn luyện và giải mã suy luận**: Khi huấn luyện dùng Teacher Forcing với `CrossEntropyLoss(ignore_index=PAD_ID)`. Khi suy luận dùng giải mã tự hồi quy bắt đầu từ `<bos>` đến khi gặp `<eos>`, đồng thời lưu lại $\alpha_t$ qua các bước để vẽ hoặc phân tích ma trận Alignment.

## Đọc hiểu code mẫu

File `examples/natural-language-processing/nlp-08.py` cài đặt ba phần thực nghiệm hoàn chỉnh và chạy toàn bộ trên CPU với `SEED = 42`:

- **Đoạn `alignment_and_padding_mask`**: Cài đặt `masked_softmax_1d` và `bahdanau_score_matrix` bằng NumPy, đối chiếu trực tiếp với ví dụ tính tay ở trên. Kết quả khớp tuyệt đối: không mask cho `w = [0.0344, 0.2541, 0.0209, 0.6907]` và `c = [6.9828, 7.4358]`; che sau Softmax làm tổng giảm còn `0.3093`; còn Padding Mask `-inf` trước Softmax cho `w = [0.1112, 0.8214, 0.0674, 0.0]` (`sum = 1.0000`, `c = [0.246, 1.7102]`) với sai lệch tối đa so với PyTorch là `0.00e+00`.
- **Các đoạn `attention_decoder_model` và `reordering_experiment`**: Tạo bộ dữ liệu song ngữ Việt-Anh có độ dài biến thiên (`5` đến `8` token, `240` câu train và `80` câu validation chưa từng thấy) yêu cầu đảo trật tự cụm danh từ và hai tính từ (ví dụ `"mèo nâu nhỏ"` thành `"small brown cat"`). Sau `20` epoch huấn luyện với cùng `emb_dim = 24`, `hidden_dim = 32`:
  - `PlainSeq2Seq` (chỉ nén một vector cuối từ Encoder) đạt `tok_acc = 0.8159` dưới Teacher Forcing, nhưng khi chạy Autoregressive tự hồi quy tụt xuống `tok_acc = 0.7207` (biểu hiện rõ của Exposure Bias), tỷ lệ khớp cả câu `exact_seq = 0.0875` và trên các câu dài từ `7` token trở lên chỉ đạt `0.0435`.
  - `AttnSeq2Seq` (BiGRU + Bahdanau Cross-Attention + Padding Mask) đạt `tok_acc = 1.0000`, `exact_seq = 1.0000` và `long_seq(>=7) = 1.0000` ở cả chế độ Teacher Forcing lẫn Autoregressive.
  - Trên câu validation `"mèo nâu nhỏ chạy trong nhà"`, `PlainSeq2Seq` dịch sai phần cuối thành `"small brown cat runs near table"`, trong khi `AttnSeq2Seq` dịch đúng `"small brown cat runs in house"`. Ma trận Alignment in ra cho thấy rõ bước sinh `"small"` tập trung `0.586` vào `"nhỏ"`, `"brown"` tập trung `0.899` vào `"nâu"`, `"cat"` tập trung `0.836` vào `"mèo"`, `"runs"` tập trung `0.982` vào `"chạy"`, còn cả hai cột `<pad>` nhận đúng trọng số `0.000`. Một chi tiết đáng chú ý là tại bước sinh `"house"`, trọng số lại dồn vào `"trong"` (`0.961`) thay vì `"nhà"` (`0.036`): vì BiGRU đã mã hóa ngữ cảnh cụm `"trong nhà"` vào trạng thái ẩn của `"trong"`, nên Decoder có thể truy xuất thông tin của cả cụm chỉ qua một vị trí khóa lân cận.
- **Đoạn `attention_mask_leakage_test`**: Thay toàn bộ trạng thái Encoder ở các vị trí `<pad>` trên một câu dài `5` token (đệm lên `8`) bằng giá trị nhiễu cực lớn `+50.0`. Khi bật Padding Mask, sai lệch đầu ra logits và ma trận Alignment đều bằng `0.00e+00` và tổng trọng số trên `<pad>` bằng `0.000000`. Ngược lại, khi tắt Padding Mask, `max|delta_logits|` vọt lên `173.4834` và phần đệm hút ngay trọng số chú ý ngay từ bước giải mã đầu tiên.

## Khi nào nên sử dụng?

| Kiến trúc / Cơ chế | Trường hợp phù hợp | Đánh đổi và lưu ý triển khai |
| --- | --- | --- |
| Seq2Seq không Attention (`nlp-07`) | Chuỗi rất ngắn (dưới 5 token), ít đảo trật tự từ, bộ nhớ cực kỳ hạn chế | Đơn giản, tốc độ suy luận nhanh nhưng mất thông tin nhanh khi câu dài hơn |
| RNN/BiGRU + Bahdanau Cross-Attention | Dịch máy, tóm tắt, chuyển đổi chuỗi có đảo trật tự từ trên tập dữ liệu vừa và nhỏ | Cần lưu `enc_outputs` kích thước `(N, T_x, d_enc)` và vòng lặp theo $T_y$, khó song song hóa như Transformer |
| Scaled Dot-Product Attention (`dl-18`, Transformer) | Tập dữ liệu lớn cần huấn luyện song song toàn chuỗi trên GPU | Tận dụng phép nhân ma trận `QK^T` nhanh hơn Bahdanau MLP khi chuỗi dài hoặc nhiều đầu chú ý |
| Padding Mask (`-inf` trước Softmax) | Mọi bài toán xử lý batch chuỗi độ dài khác nhau | Bắt buộc áp dụng ở mọi bước Cross-Attention và Self-Attention; chi phí tính toán gần như bằng không |

## Lỗi thường gặp

- **Che trọng số `<pad>` sau khi đã chạy Softmax**: Việc nhân `attn_weights * valid_mask` làm mất tính chất tổng phân phối bằng `1`, vì phần mẫu số của Softmax vẫn bị cộng thêm $\exp(e_{t, \text{pad}})$. Luôn gán `-inf` (hoặc giá trị cực tiểu theo `dtype`) vào `scores` trước Softmax.
- **Nhầm chiều phát sóng (broadcasting) của Padding Mask**: Ma trận điểm trong Attention có dạng `(N, T_q, T_k)` còn `valid_mask` của nguồn có dạng `(N, T_k)`. Cần mở rộng thêm trục giữa thành `(N, 1, T_k)` để che theo trục khóa $T_k$, tuyệt đối không che nhầm vào trục truy vấn $T_q$.
- **Diễn giải trọng số Attention như lời giải thích nhân quả tuyệt đối**: Khi dùng BiGRU hoặc BiLSTM làm Encoder, trạng thái ẩn $h_j$ đã trộn ngữ cảnh các từ xung quanh (như ví dụ `"trong"` mang theo thông tin `"nhà"` ở trên). Do đó một trọng số $\alpha_{t,j}$ cao cho thấy Decoder truy xuất thông tin từ vector $h_j$, chứ không phải lúc nào $x_j$ cũng đồng nghĩa 1-đối-1 với $y_t$.
- **Quên truyền `ignore_index=PAD_ID` ở hàm mất mát Decoder**: Bên cạnh Padding Mask cho khóa nguồn ở tầng Attention, chuỗi đích `dec_tgt` cũng chứa `<pad>`. Nếu không bỏ qua `<pad>` trong `CrossEntropyLoss`, mô hình sẽ bị phạt và học dự đoán `<pad>` không cần thiết.
- **Đánh giá mô hình chỉ trên chế độ Teacher Forcing**: Độ chính xác dưới Teacher Forcing thường cao hơn thực tế vì Decoder được nhìn nhãn chuẩn ở bước trước. Luôn kiểm tra chất lượng bằng giải mã tự hồi quy (`greedy_decode` hoặc beam search) để phát hiện sớm tác động của Exposure Bias.

## Bài tập

Hoàn thành bốn câu hỏi trắc nghiệm kiểm tra tính chất ma trận Alignment khi đảo trật tự từ, hành vi của Padding Mask trước và sau Softmax, hiện tượng Exposure Bias và kích thước tensor trong BiGRU-Attention, sau đó cài đặt hoàn chỉnh bài tập lập trình `nlp-08-ex1` viết hai hàm `compute_padding_mask` và `cross_attention_alignment` bằng NumPy.

## Tóm tắt

- **Cross-Attention** giải phóng mô hình Seq2Seq khỏi nút thắt cổ chai một vector cố định bằng cách tính vector ngữ cảnh động $c_t = \sum_{j=1}^{T_x} \alpha_{t,j} h_j$ riêng cho từng bước giải mã.
- **Ma trận Alignment** $A \in \mathbb{R}^{T_y \times T_x}$ ghi lại phân phối chú ý giữa từ đích $t$ và từ nguồn $j$, cho phép mô hình xử lý hiệu quả hiện tượng đảo trật tự từ và câu dài.
- **Padding Mask** bắt buộc phải gán $-\infty$ cho các vị trí `<pad>` **trước** hàm Softmax để triệt tiêu trọng số đệm về `0` mà vẫn bảo toàn tổng phân phối bằng `1` trên các token hợp lệ.
- Kết hợp Attention giúp tăng mạnh độ chính xác khớp toàn câu so với Seq2Seq cơ bản, nhưng khi đánh giá vẫn cần chạy suy luận tự hồi quy để kiểm soát **Exposure Bias** do huấn luyện bằng Teacher Forcing.

## Tài liệu tham khảo

- Giáo trình *Speech and Language Processing* (nguồn `slp3`, Daniel Jurafsky và James H. Martin, bản nháp web ấn bản thứ 3), Chương về *Encoder-Decoder Models, Attention, and Contextual Embeddings* tại https://web.stanford.edu/~jurafsky/slp3/.
- Giáo trình *Dive into Deep Learning* (nguồn `d2l`, Aston Zhang và cộng sự), Chương 11, Mục 11.4: *The Bahdanau Attention Mechanism* tại https://d2l.ai/.
