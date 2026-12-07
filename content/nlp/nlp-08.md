---
id: nlp-08
slug: attention-for-nlp
course: nlp
order: 12
title: "Chuyên sâu: Attention Bahdanau và Luong trong dịch máy"
englishTitle: "Optional Deep Dive: Bahdanau & Luong Attention"
difficulty: intermediate
estimatedMinutes: 13
prerequisites:
  - dl-18
tags:
  - attention
  - alignment
sources:
  - slp3
  - d2l
libraries:
  - torch
objectives:
  - Hiểu cách Attention căn gióng trực tiếp bước giải mã với từng vị trí nguồn.
playground: null
isSupplementary: true
---

<!-- tier:quick -->

## Bài toán thực tế

**Cross-Attention** là cơ chế cho phép Decoder ở mỗi bước giải mã tự động tra cứu lại toàn bộ dãy trạng thái ẩn của Encoder để tổng hợp **vector ngữ cảnh động** $c_t$ thay cho một vector tĩnh duy nhất.

Cơ chế này giải quyết trực tiếp hai nút thắt của Seq2Seq cơ bản (`nlp-07`): thông tin bị phai mờ trên câu dài và hiện tượng **đảo trật tự từ** giữa các ngôn ngữ (như `"mèo đen nhỏ"` trong tiếng Việt dịch sang `"small black cat"` trong tiếng Anh).

## Lý thuyết đủ dùng

![Sơ đồ Cross-Attention, Padding Mask và Ma trận Alignment trong Seq2Seq](/diagrams/nlp-08.svg)

**Quan sát hình:** Encoder giữ lại toàn bộ $h_1, \dots, h_{T_x}$; Decoder dùng trạng thái $s_{t-1}$ làm Query tính điểm tương thích, gán $-\infty$ tại `<pad>` **trước** Softmax để trọng số đệm bằng `0.000`, rồi kết hợp thành **ma trận Alignment** căn chỉnh chéo phụ khi dịch đảo trật tự.

Trọng số chú ý $\alpha_{t, j}$ sau khi che `<pad>` và vector ngữ cảnh động $c_t$ tại bước $t$ là:

$$
\alpha_{t, j} = \operatorname{softmax}_j(\tilde{e}_{t, j}), \qquad c_t = \sum_{j=1}^{T_x} \alpha_{t, j} h_j
$$

Với $\tilde{e}_{t, j} = -\infty$ ở vị trí `<pad>`, trọng số đệm về đúng `0` mà tổng các token thật vẫn giữ đúng `1`. Nếu che sau Softmax, tổng trọng số giảm dưới `1` và gradient từ `<pad>` vẫn rò rỉ vào mô hình.

**Khi nào nên dùng và không nên dùng:**

| Cơ chế | Nên dùng khi | Không nên dùng khi |
| --- | --- | --- |
| BiGRU + Bahdanau Cross-Attention | Dịch máy/chuyển chuỗi độ dài vừa và nhỏ có đảo trật tự từ, cần quan sát ma trận Alignment | Tập lớn trên GPU cần song song hóa toàn chuỗi (chuyển sang Multi-Head Self-Attention của Transformer ở `nlp-10`) |
| Seq2Seq thuần không Attention | Chuỗi cực ngắn (< 5 token) ít đảo trật tự | Câu dài hoặc khác cấu trúc ngữ pháp giữa nguồn và đích |

## Thư viện sử dụng

| Thư viện | Công dụng trong bài toán | API chính | Input / Output | Tham số & lỗi phổ biến | Thay thế khi cần |
| --- | --- | --- | --- | --- | --- |
| `torch` | Xây dựng lớp `BahdanauAttention`, `AttnSeq2Seq` (BiGRU) và áp Padding Mask | `scores.masked_fill(~valid_mask, float("-inf"))`, `torch.bmm` | Input: `enc_outputs` `(N, T_x, 2*d_h)`, `dec_state`; Output: `context_t`, `attn_weights` | Đặt mặt nạ sau `torch.softmax` thay vì trước Softmax; quên tính trước `W_h(enc_outputs)` làm chậm vòng lặp | `nn.MultiheadAttention(batch_first=True)` |
| `numpy` | Tính kiểm chứng đối chiếu ma trận Alignment bằng tay và kiểm tra rò rỉ `<pad>` | `np.where`, `np.exp`, `np.matmul` | Input: `Q`, `K`, `V`, `valid_key_mask`; Output: trọng số Alignment chính xác | Tràn số `exp()` khi quên trừ `max` theo trục khóa | `scipy.special.softmax` |

## Workflow thực tế

1. **Mã hóa nguồn hai chiều qua BiGRU**: dùng `pack_padded_sequence` để tạo `enc_outputs` kích thước `(N, T_x, 2 * d_h)`.
2. **Tạo mặt nạ hợp lệ và cache chiếu khóa**: đặt `valid_mask = (src_ids != PAD_ID)` và tính sẵn `W_h(enc_outputs)` một lần trước vòng lặp giải mã.
3. **Mask `-inf` trước Softmax ở mọi bước $t$**: dùng `scores.masked_fill(~valid_mask, float("-inf"))` bảo đảm cột `<pad>` bằng `0.0`.
4. **Cập nhật ngữ cảnh động $c_t$ và đầu ra**: tính $c_t = \sum_j \alpha_{t, j} h_j$ bằng `torch.bmm`, ghép `[emb(y_{t-1}), c_t]` qua `GRUCell`.
5. **Kiểm tra rò rỉ `<pad>` và đánh giá tự hồi quy**: tiêm giá trị nhiễu lớn vào `<pad>` và kiểm tra `max|delta_logits| == 0.0` trước khi chốt mô hình.

## Tổng kết nhanh

- **Cross-Attention** thay vector ngữ cảnh tĩnh của Seq2Seq bằng vector ngữ cảnh động $c_t = \sum_{j=1}^{T_x} \alpha_{t, j} h_j$ riêng cho từng bước giải mã.
- **Ma trận Alignment** $A \in \mathbb{R}^{T_y \times T_x}$ ghi lại liên kết mềm giữa từ đích và từ nguồn, xử lý tự nhiên hiện tượng đảo trật tự từ (`exact_seq` tăng từ `0.0875` ở `PlainSeq2Seq` lên `1.0000` ở `AttnSeq2Seq`).
- **Padding Mask** bắt buộc phải gán $-\infty$ vào vị trí `<pad>` **trước** hàm Softmax (mask chuẩn giữ `max|delta_logits| = 0.00e+00` trước nhiễu `+50.0`, còn thiếu mask vọt sai lệch tới `173.4834`).
- Attention giải quyết nút thắt độ dài nhưng không tự xóa **Exposure Bias**, nên vẫn cần đánh giá bằng giải mã tự hồi quy.

<!-- tier:practice -->

## Vector ngữ cảnh động, Alignment và Padding Mask

Nối tiếp cơ chế Query-Key-Value ở `dl-18` và kiến trúc Encoder-Decoder cùng Teacher Forcing ở `nlp-07`, Cross-Attention biến vector ngữ cảnh $c$ từ hằng số cố định thành hàm động theo từng bước $t$. Khi Encoder là BiGRU hai chiều kích thước ẩn $d_h$ mỗi nhánh, mỗi vector $h_j = [\overrightarrow{h}_j ; \overleftarrow{h}_j] \in \mathbb{R}^{2d_h}$ đã chứa ngữ cảnh cả hai phía của từ nguồn $x_j$.

Để tính điểm tương đồng thô $e_{t, j}$ giữa truy vấn Decoder và khóa Encoder $h_j$, có hai công thức kinh điển:

- **Bahdanau Attention (Additive Attention):** Dùng trạng thái trước cập nhật $s_{t-1} \in \mathbb{R}^{d_{\text{dec}}}$ đi qua một lớp $\tanh$ kích thước $d_a$:

$$
e_{t, j} = v_a^\top \tanh\!\big(W_s s_{t-1} + W_h h_j\big)
$$

- **Luong General / Scaled Dot-Product Cross-Attention:** Cập nhật $s_t$ trước rồi nhân song tuyến tính $e_{t, j} = s_t^\top W_a h_j$ hoặc chiếu về cùng chiều $d_k$ để tính $\frac{(W_Q^\top s_t)^\top (W_K^\top h_j)}{\sqrt{d_k}}$.

Với mặt nạ nguồn $m_j \in \{0, 1\}$ (`1` ở token thật, `0` ở `<pad>`, giả định $\sum m_k \ge 1$), ta gán $-\infty$ tại $m_j = 0$ **trước** Softmax rồi tổng hợp ngữ cảnh động $c_t$ và cập nhật GRU Decoder:

$$
\tilde{e}_{t, j} = \begin{cases} e_{t, j} & \text{nếu } m_j = 1 \\ -\infty & \text{nếu } m_j = 0 \end{cases}, \qquad \alpha_{t, j} = \frac{\exp(\tilde{e}_{t, j})}{\sum_{k=1}^{T_x} \exp(\tilde{e}_{t, k})}, \qquad c_t = \sum_{j=1}^{T_x} \alpha_{t, j} h_j
$$

$$
s_t = \text{GRU}\!\big([e(y_{t-1}) \,;\, c_t],\, s_{t-1}\big), \qquad P(y_t \mid y_{<t}, x_{1:T_x}) = \text{softmax}\!\big([s_t \,;\, c_t \,;\, e(y_{t-1})] W_o + b_o\big)
$$

Trong PyTorch (`batch_first=True`), quy ước kích thước tensor của mô hình BiGRU-Attention như sau:

| Tensor | Kích thước chuẩn | Ý nghĩa và giả định |
| --- | --- | --- |
| `src_ids` / `src_valid_mask` | `(N, T_x)` | Chỉ số nguồn (`PAD_ID = 0`) và mặt nạ boolean `src_ids != PAD_ID` |
| `enc_outputs` | `(N, T_x, 2 * d_h)` | Đầu ra BiGRU mọi bước thời gian, đóng vai trò Key và Value |
| `attn_weights` | `(N, T_y, T_x)` | Ma trận Alignment; mỗi hàng cộng lại bằng `1` trên các cột thật |
| `context_t` / `logits` | `(N, 2 * d_h)` / `(N, T_y, V_tgt)` | Ngữ cảnh động tại bước $t$ và điểm thô trước Softmax |

**Ví dụ tính bằng tay:** Xét câu nguồn `["mèo", "đen", "nhỏ", "<pad>"]` với $m = [1, 1, 1, 0]$, điểm thô $e_t = [1.0, 3.0, 0.5, 4.0]$ ($e^{1.0} \approx 2.7183$, $e^{3.0} \approx 20.0855$, $e^{0.5} \approx 1.6487$, $e^{4.0} \approx 54.5982$) và giá trị $h_1=[1,0], h_2=[0,2], h_3=[2,1], h_4=[10,10]$:
- **Không mask:** `<pad>` hút `69.07%` trọng số ($\alpha = [0.0344, 0.2541, 0.0209, 0.6907]$), kéo lệch $c \approx [6.9828, 7.4358]$.
- **Che sai sau Softmax:** Nhân $\alpha$ với `[1, 1, 1, 0]` cho $[0.0344, 0.2541, 0.0209, 0.0]$, tổng chỉ còn `0.3093` nên $c$ bị co nhỏ bất thường về $[0.0761, 0.5290]$.
- **Mask chuẩn (`-inf` trước Softmax):** $\exp(-\infty) = 0$, mẫu số chỉ còn $24.4525$, cho $\alpha^{\text{masked}} \approx [0.1112, 0.8214, 0.0674, 0.0]$ (tổng bằng `1.0000`, dồn `82.14%` vào `"đen"`) và $c^{\text{masked}} \approx [0.2460, 1.7102]$.

## Giải thích code mẫu theo khối

File [nlp-08.py](file:///examples/nlp/nlp-08.py) cài đặt hoàn chỉnh Seq2Seq + Bahdanau Cross-Attention chạy CPU qua 4 khối:

- **Khối `alignment_and_padding_mask`**: đối chiếu 3 kịch bản masking (không mask, che sau Softmax, và mask `-inf` trước Softmax) giữa NumPy và PyTorch với sai lệch `0.00e+00`, kèm phép kiểm ma trận điểm Bahdanau `2x3`.
- **Khối `attention_decoder_model`**: xây dựng tập câu đảo trật tự Việt-Anh và lớp `BahdanauAttention` có `enc_proj_cache` chiếu sẵn khóa `W_h(enc_outputs)` ngoài vòng lặp cùng `AttnSeq2Seq`.
- **Khối `reordering_experiment`**: huấn luyện đối chiếu `PlainSeq2Seq` vs `AttnSeq2Seq` trên `240` câu Train / `80` câu Val và in ma trận Alignment chi tiết cho câu `"mèo nâu nhỏ chạy trong nhà"`.
- **Khối `attention_mask_leakage_test`**: thay thế giá trị tại các vị trí `<pad>` bằng `+50.0` để đo mức độ rò rỉ sang logits khi bật và khi tắt Padding Mask.

## Đọc kết quả thực tế

Khi chạy `examples/nlp/nlp-08.py`, toàn bộ số liệu thực nghiệm ghi nhận như sau:

```text
=== Kiểm chứng ví dụ tính tay (Padding Mask & Context Vector) ===
Source tokens       : ['mèo', 'đen', 'nhỏ', '<pad>']
Raw alignment scores: [1.0, 3.0, 0.5, 4.0]
1) Không mask       : w = [0.0344, 0.2541, 0.0209, 0.6907], sum=1.0000, c=[6.9828, 7.4358]
2) Che sau Softmax  : w = [0.0344, 0.2541, 0.0209, 0.0], sum=0.3093, c=[0.0761, 0.529]
3) Mask chuẩn (-inf): w = [0.1112, 0.8214, 0.0674, 0.0], sum=1.0000, c=[0.246, 1.7102]
```

Kết quả đối chiếu trên `80` câu Validation dịch đảo trật tự Việt-Anh:
- `PlainSeq2Seq` (Autoregressive): `tok_acc = 0.7207`, `exact_seq = 0.0875`, `long_seq (>= 7) = 0.0435` (dịch sai câu `"mèo nâu nhỏ chạy trong nhà"` thành `"small brown cat runs near table"`).
- `AttnSeq2Seq` (Autoregressive): đạt `tok_acc = 1.0000`, `exact_seq = 1.0000`, `long_seq (>= 7) = 1.0000` (dịch chính xác `"small brown cat runs in house"`).
- Trong ma trận Alignment của `AttnSeq2Seq`: `small` chú ý `0.586` vào `"nhỏ"`, `brown` chú ý `0.899` vào `"nâu"`, `cat` chú ý `0.836` vào `"mèo"`, `runs` chú ý `0.982` vào `"chạy"`, còn toàn bộ cột `<pad>` bằng đúng `0.000`.
- Kiểm chứng nhiễu `+50.0` tại `<pad>`: có Padding Mask giữ `max|delta_logits| = 0.00e+00`, còn thiếu Padding Mask đẩy sai lệch lên `173.4834`.

## AI Coding Practice

Dùng prompt dưới đây để nhờ AI viết lớp Cross-Attention sạch lỗi rò rỉ padding:

```text
Viết lớp PyTorch BahdanauAttention nhận dec_state (N, dec_dim), enc_outputs (N, T_x, enc_dim) và src_valid_mask (N, T_x). Yêu cầu cache phép chiếu W_h(enc_outputs), đặt float('-inf') tại ~src_valid_mask trước torch.softmax, trả về bộ (context, attn_weights) và viết unit test kiểm tra rằng khi thay enc_outputs[~src_valid_mask] = +50.0 thì context và attn_weights hoàn toàn bất biến (max diff = 0.0).
```

**Checklist kiểm chứng code AI tạo ra trước khi tin tưởng:**
- [ ] `masked_fill(~src_valid_mask, float("-inf"))` có được gọi **trước** `torch.softmax` thay vì nhân mask sau Softmax không?
- [ ] Phát sóng mặt nạ trên Scaled Dot-Product hoặc Bahdanau có đúng trục khóa `T_k` (tức `(N, 1, T_k)`) không?
- [ ] Phép chiếu khóa `W_h(enc_outputs)` có được tính trước ngoài vòng lặp giải mã để giảm chi phí không?
- [ ] Đã viết test bơm giá trị cực lớn vào vị trí `<pad>` để khẳng định `max|delta_context| == 0.0` chưa?

<!-- tier:deep -->

## Kiến thức chuyên sâu (Tùy chọn)

### Toán học của Bahdanau Alignment và chứng minh Padding Mask

Xét phép tính Attention tại bước $t$ với điểm thô $e_{t, j} \in \mathbb{R}$, tập vị trí hợp lệ $\mathcal{V} = \{j : m_j = 1\} \neq \emptyset$ và tập đệm $\mathcal{P} = \{j : m_j = 0\}$.

**1. Chứng minh tính bảo toàn chuẩn hóa và triệt tiêu gradient của Pre-Softmax Masking:** Khi đặt $\tilde{e}_{t, j} = -\infty$ với mọi $j \in \mathcal{P}$, theo quy ước mở rộng $\exp(-\infty) = 0$:

$$
\alpha_{t, j} = \frac{\exp(\tilde{e}_{t, j})}{\sum_{k \in \mathcal{V}} \exp(e_{t, k}) + \sum_{k \in \mathcal{P}} 0} = \begin{cases} \frac{\exp(e_{t, j})}{\sum_{k \in \mathcal{V}} \exp(e_{t, k})} & \text{nếu } j \in \mathcal{V} \\ 0 & \text{nếu } j \in \mathcal{P} \end{cases}
$$

Do đó $\sum_{j \in \mathcal{V}} \alpha_{t, j} = 1$ chính xác tuyệt đối và $c_t = \sum_{j \in \mathcal{V}} \alpha_{t, j} h_j$ **hoàn toàn độc lập** với giá trị $h_j$ tại mọi $j \in \mathcal{P}$, kéo theo $\frac{\partial c_t}{\partial h_j} = \mathbf{0}$ và $\frac{\partial \alpha_{t, k}}{\partial e_{t, j}} = 0$ với mọi $j \in \mathcal{P}$. Ngược lại, nếu che sau Softmax ($\alpha^{\text{after}}_j = m_j \alpha^{\text{raw}}_j$), mẫu số $Z_{\text{all}} = \sum_{k \in \mathcal{V}} e^{e_{t, k}} + \sum_{k \in \mathcal{P}} e^{e_{t, k}}$ vẫn giữ nguyên phần tử đệm, làm tổng $\sum_{j \in \mathcal{V}} \alpha^{\text{after}}_j < 1$ và gradient $\frac{\partial L}{\partial e_{t, p}}$ tại vị trí `<pad>` vẫn khác `0` do phụ thuộc qua $Z_{\text{all}}$.

**2. So sánh Bahdanau MLP với Scaled Dot-Product Attention:** Bahdanau dùng phép cộng phát sóng `W_s s_{t-1} + W_h h_j` tạo tensor trung gian bậc 3 kích thước `(N, T_y, T_x, d_a)`, tốn bộ nhớ $O(N T_y T_x d_a)$ nhưng có tính phi tuyến $\tanh$ linh hoạt khi $d_{\text{dec}} \neq d_{\text{enc}}$ trên tập dữ liệu vừa. Ngược lại, Scaled Dot-Product Attention $\frac{Q K^\top}{\sqrt{d_k}}$ dùng trực tiếp phép nhân ma trận tối ưu trên GPU (BLAS/cuBLAS), chỉ tốn bộ nhớ $O(N T_y T_x)$ cho ma trận điểm, trở thành nền tảng tiêu chuẩn cho kiến trúc Transformer (`dl-19`, `nlp-10`).

## Tài liệu chính thức và tham khảo

- `slp3`: Daniel Jurafsky & James H. Martin, *Speech and Language Processing* (3rd ed.), Chương *Encoder-Decoder Models, Attention, and Contextual Embeddings*.
- `d2l`: Aston Zhang và cộng sự, *Dive into Deep Learning*, Chương 11, Mục 11.4: *The Bahdanau Attention Mechanism*.
