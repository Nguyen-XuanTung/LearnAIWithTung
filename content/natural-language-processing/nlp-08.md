---
id: nlp-08
slug: attention-for-nlp
course: natural-language-processing
order: 8
title: Attention trong bài toán NLP
englishTitle: Attention for NLP
difficulty: intermediate
estimatedMinutes: 13
prerequisites: [dl-18, nlp-07]
tags: [attention, alignment, padding-mask]
sources: [slp3, d2l]
playground: null
isSupplementary: false
---

<!-- tier:quick -->
## Hiểu nhanh

**Cross-Attention** là cơ chế cho phép Decoder ở mỗi bước giải mã tự động tra cứu lại toàn bộ dãy trạng thái ẩn của Encoder để tổng hợp **vector ngữ cảnh động** $c_t$ thay cho một vector tĩnh duy nhất.

Cơ chế này giải quyết trực tiếp hai nút thắt của Seq2Seq cơ bản (`nlp-07`): thông tin bị phai mờ trên câu dài và hiện tượng **đảo trật tự từ** giữa các ngôn ngữ (như `"mèo đen nhỏ"` trong tiếng Việt dịch sang `"small black cat"` trong tiếng Anh).

![Sơ đồ Cross-Attention, Padding Mask và Ma trận Alignment trong Seq2Seq](/diagrams/nlp-08.svg)

**Quan sát hình:** Encoder giữ lại toàn bộ $h_1, \dots, h_{T_x}$; Decoder dùng trạng thái $s_{t-1}$ làm Query tính điểm tương thích, gán $-\infty$ tại `<pad>` **trước** Softmax để trọng số đệm bằng `0.000`, rồi kết hợp thành **ma trận Alignment** căn chỉnh chéo phụ khi dịch đảo trật tự.

**Công thức quan trọng nhất:** Trọng số chú ý $\alpha_{t, j}$ sau khi che `<pad>` và vector ngữ cảnh động $c_t$ tại bước $t$ là:

$$\alpha_{t, j} = \operatorname{softmax}_j(\tilde{e}_{t, j}), \qquad c_t = \sum_{j=1}^{T_x} \alpha_{t, j} h_j$$

Với $\tilde{e}_{t, j} = -\infty$ ở vị trí `<pad>`, trọng số đệm về đúng `0` mà tổng các token thật vẫn giữ đúng `1`.

**Khi nào nên sử dụng:** Luôn bật Cross-Attention cho tác vụ Seq2Seq có câu dài hoặc khác cấu trúc ngữ pháp; luôn nhớ che `<pad>` **trước** Softmax (che sau Softmax làm tổng trọng số sụt dưới `1` và rò rỉ nhiễu từ phần đệm). Trong kiến trúc hiện đại, nguyên lý này được mở rộng thành Multi-Head Attention của Transformer (`nlp-10`).

**Ví dụ đơn giản:** Với chuỗi `['mèo', 'đen', 'nhỏ', '<pad>']` và điểm thô `[1.0, 3.0, 0.5, 4.0]`, nếu không mask, `<pad>` hút tới `0.6907` trọng số; mask $-\infty$ trước Softmax đưa `<pad>` về `0.0` và tổng về `1.0000`. Trên `80` câu validation đảo trật tự Việt-Anh, `AttnSeq2Seq` nâng `exact_seq` từ `0.0875` (`PlainSeq2Seq`) lên `1.0000`, dịch chuẩn `"mèo nâu nhỏ chạy trong nhà"` thành `"small brown cat runs in house"`.

<!-- tier:core -->
## Vector ngữ cảnh động, Alignment và Padding Mask

Nối tiếp cơ chế Query-Key-Value ở `dl-18` và kiến trúc Encoder-Decoder cùng Teacher Forcing ở `nlp-07`, Cross-Attention biến vector ngữ cảnh $c$ từ hằng số cố định thành hàm động theo từng bước $t$. Khi Encoder là BiGRU hai chiều kích thước ẩn $d_h$ mỗi nhánh, mỗi vector $h_j = [\overrightarrow{h}_j ; \overleftarrow{h}_j] \in \mathbb{R}^{2d_h}$ đã chứa ngữ cảnh cả hai phía của từ nguồn $x_j$.

Để tính điểm tương đồng thô $e_{t, j}$ giữa truy vấn Decoder và khóa Encoder $h_j$, có hai công thức kinh điển:

- **Bahdanau Attention (Additive Attention):** Dùng trạng thái trước cập nhật $s_{t-1} \in \mathbb{R}^{d_{\text{dec}}}$ đi qua một lớp $\tanh$ kích thước $d_a$:

$$
e_{t, j} = v_a^\top \tanh\!\big(W_s s_{t-1} + W_h h_j\big)
$$

- **Luong General / Scaled Dot-Product Cross-Attention:** Cập nhật $s_t$ trước rồi nhân song tuyến tính $e_{t,j} = s_t^\top W_a h_j$ hoặc chiếu về cùng chiều $d_k$ để tính $\frac{(W_Q^\top s_t)^\top (W_K^\top h_j)}{\sqrt{d_k}}$.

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

Lưu ý Attention giải quyết nút thắt Encoder nhưng **không** tự xóa **Exposure Bias**: lúc train dùng Teacher Forcing nên truy vấn $s_{t-1}$ đi đúng quỹ đạo, còn lúc suy luận tự hồi quy một lỗi $\hat{y}_{t-1}$ vẫn có thể làm lệch hướng chú ý ở bước sau.

**Ví dụ tính bằng tay:** Xét câu nguồn `["mèo", "đen", "nhỏ", "<pad>"]` với $m = [1, 1, 1, 0]$, điểm thô $e_t = [1.0, 3.0, 0.5, 4.0]$ ($e^{1.0} \approx 2.7183$, $e^{3.0} \approx 20.0855$, $e^{0.5} \approx 1.6487$, $e^{4.0} \approx 54.5982$) và giá trị $h_1=[1,0], h_2=[0,2], h_3=[2,1], h_4=[10,10]$:
- **Không mask:** `<pad>` hút `69.07%` trọng số ($\alpha = [0.0344, 0.2541, 0.0209, 0.6907]$), kéo lệch $c \approx [6.9828, 7.4358]$.
- **Che sai sau Softmax:** Nhân $\alpha$ với `[1, 1, 1, 0]` cho $[0.0344, 0.2541, 0.0209, 0.0]$, tổng chỉ còn `0.3093` nên $c$ bị co nhỏ bất thường về $[0.0761, 0.5290]$.
- **Mask chuẩn (`-inf` trước Softmax):** $\exp(-\infty) = 0$, mẫu số chỉ còn $24.4525$, cho $\alpha^{\text{masked}} \approx [0.1112, 0.8214, 0.0674, 0.0]$ (tổng bằng `1.0000`, dồn `82.14%` vào `"đen"`) và $c^{\text{masked}} \approx [0.2460, 1.7102]$.

## Code mẫu: Lớp `BahdanauAttention` với bộ nhớ đệm chiếu khóa

Đoạn trích từ `examples/natural-language-processing/nlp-08.py` cài đặt Bahdanau Cross-Attention có cache phép chiếu `W_h(enc_outputs)` và Padding Mask `-inf`:

```python
class BahdanauAttention(nn.Module):
    def __init__(self, dec_dim: int, enc_dim: int, attn_dim: int) -> None:
        super().__init__()
        self.w_s = nn.Linear(dec_dim, attn_dim, bias=False)
        self.w_h = nn.Linear(enc_dim, attn_dim, bias=False)
        self.v_a = nn.Linear(attn_dim, 1, bias=False)

    def forward(
        self,
        dec_state: torch.Tensor,
        enc_outputs: torch.Tensor,
        src_valid_mask: torch.Tensor,
        enc_proj_cache: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        q_proj = self.w_s(dec_state).unsqueeze(1)  # (N, 1, attn_dim)
        k_proj = enc_proj_cache if enc_proj_cache is not None else self.w_h(enc_outputs)
        scores = self.v_a(torch.tanh(q_proj + k_proj)).squeeze(-1)  # (N, T_x)
        scores = scores.masked_fill(~src_valid_mask, float("-inf"))
        attn_weights = torch.softmax(scores, dim=-1)  # (N, T_x)
        context = torch.bmm(attn_weights.unsqueeze(1), enc_outputs).squeeze(1)
        return context, attn_weights
```

- **Tính trước `enc_proj_cache`:** Vì `enc_outputs` không đổi trong suốt $T_y$ bước giải mã, `w_h(enc_outputs)` chỉ cần tính một lần ngoài vòng lặp, giảm chi phí phép nhân ma trận.
- **`masked_fill(~src_valid_mask, float("-inf"))`:** Đặt $-\infty$ trực tiếp trên cột `<pad>` trước Softmax, cho sai lệch `0.00e+00` so với cài đặt NumPy.
- **Kết quả đối chiếu từ `nlp-08.py` (`240` train / `80` val câu đảo trật tự Việt-Anh):** Sau `20` epoch (`hidden_dim = 32`), `PlainSeq2Seq` tụt xuống `tok_acc = 0.7207`, `exact_seq = 0.0875` (`long_seq >= 7` chỉ `0.0435`) khi suy luận tự hồi quy; trong khi `AttnSeq2Seq` đạt `1.0000` ở cả Teacher-Forced và Autoregressive. Trên câu `"mèo nâu nhỏ chạy trong nhà"`, Alignment tập trung `0.586` vào `"nhỏ"` khi sinh `"small"`, `0.899` vào `"nâu"` khi sinh `"brown"`, `0.836` vào `"mèo"` khi sinh `"cat"` và `0.000` trên mọi `<pad>`. Khi tiêm nhiễu `+50.0` vào `<pad>`, có Padding Mask giữ `max|delta_logits| = 0.00e+00`, còn tắt Mask làm sai lệch vọt lên `173.4834`.

## Quy trình cài đặt, lựa chọn kiến trúc và lỗi thường gặp

Một chu trình đầy đủ của Seq2Seq + Cross-Attention gồm năm bước: (1) mã hóa nguồn hai chiều qua BiGRU và `pack_padded_sequence` để tạo `enc_outputs` kích thước `(N, T_x, 2 * d_h)` cùng trạng thái khởi tạo $s_0$; (2) tạo mặt nạ nguồn `valid_mask = (src_ids != PAD_ID)` và tính trước `W_h(enc_outputs)` ngoài vòng lặp; (3) tại mỗi bước $t$, tính điểm Alignment rồi gán `-inf` vào `~valid_mask` trước Softmax để thu $\alpha_t$; (4) tính $c_t = \sum_j \alpha_{t, j} h_j$ bằng `torch.bmm`, ghép `[emb(y_{t-1}), c_t]` qua `GRUCell` rồi chiếu ra logits; (5) huấn luyện bằng Teacher Forcing (`ignore_index=PAD_ID`) và đánh giá suy luận tự hồi quy kèm trực quan hóa ma trận Alignment.

| Cơ chế | Phù hợp cho | Lưu ý triển khai |
| --- | --- | --- |
| Seq2Seq không Attention (`nlp-07`) | Chuỗi rất ngắn (< 5 token), ít đảo trật tự | Nhẹ nhưng suy giảm nhanh khi câu dài |
| BiGRU + Bahdanau Attention | Dịch máy/chuyển chuỗi dữ liệu vừa và nhỏ | Giải mã tuần tự theo $T_y$, khó song song hóa như Transformer |
| Scaled Dot-Product Attention (`dl-18`) | Tập dữ liệu lớn trên GPU | Nhân ma trận $Q K^\top$ song song nhanh khi chuỗi dài |

Năm lỗi cần tránh: che `<pad>` sau Softmax làm tổng trọng số khác `1`; phát sóng sai trục Padding Mask (phải dùng `(N, 1, T_k)` để che theo trục khóa $T_k$, không che trục truy vấn); diễn giải trọng số Alignment như đồng nghĩa từ-từng-từ tuyệt đối vì BiGRU đã trộn ngữ cảnh lân cận vào $h_j$ (như `"trong"` mang thông tin `"nhà"` nên nhận `0.961` khi sinh `"house"`); quên `ignore_index=PAD_ID` ở Decoder loss; và chỉ đánh giá trên Teacher Forcing thay vì tự hồi quy.

## Kiến thức cần nhớ

- **Cross-Attention** thay vector ngữ cảnh tĩnh của Seq2Seq bằng vector ngữ cảnh động $c_t = \sum_{j=1}^{T_x} \alpha_{t,j} h_j$ riêng cho từng bước giải mã.
- **Ma trận Alignment** $A \in \mathbb{R}^{T_y \times T_x}$ ghi lại liên kết mềm giữa từ đích và từ nguồn, xử lý tự nhiên hiện tượng đảo trật tự từ và câu dài.
- **Padding Mask** bắt buộc phải gán $-\infty$ vào vị trí `<pad>` **trước** hàm Softmax để trọng số đệm bằng `0` và tổng trọng số các token thật bằng `1`.
- Attention không tự triệt tiêu **Exposure Bias** do Teacher Forcing, nên luôn phải đánh giá mô hình bằng giải mã tự hồi quy hoàn chỉnh.

<!-- tier:deep -->
## Đào sâu: Toán học của Bahdanau Alignment và chứng minh Padding Mask

Xét phép tính Attention tại bước $t$ với điểm thô $e_{t, j} \in \mathbb{R}$, tập vị trí hợp lệ $\mathcal{V} = \{j : m_j = 1\} \neq \emptyset$ và tập đệm $\mathcal{P} = \{j : m_j = 0\}$.

**1. Chứng minh tính bảo toàn chuẩn hóa và triệt tiêu gradient của Pre-Softmax Masking:** Khi đặt $\tilde{e}_{t, j} = -\infty$ với mọi $j \in \mathcal{P}$, theo quy ước mở rộng $\exp(-\infty) = 0$:

$$
\alpha_{t, j} = \frac{\exp(\tilde{e}_{t, j})}{\sum_{k \in \mathcal{V}} \exp(e_{t, k}) + \sum_{k \in \mathcal{P}} 0} = \begin{cases} \frac{\exp(e_{t, j})}{\sum_{k \in \mathcal{V}} \exp(e_{t, k})} & \text{nếu } j \in \mathcal{V} \\ 0 & \text{nếu } j \in \mathcal{P} \end{cases}
$$

Do đó $\sum_{j \in \mathcal{V}} \alpha_{t, j} = 1$ chính xác tuyệt đối và $c_t = \sum_{j \in \mathcal{V}} \alpha_{t, j} h_j$ **hoàn toàn độc lập** với giá trị $h_j$ tại mọi $j \in \mathcal{P}$, kéo theo $\frac{\partial c_t}{\partial h_j} = \mathbf{0}$ và $\frac{\partial \alpha_{t, k}}{\partial e_{t, j}} = 0$ với mọi $j \in \mathcal{P}$. Ngược lại, nếu che sau Softmax ($\alpha^{\text{after}}_j = m_j \alpha^{\text{raw}}_j$), mẫu số $Z_{\text{all}} = \sum_{k \in \mathcal{V}} e^{e_{t, k}} + \sum_{k \in \mathcal{P}} e^{e_{t, k}}$ vẫn giữ nguyên phần tử đệm, làm tổng $\sum_{j \in \mathcal{V}} \alpha^{\text{after}}_j < 1$ và gradient $\frac{\partial L}{\partial e_{t, p}}$ tại vị trí `<pad>` vẫn khác `0` do phụ thuộc qua $Z_{\text{all}}$.

**2. So sánh Bahdanau MLP với Scaled Dot-Product Attention:** Bahdanau dùng phép cộng phát sóng `W_s s_{t-1} + W_h h_j` tạo tensor trung gian bậc 3 kích thước `(N, T_y, T_x, d_a)`, tốn bộ nhớ $O(N T_y T_x d_a)$ nhưng có tính phi tuyến $\tanh$ linh hoạt khi $d_{\text{dec}} \neq d_{\text{enc}}$ trên tập dữ liệu vừa. Ngược lại, Scaled Dot-Product Attention $\frac{(Q)(K)^\top}{\sqrt{d_k}}$ dùng trực tiếp phép nhân ma trận tối ưu trên GPU (BLAS/cuBLAS), chỉ tốn bộ nhớ $O(N T_y T_x)$ cho ma trận điểm, trở thành nền tảng tiêu chuẩn cho kiến trúc Transformer (`dl-19`, `nlp-10`).

## Tài liệu tham khảo

- Giáo trình *Speech and Language Processing* (nguồn `slp3`, Daniel Jurafsky và James H. Martin, bản nháp web ấn bản thứ 3), Chương về *Encoder-Decoder Models, Attention, and Contextual Embeddings* tại https://web.stanford.edu/~jurafsky/slp3/.
- Giáo trình *Dive into Deep Learning* (nguồn `d2l`, Aston Zhang và cộng sự), Chương 11, Mục 11.4: *The Bahdanau Attention Mechanism* tại https://d2l.ai/.
