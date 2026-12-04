---
id: nlp-11
slug: finetuning-embedding-retrieval
course: natural-language-processing
order: 11
title: "Fine-tuning và tìm kiếm ngữ nghĩa"
englishTitle: Fine-tuning and Embedding Applications
difficulty: advanced
estimatedMinutes: 15
prerequisites: [nlp-10, ml-17]
tags: [fine-tuning, semantic-search, peft, retrieval]
sources: [slp3, hf-nlp, pytorch-docs]
playground: null
isSupplementary: false
---

<!-- tier:quick -->
## Hiểu nhanh

**LoRA (Low-Rank Adaptation)** là kỹ thuật tinh chỉnh hiệu quả tham số (PEFT) chỉ học một nhánh phụ hạng thấp thay cho toàn bộ mạng, kết hợp kiến trúc **Bi-Encoder** để chuyển mô hình ngôn ngữ thành bộ tìm kiếm ngữ nghĩa.

Phương pháp này giải quyết hai rào cản thực tế: chi phí cập nhật 100% trọng số mô hình lớn quá đắt đỏ và không gian embedding chưa căn chỉnh khiến tìm kiếm từ khóa thất bại trên câu đồng nghĩa tiếng Việt (như `"trễ ngày đóng tiền học"` với `"thời_hạn nộp học_phí"`).

![Sơ đồ Fine-tuning với LoRA và Tìm kiếm ngữ nghĩa Bi-Encoder](/diagrams/nlp-11.svg)

**Quan sát hình:** **LoRA** đóng băng ma trận gốc $W_0$ và ghép song song tích hai ma trận nhỏ $A, B$ rồi cộng vào đầu ra; **Bi-Encoder** đưa truy vấn $q$ và tài liệu $d_j$ qua cùng bộ mã hóa, lọc `[PAD]` bằng Masked Mean Pooling và chuẩn hóa $\ell_2$ để tìm kiếm nhanh qua tích vô hướng.

**Công thức quan trọng nhất:** Khi huấn luyện chỉ cập nhật $A \in \mathbb{R}^{r \times d_{\text{in}}}$ và $B \in \mathbb{R}^{d_{\text{out}} \times r}$ ($r \ll d$), còn khi triển khai có thể gộp thẳng để **độ trễ tăng thêm bằng `0`**:

$$W_{\text{merged}} = W_0 + \frac{\alpha}{r} B A$$

**Khi nào nên sử dụng:** Áp dụng học tương phản **InfoNCE** cho Bi-Encoder khi cần lập chỉ mục trước hàng triệu tài liệu và lọc truy vấn ngoài phạm vi (OOS) bằng ngưỡng $\gamma$ chọn trên tập Validation.

| Chiến lược | Tham số cập nhật | Bộ nhớ & Triển khai | Độ chính xác |
| --- | --- | --- | --- |
| **Full Fine-tuning** | 100% trọng số $W_0$ | Tốn VRAM, mỗi tác vụ một bản sao lớn | Cao nhất nếu đủ dữ liệu |
| **LoRA** | Chỉ cặp hạng thấp $A, B$ | Nhẹ VRAM, gộp $W_{\text{merged}}$ không trễ | Tiệm cận Full Fine-tuning |

**Ví dụ đơn giản:** Trên `24` truy vấn đồng nghĩa tiếng Việt, `TF-IDF` chỉ đạt `R@1 = 0.3750` (`MRR = 0.5213`). Tinh chỉnh Bi-Encoder bằng `LoRA` chỉ cập nhật `11.0%` tham số (`4,032 / 36,528`, hay `2.08%` ở `d=768, r=8`) nhưng vọt lên `R@1 = 0.7083` (`MRR = 0.7946`), tiệm cận `Full Fine-tuning` (`R@1 = 0.7917`) và khớp đúng câu `"trễ ngày đóng tiền học có bị khóa lớp không"`.

<!-- tier:core -->
## Chiến lược thích ứng BERT/GPT và so sánh Full Fine-tuning với LoRA

Kế thừa kiến trúc BERT (Encoder hai chiều, MLM) và GPT (Decoder nhân quả, CLM) từ `nlp-10` cùng cách chọn ngưỡng Precision/Recall/$F_1$ từ `ml-17`, hướng tinh chỉnh phụ thuộc vào kiến trúc xương sống: Encoder dùng vector `[CLS]` hoặc Masked Mean Pooling để phân loại và truy hồi, còn Decoder thường giữ đầu sinh từ hoặc lấy trạng thái ở token cuối cùng. Khi cập nhật trọng số, hai chiến lược chính khác biệt rõ rệt:

| Tiêu chí so sánh | Full Fine-tuning | PEFT / LoRA (Low-Rank Adaptation) |
| --- | --- | --- |
| Tham số cập nhật | Toàn bộ trọng số gốc ($100\%$, $d_{\text{in}} d_{\text{out}}$ mỗi lớp) | Chỉ cặp hạng thấp $A, B$ ($r(d_{\text{in}} + d_{\text{out}})$, thường $1\%\text{-}11\%$) |
| Bộ nhớ GPU (gradient + AdamW) | Rất lớn, tỷ lệ với toàn bộ mô hình nền | Nhỏ hơn nhiều, $W_0$ đóng băng không lưu optimizer state |
| Lưu trữ cho nhiều tác vụ | Mỗi tác vụ một bản sao mô hình đầy đủ | Một mô hình nền chung kèm các adapter vài MB |
| Rủi ro khi dữ liệu ít | Dễ quá khớp và quên tri thức tiền huấn luyện | Ít xói mòn $W_0$ hơn nhờ ràng buộc bậc thấp $r$ |
| Độ trễ khi suy luận | Chuẩn của mô hình nền | Bằng đúng mô hình nền sau khi gộp $W_{\text{merged}} = W_0 + \frac{\alpha}{r}BA$ |

## Công thức LoRA, Bi-Encoder với InfoNCE và đánh giá truy hồi

**1. Lan truyền xuôi và gộp trọng số LoRA:** Với lớp tuyến tính đóng băng $W_0 \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$, hạng $r \ll \min(d_{\text{in}}, d_{\text{out}})$ và hệ số tỉ lệ $\alpha > 0$, theo quy ước batch hàng $X \in \mathbb{R}^{N \times d_{\text{in}}}$ trong PyTorch:

$$
H = X W_0^\top + \frac{\alpha}{r} \left(X A^\top\right) B^\top, \qquad W_{\text{merged}} = W_0 + \frac{\alpha}{r} B A
$$

Khởi tạo $A \sim \mathcal{N}(0, \sigma^2)$ và $B = \mathbf{0}$ đảm bảo tại bước `0`, $\Delta W = B A = \mathbf{0}$ nên mô hình giữ nguyên hành vi tiền huấn luyện.

**2. Bi-Encoder, Cross-Encoder, Masked Mean Pooling và InfoNCE:** Khác với **Cross-Encoder** ghép `[CLS] q [SEP] d_j [SEP]` chạy Transformer cho từng cặp (chính xác cao nhưng quá chậm trên hàng triệu tài liệu), **Bi-Encoder** mã hóa độc lập để lập chỉ mục ngoại tuyến. Từ đầu ra Encoder $H \in \mathbb{R}^{N \times T \times d}$ và mặt nạ $M \in \{0, 1\}^{N \times T}$ (`0` tại `[PAD]`), ta tính trung bình có mặt nạ rồi chuẩn hóa $\ell_2$:

$$
s_n = \frac{\sum_{t=1}^{T} M_{n, t}\, H_{n, t, :}}{\max\!\left(\sum_{t=1}^{T} M_{n, t},\, \varepsilon\right)}, \qquad \hat{u}_i = \frac{s_{q_i}}{\max(\|s_{q_i}\|_2, \varepsilon')}, \qquad \operatorname{sim}(q, d_j) = \hat{u}^\top \hat{v}_j
$$

Trên mini-batch gồm $B$ cặp đúng $(q_i, d_i^+)$ (không trùng `doc_id`), hàm mất mát tương phản **InfoNCE** với nhiệt độ $\tau > 0$ kéo cặp đúng lại gần và đẩy $B - 1$ tài liệu còn lại trong batch ra xa:

$$
\mathcal{L}_{\text{InfoNCE}} = -\frac{1}{B} \sum_{i=1}^{B} \log \frac{\exp\!\left(\hat{u}_i^\top \hat{v}_i^+ / \tau\right)}{\sum_{j=1}^{B} \exp\!\left(\hat{u}_i^\top \hat{v}_j^+ / \tau\right)}
$$

Chất lượng xếp hạng trên tập truy vấn $Q$ đo bằng $\operatorname{Recall@}k = \frac{1}{\lvert Q \rvert} \sum_{i=1}^{\lvert Q \rvert} \mathbb{I}(\operatorname{rank}_i \le k)$ và $\operatorname{MRR} = \frac{1}{\lvert Q \rvert} \sum_{i=1}^{\lvert Q \rvert} \frac{1}{\operatorname{rank}_i}$, đồng thời áp ngưỡng $\max_j \operatorname{sim}(q, d_j) \ge \gamma$ chọn trên tập validation để từ chối câu ngoài phạm vi.

**Ví dụ tính bằng tay:**
- **LoRA ($W_0 = I_4, r = 1, \alpha = 2 \implies \alpha/r = 2$):** Với $A = [1.0, 0.0, -1.0, 0.5]$, $B = [0.5, -0.5, 0.0, 1.0]^\top$ và $x = [2.0, 1.0, 0.0, 2.0]^\top$, ta có $A x = 3.0$, $B(Ax) = [1.5, -1.5, 0.0, 3.0]^\top$, $\Delta h = [3.0, -3.0, 0.0, 6.0]^\top$, cộng $W_0 x$ cho $h = [5.0, -2.0, 0.0, 8.0]^\top$. Khi gộp $W_{\text{merged}} = I_4 + 2BA$ rồi nhân $x$, kết quả khớp với sai số `0.0`. Ở kích thước chuẩn `d = 768, r = 8`, số tham số giảm từ `589,824` xuống `12,288` (`2.08%`).
- **Pooling & InfoNCE ($B = 2, \tau = 0.5$):** Câu có 2 token thật `[1, 0], [1, 2]` và 2 `[PAD]` `[2, -2], [2, -2]` cho Masked Mean Pool `[1.0, 1.0]` (không mặt nạ sẽ lệch thành `[1.5, -0.5]`). Với $\hat{u}_1 = [1, 0], \hat{u}_2 = [0, 1]$ và $\hat{v}_1^+ = [0.8, 0.6], \hat{v}_2^+ = [0, 1]$, logits hàng 1 là `[1.6, 0.0]` ($\ell_1 \approx 0.1839$) và hàng 2 là `[1.2, 2.0]` ($\ell_2 \approx 0.3711$), cho $\mathcal{L}_{\text{InfoNCE}} = 0.2775$.

## Code mẫu: Lớp `LoRALinear` có gộp trọng số suy luận

Đoạn trích từ `examples/natural-language-processing/nlp-11.py` cài đặt lớp `LoRALinear` đóng băng `base`, học $A, B$ và hỗ trợ `merge_weights()`:

```python
class LoRALinear(nn.Module):
    def __init__(self, in_features: int, out_features: int, rank: int = 4, alpha: float = 8.0) -> None:
        super().__init__()
        self.scaling = alpha / float(rank)
        self.merged = False
        self.base = nn.Linear(in_features, out_features)
        self.base.weight.requires_grad = False
        if self.base.bias is not None:
            self.base.bias.requires_grad = False
        self.lora_A = nn.Parameter(torch.randn(rank, in_features) * 0.02)
        self.lora_B = nn.Parameter(torch.zeros(out_features, rank))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if not self.merged:
            out = out + self.scaling * ((x @ self.lora_A.t()) @ self.lora_B.t())
        return out

    @torch.no_grad()
    def merge_weights(self) -> None:
        if not self.merged:
            self.base.weight.add_(self.scaling * (self.lora_B @ self.lora_A))
            self.merged = True
```

- **Nhân `(x @ A.t()) @ B.t()` khi huấn luyện:** Tránh tạo ma trận đầy đủ $B A$ kích thước `(d_out, d_in)` ở mỗi bước forward, giữ chi phí bộ nhớ tỷ lệ với hạng nhỏ $r$.
- **Gộp trọng số không độ trễ (`merge_weights`):** Cộng trực tiếp `scaling * (lora_B @ lora_A)` vào `base.weight` sau khi huấn luyện; kiểm chứng thực nghiệm cho sai số `0.00000000`.
- **Thực nghiệm hỏi đáp học vụ tiếng Việt (`12` tài liệu, `24` truy vấn đồng nghĩa test, `6` OOS test, `vocab = 340`):**

| Phương pháp | Recall@1 | Recall@3 | MRR | Tham số cập nhật |
| --- | --- | --- | --- | --- |
| `TF-IDF Lexical` | `0.3750` | `0.5417` | `0.5213` | Không có |
| `Pretrained Frozen` | `0.3333` | `0.5833` | `0.5098` | `0` (chỉ mới MLM) |
| `Full Fine-tuning` | `0.7917` | `0.8750` | `0.8514` | `36,528 / 36,528` (`100.0%`) |
| `LoRA Fine-tuning` | `0.7083` | `0.8333` | `0.7946` | `4,032 / 36,528` (`11.0%`) |

Khi chọn ngưỡng trên Validation qua 4 mức (`0.35`, `0.50`, `0.65`, `0.80`), Precision tăng từ `0.7500` lên `1.0000` còn Recall giảm từ `1.0000` xuống `0.4167`. Ngưỡng tối ưu trên Validation là `gamma*=0.35` (`Val F1 = 0.8571`), khi đánh giá một lần trên tập kiểm thử + ngoài phạm vi cho `P = 0.7931`, `R = 0.9583`, `F1=0.8679`.

## Quy trình triển khai, lựa chọn phương pháp và lỗi thường gặp

Quy trình tinh chỉnh LoRA và triển khai tìm kiếm ngữ nghĩa gồm năm bước: (1) nạp trọng số Encoder đã tiền huấn luyện MLM (`nlp-10`), đóng băng ma trận gốc và gắn `LoRALinear` vào các lớp chiếu Attention/FFN; (2) dựng mini-batch cặp `(q_i, d_i+)` không trùng `doc_id` để tránh mẫu âm giả; (3) trích xuất `masked_mean_pool` theo `attention_mask`, chuẩn hóa $\ell_2$ và tối ưu `infonce_loss` chỉ trên $A, B$; (4) gọi `merge_weights()` để đưa độ trễ suy luận về chuẩn mô hình gốc và mã hóa trước toàn bộ kho tài liệu thành chỉ mục $\hat{V}$; (5) xếp hạng top-$k$ theo tích vô hướng, đo Recall@k/MRR và hiệu chỉnh ngưỡng $\gamma$ trên validation.

| Phương pháp | Trường hợp phù hợp | Đánh đổi cần lưu ý |
| --- | --- | --- |
| `TF-IDF / BM25` (`nlp-02`) | Tìm mã lỗi, tên riêng, từ khóa chính xác | Nhanh, không cần train nhưng bỏ sót câu đồng nghĩa |
| `Full Fine-tuning` | Dữ liệu gán nhãn lớn, đủ ngân sách GPU | Tối đa dung lượng mô hình nhưng dễ quá khớp khi ít dữ liệu |
| `PEFT / LoRA` | Dữ liệu vừa/nhỏ, đa tác vụ trên một nền chung | Tiết kiệm mạnh tham số, gộp về `0` độ trễ tăng thêm |
| `Bi-Encoder` vs `Cross-Encoder` | `Bi-Encoder` lọc nhanh top-$K$; `Cross-Encoder` xếp hạng lại | `Bi-Encoder` lập chỉ mục trước; `Cross-Encoder` chính xác hơn nhưng chậm tuyến tính |

Năm lỗi cần tránh: dùng trực tiếp vector BERT chưa fine-tune để đo Cosine (như `Pretrained Frozen` chỉ đạt `R@1 = 0.3333`); quên mặt nạ `[PAD]` trong Mean Pooling; để trùng `doc_id` trong cùng mini-batch InfoNCE tạo mẫu âm giả; kỳ vọng InfoNCE không có mẫu âm ngoài miền sẽ tự đẩy câu hỏi ngoài phạm vi về `0` (cần bổ sung mẫu âm cứng và chọn $\gamma$ trên validation); và quên chuẩn hóa $\ell_2$ hoặc quên `merge_weights()` khi triển khai.

## Kiến thức cần nhớ

- **LoRA** đóng băng trọng số gốc $W_0$ và chỉ học cặp ma trận hạng thấp $A, B$ (khởi tạo $B = 0$), giúp tiết kiệm mạnh tham số cập nhật mà vẫn gộp lại được vào $W_0$ với độ trễ suy luận bằng `0`.
- **Bi-Encoder** kết hợp **Masked Mean Pooling**, chuẩn hóa $\ell_2$ và mất mát **InfoNCE** cho phép lập chỉ mục tài liệu ngoại tuyến và truy hồi câu đồng nghĩa vượt trội TF-IDF (`MRR = 0.7946` so với `0.5213`).
- Đánh giá truy hồi bằng **Recall@k**, **MRR** và tinh chỉnh ngưỡng từ chối $\gamma$ hoàn toàn trên tập validation để cân bằng Precision và Recall.

<!-- tier:deep -->
## Đào sâu: Tham số hóa ma trận hạng thấp $\Delta W = B A$ trong LoRA

LoRA dựa trên giả thuyết **chiều nội tại thấp (low intrinsic rank)** của Aghajanyan và cộng sự: dù một mô hình Transformer sống trong không gian tham số khổng lồ $D$, đường đi tối ưu khi thích ứng sang một tác vụ cụ thể lại nằm trong không gian con có số chiều hiệu dụng rất nhỏ. Khi tham số hóa bước cập nhật trọng số của lớp tuyến tính $W_0 \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ thành tích hai ma trận:

$$
\Delta W = \frac{\alpha}{r} B A, \qquad B \in \mathbb{R}^{d_{\text{out}} \times r}, \quad A \in \mathbb{R}^{r \times d_{\text{in}}}, \quad r \ll \min(d_{\text{in}}, d_{\text{out}})
$$

ta áp đặt ràng buộc đại số $\operatorname{rank}(\Delta W) \le r$, giảm số bậc tự do từ $d_{\text{in}} d_{\text{out}}$ xuống $r(d_{\text{in}} + d_{\text{out}})$. Phép phân tích gradient giải thích vì sao khởi tạo bất đối xứng $A \sim \mathcal{N}(0, \sigma^2)$ và $B = \mathbf{0}$ lại bắt buộc: với hàm mất mát $L$, đạo hàm tại bước `0` là:

$$
\frac{\partial L}{\partial B} = \frac{\alpha}{r} \left(\frac{\partial L}{\partial h}\right) (A x)^\top \neq \mathbf{0}, \qquad \frac{\partial L}{\partial A} = \frac{\alpha}{r} B^\top \left(\frac{\partial L}{\partial h}\right) x^\top = \mathbf{0}
$$

Nếu khởi tạo cả $A = \mathbf{0}$ và $B = \mathbf{0}$, cả hai gradient đều triệt tiêu về $\mathbf{0}$ và nhánh LoRA bị kẹt vĩnh viễn tại điểm yên ngựa. Khi đặt $A \neq \mathbf{0}$ và $B = \mathbf{0}$, tại bước `0` đầu ra giữ nguyên $W_0 x$, đồng thời $B$ nhận gradient khác `0` ngay từ bước đầu tiên để kéo theo $A$ cập nhật từ bước `1`. Hằng số tỉ lệ $\frac{\alpha}{r}$ giúp chuẩn hóa biên độ đóng góp của $\Delta W$ khi người dùng thử nghiệm các giá trị $r$ khác nhau (chẳng hạn đổi từ $r=4$ sang $r=16$) mà không phải dò lại tốc độ học từ đầu.

## Tài liệu tham khảo

- Giáo trình *Speech and Language Processing* (nguồn `slp3`, Daniel Jurafsky và James H. Martin, bản nháp web ấn bản thứ 3), Chương về *Masked Language Models*, *Fine-Tuning* và *Information Retrieval / Dense Retrieval* tại https://web.stanford.edu/~jurafsky/slp3/.
- Khóa học *Hugging Face NLP Course* (nguồn `hf-nlp`), Chương *Fine-tuning a pretrained model* và *Semantic search with embeddings* tại https://huggingface.co/learn/nlp-course/.
- Tài liệu chính thức *PyTorch Documentation* (nguồn `pytorch-docs`), hướng dẫn `nn.Module`, `F.cross_entropy` và `F.normalize` tại https://docs.pytorch.org/tutorials/.
