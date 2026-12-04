---
id: nlp-05
slug: word-embeddings
course: natural-language-processing
order: 5
title: Word Embeddings và Word2Vec
englishTitle: Word Embeddings
difficulty: intermediate
estimatedMinutes: 13
prerequisites: [nlp-02, dl-05, dl-08, dl-09]
tags: [word2vec, cbow, skip-gram, embeddings]
sources: [slp3, d2l]
playground: null
isSupplementary: false
---

<!-- tier:quick -->
## Hiểu nhanh

**Word2Vec** là phương pháp tự giám sát biến mỗi từ thành **vector embedding đặc** số chiều nhỏ ($d \ll \lvert V \rvert$, thường 50 đến 300) sao cho các từ cùng ngữ cảnh nằm gần nhau trong không gian hình học.

Kỹ thuật này khắc phục nhược điểm của vector **one-hot** dài bằng cả từ điển và khiến mọi từ đều trực giao ($e_a^\top e_b = 0$), kể cả cặp đồng nghĩa như `"cà_phê"` và `"trà"`, tạo đầu vào giàu ngữ nghĩa cho tìm kiếm và phân loại tiếng Việt.

![Sơ đồ kiến trúc Word2Vec CBOW, Skip-gram, Negative Sampling và giới hạn đa nghĩa](/diagrams/nlp-05.svg)

**Quan sát hình:** Từ cửa sổ trượt quanh từ trung tâm, **CBOW** cộng vector ngữ cảnh đoán từ giữa, còn **Skip-gram** dùng từ giữa đoán từng từ xung quanh. **Negative Sampling (SGNS)** thay Softmax tốn $O(\lvert V \rvert)$ bằng phân biệt cặp thật với $k$ mẫu nhiễu ($O(k + 1)$), tạo không gian hỗ trợ suy luận `vua - đàn_ông + phụ_nữ ≈ hoàng_hậu`, nhưng vẫn bị kéo trung bình ở từ đa nghĩa như `"đá"`.

**Công thức quan trọng nhất:** Hàm mất mát **SGNS** kéo cặp ngữ cảnh thật $(w_c, w_o)$ lại gần và đẩy $k$ mẫu nhiễu $w_i$ ra xa:

$$\mathcal{L}_{\text{SGNS}}(w_c, w_o) = -\ln \sigma(u_{w_o}^\top v_{w_c}) - \sum_{i=1}^{k} \ln \sigma(-u_{w_i}^\top v_{w_c})$$

**Khi nào nên sử dụng:** Dùng khi cần embedding gọn nhẹ trên CPU từ văn bản không nhãn. Lưu ý mỗi từ chỉ có **một vector tĩnh duy nhất**, nên không tách được từ đa nghĩa theo câu như Transformer (`nlp-10`).

| Kiến trúc | Hướng dự đoán | Thế mạnh chính | Nhược điểm |
| --- | --- | --- | --- |
| **CBOW** | Ngữ cảnh $\to$ từ giữa | Nhanh, mượt với từ phổ biến | Kém nhạy với từ hiếm |
| **Skip-gram (SGNS)** | Từ giữa $\to$ ngữ cảnh | Học tốt từ hiếm, dữ liệu nhỏ | Chậm hơn CBOW |

**Ví dụ đơn giản:** Với cặp `("mèo", "cá")` và $k = 2$ từ nhiễu `["bàn", "mây"]`, sau 1 bước SGD ($\eta = 0.5$), $s_{\text{pos}}$ tăng từ `0.4000` lên `0.6581` và loss giảm từ `1.8245` xuống `1.5775`. Trên `47` từ PyTorch, `SGNS` suy luận đúng `hoàng_hậu` (`cos = 0.8244`), còn từ đa nghĩa `"đá"` đứng giữa `"trà"` (`0.4031`) và `"cầu_thủ"` (`0.2949`).

<!-- tier:core -->
## Từ one-hot thưa đến kiến trúc CBOW và Skip-gram

Kế thừa ma trận thưa và Cosine Similarity từ `nlp-02` cùng hàm mất mát Softmax Cross-Entropy và `BCEWithLogitsLoss` từ `dl-05`, Word2Vec thay thế phép nhân ma trận one-hot bằng bảng tra cứu `nn.Embedding(|V|, d)`: hàng thứ $i$ của ma trận trọng số $W \in \mathbb{R}^{\lvert V \rvert \times d}$ chính là vector biểu diễn $v_i = e_i W$. Để phá vỡ đối xứng cứng nhắc khi từ làm tâm hay làm ngữ cảnh, mô hình dùng hai bảng riêng biệt: ma trận từ trung tâm $W$ (hàng $v_w$) và ma trận từ ngữ cảnh $W'$ (hàng $u_w$).

Với cửa sổ trượt bán kính $m$ quanh từ tâm $w_t$, hai biến thể Word2Vec đối xứng nhau theo bảng sau:

| Tiêu chí so sánh | CBOW (Continuous Bag of Words) | Skip-gram (với Negative Sampling) |
| --- | --- | --- |
| Hướng dự đoán | Từ tập ngữ cảnh $C_t$ đoán từ trung tâm $w_t$ | Từ trung tâm $w_c$ đoán từng từ ngữ cảnh $w_o$ |
| Đầu vào biểu diễn | Trung bình vector $\bar{v}_c = \frac{1}{\lvert C_t \rvert} \sum_{j \in C_t} v_{w_{t+j}}$ | Một vector trung tâm $v_{w_c}$ duy nhất |
| Số mẫu sinh từ 1 câu | $1$ mẫu trên mỗi vị trí tâm | Tối đa $2m$ cặp trên mỗi vị trí tâm |
| Độ nhạy với từ hiếm | Kém hơn do bị làm mượt khi lấy trung bình | Tốt hơn vì mỗi cặp $(w_c, w_o)$ cập nhật trực tiếp |
| Tốc độ huấn luyện | Nhanh hơn trên ngữ liệu rất lớn | Chậm hơn nếu $m$ lớn, tối ưu mạnh nhờ SGNS |

## Công thức Softmax, SGNS và Word Analogy

Trong **Skip-gram với Full Softmax**, xác suất dự đoán từ ngữ cảnh $w_o$ khi biết từ trung tâm $w_c$ đòi hỏi mẫu số duyệt toàn bộ $\lvert V \rvert$ từ với chi phí $O(\lvert V \rvert \cdot d)$ mỗi cặp:

$$
P(w_o \mid w_c) = \frac{\exp(u_{w_o}^\top v_{w_c})}{\sum_{w \in V} \exp(u_w^\top v_{w_c})}
$$

**Negative Sampling (SGNS)** thay thế bằng cách rút $k$ từ nhiễu $w_1, \dots, w_k$ từ phân phối lũy thừa $P_n(w) = f(w)^{3/4} / \sum_{w'} f(w')^{3/4}$ (giúp nâng cơ hội lấy mẫu cho từ tần suất vừa/thấp so với $f(w)^1$), rồi tối ưu hàm mất mát nhị phân tương đương `BCEWithLogitsLoss`:

$$
\mathcal{L}_{\text{SGNS}}(w_c, w_o) = -\ln \sigma(u_{w_o}^\top v_{w_c}) - \sum_{i=1}^{k} \ln \sigma(-u_{w_i}^\top v_{w_c})
$$

Đạo hàm theo $v_{w_c}$ là $\big(\sigma(u_{w_o}^\top v_{w_c}) - 1\big) u_{w_o} + \sum_{i=1}^{k} \sigma(u_{w_i}^\top v_{w_c}) u_{w_i}$: bước cập nhật SGD kéo $v_{w_c}$ lại gần $u_{w_o}$ và đẩy xa các mẫu nhiễu $u_{w_i}$ với chi phí chỉ còn $O((k + 1) \cdot d)$.

Sau khi huấn luyện, ta chuẩn hóa $\ell_2$ bảng $W$ để đo Cosine Similarity (loại bỏ ảnh hưởng độ dài vector do tần suất) và giải bài toán suy luận tương tự $a : b :: c : ?$ bằng phép `3CosAdd`:

$$
w^* = \arg\max_{w \in V \setminus \{a, b, c\}} \text{cos}\big(v_w,\, \hat{v}_b - \hat{v}_a + \hat{v}_c\big)
$$

**Ví dụ tính bằng tay:** Xét từ điển nhỏ $\lvert V \rvert = 5$ gồm `[0: "mèo", 1: "cá", 2: "ngủ", 3: "bàn", 4: "mây"]` với $d = 2$. Xét cặp dương thật `(w_c = "mèo" [0], w_o = "cá" [1])` với $v_c = [0.6, 0.2]^\top$, $u_o = [0.5, 0.5]^\top$ và hai hàng còn lại của $W'$ là `mèo` $[0.2, 0.1]^\top$, `ngủ` $[0.1, 0.3]^\top$, `bàn` $[0.4, -0.5]^\top$, `mây` $[-0.6, 0.2]^\top$.
- **Full Softmax trên cả 5 từ:** Tính toàn bộ logits $z = W' v_c = [0.14, 0.40, 0.12, 0.14, -0.32]$. Tổng $\sum_{j=0}^{4} e^{z_j} \approx 5.646019$, suy ra $P(\text{cá} \mid \text{mèo}) = 1.491825 / 5.646019 \approx 0.264226$ và $\mathcal{L}_{\text{Softmax}} = -\ln(0.264226) \approx 1.330951$.
- **SGNS với $k = 2$ mẫu nhiễu (`bàn` [3] và `mây` [4]):** Chỉ cần 3 tích vô hướng: $s_{\text{pos}} = u_o^\top v_c = 0.4000$ ($\sigma(0.4) \approx 0.598688$), $s_1 = u_3^\top v_c = 0.1400$ ($\sigma(0.14) \approx 0.534943$), $s_2 = u_4^\top v_c = -0.3200$ ($\sigma(-0.32) \approx 0.420676$). Suy ra $\mathcal{L}_{\text{SGNS}} = -\ln(0.598688) - \ln(1 - 0.534943) - \ln(1 - 0.420676) = 0.513015 + 1.311488 = 1.824503$.
- **Một bước cập nhật SGD ($\eta = 0.5$):** Tính gradient giải tích $\nabla_{v_c} = (0.598688 - 1) u_o + 0.534943 u_3 + 0.420676 u_4 \approx [-0.239084, -0.383992]$, cùng $\nabla_{u_o} \approx [-0.240787, -0.080262]$, $\nabla_{u_3} \approx [0.320966, 0.106989]$, $\nabla_{u_4} \approx [0.252405, 0.084135]$. Sau cập nhật $w \leftarrow w - 0.5 \nabla_w$, điểm dương $s_{\text{pos}}$ tăng từ `0.4000` lên `0.6581`, hai điểm âm hạ xuống `[-0.0446, -0.4606]`, kéo $\mathcal{L}_{\text{SGNS}}$ giảm từ `1.824503` xuống `1.577484`.

## Code mẫu: Skip-gram Negative Sampling bằng PyTorch

Đoạn trích từ `examples/natural-language-processing/nlp-05.py` cài đặt mô hình `SkipGramNS` với hai bảng embedding riêng biệt và hàm mất mát `binary_cross_entropy_with_logits`:

```python
class SkipGramNS(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int) -> None:
        super().__init__()
        self.in_embed = nn.Embedding(vocab_size, embed_dim)
        self.out_embed = nn.Embedding(vocab_size, embed_dim)
        nn.init.uniform_(self.in_embed.weight, -0.5 / embed_dim, 0.5 / embed_dim)
        nn.init.zeros_(self.out_embed.weight)

    def forward(self, center: torch.Tensor, pos_ctx: torch.Tensor, neg_ctx: torch.Tensor) -> torch.Tensor:
        v_c = self.in_embed(center)        # (B, d)
        u_o = self.out_embed(pos_ctx)      # (B, d)
        u_neg = self.out_embed(neg_ctx)    # (B, k, d)
        pos_logits = torch.sum(v_c * u_o, dim=1)                   # (B,)
        neg_logits = torch.bmm(u_neg, v_c.unsqueeze(2)).squeeze(2) # (B, k)
        pos_loss = F.binary_cross_entropy_with_logits(pos_logits, torch.ones_like(pos_logits))
        neg_loss = F.binary_cross_entropy_with_logits(neg_logits, torch.zeros_like(neg_logits)) * neg_logits.shape[1]
        return pos_loss + neg_loss
```

- **Khởi tạo bất đối xứng:** `in_embed` khởi tạo đều quanh `0` theo tỷ lệ `0.5 / embed_dim`, còn `out_embed` khởi tạo bằng `0` giúp gradient bước đầu ổn định.
- **Nhân `neg_logits.shape[1]` ở `neg_loss`:** Vì `binary_cross_entropy_with_logits` mặc định lấy trung bình trên toàn tensor `(B, k)`, cần nhân lại với `k` để khớp đúng tổng $-\sum_{i=1}^{k} \ln \sigma(-u_{w_i}^\top v_{w_c})$ trong công thức SGNS.
- **Kết quả thực nghiệm từ `nlp-05.py`:** Trên ngữ liệu 30 câu (`47` từ, `396` cặp Skip-gram, `144` mẫu CBOW, `d=12`, `k=5`), sau `150` epoch SGNS loss giảm từ `4.1589` xuống `1.4238`. Các láng giềng gần nhất của `"python"` là `huấn_luyện (0.9421)`, `dữ_liệu (0.8248)`, của `"cà_phê"` là `mát (0.8281)`, `trà (0.7295)`. Riêng từ đa nghĩa `"đá"` bị kéo vào giữa hai cụm (`cỏ 0.7136`, `ly 0.6267`). Ở phép thử analogy, quên loại `{a, b, c}` làm `hà_nội : việt_nam :: tokyo : ?` trả nhầm chính `'tokyo' (1.0)` thay vì `'nhật_bản' (0.981)`.

## Quy trình huấn luyện, lỗi thường gặp và phạm vi áp dụng

Quy trình huấn luyện Word2Vec chuẩn gồm năm bước: (1) chuẩn hóa NFC, tách từ ghép tiếng Việt (`học_máy`, `cà_phê`) và lọc bỏ từ quá hiếm bằng ngưỡng `min_count`; (2) giảm mẫu các từ chức năng quá phổ biến trước khi trượt cửa sổ bán kính $m$ để sinh cặp `(center, context)` hoặc mẫu CBOW; (3) dựng bảng phân phối nhiễu $P_n(w) \propto f(w)^{3/4}$; (4) tối ưu mất mát SGNS bằng `BCEWithLogitsLoss` và chỉ cập nhật các hàng tương ứng trong $W, W'$; (5) chuẩn hóa $\ell_2$ bảng $W$ để tìm láng giềng gần nhất hoặc dùng làm tầng khởi tạo cho mô hình xuôi dòng.

Bốn lỗi cần tránh khi áp dụng:
- **Quên chuẩn hóa $\ell_2$ hoặc quên loại `{a, b, c}` trong Word Analogy:** Từ tần suất cao có chuẩn vector lớn sẽ lấn át tích vô hướng thô, còn thiếu loại trừ đầu vào thường trả lại chính từ $b$ hoặc $c$.
- **Lấy nhầm phân phối đồng đều thay vì lũy thừa $3/4$ khi lấy mẫu âm:** Phân phối đều phạt quá nặng từ hiếm, còn phân phối $f(w)^1$ khiến từ chức năng chiếm hết suất mẫu âm.
- **Đặt sai cửa sổ $m$ hoặc tách tiếng Việt bằng `.split()`:** Cửa sổ nhỏ ($m \in [1, 2]$) học quan hệ cú pháp và thay thế (`cà_phê`, `trà`), cửa sổ lớn ($m \in [5, 10]$) học chủ đề rộng; tách rời âm tiết tiếng Việt làm mất nghĩa từ ghép.
- **Kỳ vọng Word2Vec xử lý OOV hoặc từ đa nghĩa:** Embedding tĩnh gán đúng một vector duy nhất cho mỗi từ trong từ điển; OOV cần subword (`nlp-09`), còn đa nghĩa cần embedding theo ngữ cảnh (`nlp-10`).

## Kiến thức cần nhớ

- Word Embeddings nén biểu diễn từ thành vector đặc $d$ chiều dựa trên giả thuyết phân bố từ ngữ cảnh.
- **CBOW** đoán từ tâm từ trung bình ngữ cảnh (nhanh, mượt nhiễu), còn **Skip-gram** dùng từ tâm đoán từng từ ngữ cảnh (tốt hơn cho từ hiếm).
- **SGNS** thay Softmax $O(\lvert V \rvert)$ bằng $k + 1$ bài toán phân loại nhị phân qua `BCEWithLogitsLoss` với phân phối nhiễu $P_n(w) \propto f(w)^{3/4}$.
- Luôn chuẩn hóa $\ell_2$ khi đo Cosine Similarity và loại bỏ `{a, b, c}` trong `3CosAdd`; ghi nhớ giới hạn đa nghĩa của vector tĩnh để chuyển sang Transformer ở các bài sau.

<!-- tier:deep -->
## Đào sâu: Subsampling từ phổ biến, PMI dịch chuyển và bất đối xứng hình học

Để tăng chất lượng biểu diễn và tốc độ huấn luyện trên ngữ liệu lớn, Word2Vec bổ sung hai cơ chế thống kê quan trọng trước và trong lúc lấy mẫu:

1. **Giảm mẫu từ chức năng quá phổ biến (Subsampling):** Các từ như `"và"`, `"là"`, `"của"` xuất hiện dày đặc nhưng mang ít thông tin phân biệt ngữ nghĩa. Trước khi tạo cặp cửa sổ trượt, mỗi từ $w$ có tần suất tương đối $f(w)$ được loại bỏ với xác suất:

$$
P_{\text{drop}}(w) = 1 - \sqrt{\frac{t}{f(w)}} \qquad \text{(thường } t \approx 10^{-5}\text{)}
$$

Phép giữ lại theo tỷ lệ $1/\sqrt{f(w)}$ vừa cắt giảm mạnh số cặp thừa của từ chức năng, vừa mở rộng hiệu quả tầm nhìn ngữ cảnh thực tế sang các từ mang nội dung quan trọng xung quanh.

2. **Bản chất phân rã ma trận PMI của SGNS:** Levy & Goldberg (2014) chứng minh rằng khi số chiều $d$ đủ lớn, tối ưu hàm mục tiêu SGNS với $k$ mẫu âm rút từ $P_n(w)$ tương đương ngầm định với việc phân rã ma trận **Pointwise Mutual Information (PMI) dịch chuyển**:

$$
u_{w_o}^\top v_{w_c} \approx \text{PMI}(w_c, w_o) - \ln k = \ln \frac{P(w_c, w_o)}{P(w_c)P(w_o)} - \ln k
$$

Nói cách khác, tích vô hướng $u_{w_o}^\top v_{w_c}$ không bị phụ thuộc thô vào tần suất mà phản ánh tỷ lệ đồng xuất hiện vượt kỳ vọng ngẫu nhiên, bị trừ bởi hằng số $\ln k$.

3. **Tính bất đẳng hướng (anisotropy) và giới hạn tĩnh:** Trong không gian embedding thực tế, các vector thường phân bố lệch về một nón hẹp theo tần suất từ thay vì trải đều đẳng hướng trên mặt cầu đơn vị, nên việc chuẩn hóa $\ell_2$ (và đôi khi trừ vector trung bình) rất quan trọng khi đo Cosine. Dù vậy, vì mỗi từ $w$ chỉ chiếm một hàng duy nhất $W[w, :]$, mọi nghĩa của từ đa nghĩa vẫn bị trộn tuyến tính theo tỷ lệ xuất hiện trong kho văn bản.

## Tài liệu tham khảo

- Daniel Jurafsky & James H. Martin, *Speech and Language Processing* (3rd ed., nguồn `slp3`), Chương 6: *Vector Semantics and Embeddings*, Mục 6.1 đến 6.8 tại https://web.stanford.edu/~jurafsky/slp3/.
- Aston Zhang, Zachary C. Lipton, Mu Li & Alexander J. Smola, *Dive into Deep Learning* (nguồn `d2l`), Chương 15: *Natural Language Processing: Pretraining*, Mục 15.1 (*Word Embedding: word2vec*) và 15.2 (*Approximate Training*) tại https://d2l.ai/.
