---
id: nlp-12
slug: end-to-end-nlp-project
course: natural-language-processing
order: 12
title: "Dự án NLP hoàn chỉnh: Phân loại và tìm kiếm tiếng Việt"
englishTitle: End-to-end NLP Project
difficulty: intermediate
estimatedMinutes: 17
prerequisites: [nlp-03, nlp-09, nlp-11]
tags: [project, vietnamese-nlp, semantic-search]
sources: [slp3, sklearn, pytorch-docs]
playground: null
isSupplementary: false
---

<!-- tier:quick -->
## Hiểu nhanh

Bài tổng kết này ghép toàn bộ quy trình NLP thành hệ thống **phân loại chủ đề và tìm kiếm ngữ nghĩa Hybrid tiếng Việt** chạy trên CPU với bộ dữ liệu `240` câu thuộc bốn lĩnh vực.

Hệ thống giải quyết bài toán thực tế nơi dữ liệu trộn `NFD`/`NFC`, câu ngắn có từ khóa chuyên ngành xen lẫn diễn đạt đồng nghĩa, và cần kiểm soát chống rò rỉ dữ liệu từ bước tách từ tới chọn ngưỡng kết hợp.

![Sơ đồ kiến trúc dự án NLP tiếng Việt: Tiền xử lý NFC và tách từ ghép, hai nhánh TF-IDF và Neural Subword Embedding, phân loại chủ đề và tìm kiếm ngữ nghĩa Hybrid](/diagrams/nlp-12.svg)

**Quan sát hình:** Văn bản được chuẩn hóa `NFC`, tách từ ghép Longest Matching và chia `160` train / `40` val / `40` test trước khi dựng từ điển. Hệ thống chạy song song **TF-IDF + Logistic Regression** (`nlp-03`) và **Neural Subword Embedding** (`nlp-09`, `nlp-11`) tối ưu Cross-Entropy + Contrastive Cosine, rồi hợp nhất thành **Hybrid Search**.

**Công thức quan trọng nhất:** Điểm xếp hạng **Hybrid Search** nội suy giữa độ tương đồng ngữ nghĩa dày và độ khớp từ khóa:

$$s_{\text{hybrid}}(q, d) = \alpha \, \big(\tilde{h}_q^\top \tilde{h}_d\big) + (1 - \alpha) \, \cos_{\text{tfidf}}(q, d)$$

Trọng số $\alpha$ chọn trên Validation giúp cân bằng khả năng hiểu đồng nghĩa với độ nhạy từ khóa chuyên ngành.

**Khi nào nên sử dụng:** Dùng làm kiến trúc tham chiếu cho hệ thống phân loại và truy xuất tiếng Việt gọn nhẹ trên CPU; luôn chia tập trước khi khớp từ điển hoặc TF-IDF và chỉ chọn $\alpha$ trên Validation.

| Thành phần | Tín hiệu chính | Độ trễ | Vai trò |
| --- | --- | --- | --- |
| **TF-IDF + LogReg** | Từ khóa 1-2 gram thưa | `~1.1 ms` | Baseline nhanh, khớp từ khóa |
| **Neural Subword** | Từ ghép, âm tiết, 3-ký tự | `~68 ms` | Giảm OOV, hiểu đồng nghĩa |
| **Hybrid Search** | Tổ hợp lồi theo $\alpha$ | Thấp trên CPU | Cân bằng ngữ nghĩa và từ khóa |

**Ví dụ đơn giản:** Trên `40` câu Test, `Neural Subword` nâng `Macro-F1` từ `0.8768` (`TF-IDF`) lên `0.9261`. Ở tìm kiếm với $\alpha = 0.85$, `Hybrid Search` đạt `P@1 = 0.9500`, `P@3 = 0.9083` và `MRR@5 = 0.9583` (vượt `P@1 = 0.6000` của TF-IDF), đồng thời xử lý đúng câu dạng `NFD` `"Lãi suất vay ngân hàng mua nhà hiện nay"`.

<!-- tier:core -->
## Kiến trúc hai nhánh và quy trình chống rò rỉ dữ liệu

Kết hợp `Pipeline` TF-IDF từ `nlp-03`, đặc trưng subword từ `nlp-09`, chuẩn hóa $\ell_2$ với học tương phản từ `nlp-11` (cùng chuẩn hóa Unicode NFC và Longest Matching từ `nlp-01`), hệ thống vận hành theo bốn tầng rõ ràng:

1. **Tiền xử lý và tách từ ghép tiếng Việt:** Đưa mọi văn bản thô về Unicode `NFC`, hạ chữ thường, làm sạch dấu câu và áp dụng Longest Matching ghép cụm đa âm tiết tối đa bằng độ dài cụm dài nhất trong từ điển (như cụm 5 âm tiết `xử_lý_ngôn_ngữ_tự_nhiên`). Với nhánh Neural, mỗi từ ghép sinh thêm âm tiết thành phần (`syl:học`, `syl:máy`) và mảnh 3 ký tự (`sub:<họ`, `sub:học`, `sub:ọc>`) để giảm mạnh `[UNK]` trên dữ liệu nhỏ.
2. **Chia tập phân tầng trước khi trích xuất đặc trưng:** Tách `160` Train / `40` Val / `40` Test với `stratify=labels` và `SEED = 42` trước khi khớp `TfidfVectorizer` hay lập `vocab` (`min_freq=2`).
3. **Hai bộ phân loại song song:** Nhánh nền `TF-IDF (1,2-gram) + LogisticRegression` chọn tham số `C` trên Validation; nhánh `Neural Subword Embedding` ánh xạ qua `nn.Embedding(..., padding_idx=0)`, tính Masked Mean Pooling theo mặt nạ $m_t = \mathbb{I}(u_t \neq 0)$, chiếu qua `ReLU` và chuẩn hóa $\ell_2$ thành vector $\tilde{h} \in \mathbb{R}^{24}$:

$$
\bar{e} = \frac{\sum_{t=1}^{T} m_t E[u_t]}{\max\big(\sum_{t=1}^{T} m_t,\, 1\big)}, \qquad h = \text{ReLU}(W_p \bar{e} + b_p), \qquad \tilde{h} = \frac{h}{\max(\lVert h \rVert_2, \epsilon)}
$$

4. **Hàm mất mát kép và tìm kiếm Hybrid:** Trên mỗi mini-batch, nhánh Neural tối ưu tổng $\mathcal{L} = \mathcal{L}_{\text{CE}} + \lambda \, \mathcal{L}_{\text{con}}$ ($\lambda = 0.40, \tau = 0.20$), trong đó $\mathcal{L}_{\text{con}}$ kéo các câu cùng nhãn chủ đề $\mathcal{P}(i)$ lại gần trên mặt cầu đơn vị:

$$
\mathcal{L}_{\text{con}} = -\frac{1}{\lvert \mathcal{A} \rvert} \sum_{i \in \mathcal{A}} \frac{1}{\lvert \mathcal{P}(i) \rvert} \sum_{p \in \mathcal{P}(i)} \ln \frac{\exp\big(\tilde{h}_i^\top \tilde{h}_p / \tau\big)}{\sum_{a \neq i} \exp\big(\tilde{h}_i^\top \tilde{h}_a / \tau\big)}
$$

Ở bước tìm kiếm, điểm xếp hạng kết hợp giữa cosine từ vector dày $\tilde{h}$ và cosine TF-IDF theo trọng số $\alpha \in [0, 1]$ chọn trên Validation, đánh giá qua $\text{P@}k$ và $\text{MRR@}5$:

$$
s_{\text{hybrid}}(q, d) = \alpha \, \big(\tilde{h}_q^\top \tilde{h}_d\big) + (1 - \alpha) \, \cos_{\text{tfidf}}(q, d)
$$

**Ví dụ tính bằng tay:**
- **Chuẩn hóa `NFD` và Masked Mean Pooling:** Truy vấn `"Lãi suất vay ngân hàng"` ở dạng `NFD` (27 ký tự) chuẩn hóa `NFC` và tách từ ghép thành `["lãi_suất", "vay", "ngân_hàng"]`. Khi đệm về $T = 4$ (`u = [4, 7, 9, 0]`, $m = [1, 1, 1, 0]$) với $E[4]=[0.6, 0.3], E[7]=[0.3, 0.9], E[9]=[0.9, 0.0]$, Masked Mean Pool chia cho $\sum m_t = 3$ cho $\bar{e} = [0.6, 0.4]$ (chuẩn hóa $\ell_2$ thành $[0.8321, 0.5547]$); chia nhầm cho `4` sẽ làm lệch biên độ đầu vào của bias $b_p$ trước `ReLU`.
- **Xếp hạng Hybrid ($\alpha = 0.6$):** Nếu $d_0$ có $s_{\text{dense}} = 0.8, \cos_{\text{tfidf}} = 0.0$ và $d_1$ có $s_{\text{dense}} = 0.6, \cos_{\text{tfidf}} = 1.0$, thì $s_{\text{hybrid}}(q, d_0) = 0.4800$ còn $s_{\text{hybrid}}(q, d_1) = 0.6(0.6) + 0.4(1.0) = 0.7600$, đưa $d_1$ lên hạng 1 nhờ khớp từ khóa chuyên ngành.

## Code mẫu: Bộ mã hóa `NeuralTextEncoderClassifier`

Đoạn trích từ `examples/natural-language-processing/nlp-12.py` cài đặt Masked Mean Pooling, chiếu `ReLU`, chuẩn hóa $\ell_2$ và đầu phân loại tuyến tính:

```python
class NeuralTextEncoderClassifier(nn.Module):
    def __init__(self, vocab_size: int, emb_dim: int, proj_dim: int, num_classes: int) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.proj = nn.Linear(emb_dim, proj_dim)
        self.dropout = nn.Dropout(0.30)
        self.classifier = nn.Linear(proj_dim, num_classes)

    def encode(self, token_ids: torch.Tensor) -> torch.Tensor:
        emb = self.embedding(token_ids)
        mask = (token_ids != 0).unsqueeze(-1).float()
        mean_emb = (emb * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        return F.normalize(F.relu(self.proj(mean_emb)), p=2, dim=1)

    def forward(self, token_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        emb_vec = self.encode(token_ids)
        return self.classifier(self.dropout(emb_vec)), emb_vec
```

- **Trả về đồng thời `(logits, emb_vec)`:** Cho phép tính trực tiếp $\mathcal{L}_{\text{CE}}$ trên `logits` và $\mathcal{L}_{\text{con}}$ trên vector đơn vị `emb_vec` trong cùng một lượt lan truyền xuôi.
- **Bảo vệ mẫu số `clamp(min=1.0)` và chuẩn hóa `F.normalize`:** Ngăn chia cho `0` khi chuỗi rỗng và đưa vector câu lên mặt cầu đơn vị 24 chiều.
- **Kết quả thực nghiệm từ `nlp-12.py`:** Trên câu `"Học máy và xử lý ngôn ngữ tự nhiên cho sinh viên"`, cả bản `NFC` (48 ký tự) lẫn `NFD` (61 ký tự) đều tách thành `['học_máy', 'và', 'xử_lý_ngôn_ngữ_tự_nhiên', 'cho', 'sinh_viên']`. Hai bảng dưới đây ghi nhận kết quả đánh giá trên `40` câu Test (tìm kiếm dùng `200` câu Train+Val làm kho tri thức với $\alpha = 0.85$ chọn trên Val):

| Mô hình phân loại | Val Macro-F1 | Test Accuracy | Test Macro-F1 | Số lỗi Test |
| --- | --- | --- | --- | --- |
| `TF-IDF + LogisticRegression` (`C = 0.5`) | `0.8268` | `0.8750` | `0.8768` | `5 / 40` |
| `Neural Subword Embedding` (`epoch 13`, `vocab = 1754`) | `0.8759` | `0.9250` | `0.9261` | `3 / 40` |

| Phương pháp tìm kiếm | P@1 | P@3 | MRR@5 |
| --- | --- | --- | --- |
| `TF-IDF Cosine` | `0.6000` | `0.6333` | `0.7279` |
| `Dense Embedding` | `0.9500` | `0.9000` | `0.9583` |
| `Hybrid (0.85 Dense + 0.15 TF-IDF)` | `0.9500` | `0.9083` | `0.9583` |

## Phân tích lỗi, lựa chọn phương án và lỗi thường gặp

Phân tích trực tiếp các câu sai trên tập `Test` cho thấy hai nguyên nhân cốt lõi: **giao thoa miền** (câu `"Mô hình học máy hỗ trợ bác sĩ phân tích dữ liệu bệnh án tại bệnh viện."` bị cả hai mô hình đoán nhầm từ `Công nghệ & AI` sang `Y tế & Sức khỏe`, với độ tự tin lần lượt `0.323` và `0.731`, vì mật độ từ khóa y khoa dày đặc `bác_sĩ`, `bệnh_án`, `bệnh_viện` lấn át `học_máy`) và **lệch từ khóa đơn lẻ** (`"Giáo trình nhập môn lập trình hướng dẫn chi tiết kiến thức nền tảng."` bị kéo từ `Giáo dục & Học đường` sang `Công nghệ & AI` với `conf = 0.591` do token `lập_trình`, còn câu `"Tập luyện thể dục đều đặn..."` thiếu từ bệnh viện nên chỉ đạt `conf = 0.414`).

Hệ thống gọn nhẹ này có 4 giới hạn rõ ràng: cỡ mẫu nhỏ (`240` câu với `160` câu train chưa đủ phủ biến thể ngôn ngữ dài); Mean-Pooling bỏ qua thứ tự từ và cấu trúc phủ định; từ điển Longest Matching cố định không xử lý được nhập nhằng ranh giới phụ thuộc ngữ cảnh; và thiếu tầng Cross-Encoder reranker tương tác chéo ở bước xếp hạng cuối.

| Bối cảnh dự án | Phương án đề xuất | Lý do kỹ thuật |
| --- | --- | --- |
| Dữ liệu nhỏ, cần diễn giải từ khóa trên CPU | `TF-IDF (1, 2)-gram + LogisticRegression` | Ít siêu tham số, xem trực tiếp trọng số từ vựng |
| Phân loại và tìm đồng nghĩa độ trễ dưới 1 ms | `Neural Subword Embedding` + `Hybrid Cosine` | Subword giảm OOV, Contrastive gom cụm, Hybrid giữ từ khóa |
| Văn bản dài, nhiều phủ định hoặc đa nghĩa | Fine-tune Transformer tiếng Việt (`nlp-10`, `nlp-11`) | Self-Attention nắm bắt trật tự và ngữ cảnh xa |

Bốn lỗi cần tránh khi triển khai: quên chuẩn hóa `NFC` trước khi tách từ ghép làm tăng đột biến `OOV`; khớp `vocab` hay `TfidfVectorizer` trước khi chia `Train / Val / Test`; chia nhầm mẫu số Mean-Pooling theo độ dài đệm $T$ thay vì số token thật $\sum m_t$; và tinh chỉnh trọng số $\alpha$ của Hybrid trực tiếp trên tập Test thay vì Validation.

Trên thực tế với lớp trợ lý `VietnameseNLPAssistant`, khi chạy truy vấn dạng `NFD` `"Lãi suất vay ngân hàng mua nhà hiện nay"`, hệ thống chuẩn hóa về `['lãi_suất', 'vay', 'ngân_hàng', 'mua', 'nhà', 'hiện', 'nay']`, phân loại đúng `Tài chính & Ngân hàng` (`conf = 0.730`) và kéo ra câu đúng đầu bảng (`hybrid = 0.876`, `dense = 0.993`, `tfidf = 0.209`), cho thấy rõ giá trị bổ trợ giữa hai nhánh.

## Kiến thức cần nhớ

- Quy trình NLP tiếng Việt bền vững bắt đầu bằng chuẩn hóa `NFC`, tách từ ghép Longest Matching (tới 5 âm tiết như `xử_lý_ngôn_ngữ_tự_nhiên`) và bổ sung đặc trưng subword để giảm OOV.
- Phân chia phân tầng `Train / Val / Test` trước khi khớp bộ biến đổi đặc trưng là nguyên tắc bắt buộc để loại trừ rò rỉ dữ liệu.
- Kết hợp Cross-Entropy với Contrastive Cosine trên `Neural Subword Embedding` nâng Test Macro-F1 từ `0.8768` lên `0.9261`, còn **Hybrid Search** ($\alpha = 0.85$ chọn trên Val) đạt `P@1 = 0.9500`, `P@3 = 0.9083` và `MRR@5 = 0.9583`.
- Phân tích lỗi giúp chỉ ra giới hạn của mô hình không xét cấu trúc cú pháp trước câu đa miền, tạo cơ sở chuyển sang fine-tune Transformer (`nlp-10`, `nlp-11`) khi quy mô bài toán mở rộng.

<!-- tier:deep -->
## Đào sâu: Supervised Contrastive Cosine so với InfoNCE và hiệu chỉnh Hybrid

Dù cùng tối ưu góc Cosine trên mặt cầu đơn vị, hàm mất mát **Supervised Contrastive Cosine ($\mathcal{L}_{\text{con}}$)** trong `nlp-12` khác **InfoNCE** trong `nlp-11` ở cấu trúc tập mẫu dương:

- Trong `nlp-11` (**fine-grained pair ranking**), mỗi truy vấn $q_i$ chỉ có duy nhất **một** tài liệu đích tương ứng $d_i^+$; mọi tài liệu khác trong batch đều bị đẩy ra xa. Do đó không gian embedding học cách phân biệt từng câu hỏi cụ thể (ví dụ phân biệt hỏi về `"học phí"` với `"điểm thi"`).
- Trong `nlp-12` (**topic-level clustering**), $\mathcal{P}(i) = \{p \neq i : y_p = y_i\}$ coi **tất cả** các câu cùng nhãn chủ đề trong mini-batch là mẫu dương, kéo cả cụm 40 câu cùng chuyên mục hội tụ về một vùng cô đặc trên mặt cầu 24 chiều. Điều này lý giải vì sao `MRR@5` đánh giá theo nhãn chủ đề tăng vọt lên `0.9583` ngay cả với mạng 1 lớp ẩn rất nhỏ, nhưng đồng thời khiến khoảng cách giữa hai tài liệu khác chủ đề gần nhau về mặt câu chữ (như câu giao thoa AI và Y tế) dễ bị kéo sát vào một cụm.

Khi triển khai tìm kiếm thực tế, tổ hợp lồi $s_{\text{hybrid}} = \alpha s_{\text{dense}} + (1 - \alpha) s_{\text{tfidf}}$ thực hiện phép nội suy giữa không gian ngữ nghĩa dày (có phân phối điểm dày, thường tập trung cao) và không gian từ khóa thưa (thường nhỏ hơn và thưa). Vì hai phân phối điểm có độ lệch chuẩn khác nhau, việc chọn $\alpha$ trên Validation (ở đây $\alpha = 0.85$) đóng vai trò cân bằng biên độ hai tín hiệu: giữ khả năng hiểu đồng nghĩa chủ đạo của Dense Embedding nhưng vẫn thưởng điểm quyết định khi xuất hiện từ khóa chuyên ngành chính xác như `P@3` tăng từ `0.9000` lên `0.9083`.

## Tài liệu tham khảo

- Giáo trình *Speech and Language Processing* (bản nháp web ấn bản thứ 3, nguồn `slp3`) của Daniel Jurafsky và James H. Martin, các chương về biểu diễn vector, phân loại văn bản và ngữ nghĩa vector tại https://web.stanford.edu/~jurafsky/slp3/.
- Tài liệu chính thức *scikit-learn User Guide* (nguồn `sklearn`), mục *Working With Text Data*, *TfidfVectorizer* và *Pipeline* tại https://scikit-learn.org/stable/tutorial/text_analytics/working_with_text_data.html.
- Tài liệu chính thức *PyTorch Documentation* (nguồn `pytorch-docs`), mục `torch.nn.Embedding` và `torch.nn.functional.normalize` tại https://docs.pytorch.org/docs/stable/nn.html.
