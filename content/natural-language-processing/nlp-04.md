---
id: nlp-04
slug: ngram-language-models
course: natural-language-processing
order: 4
title: Mô hình ngôn ngữ N-gram và Perplexity
englishTitle: N-gram Language Models
difficulty: intermediate
estimatedMinutes: 12
prerequisites: [nlp-01, fnd-06]
tags: [ngram, smoothing, perplexity]
sources: [slp3]
---

<!-- tier:quick -->
## Hiểu nhanh

**Mô hình ngôn ngữ N-gram** là mô hình thống kê ước lượng xác suất của một chuỗi từ dựa trên **giả định Markov**, chỉ xét $n - 1$ từ đứng ngay trước từ cần đoán.

Nó được dùng để chấm điểm độ tự nhiên của câu tiếng Việt, gợi ý từ tiếp theo khi nhập liệu và tái xếp hạng ứng viên trong nhận dạng giọng nói. Thay vì đếm cả câu dài vốn gần như luôn có tần suất bằng `0`, mô hình tách chuỗi thành từng cửa sổ ngắn, đồng thời xử lý cụm từ chưa gặp bằng làm mịn **Add-$k$**.

![Sơ đồ quy trình mô hình ngôn ngữ N-gram, làm mịn Add-k và tính Perplexity](/diagrams/nlp-04.svg)

**Quan sát hình:** Chuỗi được bọc biên `<s>` và `</s>` để tính đủ xác suất bắt đầu và kết thúc câu. Ở nhánh MLE, một cặp chưa gặp làm xác suất cả câu sập về `0` và Perplexity thành vô cực; nhánh Add-$k$ cộng lượng đếm giả $k > 0$ giúp mọi xác suất dương và tính trong không gian log để tránh tràn số dưới.

**Công thức quan trọng nhất:** **Perplexity** đo độ bất định trung bình của mô hình trên mỗi bước dự đoán:

$$\text{PP}(W) = \exp\!\left(-\frac{1}{N} \sum_{i=1}^{N} \ln P(w_i \mid w_{i-n+1}^{i-1})\right)$$

Mô hình dự đoán càng tự tin và sát phân phối thật thì $\ln P$ càng gần `0`, kéo giá trị `PP(W)` xuống càng thấp.

**Khi nào nên sử dụng:** Phù hợp làm baseline nhẹ, dễ kiểm chứng trên ngữ liệu nhỏ hoặc thiết bị tài nguyên thấp. Tuy nhiên, khi tăng $n$ lớn, số tổ hợp N-gram bùng nổ và dữ liệu trở nên quá thưa; cần mô hình neural (`nlp-05`, `nlp-10`) khi bài toán đòi hỏi ngữ cảnh dài hoặc khái quát hóa từ đồng nghĩa.

**Ví dụ đơn giản:** Với Bigram ($n = 2$) trên `|V| = 7` từ, câu `"bạn học toán"` (`N = 4` bước gồm `</s>`) chứa cặp chưa gặp `("bạn", "học")` nên MLE cho $P = 0$ và `PP = inf`. Làm mịn Laplace ($k = 1$) giữ phân phối dương với `P(học | bạn) = 0.1250` (`PP = 4.6807`), còn tinh chỉnh $k = 0.1$ trên ngữ liệu nhỏ giảm tiếp xuống `PP = 3.2649`.

<!-- tier:core -->
## Chuỗi Markov N-gram và làm mịn Add-$k$

Kế thừa bước chuẩn hóa Unicode và tách từ ghép giữ nguyên cụm như `học_máy` ở `nlp-01`, cùng quy tắc xác suất có điều kiện ở `fnd-06`, mô hình N-gram mở rộng câu bằng $n - 1$ token mở đầu `<s>` (khi $n \ge 2$) và một token kết thúc `</s>` để học phân phối độ dài câu:

$$
P(w_1^{m+1}) \approx \prod_{i=1}^{m+1} P(w_i \mid w_{i-n+1}^{i-1})
$$

Khi $n = 1$ (Unigram), các từ độc lập nhau; khi $n = 2$ (Bigram), từ hiện tại chỉ phụ thuộc 1 từ ngay trước; khi $n = 3$ (Trigram), từ hiện tại phụ thuộc 2 từ ngay trước. Bảng sau giúp lựa chọn bậc mô hình phù hợp:

| Tiêu chí | Unigram ($n = 1$) | Bigram / Trigram ($n = 2, 3$) | N-gram cao ($n \ge 4$) hoặc mạng neural |
| --- | --- | --- | --- |
| Ngữ cảnh sử dụng | Không xét lịch sử | $1$ đến $2$ từ đứng ngay trước | Toàn bộ ngữ cảnh dài |
| Độ thưa dữ liệu | Rất ít thưa | Thưa vừa, cần Add-$k$ | Rất thưa nếu đếm bảng; neural chia sẻ embedding |
| Tốc độ & phần cứng | Cực nhanh, bộ nhớ $O(\lvert V \rvert)$ | Chạy nhanh trên CPU | Thường cần GPU để huấn luyện |
| Ứng dụng tiêu biểu | Đường cơ sở, lọc từ khóa | Sửa chính tả nhanh, gợi ý từ nhẹ | Dịch máy, tóm tắt, sinh văn bản dài |

## Công thức ước lượng và Perplexity

Gọi $C(h, w)$ là số lần ngữ cảnh $h = w_{i-n+1}^{i-1}$ đi kèm từ $w$ trong tập huấn luyện, và $V$ là tập từ vựng dự đoán gồm các từ đã biết, `</s>` (và `<UNK>` nếu mở từ vựng, không tính `<s>`). Công thức làm mịn **Add-$k$** (khi $k = 0$ là **MLE**, khi $k = 1$ là **Laplace**) là:

$$
P_{+k}(w_i \mid w_{i-n+1}^{i-1}) = \frac{C(w_{i-n+1}^{i-1}, w_i) + k}{C(w_{i-n+1}^{i-1}) + k \lvert V \rvert}
$$

Để tránh xác suất chuỗi $P(W)$ co về `0` khi câu dài và chuẩn hóa theo số token dự đoán $N$ (gồm `</s>`, không gồm `<s>`), ta đánh giá bằng **Perplexity** tính qua tổng logarit tự nhiên:

$$
\text{PP}(W) = P(w_1, \dots, w_N)^{-1/N} = \exp\left( -\frac{1}{N} \sum_{i=1}^{N} \ln P(w_i \mid w_{i-n+1}^{i-1}) \right)
$$

Perplexity có ý nghĩa là hệ số phân nhánh trung bình: $\text{PP} = 10$ tương đương độ bất định khi đoán ngẫu nhiên đều giữa $10$ ứng viên ở mỗi bước, nên **càng thấp càng tốt**.

**Ví dụ tính bằng tay:** Xét 3 câu huấn luyện: `<s> tôi thích học_máy </s>`, `<s> tôi học toán </s>`, `<s> bạn thích toán </s>`. Tập từ vựng dự đoán (không tính `<s>`) là `V = {</s>, bạn, học, học_máy, thích, toán, tôi}` nên $\lvert V \rvert = 7$. Từ dữ liệu đếm được: $C(\text{<s>}) = 3$ (gồm `tôi`: 2, `bạn`: 1), $C(\text{tôi}) = 2$ (`thích`: 1, `học`: 1), $C(\text{bạn}) = 1$ (`thích`: 1), $C(\text{thích}) = 2$ (`học_máy`: 1, `toán`: 1), $C(\text{học}) = 1$ (`toán`: 1), $C(\text{toán}) = 2$ (`</s>`: 2).

- **Câu đã thấy `<s> tôi thích toán </s>` ($N = 4$):** Tất cả 4 cặp Bigram đều có mặt trong tập huấn luyện, nên MLE ($k = 0$) cho xác suất lần lượt là $\frac{2}{3} \cdot \frac{1}{2} \cdot \frac{1}{2} \cdot \frac{2}{2} = \frac{1}{6} \approx 0.166667$, suy ra $\text{PP}_{\text{MLE}} = 6^{1/4} \approx 1.5651$.
- **Câu chưa thấy `<s> bạn học toán </s>` ($N = 4$):** Cặp `("bạn", "học")` có $C = 0$, nên MLE cho $P_{\text{MLE}}(\text{học} \mid \text{bạn}) = 0$, làm cả câu bằng `0` và $\text{PP}_{\text{MLE}} = \infty$. Khi dùng **Laplace ($k = 1$, mẫu số cộng thêm $7$)**, bốn xác suất lần lượt là $\frac{1+1}{3+7} = 0.2000$, $\frac{0+1}{1+7} = 0.1250$, $\frac{1+1}{1+7} = 0.2500$ và $\frac{2+1}{2+7} = \frac{1}{3}$, tích bằng $\frac{1}{480} \approx 0.002083$ cho $\text{PP}_{+1} = 480^{1/4} \approx 4.6807$. Khi hạ về **Add-$0.1$ ($k = 0.1$, mẫu số cộng thêm $0.7$)**, bốn xác suất là $\frac{1.1}{3.7} \approx 0.2973$, $\frac{0.1}{1.7} \approx 0.0588$, $\frac{1.1}{1.7} \approx 0.6471$, $\frac{2.1}{2.7} \approx 0.7778$; tích bằng $0.008801$ giúp hạ $\text{PP}_{+0.1}$ xuống `3.2649` nhờ giữ lại nhiều khối xác suất cho các cặp đã gặp.

## Code mẫu: Tính xác suất Add-$k$ và Perplexity theo log-space

Đoạn trích từ `examples/natural-language-processing/nlp-04.py` cài đặt phương thức tính xác suất có điều kiện và Perplexity ổn định số học:

```python
    def prob(self, token: str, context: tuple[str, ...]) -> float:
        if not self.use_unk and token not in self.vocab:
            return 0.0
        target = token if (token in self.vocab or not self.use_unk) else UNK
        mapped_ctx = tuple(
            c if (c == BOS or c in self.vocab or not self.use_unk) else UNK
            for c in context
        )
        c_ngram = self.ngram_counts[mapped_ctx + (target,)]
        c_ctx = self.context_counts[mapped_ctx]
        denom = c_ctx + self.k * len(self.vocab)
        return 0.0 if denom == 0.0 else (c_ngram + self.k) / denom

    def perplexity(self, sentences: list[str]) -> float:
        total_log_p, total_n = 0.0, 0
        for sent in sentences:
            lp, n_pred = self.sentence_log_prob(sent)
            total_n += n_pred
            if math.isinf(lp):
                return math.inf
            total_log_p += lp
        return math.exp(-total_log_p / total_n)
```

- **Thống nhất `BOS` và `EOS`:** Khi tạo từ điển, `</s>` được thêm vào `self.vocab` để tính xác suất dừng câu, còn `<s>` chỉ nằm ở tiền tố ngữ cảnh nên không làm phình mẫu số `len(self.vocab)`.
- **Tránh tràn số dưới (`underflow_demo`):** Trên chuỗi 150 bước với xác suất mỗi bước `p = 0.005`, nhân trực tiếp `float64` chạm về `0.0`, trong khi cộng `math.log` cho `-794.7476` và khôi phục chính xác `PP = 200.0000`.
- **Thực nghiệm ngữ liệu tiếng Việt (`30` train / `6` val / `6` test, $\lvert V \rvert = 56$):** Chọn $k$ trên validation giúp Bigram đạt `Val PP = 11.25`, `Test PP = 8.96` (tại `k=0.01`), tốt hơn Unigram (`Test PP = 20.06`); còn Trigram với dữ liệu nhỏ đạt `Test PP = 9.05` nhưng nếu dùng Laplace `k=1` lại tăng vọt lên `34.11`.

## Quy trình thực hành và lỗi thường gặp

Quy trình dựng mô hình N-gram chuẩn gồm năm bước: (1) chuẩn hóa Unicode NFC, tách từ ghép nhất quán và chốt từ điển $V$ chỉ trên tập huấn luyện (thay từ hiếm bằng `<UNK>` nếu dùng từ vựng mở), thêm $n - 1$ token `<s>` ở đầu và `</s>` ở cuối mỗi câu; (2) trượt cửa sổ độ dài $n$ để đếm bảng `ngram_counts` và `context_counts`; (3) cộng $\ln P_{+k}$ trong không gian log; (4) quét lưới giá trị $k$ (ví dụ `0.001, 0.01, 0.05, 0.1, 0.5, 1.0`) trên tập validation; (5) khóa cặp $(n, k)$ tốt nhất và đánh giá một lần trên tập kiểm thử.

Bốn lỗi hay gặp khi triển khai:
- **So sánh Perplexity giữa hai bộ tách token hoặc từ vựng $V$ khác nhau:** Thay đổi từ tách âm tiết sang tách từ ghép làm thay đổi cả $N$ lẫn $\lvert V \rvert$, khiến con số Perplexity mất ý nghĩa so sánh trực tiếp.
- **Dùng Laplace ($k = 1$) mặc định cho ngữ liệu lớn hoặc Trigram:** Khi $\lvert V \rvert$ hàng chục nghìn, $k\lvert V \rvert$ áp đảo hoàn toàn $C(h)$, làm phẳng phân phối và đẩy Perplexity tăng cao. Luôn tinh chỉnh $k \ll 1$ trên tập validation.
- **Quên tính `</s>` vào $N$ hoặc đưa nhầm `<s>` vào tập dự đoán $V$:** Ký hiệu `<s>` chỉ đóng vai trò ngữ cảnh mở đầu, không bao giờ là mục tiêu dự đoán; ngược lại `</s>` bắt buộc phải nằm trong $V$ và được đếm vào $N$.
- **Tinh chỉnh siêu tham số $k$ trực tiếp trên tập kiểm thử:** Làm kết quả Perplexity bị lạc quan giả tạo do rò rỉ dữ liệu.

## Kiến thức cần nhớ

- Mô hình N-gram xấp xỉ xác suất chuỗi bằng quy tắc dây chuyền kết hợp giả định Markov bậc $n - 1$.
- Ước lượng MLE gán xác suất `0` cho N-gram chưa gặp, khiến xác suất cả câu bằng `0` và Perplexity thành $\infty$; làm mịn Add-$k$ bảo toàn tổng xác suất bằng `1` và giữ mọi xác suất dương.
- Luôn cộng log-xác suất âm rồi tính $\exp(-\frac{1}{N} \sum \ln P)$ để tránh tràn số dưới trên chuỗi dài.
- Chỉ so sánh Perplexity trên cùng tập kiểm thử và cùng bộ từ vựng/tách token; luôn chọn hệ số $k$ trên validation.

<!-- tier:deep -->
## Đào sâu: Chứng minh liên hệ Cross-Entropy với Perplexity và giới hạn của Add-$k$

Để thấy vì sao Perplexity vừa là đại lượng thông tin học vừa là hệ số phân nhánh trung bình, xét tập kiểm thử dài $N$ token. Theo định nghĩa, Entropy chéo thực nghiệm (tính bằng bit/token) giữa phân phối dữ liệu thật và mô hình $P$ là:

$$
H(W) = -\frac{1}{N} \sum_{i=1}^{N} \log_2 P(w_i \mid w_{i-n+1}^{i-1}) = \log_2 \left( \prod_{i=1}^{N} P(w_i \mid w_{i-n+1}^{i-1}) \right)^{-1/N} = \log_2 \text{PP}(W)
$$

Lấy lũy thừa cơ số $2$ hai vế thu được $\text{PP}(W) = 2^{H(W)}$. Khi đổi sang cơ số tự nhiên $e$, hàm mất mát Cross-Entropy trung bình $L_{\text{CE}} = -\frac{1}{N}\sum \ln P$ thỏa $\text{PP}(W) = \exp(L_{\text{CE}})$, nghĩa là **tối thiểu hóa Perplexity tương đương hoàn toàn với tối thiểu hóa Cross-Entropy**. Với một mô hình đoán đều trên $K$ từ ứng viên ($P = 1/K$ ở mọi bước), $\text{PP} = \big((1/K)^N\big)^{-1/N} = K$, khẳng định ý nghĩa hệ số phân nhánh hiệu dụng.

Về mặt Bayes, ước lượng Add-$k$ chính là kỳ vọng hậu nghiệm (posterior mean) của phân phối Đa thức (Multinomial) khi đặt phân phối tiên nghiệm đối xứng $\text{Dirichlet}(k, \dots, k)$ lên $\lvert V \rvert$ khả năng:

$$
\sum_{w \in V} P_{+k}(w \mid h) = \frac{\sum_{w \in V} C(h, w) + k\lvert V \rvert}{C(h) + k\lvert V \rvert} = 1
$$

Tuy nhiên, chính tính đối xứng này tạo ra điểm yếu cố hữu của Add-$k$: mọi từ chưa từng thấy sau ngữ cảnh $h$ đều nhận xác suất $\frac{k}{C(h) + k\lvert V \rvert}$ bất kể tần suất chung của từ đó trong ngôn ngữ cao hay thấp. Khi $\lvert V \rvert$ lớn và $k\lvert V \rvert \gg C(h)$, lượng xác suất bị rút từ các N-gram đã thấy để chia cho hàng vạn cặp vô nghĩa trở nên quá lớn. Trong thực tế NLP thống kê, bài toán này được giải quyết tốt hơn bằng **Interpolation** (trộn tuyến tính Unigram, Bigram, Trigram) và **Kneser-Ney Smoothing** (chiết khấu cố định và cân nhắc độ đa dạng ngữ cảnh đi trước của mỗi từ).

## Tài liệu tham khảo

- Daniel Jurafsky, James H. Martin (nguồn `slp3`), *Speech and Language Processing*, 3rd Edition Web Draft (bản thảo tháng 1/2025 và cập nhật tháng 8/2026, chưa phải bản in cuối cùng), Chương 3: *N-gram Language Models* (https://web.stanford.edu/~jurafsky/slp3/).
