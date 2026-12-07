---
id: nlp-04
slug: ngram-language-models
course: nlp
order: 10
title: "Chuyên sâu: Mô hình ngôn ngữ N-gram và Perplexity"
englishTitle: "Optional Deep Dive: N-gram & Perplexity"
difficulty: intermediate
estimatedMinutes: 12
prerequisites:
  - nlp-01
tags:
  - ngram
  - perplexity
  - smoothing
sources:
  - slp3
libraries:
  - numpy
objectives:
  - Hiểu xác suất chuỗi Markov, làm mượt Laplace/Kneser-Ney và chỉ số Perplexity.
playground: null
isSupplementary: true
---

<!-- tier:quick -->

## Bài toán thực tế

Khi xây dựng bộ gợi ý từ tiếp theo cho bàn phím tiếng Việt, kiểm tra chính tả theo ngữ cảnh hoặc tái xếp hạng câu ứng viên từ nhận dạng giọng nói, hệ thống cần chấm điểm xem chuỗi *"tôi thích học_máy"* tự nhiên hơn chuỗi *"học_máy thích tôi"* bao nhiêu. Nếu chỉ đếm tần suất nguyên cả câu trong kho văn bản, hầu hết câu mới đều có xác suất bằng `0`.

**Mô hình ngôn ngữ N-gram** giải quyết bài toán này bằng giả định Markov: tách xác suất cả câu thành tích xác suất có điều kiện trên cửa sổ ngắn $n - 1$ từ đứng ngay trước, kết hợp làm mịn **Add-$k$** và tính **Perplexity** trong không gian log để đánh giá khách quan mà không cần GPU.

## Lý thuyết đủ dùng

![Sơ đồ quy trình mô hình ngôn ngữ N-gram, làm mịn Add-k và tính Perplexity](/diagrams/nlp-04.svg)

**Quan sát hình:** Câu văn được bọc biên `<s>` (mở đầu ngữ cảnh) và `</s>` (token kết thúc cần dự đoán). Ở nhánh MLE (`k = 0`), chỉ một cặp chưa từng thấy như `("bạn", "học")` làm xác suất cả câu sập về `0` và Perplexity thành vô cực. Nhánh làm mịn Add-$k$ cộng lượng đếm giả $k > 0$ vào tử số và $k\lvert V \rvert$ vào mẫu số, giữ mọi xác suất dương và tính trong không gian log để tránh tràn số dưới.

Hai công thức cốt lõi của N-gram:

1. **Ước lượng Add-$k$** ($k = 0$ là MLE, $k = 1$ là Laplace), với $C(h, w)$ là tần suất ngữ cảnh $h = w_{i-n+1}^{i-1}$ đi cùng từ $w$, và $V$ là từ vựng dự đoán gồm các từ đã biết, `</s>` (và `<UNK>` nếu dùng từ vựng mở, không đưa `<s>` vào $V$):

$$
P_{+k}(w_i \mid w_{i-n+1}^{i-1}) = \frac{C(w_{i-n+1}^{i-1}, w_i) + k}{C(w_{i-n+1}^{i-1}) + k\lvert V \rvert}
$$

2. **Perplexity trên tập kiểm thử dài $N$ token dự đoán** (tính cả `</s>`, không đếm `<s>`):

$$
\text{PP}(W) = \exp\!\left(-\frac{1}{N} \sum_{i=1}^{N} \ln P(w_i \mid w_{i-n+1}^{i-1})\right)
$$

Perplexity biểu diễn hệ số phân nhánh trung bình hiệu dụng của mô hình (tương đương chọn ngẫu nhiên đều giữa $\text{PP}$ ứng viên ở mỗi bước), nên **giá trị càng thấp càng tốt** khi so sánh trên cùng bộ tách từ và cùng tập kiểm thử.

**Khi nào nên dùng và không nên dùng:**

| Phương pháp | Nên dùng khi | Không nên dùng khi |
| --- | --- | --- |
| Unigram / Bigram / Trigram + Add-$k$ | Cần mô hình ngôn ngữ cực nhẹ chạy CPU, sửa chính tả nhanh hoặc chấm điểm baseline độ tự nhiên câu trên ngữ liệu hẹp | Cần nắm bắt ngữ cảnh phụ thuộc xa vượt 2-3 từ hoặc khái quát hóa từ đồng nghĩa chưa thấy (chuyển sang RNN/Transformer ở `nlp-07`, `nlp-10`) |
| Laplace ($k = 1$) cố định | Tập từ vựng rất nhỏ để minh họa công thức tính tay | Từ vựng lớn ($\lvert V \rvert$ hàng nghìn trở lên) vì $k\lvert V \rvert$ làm phẳng phân phối quá mức; luôn chọn $k \ll 1$ trên validation hoặc dùng Kneser-Ney |

## Thư viện sử dụng

| Thư viện | Công dụng trong bài toán | API chính | Input / Output | Tham số & lỗi phổ biến | Thay thế khi cần |
| --- | --- | --- | --- | --- | --- |
| Python chuẩn (`collections`, `math`) | Đếm N-gram, lưu bảng ngữ cảnh và cộng log-xác suất tránh underflow | `Counter`, `math.log`, `math.exp`, `random.Random` | Input: danh sách câu tách token; Output: xác suất có điều kiện, Perplexity và câu sinh thử | Đưa nhầm `<s>` vào `vocab` làm sai mẫu số $\lvert V \rvert$; quên đếm `</s>` vào $N$; nhân trực tiếp xác suất dẫn tới `0.0` | `nltk.lm` (`MLE`, `Laplace`, `KneserNeyInterpolated`) |
| `numpy` | Xử lý vector xác suất, chọn lưới siêu tham số $k$ và kiểm tra độ lệch số học | `np.log`, `np.exp`, `np.sum`, `np.isclose` | Input: mảng tần suất/xác suất; Output: độ đo Cross-Entropy và kiểm định tổng phân phối bằng `1.0` | Chia cho `0.0` khi gặp ngữ cảnh mới chưa thấy ở nhánh MLE (`k = 0`) | `scipy.special.logsumexp` |
| `kenlm` (Môi trường thực tế) | Huấn luyện và truy vấn N-gram quy mô lớn với Kneser-Ney Smoothing tối ưu bằng C++ | `kenlm.Model`, `.score()`, `.perplexity()` | Input: file văn bản đã tách từ hoặc ARPA model; Output: log10 probability và Perplexity nhanh | So sánh nhầm Perplexity giữa hai bộ tách âm tiết và tách từ ghép khác nhau | Mô hình ngôn ngữ neural (`Qwen`, `Llama`, `GPT`) |

## Workflow thực tế

1. **Chuẩn hóa NFC và chốt bộ tách từ nhất quán**: giữ nguyên cấu trúc token đã tách (ví dụ từ ghép `học_máy`) trên cả Train, Validation và Test để bảo toàn cùng hệ quy chiếu $N$ và $\lvert V \rvert$.
2. **Đóng khung từ vựng $V$ chỉ trên tập huấn luyện**: quy các từ hiếm (`count < min_freq`) về `<UNK>`, thêm `</s>` vào $V$ và tuyệt đối không đưa `<s>` vào tập mục tiêu dự đoán.
3. **Đếm bảng tần suất với $n - 1$ token `<s>` mở đầu**: trượt cửa sổ độ dài $n$ để điền `ngram_counts` và `context_counts`.
4. **Tính tổng $\ln P_{+k}$ trong log-space và tìm $k$ trên Validation**: quét lưới $k$ (như `0.001, 0.01, 0.05, 0.1, 0.5, 1.0`) trên tập Validation để tránh tràn số dưới và tránh làm phẳng quá mức.
5. **Khóa cấu hình $(n, k)$ và đánh giá một lần trên Test**: báo cáo Perplexity cuối cùng trên tập Test tách biệt hoàn toàn với quá trình chọn $k$.

## Tổng kết nhanh

- Mô hình N-gram xấp xỉ xác suất chuỗi bằng tích xác suất có điều kiện trên $n - 1$ từ đứng trước theo giả định Markov.
- Ước lượng MLE (`k = 0`) sụp đổ về xác suất `0` (`PP = inf`) chỉ với một cặp chưa gặp; làm mịn Add-$k$ giữ mọi xác suất dương và bảo toàn tổng phân phối trên $V$ bằng `1.0`.
- Luôn tính trong log-space bằng $\text{PP}(W) = \exp(-\frac{1}{N} \sum \ln P)$ để tránh tràn số dưới về `0.0` trên chuỗi dài (`N = 150` bước với `p = 0.005` cho product `0.0`, nhưng log-space khôi phục chính xác `PP = 200.0000`).
- Trên ngữ liệu nhỏ (`|V| = 56`), tinh chỉnh $k = 0.01$ trên validation đưa Bigram xuống `Test PP = 8.96` (tốt hơn hẳn Laplace `k = 1` ở mức `Val PP = 28.64` và Unigram `Test PP = 20.06`).
- Chỉ được phép so sánh Perplexity giữa hai mô hình khi dùng chung bộ tách token và cùng tập kiểm thử.

<!-- tier:practice -->

## Giải thích code mẫu theo khối

Toàn bộ mã nguồn thực thi chạy trên CPU tại [nlp-04.py](file:///examples/nlp/nlp-04.py), chia làm 4 khối rõ ràng:

- **Khối `ngram_model_scratch` (`AddKNGramLanguageModel`):** Cài đặt trọn vẹn lớp N-gram hỗ trợ bậc $n \ge 1$ bất kỳ, tách rạch ròi `BOS = "<s>"` (chỉ đặt ở tiền tố ngữ cảnh) và `EOS = "</s>"` (có mặt trong `self.vocab` và được đếm vào `n_pred`). Phương thức `prob` ánh xạ từ ngoài từ điển sang `<UNK>` (khi `use_unk=True`), còn `perplexity` cộng dồn `math.log(p)` trước khi lấy `math.exp`.
- **Khối `hand_example` (`run_hand_worked_example`):** Dựng đúng 3 câu huấn luyện nhỏ (`|V| = 7`) để đối chiếu `k = 0` (MLE), `k = 1` (Laplace) và `k = 0.1` trên câu đã gặp `"tôi thích toán"` lẫn câu chứa cặp mới `"bạn học toán"`, đồng thời assert tổng xác suất $\sum_{w \in V} P_{+1}(w \mid \text{"bạn"}) = 1.000000$.
- **Khối `underflow_demo` (`run_underflow_demo`):** Chứng minh trực tiếp giới hạn dấu phẩy động `float64` khi nhân xác suất `p = 0.005` qua `150` bước (tụt về `0.0`) so với cộng `math.log` (`-794.7476`) để khôi phục đúng `PP = 200.0000`.
- **Khối `corpus_perplexity_experiment` (`build_vietnamese_corpus`, `run_corpus_experiment`):** Khảo sát 3 bậc `N = 1, 2, 3` trên lưới `k_grid = [0.001, 0.01, 0.05, 0.1, 0.5, 1.0]` trên bộ 30 câu Train / 6 câu Validation / 6 câu Test tiếng Việt (`use_unk=True, min_freq=2`), chọn `best_k` theo Validation rồi mới đánh giá trên Test và sinh câu mẫu.

Trích đoạn cốt lõi tính xác suất Add-$k$ và Perplexity trong `AddKNGramLanguageModel`:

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

## Đọc kết quả thực tế

Khi chạy trực tiếp `examples/nlp/nlp-04.py`, toàn bộ kết quả kiểm chứng ghi nhận từ stdout:

```text
=== 1. Đối chiếu ví dụ tính bằng tay (3 câu huấn luyện, |V| = 7) ===
Từ vựng V (7 token): ['</s>', 'bạn', 'học', 'học_máy', 'thích', 'toán', 'tôi']
MLE (k=0)      | 'tôi thích toán' (N=4): P=0.166667, PP=1.5651 | 'bạn học toán' (N=4): P=0.000000, PP=inf
Laplace (k=1)  | 'tôi thích toán' (N=4): P=0.004938, PP=3.7723 | 'bạn học toán' (N=4): P=0.002083, PP=4.6807
Add-k (k=0.1)  | 'tôi thích toán' (N=4): P=0.073271, PP=1.9221 | 'bạn học toán' (N=4): P=0.008801, PP=3.2649
Chi tiết Laplace (k=1) trên 'bạn học toán': P(bạn | <s>)=0.2000 | P(học | bạn)=0.1250 | P(toán | học)=0.2500 | P(</s> | toán)=0.3333
Kiểm tra tổng phân phối P(+1)(w | bạn) trên toàn bộ V: 1.000000

=== 2. Tránh tràn số dưới (underflow) bằng log-space ===
Chuỗi dài N=150 bước, mỗi bước p=0.005:
Nhân trực tiếp P(W) trong float64 = 0.0 (bị underflow về 0.0)
Cộng log tự nhiên ln P(W) = -794.7476 -> Perplexity = 200.0000
```

Trên thực nghiệm ngữ liệu tiếng Việt (`30` câu Train, `6` câu Validation, `6` câu Test, `|V| = 56`):
- **Unigram (`N=1`)**: ít nhạy với $k$ nhất nhưng không có ngữ cảnh nên `Best k=1.0` chỉ đạt `Val PP = 29.27`, `Test PP = 20.06`.
- **Bigram (`N=2`)**: Laplace mặc định `k=1` cho `Val PP = 28.64`, nhưng hạ xuống `k=0.01` trên Validation kéo `Val PP` còn `11.25` và đạt `Test PP = 8.96` (tốt nhất).
- **Trigram (`N=3`)**: đạt `Val PP = 10.38` tại `k=0.01` và `Test PP = 9.05`, nhưng nếu giữ nguyên `k=1` trên dữ liệu nhỏ thì `Val PP` nhảy vọt lên `34.11` vì ngữ cảnh 2 từ quá thưa và bị $k\lvert V \rvert = 56$ lấn át.

## AI Coding Practice

Dùng prompt sau để yêu cầu AI cài đặt mô hình N-gram Add-$k$ sạch lỗi tràn số và chống rò rỉ siêu tham số:

```text
Viết lớp Python AddKNGramLanguageModel hỗ trợ bậc n >= 1 và làm mịn Add-k (k >= 0):
1. Chỉ xây dựng từ điển V trên train_sentences (chứa </s> và <UNK> khi use_unk=True, không đưa <s> vào V).
2. Tính tổng ln P(w_i | context) trong không gian log và đếm chính xác tổng N token dự đoán (gồm </s>, không đếm <s>).
3. Viết hàm chọn hệ số k tối ưu trên val_sentences từ lưới [0.001, 0.01, 0.05, 0.1, 0.5, 1.0] rồi đánh giá duy nhất một lần trên test_sentences.
4. Bổ sung unit test kiểm tra tổng phân phối P(+k)(w | h) trên toàn bộ V luôn bằng 1.0 và kiểm tra khi k=0 gặp N-gram chưa thấy sẽ trả về math.inf.
```

**Checklist kiểm chứng code AI tạo ra trước khi tin tưởng:**
- [ ] `<s>` có được loại khỏi tập từ vựng dự đoán `vocab` (tránh làm phình mẫu số $k\lvert V \rvert$) và `</s>` có được đưa vào `vocab` lẫn biến đếm $N$ không?
- [ ] Hàm `perplexity` có cộng trong log-space (`math.log`) thay vì nhân tích trực tiếp dễ chạm `0.0` trên câu dài không?
- [ ] Siêu tham số $k$ có được chọn hoàn toàn trên `val_sentences` thay vì quét trực tiếp trên `test_sentences` không?
- [ ] Code có kiểm tra tổng xác suất $\sum_{w \in V} P_{+k}(w \mid h) = 1.0$ sau khi áp dụng công thức Add-$k$ chưa?

<!-- tier:deep -->

## Kiến thức chuyên sâu (Tùy chọn)

### Ví dụ tính bằng tay và chứng minh bảo toàn khối xác suất

Xét 3 câu huấn luyện: `<s> tôi thích học_máy </s>`, `<s> tôi học toán </s>`, `<s> bạn thích toán </s>`. Tập từ vựng dự đoán (không tính `<s>`) là `V = {</s>, bạn, học, học_máy, thích, toán, tôi}` nên $\lvert V \rvert = 7$. Từ dữ liệu đếm được: $C(\text{<s>}) = 3$ (`tôi`: 2, `bạn`: 1), $C(\text{tôi}) = 2$ (`thích`: 1, `học`: 1), $C(\text{bạn}) = 1$ (`thích`: 1), $C(\text{thích}) = 2$ (`học_máy`: 1, `toán`: 1), $C(\text{học}) = 1$ (`toán`: 1), $C(\text{toán}) = 2$ (`</s>`: 2).

- **Câu đã thấy `<s> tôi thích toán </s>` ($N = 4$):** Tất cả 4 cặp Bigram đều có mặt trong tập huấn luyện, nên MLE ($k = 0$) cho xác suất lần lượt là $\frac{2}{3} \cdot \frac{1}{2} \cdot \frac{1}{2} \cdot \frac{2}{2} = \frac{1}{6} \approx 0.166667$, suy ra $\text{PP}_{\text{MLE}} = 6^{1/4} \approx 1.5651$.
- **Câu chưa thấy `<s> bạn học toán </s>` ($N = 4$):** Cặp `("bạn", "học")` có $C = 0$, nên MLE cho $P_{\text{MLE}}(\text{học} \mid \text{bạn}) = 0$, làm cả câu bằng `0` và $\text{PP}_{\text{MLE}} = \infty$. Khi dùng **Laplace ($k = 1$, mẫu số cộng thêm $7$)**, bốn xác suất lần lượt là $\frac{1+1}{3+7} = 0.2000$, $\frac{0+1}{1+7} = 0.1250$, $\frac{1+1}{1+7} = 0.2500$ và $\frac{2+1}{2+7} = \frac{1}{3}$, tích bằng $\frac{1}{480} \approx 0.002083$ cho $\text{PP}_{+1} = 480^{1/4} \approx 4.6807$. Khi hạ về **Add-$0.1$ ($k = 0.1$, mẫu số cộng thêm $0.7$)**, bốn xác suất là $\frac{1.1}{3.7} \approx 0.2973$, $\frac{0.1}{1.7} \approx 0.0588$, $\frac{1.1}{1.7} \approx 0.6471$, $\frac{2.1}{2.7} \approx 0.7778$; tích bằng $0.008801$ giúp hạ $\text{PP}_{+0.1}$ xuống `3.2649` nhờ giữ lại nhiều khối xác suất cho các cặp đã gặp.

### Liên hệ Cross-Entropy với Perplexity và giới hạn của Add-$k$

Xét tập kiểm thử dài $N$ token. Theo định nghĩa, Entropy chéo thực nghiệm (tính bằng bit/token) giữa phân phối dữ liệu thật và mô hình $P$ là:

$$
H(W) = -\frac{1}{N} \sum_{i=1}^{N} \log_2 P(w_i \mid w_{i-n+1}^{i-1}) = \log_2 \left( \prod_{i=1}^{N} P(w_i \mid w_{i-n+1}^{i-1}) \right)^{-1/N} = \log_2 \text{PP}(W)
$$

Lấy lũy thừa cơ số $2$ hai vế thu được $\text{PP}(W) = 2^{H(W)}$. Khi đổi sang cơ số tự nhiên $e$, hàm mất mát Cross-Entropy trung bình $L_{\text{CE}} = -\frac{1}{N}\sum \ln P$ thỏa $\text{PP}(W) = \exp(L_{\text{CE}})$, nghĩa là **tối thiểu hóa Perplexity tương đương hoàn toàn với tối thiểu hóa Cross-Entropy**. Với một mô hình đoán đều trên $K$ từ ứng viên ($P = 1/K$ ở mọi bước), $\text{PP} = \big((1/K)^N\big)^{-1/N} = K$, khẳng định ý nghĩa hệ số phân nhánh hiệu dụng.

Về mặt Bayes, ước lượng Add-$k$ chính là kỳ vọng hậu nghiệm (posterior mean) của phân phối Đa thức (Multinomial) khi đặt phân phối tiên nghiệm đối xứng $\text{Dirichlet}(k, \dots, k)$ lên $\lvert V \rvert$ khả năng:

$$
\sum_{w \in V} P_{+k}(w \mid h) = \frac{\sum_{w \in V} C(h, w) + k\lvert V \rvert}{C(h) + k\lvert V \rvert} = 1
$$

Tuy nhiên, chính tính đối xứng này tạo ra điểm yếu cố hữu của Add-$k$: mọi từ chưa từng thấy sau ngữ cảnh $h$ đều nhận xác suất $\frac{k}{C(h) + k\lvert V \rvert}$ bất kể tần suất chung của từ đó trong ngôn ngữ cao hay thấp. Khi $\lvert V \rvert$ lớn và $k\lvert V \rvert \gg C(h)$, lượng xác suất bị rút từ các N-gram đã thấy để chia cho hàng vạn cặp vô nghĩa trở nên quá lớn. Trong thực tế NLP thống kê, bài toán này được giải quyết tốt hơn bằng **Interpolation** (trộn tuyến tính Unigram, Bigram, Trigram) và **Kneser-Ney Smoothing** (chiết khấu cố định và cân nhắc độ đa dạng ngữ cảnh đi trước của mỗi từ).

## Tài liệu chính thức và tham khảo

- `slp3`: Daniel Jurafsky & James H. Martin, *Speech and Language Processing*, 3rd Edition Web Draft (bản thảo tháng 1/2025 và cập nhật tháng 8/2026), Chương 3: *N-gram Language Models* tại https://web.stanford.edu/~jurafsky/slp3/.
