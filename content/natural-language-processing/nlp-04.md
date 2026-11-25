---
id: nlp-04
slug: ngram-language-models
course: natural-language-processing
order: 4
title: Mô hình ngôn ngữ N-gram và Perplexity
englishTitle: N-gram Language Models
difficulty: intermediate
estimatedMinutes: 30
prerequisites: [nlp-01, fnd-06]
tags: [ngram, smoothing, perplexity]
sources: [slp3]
---

## Mục tiêu bài học

Sau bài học này, bạn sẽ nắm vững nền tảng toán học và kỹ thuật cài đặt mô hình ngôn ngữ thống kê N-gram:

1. Hiểu cách mô hình hóa xác suất của một chuỗi từ bằng quy tắc dây chuyền và rút gọn bài toán nhờ giả định Markov bậc $n - 1$.
2. Tính được ước lượng hợp lý cực đại (MLE) cho mô hình Unigram, Bigram và Trigram có sử dụng ký hiệu biên câu `<s>` và `</s>`.
3. Giải thích được vì sao xác suất bằng `0` trên cặp từ chưa gặp phá hỏng toàn bộ xác suất chuỗi, đồng thời áp dụng đúng làm mịn Laplace (Add-1) và Add-$k$.
4. Suy dẫn công thức Perplexity từ xác suất nghịch đảo chuẩn hóa theo độ dài chuỗi, liên hệ với Cross-Entropy trong không gian log để tránh tràn số dưới, và tự tính bằng tay lẫn kiểm chứng bằng Python.

## Kiến thức cần biết

Bài học này kế thừa trực tiếp hai bài trước đó: cách chuẩn hóa Unicode và tách từ tiếng Việt (giữ nguyên từ ghép như `học_máy`, `sinh_viên`) từ bài `nlp-01`, cùng các khái niệm xác suất có điều kiện, quy tắc nhân và kỳ vọng từ bài `fnd-06`. Bạn cũng cần làm quen với phép lấy logarit tự nhiên $\ln$ hoặc $\log_2$ và cách biến đổi tích các số dương thành tổng trong không gian log.

## Bài toán cần giải quyết

Giả sử bạn đang xây dựng hệ thống gợi ý gõ phím tiếng Việt hoặc bộ giải mã nhận dạng giọng nói. Khi người dùng gõ `"tôi thích"`, hệ thống cần biết từ tiếp theo nào hợp lý hơn giữa `"học_máy"` và `"bàn_ghế"`. Tương tự, khi bộ nhận dạng âm thanh phân vân giữa hai cụm đồng âm `"tối nay ăn cơm"` và `"tối nay ăn cơn"`, hệ thống cần một hàm chấm điểm gán xác suất cao hơn cho câu tự nhiên về mặt ngữ pháp và ngữ nghĩa.

Mô hình giải quyết bài toán gán xác suất cho chuỗi từ (hoặc dự đoán từ tiếp theo dựa trên lịch sử phía trước) được gọi là **mô hình ngôn ngữ** (Language Model). Thách thức lớn nhất khi ước lượng xác suất chuỗi dài từ dữ liệu hữu hạn là số lượng câu có thể tạo thành tăng theo hàm mũ: hầu hết các câu hợp lệ trong tập kiểm thử chưa từng xuất hiện nguyên vẹn trong tập huấn luyện. Chúng ta làm thế nào để ước lượng đáng tin cậy xác suất của cả câu mới mà không bị rơi vào tình trạng xác suất bằng `0`?

## Ý tưởng cốt lõi

Thay vì đếm tần suất xuất hiện của cả câu dài (gần như luôn bằng `0`), **mô hình N-gram** chia xác suất đồng thời của cả chuỗi thành tích các xác suất có điều kiện từng từ, rồi áp dụng **giả định Markov**: xác suất của từ tiếp theo $w_i$ chỉ phụ thuộc vào $n - 1$ từ đứng ngay trước nó thay vì toàn bộ lịch sử từ đầu câu.

- Với **Unigram ($n = 1$)**, các từ được xem là độc lập nhau: $P(w_i \mid w_1^{i-1}) \approx P(w_i)$.
- Với **Bigram ($n = 2$)**, xác suất chỉ phụ thuộc $1$ từ ngay trước: $P(w_i \mid w_1^{i-1}) \approx P(w_i \mid w_{i-1})$.
- Với **Trigram ($n = 3$)**, xác suất phụ thuộc $2$ từ ngay trước: $P(w_i \mid w_1^{i-1}) \approx P(w_i \mid w_{i-2}, w_{i-1})$.

Tuy nhiên, ước lượng đếm tần suất thuần túy (MLE) vẫn gặp một lỗ hổng nghiêm trọng: nếu chỉ một cặp từ trong câu kiểm thử chưa từng đứng cạnh nhau ở tập huấn luyện, xác suất của cặp đó bằng `0`, kéo tích xác suất của cả câu về `0` và làm độ đo đánh giá **Perplexity** bùng nổ thành vô cực ($\infty$). Để khắc phục, **làm mịn Add-$k$** (với trường hợp đặc biệt $k = 1$ gọi là **làm mịn Laplace**) cộng thêm một lượng đếm giả $k > 0$ vào mọi N-gram có thể có trong từ vựng $V$. Thao tác này trích một phần nhỏ khối xác suất từ các N-gram đã thấy để phân bổ cho các N-gram chưa từng thấy, giữ cho mọi xác suất đều dương và tổng phân phối vẫn bằng `1`.

![Sơ đồ quy trình mô hình ngôn ngữ N-gram, làm mịn Add-k và tính Perplexity](/diagrams/nlp-04.svg)

## Công thức toán học

### 1. Quy tắc dây chuyền và ước lượng MLE cho N-gram

Xét một chuỗi gồm $m$ từ $w_1, w_2, \dots, w_m$ (ký hiệu gọn là $w_1^m$). Theo quy tắc dây chuyền xác suất, xác suất đồng thời của chuỗi là:

$$
P(w_1^m) = \prod_{i=1}^{m} P(w_i \mid w_1^{i-1})
$$

Khi gắn thêm $n - 1$ ký hiệu mở đầu `<s>` ở đầu câu (với $n \ge 2$) và một ký hiệu kết thúc `</s>` ở vị trí $m + 1$ để mô hình học được cả phân phối độ dài câu, chuỗi dự đoán gồm $N_{\text{sent}} = m + 1$ token (tính từ $w_1$ đến $w_{m+1} = \text{</s>}$, không đếm `<s>` làm mục tiêu dự đoán). Áp dụng giả định Markov bậc $n - 1$, ta thu được xấp xỉ N-gram:

$$
P(w_1^{m+1}) \approx \prod_{i=1}^{m+1} P(w_i \mid w_{i-n+1}^{i-1})
$$

Trong đó mỗi phần tử $w_j$ với $j \le 0$ là ký hiệu mở đầu `<s>`. Ước lượng hợp lý cực đại (MLE) dựa trên đếm tần suất trong tập huấn luyện là:

$$
P_{\text{MLE}}(w_i \mid w_{i-n+1}^{i-1}) = \frac{C(w_{i-n+1}^{i-1}, w_i)}{C(w_{i-n+1}^{i-1})}
$$

Trong đó:
- $C(w_{i-n+1}^{i-1}, w_i) \in \mathbb{Z}_{\ge 0}$ là số lần N-gram độ dài $n$ xuất hiện trong tập huấn luyện.
- $C(w_{i-n+1}^{i-1}) \in \mathbb{Z}_{\ge 0}$ là số lần ngữ cảnh $(n - 1)$-gram đứng trước xuất hiện trong tập huấn luyện. Với Unigram ($n = 1$), ngữ cảnh là rỗng và mẫu số là tổng số token $N_{\text{train}}$ (gồm cả `</s>`).
- Giả định cần có để công thức xác định là $C(w_{i-n+1}^{i-1}) > 0$; nếu ngữ cảnh chưa từng gặp trong huấn luyện, ước lượng MLE không xác định (hoặc quy ước bằng `0`).

### 2. Làm mịn Laplace (Add-1) và Add-$k$

Gọi $V$ là tập từ vựng các token có thể được dự đoán (bao gồm các từ đã biết, ký hiệu `</s>`, và ký hiệu `<UNK>` nếu dùng mô hình từ vựng mở; không tính `<s>` vì `<s>` chỉ làm ngữ cảnh đầu câu). Kích thước từ vựng là $\lvert V \rvert \ge 1$. Để bảo đảm không có xác suất nào bằng `0` nhưng tổng xác suất theo mọi $w \in V$ vẫn bằng `1`, phương pháp làm mịn Add-$k$ cộng thêm $k > 0$ vào tử số của mỗi trong $\lvert V \rvert$ khả năng:

$$
P_{+k}(w_i \mid w_{i-n+1}^{i-1}) = \frac{C(w_{i-n+1}^{i-1}, w_i) + k}{C(w_{i-n+1}^{i-1}) + k \lvert V \rvert}
$$

Khi $k = 1$, đây chính là **làm mịn Laplace** (Add-1). Kiểm tra điều kiện chuẩn hóa phân phối có điều kiện với bất kỳ ngữ cảnh cố định $h = w_{i-n+1}^{i-1}$:

$$
\sum_{w \in V} P_{+k}(w \mid h) = \frac{\sum_{w \in V} C(h, w) + k \lvert V \rvert}{C(h) + k \lvert V \rvert} = \frac{C(h) + k \lvert V \rvert}{C(h) + k \lvert V \rvert} = 1
$$

Ngay cả khi ngữ cảnh $h$ hoàn toàn mới ($C(h) = 0$), phép làm mịn với $k > 0$ vẫn trả về phân phối đều $P_{+k}(w \mid h) = \frac{k}{k\lvert V \rvert} = \frac{1}{\lvert V \rvert}$. Về bản chất xác suất hậu nghiệm, làm mịn Add-$k$ tương đương với việc đặt phân phối tiên nghiệm Dirichlet đối xứng $\text{Dirichlet}(k, \dots, k)$ lên phân phối đa thức của từ tiếp theo.

### 3. Suy dẫn Perplexity và liên hệ với Cross-Entropy

Trên một tập kiểm thử $W$ gồm tổng cộng $N$ token cần dự đoán (tổng số từ cộng với số ký hiệu `</s>` của từng câu), chúng ta muốn đo xem mô hình dự đoán chuỗi tốt đến đâu. Nếu dùng trực tiếp xác suất tổng $P(W)$, câu càng dài thì $P(W)$ càng nhỏ do nhân nhiều số thuộc $(0, 1)$, khiến không thể so sánh giữa các chuỗi có độ dài khác nhau.

Để chuẩn hóa theo độ dài $N$ và đưa về thang đo trực quan, **Perplexity** (ký hiệu $\text{PP}$) được định nghĩa là căn bậc $N$ của nghịch đảo xác suất chuỗi kiểm thử:

$$
\text{PP}(W) = P(w_1, w_2, \dots, w_N)^{-1/N} = \left( \prod_{i=1}^{N} \frac{1}{P(w_i \mid w_{i-n+1}^{i-1})} \right)^{1/N}
$$

Lấy logarit cơ số $2$ hai vế, ta thấy ngay mối liên hệ trực tiếp với **Entropy chéo** (Cross-Entropy) $H(W)$ tính bằng bit trên mỗi token:

$$
\log_2 \text{PP}(W) = -\frac{1}{N} \sum_{i=1}^{N} \log_2 P(w_i \mid w_{i-n+1}^{i-1}) = H(W) \implies \text{PP}(W) = 2^{H(W)}
$$

Trong cài đặt bằng phần mềm (Python/NumPy/PyTorch), ta thường dùng logarit tự nhiên $\ln$ để khớp với hàm mất mát Cross-Entropy chuẩn:

$$
\text{PP}(W) = \exp\left( -\frac{1}{N} \sum_{i=1}^{N} \ln P(w_i \mid w_{i-n+1}^{i-1}) \right)
$$

Trong đó:
- $N \ge 1$ là tổng số token được dự đoán trong tập đánh giá (tính cả `</s>` của mỗi câu, không tính `<s>`).
- $P(w_i \mid w_{i-n+1}^{i-1}) \in (0, 1]$ là xác suất mô hình gán cho token thật tại vị trí $i$. Nếu có bất kỳ vị trí nào cho xác suất `0`, tổng log thành $-\infty$ và $\text{PP}(W) = +\infty$.
- Ý nghĩa trực quan: Perplexity là **hệ số phân nhánh trung bình có trọng số** (weighted average branching factor). Một mô hình đạt $\text{PP} = 10$ nghĩa là tại mỗi bước, độ bất định của mô hình tương đương việc đoán ngẫu nhiên đều trong $10$ từ ứng viên. Do đó, **Perplexity càng thấp thì mô hình càng khớp tốt với tập kiểm thử**.

## Ví dụ tính bằng tay

Xét tập huấn luyện thu nhỏ gồm $3$ câu tiếng Việt đã tách từ ghép:

1. `<s> tôi thích học_máy </s>`
2. `<s> tôi học toán </s>`
3. `<s> bạn thích toán </s>`

Tập từ vựng các token có thể dự đoán (gồm các từ và `</s>`, không tính `<s>`) là:
$V = \{\text{</s>}, \text{bạn}, \text{học}, \text{học\_máy}, \text{thích}, \text{toán}, \text{tôi}\}$, suy ra $\lvert V \rvert = 7$.

Bảng đếm tần suất ngữ cảnh $C(w_{i-1})$ và các cặp Bigram xuất hiện trong $3$ câu là:
- $C(\text{<s>}) = 3$: `("<s>", "tôi") = 2`, `("<s>", "bạn") = 1`.
- $C(\text{tôi}) = 2$: `("tôi", "thích") = 1`, `("tôi", "học") = 1`.
- $C(\text{bạn}) = 1$: `("bạn", "thích") = 1`.
- $C(\text{thích}) = 2$: `("thích", "học_máy") = 1`, `("thích", "toán") = 1`.
- $C(\text{học\_máy}) = 1$: `("học_máy", "</s>") = 1`.
- $C(\text{học}) = 1$: `("học", "toán") = 1`.
- $C(\text{toán}) = 2$: `("toán", "</s>") = 2`.

**Trường hợp 1: Câu kiểm thử `<s> tôi thích toán </s>` ($N = 4$ token dự đoán)**

Tất cả $4$ cặp Bigram đều đã xuất hiện trong tập huấn luyện. Với **MLE ($k = 0$)**:
$$
P_{\text{MLE}}(\text{tôi} \mid \text{<s>}) = \frac{2}{3}, \quad P_{\text{MLE}}(\text{thích} \mid \text{tôi}) = \frac{1}{2}, \quad P_{\text{MLE}}(\text{toán} \mid \text{thích}) = \frac{1}{2}, \quad P_{\text{MLE}}(\text{</s>} \mid \text{toán}) = \frac{2}{2} = 1
$$
Suy ra xác suất cả câu là $\frac{2}{3} \cdot \frac{1}{2} \cdot \frac{1}{2} \cdot 1 = \frac{1}{6} \approx 0.166667$, và:
$$
\text{PP}_{\text{MLE}} = \left(\frac{1}{6}\right)^{-1/4} = 6^{1/4} \approx 1.5651
$$

**Trường hợp 2: Câu kiểm thử `<s> bạn học toán </s>` ($N = 4$ token dự đoán)**

1. **Với MLE ($k = 0$)**: cặp `("bạn", "học")` có $C(\text{bạn, học}) = 0$, nên $P_{\text{MLE}}(\text{học} \mid \text{bạn}) = \frac{0}{1} = 0$. Hệ quả là xác suất cả câu bằng `0` và $\text{PP}_{\text{MLE}} = \infty$.
2. **Với làm mịn Laplace ($k = 1$, mẫu số cộng thêm $1 \times 7 = 7$)**:
   - $P_{+1}(\text{bạn} \mid \text{<s>}) = \frac{1 + 1}{3 + 7} = \frac{2}{10} = 0.2000$
   - $P_{+1}(\text{học} \mid \text{bạn}) = \frac{0 + 1}{1 + 7} = \frac{1}{8} = 0.1250$
   - $P_{+1}(\text{toán} \mid \text{học}) = \frac{1 + 1}{1 + 7} = \frac{2}{8} = 0.2500$
   - $P_{+1}(\text{</s>} \mid \text{toán}) = \frac{2 + 1}{2 + 7} = \frac{3}{9} \approx 0.3333$

   Nhân $4$ xác suất lại được $P_{+1} = 0.2 \times 0.125 \times 0.25 \times \frac{1}{3} = \frac{1}{480} \approx 0.002083$, suy ra:
   $$
   \text{PP}_{+1} = 480^{1/4} \approx 4.6807
   $$

3. **Với làm mịn Add-$k$ ($k = 0.1$, mẫu số cộng thêm $0.1 \times 7 = 0.7$)**:
   - $P_{+0.1}(\text{bạn} \mid \text{<s>}) = \frac{1.1}{3.7} \approx 0.2973$, $P_{+0.1}(\text{học} \mid \text{bạn}) = \frac{0.1}{1.7} \approx 0.0588$
   - $P_{+0.1}(\text{toán} \mid \text{học}) = \frac{1.1}{1.7} \approx 0.6471$, $P_{+0.1}(\text{</s>} \mid \text{toán}) = \frac{2.1}{2.7} \approx 0.7778$

   Tích $4$ xác suất là $0.008801$, nên $\text{PP}_{+0.1} = (0.008801)^{-1/4} \approx 3.2649$. So với Laplace ($k = 1$), hệ số $k = 0.1$ giữ lại nhiều khối xác suất hơn cho các cặp đã gặp (như `("học", "toán")`) nên đạt Perplexity thấp hơn rõ rệt (`3.2649` so với `4.6807`).

## Các bước hoạt động

Quy trình xây dựng và đánh giá mô hình ngôn ngữ N-gram gồm năm bước:

1. **Tiền xử lý và gán biên câu**: Tách từ nhất quán (giữ từ ghép tiếng Việt bằng dấu `_`), quy hoạch tập từ vựng $V$ từ **duy nhất tập huấn luyện** (thay các từ hiếm hoặc từ ngoài từ vựng ở validation/test bằng `<UNK>` nếu dùng mô hình từ vựng mở), rồi thêm $n - 1$ token `<s>` ở đầu và một token `</s>` ở cuối mỗi câu.
2. **Đếm tần suất trên tập huấn luyện**: Duyệt qua từng cửa sổ trượt độ dài $n$ để đếm bảng tần suất `ngram_counts` và bảng tần suất ngữ cảnh `context_counts`.
3. **Tính xác suất trong không gian log**: Với mỗi câu đánh giá, tính $\ln P_{+k}(w_i \mid w_{i-n+1}^{i-1})$ rồi cộng dồn thay vì nhân trực tiếp để bảo vệ độ chính xác dấu phẩy động.
4. **Tinh chỉnh siêu tham số $k$ trên tập xác thực (validation)**: Thử lưới giá trị $k$ (ví dụ $0.001, 0.01, 0.05, 0.1, 0.5, 1.0$) trên tập validation để cân bằng giữa việc tránh xác suất bằng `0` và không làm loãng quá mức các N-gram thường gặp.
5. **Đánh giá cuối cùng trên tập kiểm thử (test)**: Khóa cặp $(n, k)$ tốt nhất và tính Perplexity một lần duy nhất trên tập test chưa từng thấy.

## Đọc hiểu code mẫu

File `examples/natural-language-processing/nlp-04.py` cài đặt hoàn chỉnh mô hình N-gram bằng Python thuần (`SEED = 42`) qua bốn khối chính:

- **Khối `ngram_model_scratch` (`AddKNGramLanguageModel`)**: Hàm `_pad_sentence` thêm chính xác $n - 1$ token `<s>` ở đầu và `</s>` ở cuối, đồng thời biến `self.total_tokens` chỉ đếm số token được dự đoán (các từ và `</s>`, bỏ qua `<s>`). Phương thức `prob` áp dụng chung công thức $(C(\text{ctx}, w) + k) / (C(\text{ctx}) + k\lvert V \rvert)$ cho cả trường hợp MLE (`k=0`), Laplace (`k=1`) và Add-$k$. Phương thức `sentence_log_prob` và `perplexity` tính bằng `math.log` và `math.exp` để tránh tràn số dưới.
- **Khối `hand_example` (`run_hand_worked_example`)**: Chạy đúng tập $3$ câu ở mục ví dụ tính tay với $\lvert V \rvert = 7$. Kết quả thực thi xác nhận chính xác các con số tính tay: trên câu `tôi thích toán`, MLE đạt `P=0.166667`, `PP=1.5651`; trên câu `bạn học toán`, MLE bị `P=0.000000`, `PP=inf`, Laplace đạt `PP=4.6807`, còn Add-0.1 giảm xuống `PP=3.2649`, đồng thời tổng phân phối có điều kiện trên toàn bộ $V$ với ngữ cảnh `bạn` bằng đúng `1.000000`.
- **Khối `underflow_demo` (`run_underflow_demo`)**: Minh họa trên chuỗi dài $N = 150$ bước với xác suất mỗi bước $p = 0.005$. Phép nhân trực tiếp cho ra `0.0` do vượt ngưỡng biểu diễn nhỏ nhất của `float64`, trong khi cộng log tự nhiên ra `-794.7476` và khôi phục chính xác $\text{PP} = 200.0000$.
- **Khối `corpus_perplexity_experiment` (`run_corpus_experiment`)**: Huấn luyện trên tập ngữ liệu $30$ câu tiếng Việt ($\lvert V \rvert = 56$ với `<UNK>` và `</s>`), tinh chỉnh $k$ trên $6$ câu validation và đánh giá trên $6$ câu test. Trên validation, Bigram tối ưu ở `k=0.01` với `Val PP = 11.25` (`Test PP = 8.96`), tốt hơn hẳn Unigram (`Val PP = 29.27`, `Test PP = 20.06`). Trigram đạt `Val PP = 10.38` ở `k=0.01` và đạt `Test PP = 9.05` (vẫn cao hơn nhẹ so với Bigram do dữ liệu huấn luyện nhỏ làm nhiều ngữ cảnh 2 từ bị thưa), và khi dùng Laplace `k=1` trên Trigram thì Perplexity tăng vọt lên `34.11` vì làm mịn quá mạnh. Các câu sinh ngẫu nhiên từ Bigram và Trigram bắt được cụm từ cục bộ tự nhiên như `dữ_liệu huấn_luyện`, `tôi thích học_máy`, nhưng vẫn dễ đứt mạch ngữ nghĩa ở câu dài do tầm nhìn Markov ngắn.

## Khi nào nên sử dụng?

Bảng sau giúp bạn chọn bậc N-gram và chiến lược mô hình hóa phù hợp với bài toán:

| Tiêu chí so sánh | Unigram ($n = 1$) | Bigram / Trigram ($n = 2, 3$) | N-gram bậc cao ($n \ge 4$) hoặc mô hình nơ-ron |
| --- | --- | --- | --- |
| Ngữ cảnh sử dụng | Không xét ngữ cảnh đứng trước | $1$ đến $2$ từ đứng ngay trước | Ngữ cảnh rộng hơn hoặc toàn bộ câu (RNN, Transformer) |
| Thưa thớt dữ liệu | Rất ít thưa thớt | Thưa thớt trung bình, cần Add-$k$ hoặc Backoff | N-gram bậc cao rất thưa; mô hình nơ-ron chia sẻ biểu diễn embedding |
| Tốc độ và tài nguyên | Rất nhanh, bộ nhớ $O(\lvert V \rvert)$ | Nhanh trên CPU, chỉ cần bảng đếm thưa | Cần GPU và bộ nhớ lớn hơn để huấn luyện mô hình nơ-ron |
| Ứng dụng phù hợp | Đường cơ sở đơn giản, lọc từ khóa | Sửa lỗi chính tả nhanh, gợi ý từ trên thiết bị yếu, đường cơ sở NLP | Dịch máy, tóm tắt văn bản, sinh ngôn ngữ tự nhiên dài |

## Lỗi thường gặp

- **Nhân xác suất trực tiếp gây tràn số dưới (underflow)**: Nhân hàng trăm xác suất nhỏ hơn `1` trong `float64` sẽ nhanh chóng chạm về `0.0` (như chuỗi $150$ bước với $p = 0.005$ ở thí nghiệm trên). Luôn cộng `math.log(p)` rồi lấy `math.exp(-total_log_p / N)` ở bước cuối.
- **So sánh Perplexity giữa hai mô hình có tập từ vựng $V$ hoặc cách tách từ khác nhau**: Perplexity phụ thuộc trực tiếp vào số đơn vị token $N$ và kích thước không gian đầu ra $\lvert V \rvert$. Nếu một mô hình tách theo âm tiết còn mô hình kia tách theo từ ghép hoặc áp dụng quy tắc gộp `<UNK>` khác nhau, việc so sánh Perplexity trực tiếp giữa chúng là vô nghĩa.
- **Dùng Laplace ($k = 1$) mặc định cho ngữ liệu lớn hoặc Trigram**: Với $\lvert V \rvert = 50\,000$ từ và ngữ cảnh chỉ xuất hiện $2$ lần, mẫu số $2 + 50\,000$ khiến xác suất của cặp đã thấy bị co rút thảm hại. Trên thực tế, luôn tinh chỉnh $k \ll 1$ trên tập validation hoặc chuyển sang **Interpolation** và **Kneser-Ney smoothing**.
- **Quên đưa `</s>` vào mẫu số $N$ khi tính Perplexity hoặc đưa nhầm `<s>` vào tập từ vựng dự đoán $V$**: Ký hiệu `<s>` chỉ xuất hiện ở vị trí ngữ cảnh đầu câu và không bao giờ được mô hình sinh ra làm từ tiếp theo; ngược lại, `</s>` bắt buộc phải nằm trong $V$ và được tính vào mẫu số $N$ để mô hình biết kết thúc câu đúng lúc.
- **Tinh chỉnh $k$ trực tiếp trên tập kiểm thử (test)**: Chọn hệ số $k$ dựa trên Perplexity của tập test là một dạng rò rỉ dữ liệu, làm kết quả báo cáo bị lạc quan giả tạo.

## Bài tập

Hoàn thành bốn câu hỏi trắc nghiệm và bài tập lập trình `bigram_add_k_evaluate` ở phần thực hành để cài đặt hoàn chỉnh bộ đếm Bigram, áp dụng làm mịn Add-$k$ trên từ vựng đóng và tính Perplexity bằng logarit tự nhiên.

## Tóm tắt

- Mô hình ngôn ngữ N-gram sử dụng giả định Markov bậc $n - 1$ để xấp xỉ xác suất chuỗi từ thành tích các xác suất có điều kiện cục bộ.
- Ước lượng MLE gán xác suất `0` cho mọi N-gram chưa từng thấy trong huấn luyện, kéo xác suất cả câu về `0` và làm Perplexity bằng $\infty$.
- Làm mịn Add-$k$ (với Laplace là $k = 1$) cộng $k$ vào tử số và $k\lvert V \rvert$ vào mẫu số để mọi xác suất đều dương mà tổng phân phối vẫn bằng `1`.
- Perplexity là $\exp\big(-\frac{1}{N}\sum_{i=1}^N \ln P(w_i \mid w_{i-n+1}^{i-1})\big)$, tương ứng với hệ số phân nhánh trung bình của mô hình; giá trị càng thấp càng tốt khi và chỉ khi so sánh trên cùng tập dữ liệu và cùng tập từ vựng $V$.

## Tài liệu tham khảo

- Daniel Jurafsky, James H. Martin (nguồn `slp3`), *Speech and Language Processing*, 3rd Edition Web Draft (bản thảo tháng 1/2025 và cập nhật tháng 8/2026, chưa phải bản in cuối cùng), Chương 3: *N-gram Language Models* (https://web.stanford.edu/~jurafsky/slp3/).
