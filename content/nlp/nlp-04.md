---
id: nlp-04
title: "Chuyên sâu: Mô hình ngôn ngữ N-gram và Perplexity"
format: lecture
---

## Đoán từ tiếp theo bằng cách đếm

Bàn phím điện thoại gợi ý từ tiếp theo. Cách đơn giản nhất là đếm: trong văn bản đã có, sau "tôi" thường là từ gì? Mô hình bigram chỉ nhìn một từ đứng trước; trigram nhìn hai từ.

Ba câu học: "tôi thích học_máy", "tôi học toán", "bạn thích toán". Mỗi câu được bọc `<s>` ở đầu và `</s>` ở cuối, để mô hình biết từ mở đầu và lúc dừng:

```figure
/images/fig/nlp/nlp-bigram-counts.png | Bảng đếm bigram của ba câu học
caption: Hàng là từ đứng trước h, cột là từ đứng sau. Cột C(h) cộng mỗi hàng: số lần h làm từ đứng trước. Lập bằng hàm bigram_table của ví dụ.
```

Xác suất từ $w$ sau từ $h$ là số lần cặp đó xuất hiện chia cho số lần $h$ đứng trước: $P(w \mid h) = C(h, w) / C(h)$. Sau "thích" có "học_máy" một lần và "toán" một lần, nên mỗi từ có xác suất 1/2.

## Xác suất một câu, tính tay

Xác suất của câu là tích các xác suất từng bước. Câu "tôi thích toán" có bốn bước: "tôi" sau `<s>`, "thích" sau "tôi", "toán" sau "thích", rồi `</s>` sau "toán". Đọc từ bảng đếm:

$$
P = \tfrac{2}{3} \cdot \tfrac{1}{2} \cdot \tfrac{1}{2} \cdot \tfrac{2}{2} = \tfrac{1}{6}
$$

Câu "bạn học toán" chưa từng gặp: cặp (bạn, học) có đếm 0, nên cả câu có xác suất 0. Một cặp lạ là đủ để mô hình coi câu là không thể có.

## Làm mịn: cộng thêm k

Cách sửa đơn giản nhất là cộng $k$ vào mọi ô đếm. Với $\lvert V \rvert$ từ có thể đoán (ở đây 7, gồm `</s>` nhưng không gồm `<s>`):

$$
P_{+k}(w \mid h) = \frac{C(h, w) + k}{C(h) + k \lvert V \rvert}
$$

Với $k = 1$ (Laplace), câu "bạn học toán" được $\tfrac{2}{10} \cdot \tfrac{1}{8} \cdot \tfrac{2}{8} \cdot \tfrac{3}{9} = \tfrac{1}{480}$:

```output
Laplace trên 'bạn học toán':
  P(bạn | <s>) = 0.2000
  P(học | bạn) = 0.1250
  P(toán | học) = 0.2500
  P(</s> | toán) = 0.3333
Tổng P(w | bạn) trên V: 1.000000
```

Mẫu số cộng $k \lvert V \rvert$ để các xác suất sau mỗi $h$ vẫn cộng lại bằng 1.

## Perplexity: độ bất ngờ trung bình

Câu dài có xác suất nhỏ hơn chỉ vì dài. Perplexity lấy trung bình theo số bước $N$ (tính cả `</s>`):

$$
\mathrm{PP} = \exp\Big( -\frac{1}{N} \sum_{i=1}^{N} \ln P(w_i \mid h_i) \Big)
$$

Với "tôi thích toán", $N = 4$ và $P = 1/6$, nên $\mathrm{PP} = 6^{1/4} \approx 1{,}565$. Mô hình đoán đều trên $K$ từ ở mọi bước có perplexity đúng bằng $K$: PP là số lựa chọn "ngang nhau" mô hình phân vân ở mỗi bước. Càng thấp càng tốt.

```output
'tôi thích toán', N=4:
  MLE      P=0.166667  PP=1.5651
  Laplace  P=0.004938  PP=3.7723
  k=0.1    P=0.073271  PP=1.9221
'bạn học toán', N=4:
  MLE      P=0.000000  PP=inf
  Laplace  P=0.002083  PP=4.6807
  k=0.1    P=0.008801  PP=3.2649
```

Làm mịn lấy bớt xác suất của câu đã gặp để chia cho câu chưa gặp. Tính tổng log thay vì nhân trực tiếp: 150 bước với $p = 0{,}005$ cho tích nhỏ hơn số float64 nhỏ nhất, máy trả về 0, trong khi tổng $\ln$ là $-794{,}75$ vẫn tính được.

## Chọn k trên tập xác thực

Trên 30 câu học tự viết, đo perplexity của 6 câu xác thực với từng $k$:

```figure
/images/fig/nlp/nlp-ngram-k.png | Perplexity trên tập xác thực theo k cho unigram, bigram và trigram
caption: Unigram gần như không đổi theo k. Bigram và trigram tốt nhất ở k = 0,01. Ở k = 1, bigram gần bằng unigram còn trigram tệ hơn cả unigram, vì phần cộng thêm k nhân 56 từ lấn át số đếm của ngữ cảnh. Tính bằng hàm corpus_val_grid của ví dụ.
```

Chọn $k$ trên tập xác thực, rồi chấm tập kiểm tra một lần. Chọn trên tập kiểm tra thì con số báo cáo lạc quan hơn thật.

```output
Chọn k trên tập xác thực:
  N=1: k=1, val 29.27, test 20.06
  N=2: k=0.01, val 11.25, test 8.96
  N=3: k=0.01, val 10.38, test 9.05
```

## Khi nào dùng

- Gợi ý từ, sửa chính tả theo ngữ cảnh, chấm lại các câu ứng viên của nhận dạng giọng nói, khi cần mô hình rất nhẹ chạy trên CPU.
- Chỉ so perplexity của hai mô hình khi dùng chung cách tách token và chung tập kiểm tra: đổi cách tách là đổi cả $N$ lẫn $V$.
- Ngữ cảnh dài hơn vài từ, hay từ đồng nghĩa chưa gặp: n-gram không làm được. Mô hình nơ-ron như ở bài [Chuyên sâu: Seq2Seq Encoder-Decoder RNN](/#/lesson/nlp-07) học được điều đó.

## Tự kiểm tra

**1.** Theo bảng đếm, xác suất "học" đứng sau "tôi" khi không làm mịn bằng bao nhiêu? Với Laplace thì sao?

> [!solution] Lời giải
> Cặp (tôi, học) gặp 1 lần và "tôi" đứng trước 2 lần, nên không làm mịn là $1/2$. Laplace: $(1 + 1)/(2 + 7) = 2/9 \approx 0{,}222$, nhỏ đi vì phải nhường phần cho các từ chưa gặp sau "tôi".

**2.** Một mô hình gán xác suất $0{,}5;\ 0{,}25;\ 0{,}5;\ 0{,}5$ cho bốn bước. Perplexity bằng bao nhiêu?

> [!solution] Lời giải
> Tích là $1/32$, nên $\mathrm{PP} = 32^{1/4} = 2^{5/4} \approx 2{,}378$: trung bình mô hình phân vân giữa khoảng 2,4 lựa chọn mỗi bước.

**3.** Ở bảng chọn $k$, trigram có perplexity xác thực thấp hơn bigram (10,38 so với 11,25) nhưng perplexity kiểm tra lại cao hơn (9,05 so với 8,96). Nên kết luận gì?

> [!solution] Lời giải
> Với 6 câu xác thực và 6 câu kiểm tra, hai mô hình ngang nhau; chênh lệch nhỏ đổi chiều giữa hai tập. Ngữ cảnh hai từ không giúp thêm khi chỉ có 30 câu học, vì phần lớn cặp hai từ làm ngữ cảnh chỉ gặp một lần:
>
> ```output
> Ngữ cảnh hai từ gặp đúng 1 lần: 103/155
> ```

## Thực hành với code

Ví dụ: `examples/nlp/nlp-04.py`, chỉ dùng thư viện chuẩn của Python. Mô hình n-gram với làm mịn cộng $k$, tính trong không gian log:

```snippet
ngram_model_scratch
```

Ví dụ tính tay và tràn số dưới:

```snippet
hand_example
```

```snippet
underflow_demo
```

```output
150 bước, mỗi bước p = 0.005
Nhân trực tiếp: 0.0
Tổng ln P: -794.7476
Perplexity: 200.0000
```

Thực nghiệm trên 30 câu tự viết và sinh câu từ mô hình:

```snippet
corpus_perplexity_experiment
```

```output
Val PP theo k (|V| = 56):
k          N=1    N=2    N=3
0.001    29.46  13.83  13.88
0.01     29.46  11.25  10.38
0.05     29.44  12.07  12.35
0.1      29.41  13.81  15.04
0.5      29.29  22.76  27.05
1        29.27  28.64  34.11
```

```snippet
main_run
```

> [!deep] Đào sâu: perplexity và cross-entropy, điểm yếu của cộng k
> Trung bình $-\ln P$ trên các bước chính là cross-entropy mà mạng nơ-ron tối thiểu khi học mô hình ngôn ngữ, nên $\mathrm{PP} = e^{L_{\mathrm{CE}}}$: giảm loss là giảm perplexity. Đo bằng $\log_2$ thì $\mathrm{PP} = 2^{H}$ với $H$ tính bằng bit mỗi token.
>
> Cộng $k$ cho mọi từ chưa gặp sau $h$ cùng một xác suất $k / (C(h) + k \lvert V \rvert)$, dù từ đó phổ biến hay hiếm. Khi $\lvert V \rvert$ lớn, $k \lvert V \rvert$ lấn át $C(h)$ và phần lớn xác suất bị chia cho các cặp vô nghĩa, đúng điều hình chọn $k$ cho thấy ở $k = 1$. Các cách làm mịn tốt hơn, như Kneser-Ney trong sách Jurafsky và Martin, dựa vào việc một từ xuất hiện sau bao nhiêu ngữ cảnh khác nhau.

> [!sources]
> - Daniel Jurafsky, James H. Martin, Speech and Language Processing, bản nháp 3, chương về mô hình ngôn ngữ n-gram, làm mịn và perplexity.
