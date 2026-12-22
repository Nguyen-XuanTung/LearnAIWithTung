---
id: nlp-07
title: "Chuyên sâu: Seq2Seq Encoder-Decoder RNN"
format: lecture
---

## Thuộc câu đã học, hỏng câu mới

Dịch "cô_giáo chăm_chỉ đọc từ_điển hay ở lớp_học" sang tiếng Anh: 7 từ thành 9 từ, tính từ đổi chỗ, chữ "a" mọc thêm. Gán một nhãn cho mỗi từ như bài [Named Entity Recognition (NER) thực hành](/#/lesson/nlp-06) không làm được. Cần một mô hình đọc hết câu nguồn rồi viết câu đích từng từ một.

Ví dụ học một mô hình như vậy trên 400 cặp câu tự sinh, rồi đếm số câu dịch đúng từng chữ:

```figure
/images/fig/nlp/nlp-seq2seq-exact.png | Tỉ lệ câu dịch đúng hoàn toàn theo cỡ vector ngữ cảnh, với câu ngắn mới, câu dài đã học và câu dài mới
caption: Với vector 64 số, câu ngắn chưa gặp đúng 40/40, câu dài đã gặp khi học đúng 198/200, nhưng câu dài chưa gặp đúng 0/40. Vector 256 số mới được 4/40. Đếm bằng hàm run_seq2seq_experiments của ví dụ.
```

Câu dài 13 từ. Mô hình nhớ được câu đã học, nhưng chưa học được cách nén một câu dài bất kỳ.

## Encoder nén, decoder viết

Encoder là một GRU đọc câu nguồn từ trái sang phải; trạng thái ẩn cuối cùng $c$ là **vector ngữ cảnh**, 64 số dù câu dài bao nhiêu. Decoder là một GRU khác: bắt đầu từ `<bos>`, mỗi bước nhận $c$ và từ vừa viết, đoán từ tiếp theo, dừng khi ra `<eos>`. Xác suất của cả câu đích là tích các xác suất từng bước:

$$
P(y_1, \dots, y_T \mid x) = \prod_{t=1}^{T} P(y_t \mid y_{<t}, c)
$$

Mọi thông tin của câu nguồn phải đi qua $c$. Bahdanau và cộng sự (2015) gọi vector độ dài cố định này là nút thắt (bottleneck) của kiến trúc encoder-decoder. Ở câu dài mới, mô hình 64 số giữ đúng khung câu nhưng lẫn từ giữa hai vế:

```output
vế 2, đúng: the young student reads a large book at library
vế 2, đoán: the diligent teacher watches a good book at library
```

## Loss không tính phần đệm

Câu trong một lô dài ngắn khác nhau, nên câu ngắn được đệm `<pad>` cho đủ độ dài. Loss từng vị trí của một lô hai câu, ô mờ là vị trí đệm:

```matrix
[loss từng vị trí, 2 câu x 3 bước]
0,341 0,512 ~0,053
0,744 0,341 0,341
caption: Mỗi ô là âm log xác suất mô hình gán cho từ đúng ở vị trí đó.
```

Có mask: cộng 5 ô thật, chia 5, được $2{,}279/5 = 0{,}456$. Không mask: thêm ô đệm 0,053 rồi chia 6, được $2{,}332/6 = 0{,}389$. Loss thấp hơn nhưng tệ hơn: mô hình được thưởng vì đoán ra `<pad>`.

```output
Có mask, tính tay: 0.4557
Có mask, PyTorch:  0.4557
Không mask:        0.3886
```

Encoder cũng phải bỏ qua phần đệm: đọc cả `<pad>` làm trạng thái ẩn lệch 0,573; `pack_padded_sequence` cho đúng trạng thái của câu không đệm.

## Khi nào dùng

- Seq2seq RNN chủ yếu để hiểu khung encoder-decoder. Attention ở bài [Chuyên sâu: Attention Bahdanau và Luong trong dịch máy](/#/lesson/nlp-08) cho decoder nhìn lại trạng thái của từng từ nguồn, bỏ nút thắt; Transformer ở bài [BERT và Transformer cho NLP ứng dụng](/#/lesson/nlp-10) đi tiếp hướng đó.
- Luôn chấm trên câu chưa gặp. 198/200 câu dài đã học suýt che mất con số 0/40.
- Beam search không cứu được mô hình học sai: ở đây beam 3 vẫn 0/40, BLEU 0,52 so với 0,53 khi chọn tham lam.
- BLEU cho điểm từng phần theo cụm từ trùng, nên nhích lên (0,53 lên 0,70) khi số câu đúng hết vẫn gần 0.

## Tự kiểm tra

**1.** Một lô có 3 vị trí thật với loss 0,2; 0,4; 0,6 và 1 vị trí đệm với loss 0,1. Tính loss có mask và không mask.

> [!solution] Lời giải
> Có mask: $(0{,}2 + 0{,}4 + 0{,}6)/3 = 0{,}4$. Không mask: $(1{,}2 + 0{,}1)/4 = 0{,}325$. Không mask cho số đẹp hơn vì vị trí đệm dễ đoán, không phải vì mô hình dịch tốt hơn.

**2.** Vector 64 số dịch đúng 198/200 câu dài đã học nhưng 0/40 câu dài mới. Nếu chỉ chấm trên câu đã học, ta kết luận sai thế nào?

> [!solution] Lời giải
> Ta sẽ nghĩ mô hình dịch được câu dài. Thật ra nó nhớ từng câu đã gặp: câu dài có tới $4^{10} \cdot 3$ tổ hợp, 200 câu học chỉ là phần rất nhỏ, và mô hình chưa học được cách ghép từng vế cho tổ hợp mới. Đây là lý do luôn giữ riêng câu test.

**3.** Lúc học, decoder ở bước $t$ nhận từ đúng $y_{t-1}$ (teacher forcing). Lúc dịch thật nó nhận gì, và chuyện gì xảy ra khi từ đầu tiên sai?

> [!solution] Lời giải
> Nó nhận từ chính nó vừa đoán. Một từ sai đưa decoder vào tình huống chưa từng gặp lúc học, nên lỗi kéo theo lỗi. Ví dụ ép từ đầu thành "a": tỉ lệ từ đúng đúng chỗ tụt từ 0,80 xuống 0,43.
>
> ```output
> cách học    có đáp án  tự sinh  đầu sai
> chỉ TF           0.88     0.80     0.43
> ```

## Thực hành với code

Ví dụ: `examples/nlp/nlp-07.py`. Loss có mask và phép thử `pack_padded_sequence`:

```snippet
seq2seq_padding_and_masks
```

Encoder, decoder, giải mã tham lam và beam search:

```snippet
encoder_decoder_gru
```

Dữ liệu và BLEU, vòng học, phép đo:

```snippet
dataset_and_bleu
```

```snippet
teacher_forcing_and_exposure_bias
```

```snippet
bottleneck_and_beam_eval
```

```output
   h  ngắn mới  dài đã học  dài mới
  16      1/40       0/200     0/40
  64     40/40     198/200     0/40
 256     40/40     200/200     4/40
```

> [!deep] Đào sâu: exposure bias và scheduled sampling
> Teacher forcing làm việc học đơn giản: đầu vào của mọi bước đã biết trước, nên cả câu đích đưa vào GRU một lần. Đổi lại, decoder không bao giờ thấy lỗi của chính nó. Bengio và cộng sự (2015) gọi đây là khác biệt giữa lúc học và lúc suy luận, khiến lỗi tích tụ dọc chuỗi sinh ra. Scheduled sampling thỉnh thoảng đưa từ mô hình tự đoán vào lúc học.
>
> Trong ví dụ, 7 lượt cuối giảm dần tỉ lệ dùng từ đúng xuống 0,45. Khi từ đầu bị ép sai, mô hình hồi phục tốt hơn một chút, đổi lại kém hơn khi không bị ép. Đây là một lần chạy với một seed, chưa đủ để kết luận cách nào tốt hơn.
>
> ```output
> scheduled        0.87     0.76     0.48
> ```

> [!deep] Đào sâu: beam search và phạt độ dài
> Chọn tham lam lấy từ xác suất cao nhất ở mỗi bước. Beam search giữ $B$ câu dở dang có tổng log xác suất cao nhất, mở rộng từng câu, lại giữ $B$ câu tốt nhất. Tổng log xác suất luôn âm nên câu ngắn được lợi; ví dụ chia điểm cho $L^{0{,}6}$ với $L$ là độ dài câu.

> [!sources]
> - Dzmitry Bahdanau, Kyunghyun Cho, Yoshua Bengio, Neural Machine Translation by Jointly Learning to Align and Translate, ICLR 2015.
> - Ilya Sutskever, Oriol Vinyals, Quoc V. Le, Sequence to Sequence Learning with Neural Networks, arXiv:1409.3215, 2014.
> - Samy Bengio và cộng sự, Scheduled Sampling for Sequence Prediction with Recurrent Neural Networks, arXiv:1506.03099, 2015.
> - Kishore Papineni và cộng sự, BLEU: a Method for Automatic Evaluation of Machine Translation, ACL 2002.
> - Daniel Jurafsky, James H. Martin, Speech and Language Processing, bản nháp 3, chương về mô hình encoder-decoder.
> - D2L, chương về encoder-decoder, seq2seq và beam search.
