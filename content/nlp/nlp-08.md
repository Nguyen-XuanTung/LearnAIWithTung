---
id: nlp-08
title: "Chuyên sâu: Attention Bahdanau và Luong trong dịch máy"
format: lecture
---

## Decoder được nhìn lại câu nguồn

Ở bài [Chuyên sâu: Seq2Seq Encoder-Decoder RNN](/#/lesson/nlp-07), cả câu nguồn phải chui qua một vector. Attention bỏ ràng buộc đó: mỗi khi viết một từ, decoder nhìn lại trạng thái của **từng** từ nguồn và tự chọn nên dựa vào từ nào.

```figure
/images/fig/nlp/nlp-attn-alignment.png | Trọng số chú ý của mô hình attention khi dịch câu mèo nâu nhỏ chạy trong nhà, mỗi hàng một từ đích
caption: Mỗi hàng cộng lại bằng 1. Viết brown thì nhìn nâu 0,90, viết cat thì nhìn mèo 0,84: ba hàng đầu đi ngược thứ tự nguồn vì tiếng Anh đặt tính từ trước danh từ. Hai cột pad bằng đúng 0; ô ghi 0 khác là dưới 0,005. Tính bằng hàm train_and_evaluate của ví dụ.
```

Trên 80 câu val chưa gặp, cùng cỡ GRU, mô hình không attention dịch đúng 7 câu, mô hình có attention đúng cả 80:

```output
mô hình      token  cả câu  câu 8 từ
không attn    0.72    7/80      2/46
attention     1.00   80/80     46/46
```

## Trọng số chú ý tính thế nào

Ở bước $t$, decoder chấm điểm $e_{t,i}$ cho từng trạng thái encoder $h_i$, đổi điểm thành trọng số bằng softmax, rồi lấy tổng có trọng số làm vector ngữ cảnh riêng cho bước đó:

$$
\alpha_{t,i} = \operatorname{softmax}_i(e_{t,i}), \qquad c_t = \sum_i \alpha_{t,i} \, h_i
$$

Hai cách chấm điểm phổ biến. Bahdanau dùng trạng thái decoder trước bước, $s_{t-1}$, qua một lớp ẩn nhỏ (cộng); Luong dùng trạng thái sau bước, $s_t$, nhân thẳng với $h_i$:

$$
e^{\text{B}}_{t,i} = v^\top \tanh(W_s s_{t-1} + W_h h_i)
$$

$$
e^{\text{L}}_{t,i} = s_t^\top W h_i
$$

Ví dụ chỉ cài kiểu Bahdanau.

## Che pad trước softmax

Câu "mèo đen nhỏ" được đệm thêm một `<pad>`, và điểm của `<pad>` lỡ cao nhất (4). Trạng thái encoder của bốn ô là $(1, 0)$, $(0, 2)$, $(2, 1)$ và $(10, 10)$.

- Không che: `<pad>` lấy 0,691 trọng số, $c$ bị kéo về $(6{,}98; 7{,}44)$.
- Gán 0 sau softmax: ba ô còn lại chỉ cộng được 0,309, $c$ bị thu nhỏ.
- Gán $-\infty$ trước softmax: $e^1 = 2{,}718$, $e^3 = 20{,}086$, $e^{0{,}5} = 1{,}649$, tổng 24,453, nên trọng số là 0,111; 0,821; 0,067.

$c = 0{,}111 \cdot (1, 0) + 0{,}821 \cdot (0, 2) + 0{,}067 \cdot (2, 1) = (0{,}246; 1{,}710)$.

```output
không mask: 0.034 0.254 0.021 0.691
che sau:    0.034 0.254 0.021 0.000
che trước:  0.111 0.821 0.067 0.000
c che trước:  0.246 1.710
```

Ví dụ thử thêm trên mô hình đã học: đặt $+50$ vào trạng thái encoder ở mọi ô `<pad>`. Có mask, logits không đổi một chữ số nào; không mask, logits lệch tới 173.

## Đọc trọng số cho đúng

Viết "house", mô hình nhìn "trong" 0,96 chứ không nhìn "nhà". Encoder là GRU hai chiều, nên trạng thái ở "trong" đã mang thông tin của từ ngay sau nó. Trọng số cho biết mô hình lấy trạng thái nào, không phải từ nào được dịch thành từ nào.

## Khi nào dùng

- Attention trên RNN ngày nay chủ yếu để hiểu ý tưởng. Transformer ở bài [BERT và Transformer cho NLP ứng dụng](/#/lesson/nlp-10) bỏ hẳn RNN và dùng attention ở mọi tầng; bài [Attention và Transformer](/#/lesson/llm-05) có hình tương tác.
- Mỗi câu tốn $T_y \cdot T_x$ điểm, một điểm cho mỗi cặp từ đích và từ nguồn.
- Luôn che `<pad>` bằng $-\infty$ trước softmax, và kiểm tra bằng phép đặt nhiễu vào ô đệm như trên.
- Đừng coi bản đồ trọng số là lời giải thích của mô hình, như ví dụ "house" ở trên.

## Tự kiểm tra

**1.** Điểm của ba ô là 2, 2, 5, ô cuối là `<pad>`. Tính trọng số có mask và không mask.

> [!solution] Lời giải
> Có mask: hai ô thật bằng điểm nhau, mỗi ô 0,5. Không mask: $e^5 = 148{,}4$, $e^2 = 7{,}39$, nên `<pad>` lấy $148{,}4/(2 \cdot 7{,}39 + 148{,}4) = 0{,}909$, hai ô thật chỉ còn 0,045 mỗi ô.

**2.** Vì sao gán 0 cho `<pad>` sau softmax vẫn sai, dù `<pad>` không còn góp vào $c$?

> [!solution] Lời giải
> Các trọng số còn lại không được chuẩn hóa lại: ở ví dụ chúng chỉ cộng được 0,309, nên $c$ nhỏ đi khoảng ba lần, và mức nhỏ đi phụ thuộc vào điểm của ô đệm. Gán $-\infty$ trước softmax vừa loại ô đệm vừa giữ tổng bằng 1.

**3.** Hàng "house" dồn 0,96 vào "trong". Có phải mô hình dịch "trong" thành "house"?

> [!solution] Lời giải
> Không. $h_i$ là trạng thái của GRU hai chiều, đã trộn thông tin của các từ xung quanh, nên trạng thái ở "trong" cũng biết từ sau là "nhà". Mô hình chỉ cần một trạng thái chứa đủ thông tin; nó không bị buộc phải chọn đúng ô của từ "nhà".

## Thực hành với code

Ví dụ: `examples/nlp/nlp-08.py`. Softmax có mask và điểm Bahdanau bằng NumPy:

```snippet
alignment_and_padding_mask
```

Dữ liệu đảo trật tự, mô hình không attention và mô hình có attention:

```snippet
attention_decoder_model
```

Học hai mô hình 20 lượt, chấm trên 80 câu val, phép thử nhiễu ở `<pad>`:

```snippet
reordering_experiment
```

```snippet
attention_mask_leakage_test
```

```snippet
main_run
```

```output
Có mask: logits giữ nguyên True
Không mask: <pad> nhận 0.06 ở bước 1
```

> [!deep] Đào sâu: khác biệt giữa Bahdanau và Luong
> Bahdanau và cộng sự (2015) chấm điểm bằng $s_{t-1}$, trạng thái decoder trước khi viết từ $t$, rồi đưa $c_t$ vào GRU để tính $s_t$. Luong và cộng sự (2015) chạy bước RNN trước, chấm điểm bằng $s_t$, rồi ghép $[c_t; s_t]$ để đoán từ. Bài của Luong thử ba hàm điểm: tích vô hướng $s_t^\top h_i$, dạng có ma trận $s_t^\top W h_i$, và dạng cộng giống Bahdanau.
>
> Tích vô hướng rẻ nhất và tính được cho cả ma trận một lần, đó là ý mà Transformer dùng lại. Ví dụ của bài không chạy kiểu Luong, nên không có số đo để so hai kiểu ở đây.

> [!sources]
> - Dzmitry Bahdanau, Kyunghyun Cho, Yoshua Bengio, Neural Machine Translation by Jointly Learning to Align and Translate, ICLR 2015.
> - Minh-Thang Luong, Hieu Pham, Christopher D. Manning, Effective Approaches to Attention-based Neural Machine Translation, EMNLP 2015.
> - Daniel Jurafsky, James H. Martin, Speech and Language Processing, bản nháp 3, chương về encoder-decoder và attention.
> - D2L, mục Bahdanau attention.
> - PyTorch Documentation: `torch.nn.GRUCell`, `Tensor.masked_fill`.
