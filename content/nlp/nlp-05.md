---
id: nlp-05
title: Embeddings và Semantic Similarity
format: lecture
---

## Cùng nghĩa nhưng không chung chữ

Khách gõ "tụt yếu chậm sạc". Trong kho có câu "thời_lượng pin kém mau hết điện sụt nguồn": cùng nói pin yếu, nhưng không chung một chữ nào. TF-IDF chấm hai câu này 0 điểm.

```figure
/images/fig/nlp/nlp-cosine-tables.png | Cosine giữa ba truy vấn và năm câu, theo TF-IDF và theo trung bình embedding
caption: Ô viền cam là câu đúng của mỗi truy vấn. TF-IDF chỉ khác 0 khi có chữ chung, nên truy vấn đầu chọn nhầm câu giao hàng chỉ vì chung chữ chậm. Embedding cho câu đúng điểm cao nhất ở cả ba hàng. Tính bằng hàm similarity_tables của ví dụ.
```

Embedding biến mỗi từ thành một vector số thực vài chục chiều, sao cho từ dùng trong ngữ cảnh giống nhau có vector gần nhau. Câu thành vector bằng cách lấy trung bình vector các từ, rồi so bằng cosine.

## Đo độ gần bằng cosine

Cosine đo góc giữa hai vector, không quan tâm độ dài:

$$
\cos(a, b) = \frac{a \cdot b}{\lVert a \rVert \, \lVert b \rVert}
$$

Tính tay với $a = (3, 4)$ và $b = (4, 3)$: $a \cdot b = 12 + 12 = 24$, mỗi vector dài 5, nên $\cos = 24/25 = 0{,}96$, gần cùng hướng. Với $(1, 0)$ và $(0, 1)$, tích vô hướng bằng 0: vuông góc, cosine bằng 0. TF-IDF có mọi giá trị không âm, nên hai câu không chung chữ luôn ra đúng 0.

## Vector từ học từ ngữ cảnh

`nn.Embedding` là một bảng: hàng thứ $i$ là vector của từ có mã $i$. Ban đầu các hàng ngẫu nhiên. Skip-gram học chúng bằng một câu hỏi: từ $c$ có hay đứng gần từ $o$ không? Với mỗi cặp thật trong cửa sổ hai từ, mô hình đẩy $v_c \cdot u_o$ lên; với vài từ nhiễu lấy ngẫu nhiên, nó đẩy xuống (negative sampling).

Mười câu học được viết thành năm cặp câu cùng chủ đề. "tụt" chỉ có ở câu "pin tụt nhanh hết điện sạc chậm yếu", "thời_lượng" chỉ có ở câu kia, nhưng cả hai đều đứng cạnh "pin", "hết", "điện". Vì thế vector của chúng bị kéo về cùng một vùng:

```output
Từ gần nhất (cosine):
  pin: hết 0.75, thời_lượng 0.70
  giao: hóa 0.89, vận_chuyển 0.72
  đóng_gói: sốc 0.89, cẩn_thận 0.68
  nhân_viên: hỗ_trợ 0.84, tư_vấn 0.76
```

Vẽ 58 vector 16 chiều lên mặt phẳng bằng PCA thì các nhóm chủ đề tách ra một phần:

```figure
/images/fig/nlp/nlp-embedding-2d.png | Vector của 58 từ chiếu xuống hai chiều, tô màu theo cặp câu chứa từ
caption: Đây là hình chiếu, chỉ giữ 27% phương sai của 16 chiều, nên khoảng cách trên hình chỉ gần đúng; cosine ở trên tính trên đủ 16 chiều. Chấm rỗng là từ có ở nhiều cặp câu, như chậm hay nhanh. Chiếu bằng PCA từ vector mà hàm train_word_embeddings của ví dụ học được.
```

## Khi nào dùng

- Tìm theo nghĩa, gom nhóm câu, phát hiện câu hỏi trùng ý: embedding. Cần khớp đúng chữ (mã sản phẩm, tên riêng): TF-IDF. Nhiều hệ thống dùng cả hai.
- So sánh thứ hạng, không so trị tuyệt đối: ở hình trên, mọi cặp câu đều có cosine embedding từ 0,31 trở lên; chỉ câu đứng đầu mới có nghĩa.
- Embedding học từ 10 câu chỉ biết 10 câu đó. Dùng thật thì lấy mô hình đã học trên rất nhiều văn bản, như ở bài [Sentence Transformers và tìm kiếm ngữ nghĩa](/#/lesson/nlp-11).
- Trung bình vector bỏ trật tự từ và cho mỗi từ đúng một vector, nên "đường" (đường ăn) và "đường" (đường đi) là một.

## Tự kiểm tra

**1.** Tính cosine của $(1, 1)$ và $(2, 2)$, rồi của $(1, 2)$ và $(2, -1)$.

> [!solution] Lời giải
> $(2, 2) = 2 \cdot (1, 1)$, cùng hướng, cosine bằng 1: cosine không quan tâm độ dài. $(1, 2) \cdot (2, -1) = 2 - 2 = 0$, nên cosine bằng 0: hai vector vuông góc.

**2.** Vì sao TF-IDF chọn câu giao hàng cho truy vấn "tụt yếu chậm sạc"?

> [!solution] Lời giải
> Chữ duy nhất truy vấn chung với năm câu là "chậm", nằm trong câu "vận_chuyển lề_mề giao trễ hàng hóa chậm". Câu pin không chung chữ nào nên được 0.
>
> ```output
> 'tụt yếu chậm sạc', câu đúng 0
>   TF-IDF: chọn câu 1, cosine 0.39
>   embedding: chọn câu 0, cosine 0.80
>   TF-IDF với câu đúng: 0.00
> ```

**3.** Truy vấn chỉ gồm từ không có trong 58 từ đã học. Hàm `encode_sentence_dense` trả về gì, và cosine với các câu là bao nhiêu?

> [!solution] Lời giải
> Hàm bỏ qua từ lạ, nên không còn từ nào: nó trả về vector 0. Vector 0 không có hướng; `cosine_similarity` của scikit-learn trả về 0 với mọi câu. Mô hình không biết gì về từ nó chưa gặp, nên kho từ khi học phải phủ được từ người dùng gõ.
>
> ```output
> Truy vấn toàn từ lạ: độ dài vector 0.0
>   cosine lớn nhất 0.00
> ```

## Thực hành với code

Ví dụ: `examples/nlp/nlp-05.py`. Skip-gram với negative sampling bằng `nn.Embedding` của PyTorch, 16 chiều, 200 lượt trên 10 câu:

```snippet
sgns_embedding
```

Câu thành vector bằng trung bình có chuẩn hóa, so với TF-IDF:

```snippet
semantic_vs_tfidf
```

```snippet
main_run
```

```output
Đúng: TF-IDF 2/3, embedding 3/3
```

> [!deep] Đào sâu: negative sampling thay cho softmax trên cả từ điển
> Muốn biết từ nào đứng cạnh $c$, cách thẳng là softmax trên cả từ điển: $P(o \mid c) = e^{u_o \cdot v_c} / \sum_w e^{u_w \cdot v_c}$. Mẫu số chạy qua mọi từ, hàng trăm nghìn phép tính cho mỗi cặp. Negative sampling đổi thành bài phân loại nhị phân: cặp thật nhận nhãn 1, $K$ cặp với từ nhiễu nhận nhãn 0, mỗi bước chỉ tính $K + 1$ tích vô hướng.
>
> Từ nhiễu được lấy theo tần suất mũ 0,75, cách word2vec làm như sách Jurafsky và Martin mô tả, để từ hiếm có cơ hội được chọn hơn so với lấy đúng theo tần suất. Mỗi từ có hai vector, $v$ khi làm tâm và $u$ khi làm ngữ cảnh; ví dụ chỉ giữ $v$ làm embedding.

> [!sources]
> - Tomas Mikolov và cộng sự, Efficient Estimation of Word Representations in Vector Space, 2013.
> - Daniel Jurafsky, James H. Martin, Speech and Language Processing, bản nháp 3, chương về embedding và word2vec.
> - PyTorch Documentation: `torch.nn.Embedding`.
> - scikit-learn User Guide: `cosine_similarity`, `PCA`.
