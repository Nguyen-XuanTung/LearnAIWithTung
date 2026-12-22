---
id: nlp-06
title: Named Entity Recognition (NER) thực hành
format: lecture
---

## Nam là người, nơi chốn hay tổ chức?

Một hệ thống đọc tin nhắn cần rút ra tên người, nơi chốn và tổ chức. Cùng chữ "Nam" trong ba câu dưới đây thuộc ba loại khác nhau, và chỉ những từ đứng sau nó mới cho biết loại nào.

```figure
/images/fig/nlp/nlp-bio-sentences.png | Ba câu bắt đầu giống nhau, mỗi từ một khung màu theo loại thực thể và nhãn BIO bên dưới
caption: Bốn từ đầu của ba câu giống hệt nhau. Nam là người khi đứng một mình, là nơi chốn trong Nam Bộ, là tổ chức trong Nam Á Bank. Cả ba câu đều có trong dữ liệu của ví dụ, nhãn sinh bằng hàm spans_to_bio.
```

Nhận dạng thực thể có tên (Named Entity Recognition, NER) gán cho **mỗi từ** một nhãn. Lược đồ BIO dùng ba loại nhãn: B- cho từ đầu của một thực thể, I- cho các từ tiếp theo của cùng thực thể đó, O cho từ nằm ngoài mọi thực thể. Đọc ngược chuỗi nhãn sẽ ra các khoảng (vị trí đầu, vị trí cuối, loại).

## Chấm theo thực thể, không theo từ

Câu "Lan làm ở FPT Software tại Huế" có ba thực thể. Một mô hình cắt cụt "FPT Software" và gọi Huế là tổ chức:

```output
  từ        đúng   đoán
  Lan       B-PER  B-PER
  làm       O      O
  ở         O      O
  FPT       B-ORG  B-ORG
  Software  I-ORG  O
  tại       O      O
  Huế       B-LOC  B-ORG
```

Năm trên bảy từ có nhãn đúng: độ chính xác theo token là $5/7 = 0{,}714$. Nhưng người dùng cần cả thực thể. Đọc ngược hai chuỗi nhãn:

```output
Đúng: (0, 0, PER) (3, 4, ORG) (6, 6, LOC)
Đoán: (0, 0, PER) (3, 3, ORG) (6, 6, ORG)
```

Chỉ "Lan" khớp cả ranh giới lẫn loại. Gọi $k$ là số thực thể trùng khớp, $m$ số thực thể đoán, $n$ số thực thể thật. Ở đây $k = 1$, $m = n = 3$:

$$
P = \frac{k}{m}, \qquad R = \frac{k}{n}
$$

$$
F_1 = \frac{2PR}{P + R} = \frac{2k}{m + n}
$$

Precision, recall và F1 đều bằng $1/3$, trong khi theo token là 0,714.

## Mô hình cần nhìn từ phía sau

Ví dụ sinh 432 câu theo mẫu, như ba câu trong hình đầu, và giữ 108 câu để chấm. Ba mô hình học trên 324 câu còn lại; dòng đầu là mốc đoán toàn O:

```output
mô hình             token     F1 sai BIO
đoán toàn O        0.5084 0.0000       0
LogReg cửa sổ ±1   1.0000 1.0000       0
LSTM một chiều     0.8986 0.6452      33
LSTM hai chiều     1.0000 1.0000       0
```

LSTM một chiều đúng gần 90% số token nhưng F1 chỉ 0,65. Lý do nằm ở từ Nam:

```figure
/images/fig/nlp/nlp-nam-confusion.png | Hai bảng đếm nhãn đoán cho từ Nam theo loại đúng, LSTM một chiều và LSTM hai chiều
caption: Mỗi hàng là loại đúng của Nam trong 98 câu xác thực có Nam sau chữ đến. LSTM một chiều gán B-ORG cho cả ba hàng; LSTM hai chiều đúng hết. Đếm bằng hàm nam_confusion của ví dụ.
```

LSTM một chiều đọc từ trái sang phải. Khi tới Nam, nó mới thấy "Minh nhắc đến", giống nhau ở cả ba loại, nên chỉ chọn được một nhãn cho mọi câu. LSTM hai chiều đọc thêm một lượt từ phải sang trái, nên tại Nam nó đã biết từ sau là "Bộ", "Á" hay "trong_lớp". Hồi quy logistic với cửa sổ một từ hai bên cũng thấy từ ngay sau, nên cũng đúng hết.

Tính lại F1 của LSTM một chiều từ số đếm:

```output
Một chiều: trùng 150, đoán 249, thật 216
```

$F_1 = 2k/(m + n) = 300/465 = 0{,}645$.

## Khi nào dùng

- Báo cáo F1 theo thực thể, tách theo từng loại. Đoán toàn O đã đúng một nửa số token mà không tìm được thực thể nào.
- Đếm chuyển nhãn sai, như O rồi I-PER, hay B-ORG rồi I-LOC: chuỗi như vậy không đọc ngược thành thực thể hợp lệ.
- Điểm 1,0 ở đây không nói gì về văn bản thật: câu chấm và câu học sinh từ cùng mẫu, như cái bẫy trong bài [Text Classification và Sentiment Analysis: Truyền thống vs Hiện đại](/#/lesson/nlp-03). Ví dụ chỉ cho thấy mô hình nào nhìn được từ phía sau.
- Với tiếng Việt thật, thường tinh chỉnh một mô hình đã học sẵn, như ở bài [BERT và Transformer cho NLP ứng dụng](/#/lesson/nlp-10). Cách tách từ khi gán nhãn và khi dự đoán phải giống nhau, nếu không ranh giới thực thể sẽ lệch.

## Tự kiểm tra

**1.** Gán nhãn BIO cho câu "Trang ghé qua tỉnh Hà Nam ăn_tối", với Trang là người và Hà Nam là nơi chốn. Đọc ngược ra những khoảng nào?

> [!solution] Lời giải
> B-PER O O O B-LOC I-LOC O. Đọc ngược: (0, 0, PER) và (4, 5, LOC). "tỉnh" mang nhãn O vì theo cách gán nhãn của ví dụ, nó không thuộc tên riêng.

**2.** Vì sao LSTM một chiều có đúng 33 chuyển nhãn sai?

> [!solution] Lời giải
> Nó gán B-ORG cho mọi Nam đứng sau "đến". Trong 33 câu Nam Bộ, từ "Bộ" vẫn được gán I-LOC, nên có cặp B-ORG rồi I-LOC: mỗi câu một chuyển nhãn sai. Câu Nam Á Bank cho B-ORG rồi I-ORG, hợp lệ. Câu Nam là người cho B-ORG rồi O, hợp lệ về cấu trúc nhưng sai loại.

**3.** Mô hình đoán toàn O có precision, recall và F1 bằng bao nhiêu?

> [!solution] Lời giải
> Nó không đoán thực thể nào, nên trùng bằng 0 và recall bằng $0/216 = 0$. Precision là $0/0$, chưa xác định; hàm của ví dụ quy ước bằng 0, nên F1 cũng bằng 0.

## Thực hành với code

Ví dụ: `examples/nlp/nlp-06.py`. Chuyển khoảng sang nhãn BIO, đọc ngược, đếm chuyển nhãn sai và chấm F1 theo thực thể:

```snippet
bio_span_metrics
```

Dữ liệu tự sinh từ mẫu câu:

```snippet
ner_dataset
```

Hồi quy logistic trên đặc trưng cửa sổ, LSTM một chiều và hai chiều cùng một lớp `BiLSTMTagger`, 40 lượt học:

```snippet
bilstm_vs_sklearn
```

```snippet
main_run
```

> [!deep] Đào sâu: ràng buộc chuyển nhãn và subword
> Mỗi vị trí chọn nhãn riêng bằng softmax, nên không có gì cấm O rồi I-PER. Lớp CRF (conditional random field) đặt trên LSTM học thêm điểm cho từng cặp nhãn liền nhau, rồi dùng thuật toán Viterbi tìm cả chuỗi nhãn có tổng điểm cao nhất. Cách đơn giản hơn là giải mã có ràng buộc: cấm hẳn các cặp sai khi chọn chuỗi.
>
> Mô hình như PhoBERT tách từ thành subword, nên một từ có thể thành nhiều mảnh. Hai cách gán nhãn thường gặp: chỉ giữ nhãn ở mảnh đầu và gán $-100$ cho các mảnh sau để hàm mất mát bỏ qua, hoặc gán nhãn cho mọi mảnh với B- đổi thành I-. Khóa học NLP của Hugging Face dùng cách thứ hai và nêu cách thứ nhất. Khi chấm, vẫn đọc ngược về từ rồi tính F1 theo thực thể, ví dụ bằng thư viện seqeval.

> [!sources]
> - Daniel Jurafsky, James H. Martin, Speech and Language Processing, bản nháp 3, chương gán nhãn chuỗi cho từ loại và thực thể có tên.
> - Hugging Face NLP Course, chương về token classification.
> - PyTorch Documentation: `torch.nn.LSTM`, `pack_padded_sequence`.
> - scikit-learn User Guide: `DictVectorizer`, `LogisticRegression`.
