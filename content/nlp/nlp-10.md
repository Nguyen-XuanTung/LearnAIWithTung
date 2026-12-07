---
id: nlp-10
slug: transformer-language-models
course: nlp
order: 7
title: BERT và Transformer cho NLP ứng dụng
englishTitle: Applied BERT & Transformer NLP
difficulty: advanced
estimatedMinutes: 14
prerequisites:
  - dl-19
  - nlp-09
tags:
  - bert
  - gpt
  - transformers
  - huggingface
sources:
  - slp3
  - hf-nlp
  - transformers-docs
libraries:
  - torch
  - transformers-api
playground: null
objectives:
  - Phân biệt rõ kiến trúc và mặt nạ Attention hai chiều của Encoder (BERT/PhoBERT) vs mặt nạ nhân quả một chiều của Decoder (GPT/LLM).
  - Hiểu cách xây dựng bộ phân loại văn bản trên đầu ra TransformerEncoder (Masked Mean Pooling, Padding Mask) bằng PyTorch.
  - Nhận ra giới hạn thực tế khi train Transformer từ đầu trên dữ liệu nhỏ (product_reviews_vi.csv) và nắm quy trình dùng pretrained PhoBERT / AutoModelForSequenceClassification trên Colab.
isSupplementary: false
---

<!-- tier:quick -->

## Bài toán thực tế

Ở bài `nlp-03`, mô hình tuyến tính `TF-IDF + LinearSVC` xử lý rất nhanh nhưng vẫn bị đánh lừa bởi câu có vế tương phản (*"Giao hàng nhanh nhưng sản phẩm bên trong bị lỗi nặng"*). Để giải mã đúng quan hệ phụ thuộc hai chiều giữa các từ cách xa nhau trong câu, ta cần kiến trúc **Transformer**.

Tuy nhiên, khi đưa Transformer vào bài toán phân loại đánh giá trên `datasets/product_reviews_vi.csv`, nhiều kỹ sư mới thường mắc hai sai lầm đắt giá:
1. Nhầm lẫn cách dùng mặt nạ Attention (quên che `[PAD]` hoặc dùng nhầm mặt nạ causal một chiều cho bài toán phân loại cần đọc hai chiều).
2. Khởi tạo một mô hình Transformer từ đầu (**from scratch**) trên vài trăm dòng dữ liệu rồi kỳ vọng nó đánh bại TF-IDF: thực tế một kiến trúc nhiều tham số không có tiền huấn luyện sẽ nhanh chóng học vẹt tập Train (`loss -> 0.001`) và dự đoán tệ trên tập Test mới!

## Lý thuyết đủ dùng

![So sánh mặt nạ hai chiều BERT Encoder vs mặt nạ nhân quả GPT Decoder và Classifier](/diagrams/nlp-10.svg)

**Quan sát hình:** Hình minh họa ma trận mặt nạ Attention $M \in \mathbb{R}^{T \times T}$ cộng vào trước bước Softmax. Bên trái (**BERT / Encoder**), mọi token hợp lệ nhìn thấy nhau theo cả hai hướng quá khứ lẫn tương lai và chỉ gán $-\infty$ tại các cột `[PAD]`. Bên phải (**GPT / Causal Decoder**), nửa tam giác trên bị che bằng $-\infty$ để bước $t$ chỉ đọc thông tin từ $0 \dots t$ khi sinh văn bản.

Điểm mấu chốt để lập trình Transformer đúng trong PyTorch:
1. **Quy ước Padding Mask của PyTorch `nn.TransformerEncoder`**:
   - Với hàm cộng điểm thủ công $\text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}} + M\right)$, vị trí bị che mang giá trị `-inf` (hoặc `-1e9`).
   - Nhưng trong `nn.TransformerEncoder.forward(..., src_key_padding_mask=...)`, giá trị boolean `True` nghĩa là **vị trí đó bị che (`[PAD]`)**, còn `False` nghĩa là token thật được phép chú ý! Nhầm dấu boolean sẽ làm toàn bộ token thật bị che đi!
2. **Tại sao Pretraining (PhoBERT / XLM-RoBERTa) là bắt buộc khi dữ liệu nhỏ**:
   - Transformer không có sẵn thiên kiến quy nạp cục bộ như CNN hay đếm từ như TF-IDF; nó cần hàng trăm triệu đến hàng tỷ token tiền huấn luyện (Masked Language Modeling ở BERT) để học sẵn ngữ pháp, đồng nghĩa và ngữ nghĩa từ phủ định *"nhưng"*.
   - Nếu chỉ train từ đầu trên 21 câu mẫu duy nhất của `product_reviews_vi.csv`, mạng dễ rơi vào overfitting cục bộ và lệch lớp. Trong thực tế luôn tải checkpoint tiền huấn luyện bằng `AutoModelForSequenceClassification` rồi tinh chỉnh (fine-tune) nhẹ vài epoch.

**Khi nào nên dùng và không nên dùng:**

| Mô hình | Nên dùng khi | Không nên dùng khi |
| --- | --- | --- |
| Transformer Pretrained Encoder (`PhoBERT`, `XLM-R`) | Phân loại cảm xúc có phủ định/tương phản, NER, gán nhãn ngữ cảnh sâu trên tập có vài trăm đến vài vạn mẫu gán nhãn | Tập quá nhỏ dưới 100 câu đa dạng và yêu cầu chạy CPU dưới 10 ms; khi đó ưu tiên `TF-IDF + LinearSVC` hoặc Bi-Encoder nhẹ |
| Transformer train từ đầu (Random Init) | Chỉ dùng để học hiểu cơ chế toán học hoặc có bộ dữ liệu khổng lồ hàng triệu mẫu chuyên biệt | Mọi bài toán ứng dụng công nghiệp cỡ nhỏ và vừa |

## Thư viện sử dụng

| Thư viện | Công dụng trong bài toán | API chính | Input / Output | Tham số & lỗi phổ biến | Thay thế khi cần |
| --- | --- | --- | --- | --- | --- |
| `torch` (`nn.TransformerEncoder`) | Cài đặt khối Self-Attention hai chiều, Causal Mask và Classifier | `nn.TransformerEncoderLayer(batch_first=True)`, `src_key_padding_mask` | Input: tensor `input_ids` `(B, T)`; Output: logits `(B, C)` | Đảo ngược True/False ở `src_key_padding_mask` hoặc quên `batch_first=True` gây sai chiều tensor | Tự viết Multi-Head Attention cho kiểm soát từng đầu attention |
| HuggingFace `transformers` (`transformers-api` trên Colab) | Tải mô hình tiền huấn luyện PhoBERT / XLM-R kèm tokenizer tương thích | `AutoTokenizer.from_pretrained(...)`, `AutoModelForSequenceClassification.from_pretrained(...)` | Input: văn bản thô; Output: logits, loss, `hidden_states` | Fine-tune quên đưa `attention_mask` vào mô hình hoặc dùng PhoBERT mà quên tách từ ghép tiếng Việt | API `Trainer` của `transformers`, `vLLM` |
| `scikit-learn` | Chia tập `GroupShuffleSplit` chống leakage và đo Macro-F1 | `GroupShuffleSplit`, `accuracy_score`, `f1_score` | Input: `y_true`, `y_pred`; Output: Accuracy & Macro-F1 | Đánh giá chỉ Accuracy mà bỏ qua Macro-F1 khiến không phát hiện mô hình đoán thiên về lớp đa số | `evaluate` (HuggingFace) |

## Workflow thực tế

1. **Kiểm chứng mặt nạ trước khi chạy mô hình**: xác nhận trọng số chú ý vào `[PAD]` bằng `0.0` (ở cả Encoder lẫn Decoder) và trọng số tương lai bằng `0.0` (chỉ ở Causal Decoder).
2. **Làm sạch và tách tập không rò rỉ**: áp dụng `GroupShuffleSplit` trên `product_reviews_vi.csv` để đánh giá trung thực khả năng tổng quát hóa lên câu mới.
3. **Chẩn đoán bằng Baseline cổ điển trước, Transformer sau**: so sánh `Transformer` train từ đầu với `TF-IDF + LinearSVC` ở bài `nlp-03` để kiểm chứng vai trò quyết định của tiền huấn luyện.
4. **Chuyển sang `AutoModelForSequenceClassification` trên Colab/GPU**: dùng `vinai/phobert-base-v2` (có nối từ `_`) hoặc `xlm-roberta-base` với `lr = 2e-5` đến `5e-5`, fine-tune 3-5 epoch có Early Stopping theo Validation Macro-F1.

## Tổng kết nhanh

- Encoder (BERT/PhoBERT) dùng mặt nạ **hai chiều** (chỉ che `[PAD]`), phù hợp phân loại và trích xuất thực thể; Decoder (GPT) dùng mặt nạ **nhân quả (causal)** che tương lai để sinh tuần tự từng token.
- Trong PyTorch `nn.TransformerEncoder`, vị trí `[PAD]` phải truyền giá trị `True` trong `src_key_padding_mask`, đồng thời cần Masked Mean Pooling trước đầu phân loại để bỏ ảnh hưởng của đệm.
- Thực nghiệm chạy offline trên `product_reviews_vi.csv` chứng minh một `TransformerSequenceClassifier` train từ đầu giảm train loss về `0.0010` nhưng Group Test `Macro-F1` chỉ đạt `0.4091` (thua `0.7636` của `TF-IDF + LinearSVC`) - bài học thực tế chứng minh vì sao ngoài đời luôn phải fine-tune **Pretrained Transformer** (`PhoBERT` / `XLM-R`).

<!-- tier:practice -->

## Giải thích code mẫu theo khối

File [nlp-10.py](file:///examples/nlp/nlp-10.py) minh họa hai phần cốt lõi chạy hoàn toàn trên CPU mà không cần tải checkpoint nặng trăm MB:

- **Khối `attention_masks`**: hàm `build_attention_mask(seq_len, is_causal, pad_mask)` dựng chính xác mặt nạ 4D kết hợp cả điều kiện nhân quả (`torch.triu(..., diagonal=1)`) và điều kiện che `[PAD]`. Khi chạy thực nghiệm tại bước $t = 1$ trên chuỗi 4 token với token thứ 4 là `[PAD]`, ta nhìn thấy rõ sự khác biệt trọng số Attention giữa BERT và GPT.
- **Khối `transformer_classifier`**: định nghĩa lớp `TransformerSequenceClassifier` đầy đủ (`token_emb`, `pos_emb`, `nn.TransformerEncoder` 2 tầng 4 head `batch_first=True`, `LayerNorm`, `Masked Mean Pooling`, `Linear`), nạp `datasets/product_reviews_vi.csv` (kèm fallback URL GitHub), chia bằng `GroupShuffleSplit` chống leakage và huấn luyện 35 epoch với `AdamW` + gradient clipping `1.0`.

## Đọc kết quả thực tế

Khi chạy `examples/nlp/nlp-10.py`, kết quả xác thực cho thấy:

```text
=== 1. Kiểm chứng mặt nạ BERT (2 chiều) vs GPT (Causal) ===
BERT weights[t=1] (nhìn 2 chiều, che [PAD]): [0.06340000033378601, 0.4683000147342682, 0.4683000147342682, 0.0]
GPT  weights[t=1] (causal, che tương lai)  : [0.11919999867677689, 0.8808000087738037, 0.0, 0.0]
```

- Ở vị trí `t=1`: **BERT** chú ý tới cả quá khứ (`0.0634`), hiện tại (`0.4683`) lẫn tương lai `t=2` (`0.4683`), đồng thời gán đúng `0.0` cho `[PAD]` ở `t=3`. Ngược lại, **GPT** gán `0.0` cho cả tương lai `t=2` lẫn `[PAD]` ở `t=3`.

Trên tập `product_reviews_vi.csv` khi huấn luyện `TransformerSequenceClassifier` từ đầu (`vocab_size = 164` fit trên Train):
- `Loss: 0.7360 -> 0.0010` (mô hình học khớp gần như tuyệt đối 21 câu mẫu trong Train).
- `Test Accuracy = 0.6923 | Test Macro-F1 = 0.4091`.
- `Sample logits[0]=[-2.0364, 2.8772] -> probs=[0.0073, 0.9927] (gold=0)`: mô hình tự tin tới 99.27% vào nhãn sai trên câu chưa thấy ở tập Test!
- Ý nghĩa thực tế: đây là minh chứng rõ ràng nhất cho thấy **không bao giờ nên train Transformer từ đầu trên tập dữ liệu nhỏ**; trên Google Colab/Sản xuất, ta phải tải trọng số đã tiền huấn luyện qua `AutoModelForSequenceClassification.from_pretrained("vinai/phobert-base-v2")` hoặc `"xlm-roberta-base"`.

## AI Coding Practice

Dùng prompt sau để AI viết cấu trúc fine-tune Transformer chuẩn trên PyTorch hoặc HuggingFace:

```text
Viết hai phần code: (1) lớp PyTorch TransformerSequenceClassifier có nn.TransformerEncoder(batch_first=True), truyền đúng src_key_padding_mask=(input_ids == pad_id) và thực hiện Masked Mean Pooling trước lớp Linear phân loại; (2) đoạn snippet chuẩn HuggingFace sử dụng AutoTokenizer và AutoModelForSequenceClassification cho mô hình tiếng Việt (vinai/phobert-base-v2) với DataCollatorWithPadding và chú thích rõ yêu cầu tách từ nối dấu gạch dưới cho PhoBERT.
```

**Checklist kiểm chứng code AI tạo ra trước khi tin tưởng:**
- [ ] `src_key_padding_mask` truyền vào `nn.TransformerEncoder` có đúng chuẩn PyTorch (`True` tại vị trí `[PAD]`) không?
- [ ] Lớp phân loại đầu ra có dùng Masked Mean Pooling (hoặc `[CLS]` sau Encoder) thay vì tính trung bình cộng gộp cả vector `[PAD]` không?
- [ ] Khi dùng snippet `vinai/phobert-base-v2` trong HuggingFace, đã có nhắc bước tách từ nối `_` (như `pyvi`/`underthesea`) cho khớp dữ liệu tiền huấn luyện của PhoBERT chưa?
- [ ] Có tách tập bằng `GroupShuffleSplit` và báo cáo `Macro-F1` thay vì chỉ `Accuracy` không?

<!-- tier:deep -->

## Kiến thức chuyên sâu (Tùy chọn)

### Giải phẫu quy trình Fine-tuning `AutoModelForSequenceClassification` trên Colab

Trong môi trường Colab có GPU và thư viện `transformers`, bạn chỉ cần thay toàn bộ phần khởi tạo ngẫu nhiên bằng checkpoint đã học sẵn ngữ nghĩa tiếng Việt từ hàng chục GB văn bản:

```python
# Chạy trên Google Colab GPU (không chạy offline trong môi trường không cài transformers)
from transformers import AutoTokenizer, AutoModelForSequenceClassification

model_name = "xlm-roberta-base"  # hoặc "vinai/phobert-base-v2" (nếu đã word-segment '_')
# tokenizer = AutoTokenizer.from_pretrained(model_name)
# model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)
# batch = tokenizer(texts, padding=True, truncation=True, max_length=128, return_tensors="pt")
# outputs = model(**batch, labels=labels)
```

Lưu ý ba mẹo tối ưu khi fine-tune PhoBERT/XLM-R: dùng learning rate nhỏ (`2e-5` đến `3e-5`), khởi động ấm (`warmup_ratio=0.1`) để tránh phá vỡ trọng số tiền huấn luyện ở các bước đầu, và kiểm soát `max_length` theo phân vị p95 độ dài token của tập huấn luyện.

## Tài liệu chính thức và tham khảo

- `slp3`: Daniel Jurafsky & James H. Martin, *Speech and Language Processing* (3rd ed.), Chapter 10 & 11: Transformers, Pretrained Language Models (BERT, Masked LM, Causal LM).
- `hf-nlp`: Hugging Face NLP Course, Chapter 3: Fine-tuning a Pretrained Model (`AutoTokenizer`, `AutoModelForSequenceClassification`, `Trainer`).
- `transformers-docs`: Tài liệu chính thức Hugging Face Transformers (`AutoModelForSequenceClassification`, attention masks và model cards tiếng Việt).
