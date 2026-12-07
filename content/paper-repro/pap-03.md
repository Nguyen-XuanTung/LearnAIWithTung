---
id: pap-03
slug: reproducing-papers-with-libraries
course: paper-repro
order: 3
title: Tìm implementation chính thức và tái lập bằng thư viện hiện có
englishTitle: Reproducing Papers with Standard Libraries
difficulty: advanced
estimatedMinutes: 15
prerequisites: [pap-02, dl-15, dl-18]
tags: [reproducibility, implementation, verification, pytorch]
sources: [pytorch-docs, d2l]
libraries: [torch, scikit-learn, numpy]
objectives:
  - Tìm và thẩm định mã nguồn chính thức (GitHub official, Hugging Face, torchvision/timm) thay vì tự viết lại toàn bộ từ số 0.
  - Tái lập mô hình cốt lõi của paper ở quy mô tối giản trên `nn.Module` và kiểm chứng khớp hành vi/xu hướng kết quả.
  - Đóng gói mô hình đã tái lập để áp dụng lên dataset riêng của bản thân.
playground: null
isSupplementary: false
---

<!-- tier:quick -->

## Bài toán thực tế

Sau khi đọc hiểu một bài báo AI và xác nhận ý tưởng đáng áp dụng qua bảng Ablation ở `pap-02`, sai lầm tốn công nhất là lao vào viết lại toàn bộ repo hàng nghìn dòng code từ con số `0` hoặc sao chép một repo GitHub trôi nổi không rõ nguồn gốc, thiếu file phụ thuộc và chứa sẵn rò rỉ dữ liệu trong bước tiền xử lý. Thực tế, phần lớn ý tưởng cốt lõi của paper hiện đại có thể được kiểm chứng trước bằng cách: (1) thẩm định độ tin cậy của **implementation chính thức** (Official GitHub / Hugging Face / `torchvision` / `timm`), và (2) tái lập **đúng khối kiến trúc cốt lõi** ở quy mô tối giản bằng các lớp chuẩn của `PyTorch` (`nn.Module`, `nn.LayerNorm`, `nn.Linear`, `nn.SiLU`) kết hợp tiền xử lý sạch của `scikit-learn`. Bài học này hướng dẫn bộ tiêu chí thẩm định repo chính thức và thực hành tái lập hoàn chỉnh một khối **Residual Gated Network** cho dữ liệu bảng ngay trên CPU.

## Lý thuyết đủ dùng

Quy trình tái lập nghiên cứu thực dụng tuân theo bốn bước kỷ luật:

1. **Thẩm định implementation chính thức trước khi chạy (`Repo Audit Checklist`):**
   - Tìm mã nguồn chính thức qua liên kết trực tiếp trong bài báo, trang tổ chức tác giả, hoặc tích hợp chuẩn trong **Hugging Face `transformers`**, **`torchvision`**, **`timm`**.
   - Kiểm tra 6 tiêu chí tối thiểu: (1) link xác thực từ paper/tổ chức; (2) khai báo rõ `requirements.txt` có pin version; (3) script cố định `seed` tái lập; (4) tách bạch `Train/Val/Test` không rò rỉ scaler/split; (5) có trọng số pretrained hoặc log kết quả đối chiếu; (6) dùng module chuẩn của `PyTorch`/`scikit-learn` thay vì mã C++/CUDA tự chế khó debug.
2. **Tái lập cốt lõi bằng thư viện hiện có (`nn.Module` chuẩn):**
   - Thay vì sao chép nguyên khối hạ tầng phức tạp của tác giả, hãy tách riêng **khối đổi mới cốt lõi** bằng các lớp chuẩn `torch.nn`. Ví dụ với kiến trúc **Pre-LN Residual Gated Block** (cốt lõi trong nhiều mô hình tabular deep learning và Gated MLP hiện đại):

$$
h = \mathrm{LayerNorm}(x), \qquad \mathrm{Out}(x) = x + \mathrm{Dropout}\Big(\mathrm{SiLU}(W_v h + b_v) \odot \sigma(W_g h + b_g)\Big)
$$

   - Toàn bộ khối chỉ tốn khoảng `20` dòng PyTorch sạch sẽ dùng `nn.LayerNorm`, `nn.Linear`, `nn.SiLU`, `torch.sigmoid` và `nn.Dropout`.
3. **Ba kiểm tra bất biến trước khi benchmark (`Shape`, `Gradient`, `Seed`):**
   - **Shape & Param Count:** Xác nhận tensor `(B, D_in)` đi qua mạng trả về đúng `(B, 1)` và đếm chính xác tổng tham số huấn luyện.
   - **Gradient Flow:** Chạy một bước `loss.backward()` giả lập và `assert` chuẩn gradient ở tầng đầu (`stem.weight.grad.norm()`) hữu hạn và lớn hơn `0` (bảo đảm không bị đứt mạch gradient).
   - **Seed Determinism (bắt buộc gọi `.eval()`):** Khi tắt `Dropout` bằng `.eval()` và đặt lại `torch.manual_seed(SEED)`, hai lần khởi tạo và chạy suy luận phải cho độ lệch `max_diff == 0.0`.
4. **Đối chiếu trung thực trên dữ liệu thật của mình:**
   - Gắn `ColumnTransformer` (chỉ fit trên `X_train`) trước mô hình PyTorch và so sánh công bằng với `PlainMLP` và `LogisticRegression` của `scikit-learn` trên cùng tập `Test`.

![Sơ đồ thẩm định Repo chính thức và tái lập lõi Paper bằng PyTorch chuẩn](/diagrams/pap-03.svg)

**Quan sát hình:** Khối 1 trình bày bộ chấm điểm 6/6 tiêu chí cho Official Repo trước khi clone. Khối 2 mô tả kiến trúc `TabularResNetRepro` (`4,865` tham số) tái lập hoàn toàn bằng các lớp `torch.nn` tiêu chuẩn kèm 3 cổng kiểm thử bất biến (`Shape (16, 1)`, `stem_grad_norm = 0.65299`, `seed_max_diff = 0.0` ở chế độ `eval()`). Khối 3 hiển thị kết quả trên `telecom_churn.csv`: bản tái lập `ResidualGated` đạt `Test AUC = 0.8511` (`LogLoss = 0.4132`), vượt cả `PlainMLP` (`0.8212`) lẫn `sklearn LogisticRegression` (`0.8436`).

**Khi nào dùng và giới hạn:**
- **Nên dùng:** Khi muốn kiểm chứng nhanh xem một ý tưởng trong bài báo có thật sự mang lại cải thiện trên bài toán của mình trước khi tích hợp vào codebase lớn.
- **Hạn chế:** Với mô hình nền tảng lớn (LLM, ViT hàng trăm triệu tham số), tuyệt đối không train lại từ đầu mà tải trọng số qua `transformers` / `timm` rồi kiểm thử fine-tuning nhẹ (`LoRA`/Linear Probe). Ngoài ra, kết quả tái lập trên `1` split `80/20` cần được nâng lên `5-fold CV` nếu muốn đưa vào sản xuất.

## Thư viện sử dụng

| Thư viện | Công dụng trong bài toán | API chính | Input / Output | Tham số & lỗi phổ biến | Thay thế khi cần |
| --- | --- | --- | --- | --- | --- |
| `torch` ([tài liệu](https://docs.pytorch.org/docs/stable/nn.html)) | Tái lập khối kiến trúc paper bằng các lớp chuẩn, huấn luyện `AdamW` trên CPU | `nn.Module`, `nn.Linear`, `nn.LayerNorm`, `nn.SiLU`, `nn.Dropout`, `nn.BCEWithLogitsLoss` | Tensor `(B, D)` float32 -> logits `(B, 1)` | Quên gọi `model.eval()` khi kiểm tra seed determinism khiến `Dropout` ngẫu nhiên làm lệch kết quả; truyền `Sigmoid` rồi dùng `BCEWithLogitsLoss` gây mất ổn định | `timm` (CV), Hugging Face `transformers` (NLP/LLM) |
| `scikit-learn` ([tài liệu](https://scikit-learn.org/stable/)) | Tiền xử lý sạch (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`) và cung cấp Baseline | `ColumnTransformer`, `Pipeline`, `LogisticRegression`, `roc_auc_score` | `DataFrame` -> mảng `float32` không `NaN` | Fit `StandardScaler` trên toàn bảng trước khi tách Train/Test gây rò rỉ | Chuẩn hóa thủ công bằng tensor Train |
| `numpy` ([tài liệu](https://numpy.org/doc/stable/)) | Chuyển đổi mảng, kiểm tra hữu hạn gradient và kẹp biên xác suất tính `LogLoss` | `np.isfinite`, `np.clip` | Xác suất PyTorch -> chỉ số đánh giá | Truyền xác suất `0.0` hoặc `1.0` vào `log_loss` | `torch.clamp` |

## Workflow thực tế

1. **Thẩm định Repo chính thức theo 6 tiêu chí (`audit_official_repo`):** Xác nhận nguồn gốc paper, dependencies, seed, chia tập sạch, trọng số có sẵn và mức độ sử dụng thư viện chuẩn.
2. **Tối giản ý tưởng cốt lõi thành `nn.Module` độc lập:** Xây dựng cặp đối chứng `PlainMLP` (baseline mạng thần kinh thô) và `TabularResNetRepro` (`LayerNorm + SiLU Gating + Residual Skip`).
3. **Chạy 3 cổng kiểm thử kỹ thuật (`verify_pytorch_repro_invariants`):** Kiểm tra kích thước tensor đầu ra, kiểm tra `stem.weight.grad.norm() > 0` sau `backward()`, và xác nhận `seed_max_diff < 1e-6` trong chế độ `model.eval()`.
4. **Tiền xử lý chống rò rỉ bằng `scikit-learn` trước khi nạp vào PyTorch:** Fit `ColumnTransformer` chỉ trên `X_train`, chuyển mảng sang `torch.float32` rồi huấn luyện 80 epoch bằng `AdamW` trên CPU.
5. **Đo `Test ROC-AUC` và `Test LogLoss` công bằng với Baseline thư viện chuẩn:** Chỉ giữ mô hình tái lập nếu nó vượt rõ rệt `PlainMLP` (xác nhận xu hướng kiến trúc paper đúng) và cạnh tranh sòng phẳng với `LogisticRegression`.

## Tổng kết nhanh

- Luôn thẩm định mã nguồn chính thức qua 6 tiêu chí (nguồn gốc, pin dependency, seed, split sạch, checkpoint, thư viện chuẩn) trước khi tải về chạy; tránh tự viết lại toàn bộ repo từ con số 0.
- Tái lập **ý tưởng cốt lõi** bằng `torch.nn` chuẩn (`nn.LayerNorm`, `nn.Linear`, `nn.SiLU`, kết nối tắt Residual) để dễ kiểm chứng, ít lỗi và tương thích lâu dài.
- Trước khi benchmark, bắt buộc chạy 3 cổng kiểm tra: **Output Shape**, **Gradient Flow** (`grad.norm() > 0`) và **Seed Determinism** (phải gọi `model.eval()` để tắt `Dropout`).
- Kết nối tiền xử lý sạch từ `scikit-learn` (fit `ColumnTransformer` trên Train) vào `PyTorch` trên `telecom_churn.csv` giúp khối `ResidualGated` với `4,865` tham số tái lập xu hướng vượt trội `PlainMLP`: đạt `0.8511` so với `0.8212` AUC.

<!-- tier:practice -->

## Giải thích code mẫu theo khối

Code hoàn chỉnh tại `examples/paper-repro/pap-03.py` thực hiện quy trình thẩm định và tái lập hoàn toàn trên CPU trong chưa đầy `2` giây:

1. **Khối chấm điểm Repo (`audit_official_repo`):** Nhận từ điển `6` cờ kiểm tra của một repository, chấm điểm tổng và phân loại `READY_TO_REPRODUCE` (`>= 5/6`), `PARTIAL_NEEDS_AUDIT` (`3-4/6`) hay `HIGH_RISK_AVOID` (`< 3/6`).
2. **Khối tái lập kiến trúc PyTorch (`PlainMLP`, `ResidualGatedBlock`, `TabularResNetRepro`):** `PlainMLP` gồm `Linear -> ReLU -> Linear -> ReLU -> Linear` làm mốc sàn; `TabularResNetRepro` bọc `2` khối `ResidualGatedBlock` (`LayerNorm -> SiLU(fc_value) * sigmoid(fc_gate) -> Dropout -> skip x + ...`) và tầng `head` dự đoán logit.
3. **Khối kiểm chứng bất biến (`verify_pytorch_repro_invariants`):** Tạo batch giả lập cố định `(16, 12)`, chạy `forward` kiểm tra shape `(16, 1)`, chạy `BCEWithLogitsLoss().backward()` kiểm tra `stem.weight.grad.norm()`, rồi đặt `model.eval()` và kiểm chứng hai lần khởi tạo cùng `torch.manual_seed(42)` cho đầu ra giống hệt nhau (`max_diff = 0.0`).
4. **Khối tích hợp tiền xử lý và benchmark (`train_pytorch_classifier`, `run_reproduction_benchmark`):** Tách `telecom_churn.csv` `80/20` phân tầng, fit `ColumnTransformer` chỉ trên `X_tr`, huấn luyện cả `PlainMLP` và `TabularResNetRepro` `80` epoch với `AdamW(lr=2e-3, weight_decay=1e-2)` và đối chiếu với `sklearn_LogisticRegression`.

## Đọc kết quả thực tế

Khi chạy `examples/paper-repro/pap-03.py`, kết quả thực nghiệm khẳng định từng bước kiểm chứng:

1. **Thẩm định Repo (`audit_official_repo`):**
   - `Official Repo` đạt `6/6` -> `READY_TO_REPRODUCE` (`missing: []`).
   - `Risky Repo` (thiếu link chính thức, không pin package, không seed, không weights, viết thuần ngoài chuẩn) chỉ đạt `1/6` -> `HIGH_RISK_AVOID`.
2. **Cổng kiểm tra kỹ thuật PyTorch (`verify_pytorch_repro_invariants`):**
   - `output_shape: (16, 1)`, `trainable_params: 4865`, `stem_grad_norm: 0.65299` (gradient truyền thông suốt tới tầng đầu, hữu hạn), và **`seed_max_diff: 0.0`** (tái lập bit-cho-bit ở chế độ `eval()`).
   - **Bài học debug thực tế:** Nếu quên gọi `.eval()` khi đo `seed_max_diff`, lớp `nn.Dropout(0.1)` sẽ gây ra sai lệch khoảng `0.175` giữa hai lần gọi `forward`, dễ bị nhầm là lỗi không tái lập được seed!
3. **Đối chiếu tái lập trên `datasets/telecom_churn.csv` (160 mẫu Test):**
   - `PyTorch_PlainMLP`: `Test AUC = 0.8212`, `Test LogLoss = 0.4432`.
   - `sklearn_LogisticRegression`: `Test AUC = 0.8436`, `Test LogLoss = 0.4170`.
   - `PyTorch_ResidualGatedRepro`: **`Test AUC = 0.8511`**, **`Test LogLoss = 0.4132`**.
   - Bản tái lập `ResidualGated` nâng cấp `+0.0299` AUC so với `PlainMLP` và vượt nhẹ cả `LogisticRegression` (`+0.0075`), chứng minh thành công cơ chế `LayerNorm + Gated Residual` có ích cho dữ liệu bảng ngay cả với chỉ `4,865` tham số trên CPU.

## AI Coding Practice

Khi nhờ AI tái lập một khối kiến trúc từ paper bằng PyTorch cho dữ liệu bảng hoặc chuỗi của bạn, hãy yêu cầu rõ kiểm tra shape, gradient và seed determinism:

```text
Tôi muốn tái lập khối Pre-LN Residual Gated Block (h = LayerNorm(x), out = x + Dropout(SiLU(W_v h) * sigmoid(W_g h))) bằng PyTorch chuẩn và thử nghiệm trên datasets/telecom_churn.csv.
Hãy viết script Python:
1. Xây dựng class ResidualGatedBlock(nn.Module) và TabularResNetRepro(nn.Module), cùng đối chứng PlainMLP(nn.Module).
2. Viết hàm kiểm tra 3 bất biến trước khi train: output shape (16, 1), stem.weight.grad.norm() > 0 sau backward, và max_diff < 1e-6 khi reset torch.manual_seed(42) ở chế độ model.eval().
3. Fit ColumnTransformer (SimpleImputer + StandardScaler + OneHotEncoder) CHỈ trên X_train (80/20 stratify=y), train PlainMLP và TabularResNetRepro 80 epoch bằng AdamW + BCEWithLogitsLoss trên CPU, so sánh Test ROC-AUC và Test LogLoss với LogisticRegression.
```

**Checklist kiểm chứng code AI tạo ra:**
- [ ] `ColumnTransformer` có được `.fit_transform()` chỉ trên `X_train` và `.transform()` trên `X_test` thay vì chuẩn hóa cả bảng trước khi chia không?
- [ ] Code có dùng `BCEWithLogitsLoss()` trực tiếp trên `logits` thô (không kẹp `torch.sigmoid` ở cuối hàm `forward`) để đảm bảo ổn định số học không?
- [ ] Kiểm tra tái lập seed có bật `model.eval()` và `with torch.no_grad():` để tắt `Dropout` không?
- [ ] Khi đóng gói lại sau train, code có dùng `model.eval()` trước khi xuất xác suất bằng `torch.sigmoid(...)` không?

<!-- tier:deep -->

## Kiến thức chuyên sâu (Tùy chọn)

Tại sao đặt `LayerNorm` **trước** phép chiếu tuyến tính (**Pre-LN**: $x + F(\mathrm{LN}(x))$) lại giúp mạng sâu ổn định hơn so với **Post-LN** ($\mathrm{LN}(x + F(x))$) trong cả bài báo Transformer gốc lẫn kiến trúc dữ liệu bảng hiện đại? Xét đạo hàm lan truyền ngược qua một chuỗi $L$ khối Pre-LN:

$$
x_L = x_0 + \sum_{l=0}^{L-1} F_l\big(\mathrm{LN}(x_l)\big) \implies \frac{\partial \mathcal{L}}{\partial x_0} = \frac{\partial \mathcal{L}}{\partial x_L} \left( I + \sum_{l=0}^{L-1} \frac{\partial F_l(\mathrm{LN}(x_l))}{\partial x_0} \right)
$$

Nhờ đường truyền thẳng đồng nhất (identity skip pathway) không bị `LayerNorm` chặn ngang ở trục chính, thành phần $I$ luôn giữ cho gradient $\frac{\partial \mathcal{L}}{\partial x_0}$ chảy thẳng về lớp đầu mà không bị suy giảm hay bùng nổ ngay từ bước khởi tạo đầu tiên (đây là lý do `stem_grad_norm = 0.65299` ổn định ngay cả khi chưa qua warmup phức tạp). Ngược lại, trong Post-LN, mỗi khối đều đi qua phép chia chuẩn hóa làm thu nhỏ hoặc nhiễu gradient ở trục chính, khiến quá trình huấn luyện rất nhạy cảm với `learning_rate` và thường bắt buộc có learning rate warmup.

## Tài liệu chính thức và tham khảo

- PyTorch Developers (`pytorch-docs`), *PyTorch `torch.nn` API (`LayerNorm`, `Linear`, `SiLU`, `BCEWithLogitsLoss`)* và *Reproducibility Notes (`torch.manual_seed`, `model.eval()`)*.
- Aston Zhang et al. (`d2l`), *Dive into Deep Learning*, Chương 8 & Chương 11 (*Residual Networks & Modern Architectures*).
