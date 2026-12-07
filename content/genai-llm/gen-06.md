---
id: gen-06
slug: finetuning-llm-lora-peft
course: genai-llm
order: 6
title: Fine-tuning LLM, LoRA và PEFT thực hành nhẹ
englishTitle: LLM Fine-Tuning, LoRA & PEFT
difficulty: advanced
estimatedMinutes: 15
prerequisites:
  - dl-19
  - nlp-10
  - gen-01
tags:
  - fine-tuning
  - lora
  - peft
  - qlora
sources:
  - peft-docs
  - hf-nlp
  - pytorch-docs
libraries:
  - torch
objectives:
  - Phân tích ma trận quyết định giữa Prompting, RAG và Fine-tuning dựa trên bài toán kiến thức động vs phong cách và định dạng.
  - Hiểu bản chất toán học phân rã hạng thấp Delta W = (alpha / r) * B @ A của LoRA, cách khởi tạo B = 0 và gộp trọng số khi suy luận.
  - Triển khai LoRALinear trong PyTorch giúp giảm trên 95% tham số huấn luyện mà vẫn đạt chất lượng tương đương Full Fine-tuning.
playground: null
isSupplementary: false
---

<!-- tier:quick -->

## Bài toán thực tế

Giả sử bạn cần mô hình hiểu cấu trúc phản hồi tiếng Việt đặc thù ngành thương mại điện tử trên `datasets/product_reviews_vi.csv`, hoặc xuất ra văn phong chuẩn xác của doanh nghiệp mà Prompt Engineering vẫn chưa ổn định. Nếu bạn cập nhật toàn bộ trọng số (Full Fine-tuning) một mô hình LLM 7 tỷ tham số (7B) ở độ chính xác FP16 với bộ tối ưu AdamW, chỉ riêng lưu trọng số, gradient và trạng thái optimizer đã tiêu tốn xấp xỉ **112 GB VRAM**, vượt xa GPU Colab T4 16 GB.

Câu hỏi thực chiến gồm hai phần: (1) Khi nào thực sự cần Fine-tuning thay vì RAG hay Prompting? (2) Làm sao huấn luyện mô hình lớn trên phần cứng hạn chế bằng **LoRA (Low-Rank Adaptation)** và **PEFT (Parameter-Efficient Fine-Tuning)**?

## Lý thuyết đủ dùng

![Kiến trúc LoRA W_0 + (alpha/r) * B @ A và so sánh VRAM với Full Fine-tuning](/diagrams/gen-06.svg)

**Quan sát hình:** Nhánh trái là ma trận trọng số gốc $W_0 \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ được **đóng băng hoàn toàn** (`requires_grad = False`). Nhánh phải là hai ma trận nhỏ hạng thấp $A \in \mathbb{R}^{r \times d_{\text{in}}}$ và $B \in \mathbb{R}^{d_{\text{out}} \times r}$ với $r \ll \min(d_{\text{in}}, d_{\text{out}})$. Khi suy luận trong sản xuất, $B A$ có thể gộp trực tiếp vào $W_0$ để loại bỏ hoàn toàn độ trễ phụ trội.

Công thức cốt lõi của lớp **LoRA Linear**:

$$
h = W_0 x + \frac{\alpha}{r} B A x
$$

Ba điểm thiết kế tinh tế quyết định thành công của LoRA:
1. **Khởi tạo không làm hỏng mô hình gốc**: $A$ khởi tạo phân phối chuẩn (hoặc Kaiming), còn **$B$ bắt buộc khởi tạo bằng $0$**. Nhờ vậy tại bước 0, $\Delta W = B A = 0$, đầu ra ban đầu khớp tuyệt đối mô hình tiền huấn luyện gốc.
2. **Giảm mạnh số tham số huấn luyện**: thay vì cập nhật $d_{\text{out}} \times d_{\text{in}}$ trọng số, LoRA chỉ huấn luyện $r(d_{\text{in}} + d_{\text{out}})$ tham số. Ví dụ với lớp $4096 \times 4096$ và $r = 8$, số tham số cần cập nhật giảm hơn 250 lần!
3. **Suy luận không độ trễ bằng `merge_weights()`**: sau khi huấn luyện xong, ta tính một lần $W_{\text{merged}} = W_0 + \frac{\alpha}{r} B A$. Lúc phục vụ người dùng, chỉ còn đúng một phép nhân ma trận như mô hình gốc.

**Khi nào nên dùng và không nên dùng (Prompting vs RAG vs Fine-tuning):**

| Phương pháp | Nên dùng khi | Không nên dùng khi |
| --- | --- | --- |
| Prompt Engineering + Few-shot | Muốn thử nghiệm nhanh trong vài giờ, tác vụ tổng quát, chưa có dữ liệu gắn nhãn lớn | Cần định dạng phức tạp ổn định với chi phí prompt ngắn hoặc độ chính xác cao ở miền hẹp |
| RAG | Cần tra cứu **kiến thức mới thay đổi hàng ngày** (giá bán, tồn kho, chính sách) và bắt buộc trích nguồn chống bịa đặt | Dùng RAG để ép giọng văn hay học cú pháp ngôn ngữ mới |
| LoRA / QLoRA Fine-tuning | Cần dạy mô hình **phong cách, định dạng chuyên biệt, khả năng xử lý ngôn ngữ/thuật ngữ hẹp**, hoặc nén năng lực mô hình lớn xuống mô hình nhỏ chạy rẻ hơn | Muốn "nhồi" tri thức thời gian thực hay dữ liệu thay đổi liên tục (vẫn phải kết hợp RAG!) |

## Thư viện sử dụng

| Thư viện | Công dụng trong bài toán | API chính | Input / Output | Tham số & lỗi phổ biến | Thay thế khi cần |
| --- | --- | --- | --- | --- | --- |
| `torch` | Tự cài đặt lớp `LoRALinear`, đóng băng $W_0$ và kiểm chứng phép gộp trọng số | `nn.Module`, `nn.Linear`, `F.linear`, `requires_grad` | Input: tensor `x`; Output: `h = W_0 x + (alpha/r) B A x` | Quên `requires_grad_(False)` cho $W_0$ hoặc quên khởi tạo $B = 0$ ở bước đầu | Viết trực tiếp cho mọi lớp `Conv1d`/`Embedding` |
| HuggingFace `peft` (Sản xuất / Colab) | Tự động gắn Adapter LoRA vào các mô hình Transformer (`q_proj`, `v_proj`, v.v.) | `LoraConfig`, `get_peft_model()`, `merge_and_unload()` | Input: pretrained model; Output: `PeftModel` chỉ train adapter | Chọn sai `target_modules` theo từng họ kiến trúc (ví dụ Llama là `q_proj, v_proj`, còn BERT/PhoBERT khác tên) | `trl` `SFTTrainer`, `Unsloth` |
| `bitsandbytes` + `transformers` (Sản xuất QLoRA) | Nén trọng số đóng băng $W_0$ xuống 4-bit NF4 để train mô hình 7B trên GPU 16 GB | `BitsAndBytesConfig(load_in_4bit=True)` | Input: checkpoint HuggingFace; Output: model lượng tử hóa 4-bit + adapter FP16/BF16 | Không cài tương thích phiên bản CUDA trên máy local (khuyên chạy trên Colab GPU T4) | Dịch vụ Fine-tuning quản lý sẵn hoặc `llama.cpp` |
| `scikit-learn` (`TfidfVectorizer`, `GroupShuffleSplit`) | Tách tập train/test không trùng lặp văn bản và rút trích đặc trưng baseline nhẹ chạy CPU | `GroupShuffleSplit`, `TfidfVectorizer(analyzer="char_wb")` | Input: `product_reviews_vi.csv`; Output: ma trận đặc trưng `(N, D)` không leakage | Chia ngẫu nhiên làm câu trùng rò rỉ giữa Train và Test | Chia theo thời gian hoặc mã người dùng |

## Workflow thực tế

1. **Chẩn đoán trước khi Fine-tune**: xác định rõ đây là bài toán **tri thức động** (dùng RAG) hay **hành vi / cấu trúc / miền ngôn ngữ** (dùng Fine-tuning). Kiểm chứng bằng Prompt Engineering và TF-IDF/LinearSVC trước làm mốc so sánh.
2. **Làm sạch và chống rò rỉ dữ liệu**: loại bỏ mẫu trùng lặp (như dùng `GroupShuffleSplit` trên `product_reviews_vi.csv`), kiểm tra cân bằng nhãn và chuẩn bị tối thiểu vài trăm đến vài nghìn cặp chuẩn.
3. **Đóng băng $W_0$ và gắn LoRA**: chọn hạng $r$ nhỏ (`4`, `8`, hoặc `16`), `lora_alpha = 2 * r`, đóng băng toàn bộ trọng số gốc, chỉ mở `requires_grad` cho ma trận $A, B$ và lớp đầu ra phân loại.
4. **Huấn luyện và theo dõi**: thường dùng learning rate cho LoRA cao hơn Full Fine-tuning nhẹ (ví dụ `1e-4` đến `3e-4` trên Transformer), theo dõi lỗi và Macro-F1 trên tập Validation tách biệt.
5. **Gộp trọng số và triển khai**: chạy `merge_weights()` (hoặc `model.merge_and_unload()` trong `peft`) để xuất mô hình hợp nhất không độ trễ phụ trội, hoặc giữ nguyên một mô hình nền dùng chung nhiều file adapter nhẹ vài MB theo từng khách hàng.

## Tổng kết nhanh

- Fine-tuning dạy mô hình **cách thực hiện và định dạng**, còn RAG cung cấp **kiến thức mới và trích dẫn**.
- LoRA đóng băng ma trận gốc $W_0$ và chỉ huấn luyện tích hai ma trận hạng thấp $\Delta W = \frac{\alpha}{r} B A$, cắt giảm trên 95% tham số cần học.
- Khởi tạo $B = 0$ đảm bảo bước 0 cho đầu ra giống hệt mô hình gốc trước khi học dữ liệu mới.
- Sau khi huấn luyện, `merge_weights()` cộng $\frac{\alpha}{r} B A$ trực tiếp vào $W_0$ giúp giữ nguyên tốc độ suy luận ban đầu.
- QLoRA (4-bit NF4 + LoRA) hạ mức VRAM của mô hình 7B từ ~112 GB (Full FT FP16+AdamW) xuống còn khoảng ~6 GB, vừa vặn GPU Colab T4 16 GB.

<!-- tier:practice -->

## Giải thích code mẫu theo khối

File [gen-06.py](file:///examples/genai-llm/gen-06.py) cài đặt hoàn chỉnh kiến trúc LoRA bằng PyTorch thuần và đối chiếu trực tiếp với Full Fine-tuning trên dữ liệu `datasets/product_reviews_vi.csv`:

- **Khối `lora_layer`**: tự viết lớp `LoRALinear(nn.Module)` có `base_linear` đóng băng (`requires_grad = False`), cặp ma trận hạng thấp `lora_A` (khởi tạo chuẩn) và `lora_B` (khởi tạo toàn số `0`), cùng hệ số tỷ lệ `alpha / r`. Cài đặt đầy đủ phương thức `merge_weights()` trả về lớp `nn.Linear` đã hợp nhất để kiểm chứng độ khớp số học.
- **Khối `lora_backbone`**: xây dựng `MiniLLMClassifier` gồm tầng chiếu đầu vào `proj_in` (`256 -> 128`), khối FFN có kết nối phần dư `ffn_up` / `ffn_down` và đầu phân loại `head` (`128 -> 2`), cùng hai hàm `attach_lora_adapters` (đóng băng toàn bộ backbone rồi gắn `LoRALinear`) và `count_parameters` đếm chính xác số lượng và tỷ lệ phần trăm tham số bị đóng băng.
- **Khối `lora_train_eval`**: tải `product_reviews_vi.csv` (có fallback URL GitHub cho Colab), chia bằng `GroupShuffleSplit` để chống rò rỉ 28 câu mẫu lặp, trích xuất đặc trưng `char_wb` 3-4 gram rồi huấn luyện song song mô hình Full Fine-tuning và mô hình LoRA ($r = 2, \alpha = 4$) trên cùng một điểm khởi tạo.

## Đọc kết quả thực tế

Khi chạy `examples/genai-llm/gen-06.py`, hệ thống in ra các số liệu kiểm chứng sau:

```text
=== 1. Chuẩn bị dữ liệu product_reviews_vi.csv (GroupShuffleSplit chống leakage) ===
Train: 235 dòng (21 câu) | Test: 65 dòng (7 câu)

=== 2. So sánh Full Fine-tuning vs LoRA (r=2, alpha=4) ===
Kiểm chứng bước 0 (B=0) max_diff = 0.00000000
Kiểm chứng gộp trọng số merge_weights() max_diff = 0.00003052
Full FT: trainable=66,178/66,178 (frozen 0.00%) | Test Acc=0.7692, Macro-F1=0.7636
LoRA r=2: trainable=2,052/68,230 (frozen 96.99%) | Test Acc=0.7692, Macro-F1=0.7636
```

Những điểm cần chú ý khi đọc kết quả:
- Tại bước 0 trước khi cập nhật gradient, sai khác giữa nhánh có LoRA và mô hình gốc là `max_diff = 0.00000000`, chứng minh phép khởi tạo $B = 0$ hoạt động chuẩn xác.
- Sau khi gộp trọng số qua `merge_weights()`, sai khác giữa tính hai nhánh tách rời và một lớp tuyến tính gộp chỉ ở mức sai số dấu phẩy động `float32` rất nhỏ (`0.00003052`).
- Nhờ dùng LoRA hạng thấp $r = 2$, số tham số phải học giảm từ `66,178` xuống chỉ còn `2,052` (tương đương **đóng băng 96.99% tham số**), nhưng vẫn đạt đúng cùng mức chất lượng trên tập Group Test: `Test Acc = 0.7692`, `Macro-F1 = 0.7636`.

Ước lượng mức tiêu thụ bộ nhớ VRAM cho mô hình 7B tham số minh họa vì sao PEFT trở thành tiêu chuẩn công nghiệp:
- Full Fine-tuning (FP16 + AdamW): `~112 GB VRAM` (trọng số + gradient + optimizer states).
- LoRA FP16 ($r=8$, ~0.6% tham số): `~16 GB VRAM`.
- QLoRA 4-bit NF4 + LoRA: `~6 GB VRAM` (chạy vừa GPU Colab T4 16GB).

## AI Coding Practice

Khi muốn AI viết code PyTorch hoặc cấu hình `peft` cho bài toán tinh chỉnh nhẹ, hãy dùng prompt sau:

```text
Viết lớp PyTorch LoRALinear bọc quanh nn.Linear, đóng băng toàn bộ trọng số gốc W_0, khởi tạo ma trận A theo phân phối chuẩn nhỏ và ma trận B bằng 0, áp dụng hệ số tỷ lệ alpha / r, và cài đặt phương thức merge_weights() trả về một nn.Linear đã hợp nhất trọng số. Viết thêm đoạn code minh họa cấu hình LoraConfig chuẩn của thư viện peft (r=8, lora_alpha=16) cùng kiểm thử tự động chứng minh sai khác bước 0 bằng 0 và số tham số đóng băng trên 95%.
```

**Checklist kiểm chứng code AI tạo ra trước khi tin tưởng:**
- [ ] Trọng số gốc $W_0$ và bias gốc của nó đã bị tắt `requires_grad = False` chưa?
- [ ] Ma trận $B$ có chắc chắn được khởi tạo toàn số `0` (`nn.init.zeros_`) để bước 0 không làm biến dạng mô hình nền không?
- [ ] Khi gộp trọng số `merge_weights()`, code có nhớ nhân đúng hệ số $\frac{\alpha}{r}$ vào tích $B A$ và xử lý chuyển vị chiều ma trận giữa `nn.Linear` (`(out, in)`) với phép tính của bạn không?
- [ ] Nếu dùng `peft` trên HuggingFace cho Colab, `target_modules` đã khớp với tên lớp Linear trong kiến trúc mô hình cụ thể (ví dụ `q_proj`, `v_proj` cho Qwen/Llama hay `query`, `value` cho PhoBERT) chưa?

<!-- tier:deep -->

## Kiến thức chuyên sâu (Tùy chọn)

### Giải mã con số ~112 GB VRAM khi Full Fine-tuning mô hình 7B

Tại sao mô hình 7 tỷ tham số (7B) lưu trên đĩa ở FP16 chỉ nặng khoảng $7 \times 2 = 14\text{ GB}$, nhưng khi Full Fine-tuning bằng AdamW lại vọt lên hơn 112 GB VRAM?
1. **Trọng số mô hình (FP16/BF16)**: $7\text{B} \times 2\text{ bytes} = 14\text{ GB}$.
2. **Gradient cho mọi tham số (FP16/BF16)**: $7\text{B} \times 2\text{ bytes} = 14\text{ GB}$.
3. **Trạng thái bộ tối ưu AdamW (Mixed Precision FP32)**: AdamW cần bản sao Master Weights (FP32: $4\text{B} \times 7\text{B} = 28\text{ GB}$), moment bậc 1 `m` (FP32: $28\text{ GB}$) và moment bậc 2 `v` (FP32: $28\text{ GB}$), cộng lại đã là $84\text{ GB}$.
Tổng 3 thành phần trên là $14 + 14 + 84 = 112\text{ GB}$ (chưa tính Activation Memory theo batch size và độ dài chuỗi). Với LoRA, chỉ ~0.5%-3% tham số có gradient và trạng thái AdamW, giúp cắt gần như toàn bộ phần 112 GB bộ nhớ trạng thái tối ưu hóa.

### Tích hợp trực tiếp với Hugging Face `peft` trên Colab GPU

Trong môi trường Google Colab có GPU T4, phần logic `LoRALinear` bạn vừa tự viết trong `gen-06.py` được thư viện `peft` tự động hóa gọn nhẹ:

```python
# Minh họa API peft trên Colab GPU (không chạy mặc định trong CI CPU)
from peft import LoraConfig, get_peft_model

config = LoraConfig(
    r=8,
    lora_alpha=16,
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)
# peft_model = get_peft_model(base_model, config)
# peft_model.print_trainable_parameters()
# merged_model = peft_model.merge_and_unload()
```

## Tài liệu chính thức và tham khảo

- `peft-docs`: Tài liệu chính thức Hugging Face PEFT (`huggingface.co/docs/peft`), hướng dẫn `LoraConfig`, `get_peft_model`, QLoRA và `merge_and_unload`.
- `hf-nlp`: Hugging Face NLP Course, phần Fine-tuning pretrained models và chuyển giao tri thức cho tác vụ hạ nguồn.
- `pytorch-docs`: Tài liệu PyTorch về `nn.Linear`, `requires_grad`, cơ chế Autograd và quản lý bộ nhớ Tensor.
