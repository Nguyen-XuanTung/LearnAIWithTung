---
id: gen-06
title: Fine-tuning LLM, LoRA và PEFT thực hành nhẹ
format: lecture
---

## Chỉ học phần thay đổi

Tinh chỉnh (fine-tuning) là học tiếp một mô hình đã huấn luyện sẵn trên dữ liệu của nhiệm vụ mới. Tinh chỉnh toàn bộ cập nhật mọi trọng số. LoRA (Low-Rank Adaptation) giữ nguyên ma trận gốc $W_0$ và chỉ học phần thay đổi dưới dạng tích của hai ma trận nhỏ.

Ví dụ của bài dùng một lớp 64 x 64 làm "lớp đã huấn luyện". Nhiệm vụ mới cần $W_0 + \Delta W$, với $\Delta W$ tự tạo có hạng 4 hoặc hạng đầy đủ 64:

```figure
/images/fig/gen/gen-lora-rank.png | MSE trên tập kiểm tra của LoRA ở các hạng r, khi phần thay đổi cần học có hạng 4 hoặc hạng 64
caption: Khi phần thay đổi có hạng 4, LoRA r = 4 với 512 tham số đạt mức của tinh chỉnh toàn bộ 4096 tham số. Khi nó có hạng 64, r = 16 vẫn còn xa. Số liệu tính từ ví dụ của bài.
```

```output
LoRA r         1     2     4     8    16
ΔW hạng 4  0.390 0.229 0.003 0.003 0.003
ΔW hạng 64 0.565 0.517 0.431 0.299 0.145
tinh chỉnh toàn bộ: 0.003 và 0.003
mức nhiễu: 0.0025
```

## Đọc hình

Với phần thay đổi hạng 4, từ $r = 4$ trở đi MSE chạm mức nhiễu của dữ liệu (0,0025): LoRA học đủ phần cần học. Với $r = 1$ hay 2, nó chỉ học được một phần.

Với phần thay đổi hạng 64, hạng 16 vẫn còn MSE 0,145, trong khi tinh chỉnh toàn bộ đạt 0,003. LoRA đặt cược rằng phần thay đổi khi tinh chỉnh có hạng thấp. Bài báo LoRA nêu đây là giả thuyết và kiểm trên các mô hình ngôn ngữ của họ; trên mô hình và dữ liệu của mình, phải đo.

## Công thức

$$
h = W_0 x + \frac{\alpha}{r} B A x
$$

$$
A \in \mathbb{R}^{r \times d_{in}}, \qquad B \in \mathbb{R}^{d_{out} \times r}
$$

$W_0$ đóng băng. Chỉ $A$ và $B$ được học, tổng cộng $r(d_{in} + d_{out})$ tham số thay vì $d_{in} \cdot d_{out}$. Hệ số $\alpha/r$ chỉnh độ lớn của phần thêm; ví dụ đặt $\alpha = r$ nên hệ số bằng 1.

Tính tay cho một ma trận 4096 x 4096 với $r = 8$: tinh chỉnh toàn bộ học $4096^2 = 16.777.216$ tham số. LoRA học $8 \cdot (4096 + 4096) = 65.536$ tham số, ít hơn 256 lần.

## B bằng 0, rồi gộp lại

$A$ khởi tạo ngẫu nhiên nhỏ, $B$ khởi tạo bằng 0. Vì vậy trước khi học, $BA = 0$ và lớp cho đúng đầu ra của mô hình gốc. Học xong, cộng $\frac{\alpha}{r} BA$ vào $W_0$ một lần thì lúc chạy chỉ còn một phép nhân ma trận như cũ:

```output
trước khi học, đầu ra giống hệt W0 x: True
sau khi gộp, sai khác dưới 1e-5: True
```

Sai khác sau khi gộp không bằng 0 tuyệt đối, cỡ một phần triệu so với đầu ra cỡ 6, vì số thực float32 được làm tròn theo thứ tự phép tính khác.

## Bộ nhớ khi tinh chỉnh mô hình 7 tỷ tham số

Tinh chỉnh toàn bộ với Adam ở độ chính xác hỗn hợp giữ 16 byte trạng thái cho mỗi tham số: 2 byte trọng số fp16, 2 byte gradient, 4 byte bản sao fp32 và 8 byte cho hai trạng thái của Adam. Với LoRA, $W_0$ chỉ cần lưu để tính, không cần gradient hay trạng thái Adam.

Giả định mô hình có 32 lớp, chiều 4096, gắn LoRA $r = 8$ vào hai ma trận mỗi lớp:

```output
tham số adapter: 4194304
tinh chỉnh toàn bộ: 112.0 GB
LoRA, W0 fp16: 14.1 GB
LoRA, W0 4 bit: 3.6 GB
chưa tính activation và hằng số lượng tử hóa
```

Đây là phép nhân theo giả định, không phải số đo trên GPU. Activation tăng theo độ dài chuỗi và kích thước batch, có thể lớn hơn cả phần trên. Lưu $W_0$ ở 4 bit rồi học LoRA trên đó là ý tưởng của QLoRA.

## Khi nào dùng

- Thông tin thay đổi thường xuyên như giá, tồn kho, chính sách: dùng [RAG](/#/lesson/app-08), không tinh chỉnh.
- Cần một định dạng hay giọng văn ổn định mà prompt chưa giữ được: thử LoRA, đo trên tập kiểm tra riêng, so với prompt tốt nhất đang có.
- Chọn $r$ bằng cách đo vài giá trị như hình trên; hạng quá nhỏ học thiếu, hạng lớn tốn thêm tham số mà không hơn.

## Tự kiểm tra

**1.** Một ma trận $d_{in} = 1024$, $d_{out} = 4096$ gắn LoRA $r = 16$. LoRA học bao nhiêu tham số, bằng bao nhiêu phần trăm của ma trận?

> [!solution] Lời giải
> $16 \cdot (1024 + 4096) = 81.920$ tham số. Ma trận có $1024 \cdot 4096 = 4.194.304$ tham số, nên LoRA học khoảng 1,95%.

**2.** Nhìn hình: vì sao với phần thay đổi hạng 64, tăng $r$ từ 8 lên 16 vẫn giảm được MSE, còn với hạng 4 thì không?

> [!solution] Lời giải
> Với hạng 4, từ $r = 4$ LoRA đã biểu diễn được toàn bộ $\Delta W$, phần còn lại là nhiễu không học được. Với hạng 64, mỗi hạng thêm vào biểu diễn thêm được một phần của $\Delta W$, nên MSE còn giảm khi tăng $r$; về lý thuyết chỉ hết giảm khi $r$ đạt 64.

**3.** Nếu khởi tạo cả $A$ và $B$ bằng 0 thì sao?

> [!solution] Lời giải
> Gradient theo $B$ tỉ lệ với $Ax = 0$, gradient theo $A$ tỉ lệ với $B = 0$. Cả hai bằng 0 nên không tham số nào thay đổi và LoRA không học được gì. Vì vậy chỉ $B$ bằng 0, còn $A$ ngẫu nhiên.

## Thực hành với code

Ví dụ: `examples/genai-llm/gen-06.py`. Không có LLM thật; lớp 64 x 64 và phần thay đổi đều tự tạo với seed cố định.

```snippet
lora_layer
```

```snippet
adaptation_task
```

```snippet
memory_estimate
```

```snippet
main_run
```

> [!deep] Đào sâu: LoRA trên mô hình thật bằng thư viện PEFT
> Thư viện PEFT của Hugging Face gắn LoRA vào các lớp có tên chỉ định. Đoạn sau chưa được chạy trong bài; tên lớp như `q_proj`, `v_proj` khác nhau giữa các họ mô hình, nên phải xem tên lớp của mô hình mình dùng.
>
> ```text
> config = LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"])
> model = get_peft_model(base_model, config)
> model.print_trainable_parameters()
> merged = model.merge_and_unload()
> ```

> [!deep] Đào sâu: QLoRA
> QLoRA lưu mô hình gốc ở dạng 4 bit NF4 và học LoRA ở độ chính xác cao hơn. Theo bài báo, cách này đủ để tinh chỉnh mô hình 65 tỷ tham số trên một GPU 48 GB. Lượng tử hóa làm sai lệch trọng số gốc một chút, nên chất lượng cần đo lại sau khi tinh chỉnh.

> [!sources]
> - Edward J. Hu và cộng sự, LoRA: Low-Rank Adaptation of Large Language Models, ICLR 2022.
> - Tim Dettmers và cộng sự, QLoRA: Efficient Finetuning of Quantized LLMs, NeurIPS 2023.
> - Samyam Rajbhandari và cộng sự, ZeRO: Memory Optimizations Toward Training Trillion Parameter Models, SC 2020: 16 byte trạng thái mỗi tham số khi huấn luyện Adam độ chính xác hỗn hợp.
> - Hugging Face PEFT Documentation: `LoraConfig`, `get_peft_model`, `merge_and_unload`.
