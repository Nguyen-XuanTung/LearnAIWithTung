"""GEN-06: LoRA, tinh chỉnh bằng hai ma trận hạng thấp, và bộ nhớ khi tinh chỉnh.

Không có LLM thật. Một lớp tuyến tính 64 x 64 đóng vai lớp đã huấn luyện sẵn (W0), và nhiệm vụ mới cần
W0 + ΔW với ΔW tự tạo có hạng biết trước. So LoRA với các hạng r khác nhau và với tinh chỉnh toàn bộ.
Phần bộ nhớ là phép tính theo giả định ghi rõ, không phải số đo trên GPU.
"""

from __future__ import annotations

import torch
import torch.nn as nn

SEED = 0
D = 64
N = 512
NOISE = 0.05
STEPS = 1500
LR = 0.01


# === SNIPPET: lora_layer | Lớp LoRALinear: W0 đóng băng cộng (alpha/r) * B @ A ===
class LoRALinear(nn.Module):
    """Đầu ra = W0 x + (alpha / r) * B A x. W0 đóng băng, chỉ A và B được học."""

    def __init__(self, base_layer: nn.Linear, rank: int, alpha: float) -> None:
        super().__init__()
        self.base = base_layer
        for p in self.base.parameters():
            p.requires_grad = False
        self.scaling = alpha / rank
        self.merged = False
        self.lora_A = nn.Parameter(torch.randn(rank, base_layer.in_features) * 0.02)
        self.lora_B = nn.Parameter(torch.zeros(base_layer.out_features, rank))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if not self.merged:
            out = out + self.scaling * (x @ self.lora_A.t()) @ self.lora_B.t()
        return out

    @torch.no_grad()
    def merge_weights(self) -> None:
        """Cộng ΔW vào W0 một lần, sau đó chỉ còn một phép nhân ma trận như lớp gốc."""
        if not self.merged:
            self.base.weight.add_(self.scaling * (self.lora_B @ self.lora_A))
            self.merged = True


def trainable_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# === SNIPPET: adaptation_task | Lớp "đã huấn luyện" W0 và nhiệm vụ mới cần W0 + ΔW có hạng biết trước ===
def make_task(true_rank: int) -> dict[str, torch.Tensor]:
    """ΔW = U V có hạng true_rank, độ lớn bằng 0,8 lần W0. Dữ liệu y = (W0 + ΔW) x + nhiễu 0,05."""
    g = torch.Generator().manual_seed(SEED)
    w0 = torch.randn(D, D, generator=g) / D**0.5
    delta = torch.randn(D, true_rank, generator=g) @ torch.randn(true_rank, D, generator=g)
    delta = delta / delta.norm() * 0.8 * w0.norm()
    w_true = w0 + delta
    x_tr, x_te = torch.randn(N, D, generator=g), torch.randn(N, D, generator=g)
    y_tr = x_tr @ w_true.T + NOISE * torch.randn(N, D, generator=g)
    y_te = x_te @ w_true.T + NOISE * torch.randn(N, D, generator=g)
    return {"w0": w0, "x_tr": x_tr, "y_tr": y_tr, "x_te": x_te, "y_te": y_te}


def base_layer(w0: torch.Tensor) -> nn.Linear:
    layer = nn.Linear(D, D, bias=False)
    with torch.no_grad():
        layer.weight.copy_(w0)
    return layer


def fit(model: nn.Module, task: dict[str, torch.Tensor]) -> float:
    """Adam trên các tham số còn được học, trả về MSE trên tập kiểm tra."""
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=LR)
    for _ in range(STEPS):
        opt.zero_grad()
        loss = ((model(task["x_tr"]) - task["y_tr"]) ** 2).mean()
        loss.backward()
        opt.step()
    with torch.no_grad():
        return float(((model(task["x_te"]) - task["y_te"]) ** 2).mean())


def run_ranks(true_rank: int, ranks: tuple[int, ...] = (1, 2, 4, 8, 16)) -> dict[str, object]:
    task = make_task(true_rank)
    with torch.no_grad():
        before = float(((task["x_te"] @ task["w0"].T - task["y_te"]) ** 2).mean())
    lora = {}
    for r in ranks:
        torch.manual_seed(1)
        lora[r] = fit(LoRALinear(base_layer(task["w0"]), rank=r, alpha=r), task)
    full = fit(base_layer(task["w0"]), task)
    return {"before": before, "lora": lora, "full": full}


# === SNIPPET: memory_estimate | Bộ nhớ trạng thái khi tinh chỉnh một mô hình 7 tỷ tham số, theo giả định ===
BYTES_FULL_ADAM = 16    # fp16 trọng số 2 + fp16 gradient 2 + fp32 bản sao 4 + Adam m 4 + Adam v 4
BYTES_FROZEN_FP16 = 2
BYTES_FROZEN_4BIT = 0.5


def adapter_params(layers: int = 32, d: int = 4096, rank: int = 8, matrices_per_layer: int = 2) -> int:
    """LoRA hạng r trên hai ma trận d x d mỗi lớp (ví dụ chiếu query và value)."""
    return layers * matrices_per_layer * rank * (d + d)


def memory_gb(n_params: float, bytes_per_param: float) -> float:
    return n_params * bytes_per_param / 1e9


# === SNIPPET: main_run | Chạy toàn bộ ví dụ ===
def main() -> None:
    print("=== 1. Số tham số được học, lớp 64 x 64 ===")
    print(f"tinh chỉnh toàn bộ: {trainable_count(base_layer(torch.zeros(D, D)))}")
    for r in (1, 2, 4, 8, 16):
        print(f"LoRA r={r}: {trainable_count(LoRALinear(base_layer(torch.zeros(D, D)), r, r))}")

    print("\n=== 2. MSE trên tập kiểm tra ===")
    results = {true_rank: run_ranks(true_rank) for true_rank in (4, 64)}
    print(f"{'LoRA r':10}" + "".join(f"{r:>6}" for r in results[4]["lora"]))
    for true_rank, res in results.items():
        print(f"{'ΔW hạng ' + str(true_rank):10}" + "".join(f"{v:6.3f}" for v in res["lora"].values()))
    print("trước khi học: " + " và ".join(f"{res['before']:.3f}" for res in results.values()))
    print("tinh chỉnh toàn bộ: " + " và ".join(f"{res['full']:.3f}" for res in results.values()))
    print(f"mức nhiễu: {NOISE ** 2:.4f}")

    print("\n=== 3. B = 0 và gộp trọng số ===")
    task = make_task(4)
    torch.manual_seed(1)
    layer = LoRALinear(base_layer(task["w0"]), rank=4, alpha=4)
    with torch.no_grad():
        same = torch.equal(layer(task["x_te"]), layer.base(task["x_te"]))
    print(f"trước khi học, đầu ra giống hệt W0 x: {same}")
    fit(layer, task)
    with torch.no_grad():
        before_merge = layer(task["x_te"])
        layer.merge_weights()
        after_merge = layer(task["x_te"])
    print(f"sau khi gộp, sai khác dưới 1e-5: {torch.allclose(before_merge, after_merge, atol=1e-5)}")

    print("\n=== 4. Bộ nhớ trạng thái, mô hình 7 tỷ tham số ===")
    n = 7e9
    a = adapter_params()
    print(f"tham số adapter: {a}")
    print(f"tinh chỉnh toàn bộ: {memory_gb(n, BYTES_FULL_ADAM):.1f} GB")
    print(f"LoRA, W0 fp16: {memory_gb(n, BYTES_FROZEN_FP16) + memory_gb(a, BYTES_FULL_ADAM):.1f} GB")
    print(f"LoRA, W0 4 bit: {memory_gb(n, BYTES_FROZEN_4BIT) + memory_gb(a, BYTES_FULL_ADAM):.1f} GB")
    print("chưa tính activation và hằng số lượng tử hóa")


if __name__ == "__main__":
    main()
