"""DL-13: Batch Normalization và Layer Normalization (train vs eval và running stats)."""

from __future__ import annotations

import copy
import math

import numpy as np
import torch
import torch.nn as nn

SEED = 42


# === SNIPPET: batchnorm_scratch | Cài đặt BatchNorm1d từ đầu (train vs eval và running stats) ===
class BatchNorm1dScratch:
    """Cài đặt chuẩn BatchNorm1d cho tensor 2 chiều (N, d) theo quy ước PyTorch."""

    def __init__(self, num_features: int, eps: float = 1e-5, momentum: float = 0.1) -> None:
        if num_features <= 0:
            raise ValueError("num_features phải là số nguyên dương.")
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum

        # Tham số học được (scale và shift)
        self.gamma = np.ones(num_features, dtype=np.float64)
        self.beta = np.zeros(num_features, dtype=np.float64)

        # Thống kê trượt (running stats) không cập nhật bằng gradient mà bằng EMA
        self.running_mean = np.zeros(num_features, dtype=np.float64)
        self.running_var = np.ones(num_features, dtype=np.float64)
        self.training = True

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Chạy lượt xuôi cho đầu vào x có kích thước (N, d)."""
        x_arr = np.asarray(x, dtype=np.float64)
        if x_arr.ndim != 2 or x_arr.shape[1] != self.num_features:
            raise ValueError(f"Kỳ vọng tensor 2D dạng (N, {self.num_features}), nhận {x_arr.shape}.")

        if self.training:
            if x_arr.shape[0] < 2:
                raise ValueError("BatchNorm ở chế độ train yêu cầu batch_size >= 2 để ước lượng phương sai.")
            # Chuẩn hóa batch dùng phương sai chệch (ddof=0)
            batch_mean = np.mean(x_arr, axis=0)
            batch_var_biased = np.var(x_arr, axis=0, ddof=0)
            # PyTorch cập nhật running_var bằng phương sai không chệch (ddof=1)
            batch_var_unbiased = np.var(x_arr, axis=0, ddof=1)

            self.running_mean = (1.0 - self.momentum) * self.running_mean + self.momentum * batch_mean
            self.running_var = (1.0 - self.momentum) * self.running_var + self.momentum * batch_var_unbiased

            mean_use = batch_mean
            var_use = batch_var_biased
        else:
            # Chế độ eval dùng thống kê trượt cố định, hoạt động được cả khi N = 1
            mean_use = self.running_mean
            var_use = self.running_var

        x_hat = (x_arr - mean_use) / np.sqrt(var_use + self.eps)
        return self.gamma * x_hat + self.beta


# === SNIPPET: layernorm_scratch | Cài đặt LayerNorm từ đầu trên (N, d) và (N, T, d_model) ===
def layer_norm_scratch(
    x: np.ndarray,
    gamma: np.ndarray,
    beta: np.ndarray,
    eps: float = 1e-5,
) -> np.ndarray:
    """Chuẩn hóa từng mẫu theo trục đặc trưng cuối (axis=-1), giống hệt ở cả train và eval."""
    x_arr = np.asarray(x, dtype=np.float64)
    gamma_arr = np.asarray(gamma, dtype=np.float64)
    beta_arr = np.asarray(beta, dtype=np.float64)
    if x_arr.ndim < 2:
        raise ValueError("Đầu vào LayerNorm phải có ít nhất 2 chiều, ví dụ (N, d) hoặc (N, T, d_model).")
    d_last = x_arr.shape[-1]
    if gamma_arr.shape != (d_last,) or beta_arr.shape != (d_last,):
        raise ValueError(f"gamma và beta phải có kích thước ({d_last},).")

    # Thống kê được tính độc lập cho từng mẫu (hoặc từng token) dọc trục cuối
    mean = np.mean(x_arr, axis=-1, keepdims=True)
    var = np.var(x_arr, axis=-1, ddof=0, keepdims=True)
    x_hat = (x_arr - mean) / np.sqrt(var + eps)
    return gamma_arr * x_hat + beta_arr


# === SNIPPET: hand_example | Đối chiếu ví dụ tính bằng tay BatchNorm và LayerNorm ===
def run_hand_calculated_example() -> None:
    """Chạy đúng ma trận X (2, 4) trong phần tính bằng tay và đối chiếu với PyTorch."""
    X = np.array(
        [
            [1.0, 1.0, 5.0, 5.0],
            [3.0, 7.0, 3.0, 7.0],
        ],
        dtype=np.float64,
    )
    gamma = np.array([2.0, 2.0, 2.0, 2.0], dtype=np.float64)
    beta = np.array([1.0, 0.0, -1.0, 0.5], dtype=np.float64)

    # 1. BatchNorm1d: so sánh Scratch vs PyTorch ở chế độ train() và eval()
    bn_np = BatchNorm1dScratch(num_features=4, eps=1e-5, momentum=0.1)
    bn_np.gamma = gamma.copy()
    bn_np.beta = beta.copy()
    y_bn_np = bn_np.forward(X)

    bn_pt = nn.BatchNorm1d(num_features=4, eps=1e-5, momentum=0.1, dtype=torch.float64)
    with torch.no_grad():
        bn_pt.weight.copy_(torch.from_numpy(gamma))
        bn_pt.bias.copy_(torch.from_numpy(beta))

    bn_pt.train()
    y_bn_pt = bn_pt(torch.from_numpy(X)).detach().numpy()
    bn_diff = float(np.max(np.abs(y_bn_np - y_bn_pt)))
    rm_diff = float(np.max(np.abs(bn_np.running_mean - bn_pt.running_mean.numpy())))
    rv_diff = float(np.max(np.abs(bn_np.running_var - bn_pt.running_var.numpy())))

    # Kiểm tra suy luận trên 1 mẫu đơn lẻ ở chế độ eval() với torch.no_grad()
    x_single = np.array([[1.2, 0.4, 1.4, 1.6]], dtype=np.float64)
    bn_np.training = False
    y_eval_np = bn_np.forward(x_single)
    bn_pt.eval()
    with torch.no_grad():
        y_eval_pt = bn_pt(torch.from_numpy(x_single)).numpy()
    eval_diff = float(np.max(np.abs(y_eval_np - y_eval_pt)))

    # 2. LayerNorm trên cùng ma trận X (2, 4) và trên tensor chuỗi (2, 3, 4)
    y_ln_np = layer_norm_scratch(X, gamma, beta, eps=1e-5)
    ln_pt = nn.LayerNorm(normalized_shape=4, eps=1e-5, dtype=torch.float64)
    with torch.no_grad():
        ln_pt.weight.copy_(torch.from_numpy(gamma))
        ln_pt.bias.copy_(torch.from_numpy(beta))
    y_ln_pt = ln_pt(torch.from_numpy(X)).detach().numpy()
    ln_diff = float(np.max(np.abs(y_ln_np - y_ln_pt)))

    rng = np.random.default_rng(SEED)
    seq_x = rng.normal(2.0, 3.0, size=(2, 3, 4))
    y_seq_np = layer_norm_scratch(seq_x, gamma, beta, eps=1e-5)
    y_seq_pt = ln_pt(torch.from_numpy(seq_x)).detach().numpy()
    seq_diff = float(np.max(np.abs(y_seq_np - y_seq_pt)))

    tol = 1e-12  # cùng float64, chỉ khác thứ tự phép tính
    print("=== 1. Đối chiếu ví dụ tính bằng tay X shape (2, 4) ===")
    print("BatchNorm train output (NumPy):", np.round(y_bn_np, 5).tolist())
    print("running_mean sau 1 bước:", np.round(bn_np.running_mean, 4).tolist())
    print("running_var sau 1 bước:", np.round(bn_np.running_var, 4).tolist())
    print(f"BatchNorm NumPy khớp PyTorch (đầu ra, running_mean, running_var): {max(bn_diff, rm_diff, rv_diff) < tol}")
    print("BatchNorm eval trên 1 mẫu:", np.round(y_eval_np, 5).tolist())
    print(f"-> khớp PyTorch: {eval_diff < tol}")
    print("LayerNorm trên (2, 4):", np.round(y_ln_np, 5).tolist())
    print(f"-> khớp PyTorch, cả trên tensor chuỗi (2, 3, 4): {max(ln_diff, seq_diff) < tol}")


# === SNIPPET: tensor_shapes_demo | So sánh trục chuẩn hóa trên (N, d), (N, C, H, W) và (N, T, d_model) ===
def inspect_tensor_axes() -> None:
    """Minh họa số lượng thống kê mean/var cho từng định dạng tensor phổ biến."""
    torch.manual_seed(SEED)
    # 1. Bảng dữ liệu (N=8, d=16)
    x_tab = torch.randn(8, 16)
    bn_1d = nn.BatchNorm1d(16)
    ln_1d = nn.LayerNorm(16)
    _ = bn_1d(x_tab)
    _ = ln_1d(x_tab)

    # 2. Ảnh 2D trong CNN (N=4, C=3, H=8, W=8): BatchNorm2d tính theo từng kênh C trên (N, H, W)
    x_img = torch.randn(4, 3, 8, 8)
    bn_2d = nn.BatchNorm2d(3)
    y_img = bn_2d(x_img)

    # 3. Chuỗi văn bản / Transformer (N=4, T=10, d_model=32): LayerNorm tính trên trục d_model
    x_seq = torch.randn(4, 10, 32)
    ln_seq = nn.LayerNorm(32)
    y_seq = ln_seq(x_seq)

    print("\n=== 2. Trục chuẩn hóa trên các định dạng Tensor ===")
    print(f"Bảng {tuple(x_tab.shape)}, BatchNorm1d: running_mean {tuple(bn_1d.running_mean.shape)}")
    print(f"Ảnh {tuple(x_img.shape)}, BatchNorm2d: running_mean {tuple(bn_2d.running_mean.shape)}")
    print(f"Chuỗi {tuple(x_seq.shape)}, LayerNorm: weight {tuple(ln_seq.weight.shape)}, ra {tuple(y_seq.shape)}")


# === SNIPPET: running_stats | running_mean tích lũy dần, và một mẫu phụ thuộc batch đi cùng ===
def running_mean_demo(steps: int = 40, batch_size: int = 8) -> dict[str, list[float]]:
    """Cho BatchNorm1d(1) thấy các batch từ N(5, 2^2), ghi trung bình batch và running_mean sau mỗi bước."""
    rng = np.random.default_rng(SEED)
    bn = nn.BatchNorm1d(1, momentum=0.1, dtype=torch.float64)
    bn.train()
    batch_means: list[float] = []
    running: list[float] = []
    for _ in range(steps):
        xb = rng.normal(5.0, 2.0, size=(batch_size, 1))
        with torch.no_grad():
            bn(torch.from_numpy(xb))
        batch_means.append(float(xb.mean()))
        running.append(float(bn.running_mean.item()))
    print("\n=== 2b. running_mean của BatchNorm (momentum=0.1, dữ liệu trung bình 5) ===")
    for k in (1, 10, 20, 40):
        print(f"sau {k} bước: running_mean={running[k - 1]:.2f}, 5*(1 - 0.9^{k})={5 * (1 - 0.9 ** k):.2f}")
    return {"batch_means": batch_means, "running": running, "bn": bn}


def batch_dependence_demo(bn: nn.BatchNorm1d, x_value: float = 6.0, n_batches: int = 20) -> dict[str, object]:
    """Cùng một mẫu x, ghép với 7 mẫu khác nhau mỗi lần: train() cho số khác nhau, eval() cho một số."""
    rng = np.random.default_rng(SEED + 1)
    x = torch.tensor([[x_value]], dtype=torch.float64)
    bn.eval()
    with torch.no_grad():
        eval_out = float(bn(x).item())
    train_outs: list[float] = []
    for _ in range(n_batches):
        others = torch.from_numpy(rng.normal(5.0, 2.0, size=(7, 1)))
        layer = copy.deepcopy(bn)  # bản sao để không làm bẩn running stats của lớp gốc
        layer.train()
        with torch.no_grad():
            train_outs.append(float(layer(torch.cat([x, others]))[0].item()))
    print(f"Mẫu x={x_value}: eval() luôn ra {eval_out:.2f}")
    print(f"train() qua {n_batches} batch khác nhau: từ {min(train_outs):.2f} đến {max(train_outs):.2f}")
    return {"eval": eval_out, "train": train_outs}


# === SNIPPET: train_vs_eval_experiment | Huấn luyện MLP sâu và đối chiếu model.train() vs model.eval() ===
def build_deep_mlp(norm_type: str, in_dim: int = 4, hidden: int = 64, n_classes: int = 3) -> nn.Module:
    """Tạo MLP 6 lớp tuyến tính để quan sát tác động của chuẩn hóa khi đặc trưng lệch thang đo."""
    layers: list[nn.Module] = []
    dims = [in_dim, hidden, hidden, hidden, hidden, hidden]
    for idx in range(len(dims) - 1):
        layers.append(nn.Linear(dims[idx], dims[idx + 1], bias=(norm_type != "batchnorm")))
        if norm_type == "batchnorm":
            layers.append(nn.BatchNorm1d(dims[idx + 1]))
        elif norm_type == "layernorm":
            layers.append(nn.LayerNorm(dims[idx + 1]))
        layers.append(nn.ReLU())
    layers.append(nn.Linear(hidden, n_classes))
    return nn.Sequential(*layers)


def make_imbalanced_scale_dataset(rng: np.random.Generator) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Tạo dữ liệu phân loại 3 lớp với các đặc trưng lệch thang đo (100x và 0.01x)."""
    n_per_class = 120
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    centers = np.array([[0.0, 0.0, 1.0, -1.0], [2.2, 2.0, -1.0, 1.0], [-2.2, 2.1, 0.5, 0.5]])
    for cls_idx in range(3):
        pts = centers[cls_idx] + rng.normal(0.0, 0.85, size=(n_per_class, 4))
        xs.append(pts)
        ys.append(np.full(n_per_class, cls_idx, dtype=np.int64))

    X_all = np.vstack(xs)
    y_all = np.concatenate(ys)
    # Cố ý phóng đại cột 0 và thu nhỏ cột 1 để mô phỏng đặc trưng chưa chuẩn hóa
    scale = np.array([100.0, 0.01, 20.0, 1.0], dtype=np.float64)
    X_all = X_all * scale

    perm = rng.permutation(len(X_all))
    X_all = X_all[perm]
    y_all = y_all[perm]

    n_train = 240
    return (
        torch.tensor(X_all[:n_train], dtype=torch.float32),
        torch.tensor(y_all[:n_train], dtype=torch.long),
        torch.tensor(X_all[n_train:], dtype=torch.float32),
        torch.tensor(y_all[n_train:], dtype=torch.long),
    )


def train_and_evaluate(
    norm_type: str,
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    X_val: torch.Tensor,
    y_val: torch.Tensor,
    epochs: int = 20,
    batch_size: int = 32,
) -> tuple[nn.Module, float, float]:
    """Huấn luyện MLP sâu bằng SGD và đánh giá đúng chuẩn với model.eval() + torch.no_grad()."""
    # Lưu ý: torch.manual_seed cố định bộ sinh ngẫu nhiên trên CPU hiện tại,
    # nhưng tính tất định tuyệt đối giữa các backend phần cứng hoặc GPU khác nhau không được đảm bảo.
    torch.manual_seed(SEED)
    model = build_deep_mlp(norm_type)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9)

    n_train = X_train.shape[0]
    avg_loss = 0.0
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n_train)
        epoch_loss_sum = 0.0
        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            xb, yb = X_train[idx], y_train[idx]

            # Luôn xóa gradient cũ trước bước lan truyền ngược mới
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            epoch_loss_sum += float(loss.item()) * xb.size(0)
        avg_loss = epoch_loss_sum / n_train

    # Suy luận chuẩn: bật model.eval() để đóng băng running stats và bọc trong torch.no_grad()
    model.eval()
    with torch.no_grad():
        val_logits = model(X_val)
        val_acc = float((val_logits.argmax(dim=1) == y_val).float().mean().item())
    return model, avg_loss, val_acc


def run_train_vs_eval_experiment() -> None:
    """So sánh hội tụ và kiểm chứng sự khác biệt giữa model.train() và model.eval()."""
    rng = np.random.default_rng(SEED)
    X_train, y_train, X_val, y_val = make_imbalanced_scale_dataset(rng)

    print("\n=== 3. Thực nghiệm MLP sâu trên dữ liệu lệch thang đo (N_train=240, N_val=120) ===")
    print("Đặc trưng thô (cột nhân 100, 0.01, 20, 1):")
    models: dict[str, nn.Module] = {}
    for norm_type in ("none", "batchnorm", "layernorm"):
        model, train_loss, val_acc = train_and_evaluate(norm_type, X_train, y_train, X_val, y_val)
        models[norm_type] = model
        print(f"{norm_type}: val acc {val_acc * 100:.2f}%, loss cuối hữu hạn: {math.isfinite(train_loss)}")

    # Chuẩn hóa đầu vào bằng mean, std của tập train rồi chạy lại đúng ba cấu hình
    mu, sd = X_train.mean(dim=0), X_train.std(dim=0)
    print("Chuẩn hóa đầu vào bằng mean, std của train:")
    for norm_type in ("none", "batchnorm", "layernorm"):
        _, _, val_acc = train_and_evaluate(norm_type, (X_train - mu) / sd, y_train, (X_val - mu) / sd, y_val)
        print(f"{norm_type}: val acc {val_acc * 100:.2f}%")

    # Minh họa bẫy thường gặp khi quên model.eval() trên BatchNorm
    bn_model = models["batchnorm"]
    ln_model = models["layernorm"]

    # Bẫy 1: gọi model(x_single) khi đang ở model.train() với batch_size = 1
    bn_model.train()
    try:
        _ = bn_model(X_val[:1])
    except ValueError as exc:
        print("\nQuên model.eval(), đưa 1 mẫu qua BatchNorm:")
        print(f"ValueError: {exc}")

    # Đúng chuẩn: chuyển sang eval() và dùng torch.no_grad()
    bn_model.eval()
    with torch.no_grad():
        pred_single_eval = bn_model(X_val[:1]).argmax(dim=1).item()
    print(f"BatchNorm ở model.eval() + no_grad() dự đoán 1 mẫu (N=1) thành công: nhãn={pred_single_eval}")

    # Bẫy 2: batch nhỏ cùng lớp hoặc ít mẫu ở chế độ train() làm lệch dự đoán so với eval()
    # Đọc kết quả eval() trước để tránh làm ô nhiễm running_mean/running_var khi chạy train() trên small_val
    small_val = X_val[:4]
    bn_model.eval()
    with torch.no_grad():
        logits_bn_eval = bn_model(small_val)
    bn_model.train()
    with torch.no_grad():
        logits_bn_train = bn_model(small_val)
    bn_mode_gap = float((logits_bn_train - logits_bn_eval).abs().max().item())

    # Ngược lại, LayerNorm cho kết quả giống hệt nhau ở cả train() và eval()
    ln_model.train()
    with torch.no_grad():
        logits_ln_train = ln_model(X_val[:1])
    ln_model.eval()
    with torch.no_grad():
        logits_ln_eval = ln_model(X_val[:1])
    ln_mode_gap = float((logits_ln_train - logits_ln_eval).abs().max().item())

    print(f"Độ lệch logit BatchNorm giữa train() và eval() trên 4 mẫu: {bn_mode_gap:.1f}")
    print(f"LayerNorm cho cùng logit ở train() và eval(): {ln_mode_gap == 0.0}")


# === SNIPPET: main_run | Chạy cả bài ===
def main() -> None:
    run_hand_calculated_example()
    inspect_tensor_axes()
    demo = running_mean_demo()
    batch_dependence_demo(demo["bn"])
    run_train_vs_eval_experiment()


if __name__ == "__main__":
    main()
