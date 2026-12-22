"""CV-15: Vision Transformer (ViT) từ Patch Embedding đến Multi-Head Self-Attention."""

from __future__ import annotations

import cv2
import numpy as np
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
import torchvision.models as tv_models

SEED = 42
CLASS_NAMES = [
    "same_red",
    "same_blue",
    "red_tl_blue_br",
    "blue_tl_red_br",
]


def set_seed(seed: int = SEED) -> np.random.Generator:
    """Thiết lập seed cố định cho NumPy và PyTorch CPU."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    return rng


# === SNIPPET: patch_embedding_and_bgr_prep | Ảnh BGR sang RGB và cắt ảnh thành chuỗi patch bằng Conv2d ===
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def bgr_uint8_to_nchw_float32(
    images_bgr: np.ndarray,
    mean: tuple[float, float, float] | np.ndarray = (0.0, 0.0, 0.0),
    std: tuple[float, float, float] | np.ndarray = (1.0, 1.0, 1.0),
    target_hw: tuple[int, int] | None = None,
) -> np.ndarray:
    """Chuyển ảnh OpenCV BGR (H, W, 3) hoặc (N, H, W, 3) uint8 sang PyTorch RGB (N, 3, H, W) float32."""
    arr = np.asarray(images_bgr)
    if arr.ndim == 3:
        arr = arr[np.newaxis, ...]
    if arr.ndim != 4 or arr.shape[0] == 0 or arr.shape[-1] != 3:
        raise ValueError("images_bgr phải có dạng (H, W, 3) hoặc (N, H, W, 3) khác rỗng.")
    if arr.dtype != np.uint8:
        raise ValueError("Ảnh OpenCV đầu vào phải có kiểu uint8 trong đoạn [0, 255].")

    mean_arr = np.asarray(mean, dtype=np.float32)
    std_arr = np.asarray(std, dtype=np.float32)
    if mean_arr.shape != (3,) or std_arr.shape != (3,) or np.any(std_arr <= 0):
        raise ValueError("mean và std phải có 3 phần tử và mọi phần tử std > 0.")
    mean_arr = mean_arr.reshape(1, 3, 1, 1)
    std_arr = std_arr.reshape(1, 3, 1, 1)

    rgb_list = []
    for img in arr:
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if target_hw is not None and (rgb.shape[0], rgb.shape[1]) != target_hw:
            rgb = cv2.resize(rgb, (target_hw[1], target_hw[0]), interpolation=cv2.INTER_AREA)
        rgb_list.append(rgb)

    rgb_float = np.stack(rgb_list, axis=0).astype(np.float32) / 255.0
    nchw = np.transpose(rgb_float, (0, 3, 1, 2))
    return (nchw - mean_arr) / std_arr


class PatchEmbedding(nn.Module):
    """Chuyển tensor ảnh (N, C, H, W) thành chuỗi token (N, N_p, d_model) bằng Conv2d stride=P."""

    def __init__(self, img_size: int = 32, patch_size: int = 8, in_channels: int = 3, d_model: int = 48) -> None:
        super().__init__()
        if img_size % patch_size != 0:
            raise ValueError("img_size phải chia hết cho patch_size.")
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = (img_size // patch_size) ** 2
        self.proj = nn.Conv2d(in_channels, d_model, kernel_size=patch_size, stride=patch_size, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # (N, C, H, W) -> (N, d_model, H/P, W/P) -> (N, d_model, N_p) -> (N, N_p, d_model)
        return self.proj(x).flatten(2).transpose(1, 2)


def demo_patch_embedding_equivalence() -> dict[str, tuple[int, ...]]:
    """Conv2d(kernel=P, stride=P) cho cùng kết quả với cắt patch rồi nhân Linear, trên ảnh BGR 5x5 -> 4x4."""
    print("=== 1. Ảnh thành chuỗi patch ===")
    crop_5x5_bgr = np.zeros((5, 5, 3), dtype=np.uint8)
    crop_5x5_bgr[0:2, 0:2] = [0, 0, 255]  # Đỏ theo BGR
    crop_5x5_bgr[3:5, 3:5] = [255, 0, 0]  # Xanh dương theo BGR

    # Resize 5x5 -> 4x4 để chia hết cho patch_size=2, đồng thời đổi BGR->RGB và chuẩn hóa ImageNet
    x_4x4_norm = bgr_uint8_to_nchw_float32(crop_5x5_bgr, mean=IMAGENET_MEAN, std=IMAGENET_STD, target_hw=(4, 4))
    x_tensor = torch.from_numpy(x_4x4_norm)

    patch_embed = PatchEmbedding(img_size=4, patch_size=2, in_channels=3, d_model=4)
    with torch.no_grad():
        tokens_conv = patch_embed(x_tensor)

        # Cắt patch thủ công bằng unfold + nn.Linear dùng chung trọng số với Conv2d
        p = 2
        patches = x_tensor.unfold(2, p, p).unfold(3, p, p)  # (N, C, 2, 2, P, P)
        patches = patches.permute(0, 2, 3, 1, 4, 5).reshape(1, 4, 3 * p * p)
        w_linear = patch_embed.proj.weight.reshape(4, -1).t()
        b_linear = patch_embed.proj.bias
        tokens_linear = patches @ w_linear + b_linear

    same = bool(torch.allclose(tokens_conv, tokens_linear, atol=1e-6))
    print(f"Ảnh {tuple(x_tensor.shape)}, P=2: {tokens_conv.shape[1]} patch")
    print(f"Mỗi patch 3*2*2 = {patches.shape[-1]} số -> token {tokens_conv.shape[-1]} chiều")
    print(f"Chuỗi token: {tuple(tokens_conv.shape)}")
    print(f"Conv2d trùng cắt patch + Linear: {same}")
    return {"tokens": tuple(tokens_conv.shape)}


# === SNIPPET: hand_worked_vit_forward | Tính tay ViT 4x4: P=2, d=4, 2 head ===
def verify_hand_worked_vit() -> dict[str, np.ndarray]:
    """Đối chiếu từng bước ví dụ tính tay ViT 4x4 (P=2, d_model=4, 2 heads) bằng PyTorch."""
    print("\n=== 2. Tính tay: ảnh 4x4, P=2, d=4, 2 head ===")
    img_bgr = np.zeros((4, 4, 3), dtype=np.uint8)
    img_bgr[0, 0] = [0, 0, 255]  # Patch 0 (trên-trái): Đỏ (R=255 -> 1.0)
    img_bgr[0, 2] = [0, 255, 0]  # Patch 1 (trên-phải): Lục (G=255 -> 1.0)
    img_bgr[2, 0] = [255, 0, 0]  # Patch 2 (dưới-trái): Lam (B=255 -> 1.0)
    # Patch 3 (dưới-phải): toàn 0

    x_nchw = bgr_uint8_to_nchw_float32(img_bgr, mean=(0.0, 0.0, 0.0), std=(1.0, 1.0, 1.0))
    x_t = torch.from_numpy(x_nchw)

    # Trọng số Conv2d(3, 4, kernel_size=2, stride=2, bias=False) khớp ma trận chiếu W_E trong bài
    conv = nn.Conv2d(3, 4, kernel_size=2, stride=2, bias=False)
    with torch.no_grad():
        conv.weight.zero_()
        # Phần tử (0, 0) của từng kênh (R, G, B) ánh xạ sang 4 chiều embedding
        conv.weight[:, 0, 0, 0] = torch.tensor([0.5, 0.5, -0.5, -0.5])   # R
        conv.weight[:, 1, 0, 0] = torch.tensor([0.5, -0.5, 0.5, -0.5])   # G
        conv.weight[:, 2, 0, 0] = torch.tensor([-0.5, 0.5, 0.5, -0.5])   # B
        patch_tokens = conv(x_t).flatten(2).transpose(1, 2).squeeze(0)   # (4, 4)

    cls_token = torch.tensor([[0.5, 0.5, -0.5, -0.5]], dtype=torch.float32)
    pos_embed = torch.tensor(
        [
            [0.5, 0.5, -0.5, -0.5],   # pos 0: [CLS]
            [0.5, 0.5, -0.5, -0.5],   # pos 1: Patch 0
            [0.5, -0.5, 0.5, -0.5],   # pos 2: Patch 1
            [-0.5, 0.5, 0.5, -0.5],   # pos 3: Patch 2
            [1.0, -1.0, -1.0, 1.0],   # pos 4: Patch 3
        ],
        dtype=torch.float32,
    )

    tokens = torch.cat([cls_token, patch_tokens], dim=0) + pos_embed  # (5, 4)
    ln = nn.LayerNorm(4, eps=1e-5, elementwise_affine=False)
    tokens_ln = ln(tokens)  # Vì mỗi hàng có mean=0, var=1 nên tokens_ln ~ tokens

    # Multi-Head Self-Attention với h=2 heads (d_k=2), W_Q = W_K = W_V = W_O = I_4
    num_heads = 2
    d_k = 2
    q = tokens_ln.view(5, num_heads, d_k).transpose(0, 1)  # (2, 5, 2)
    k = tokens_ln.view(5, num_heads, d_k).transpose(0, 1)
    v = tokens_ln.view(5, num_heads, d_k).transpose(0, 1)

    scores = (q @ k.transpose(-2, -1)) / np.sqrt(d_k)  # (2, 5, 5)
    attn_weights = torch.softmax(scores, dim=-1)
    attn_out = (attn_weights @ v).transpose(0, 1).reshape(5, 4)
    z1 = tokens + attn_out  # Residual connection sau Pre-LN Attention

    # Classification head đơn giản: W_head = [1, 1, 0, 0; -1, 0, 1, 0]^T
    w_head = torch.tensor([[1.0, -1.0], [1.0, 0.0], [0.0, 1.0], [0.0, 0.0]], dtype=torch.float32)
    logits = z1[0] @ w_head

    print("Token sau [CLS] + PosEmbed (5x4):")
    print(np.round(tokens.numpy(), 4))
    print("Chú ý của [CLS], head 0:")
    print([round(float(x), 4) for x in attn_weights[0, 0].numpy()])
    print(f"[CLS] sau residual: {[round(float(x), 4) for x in z1[0].numpy()]}")
    print(f"Logits: {[round(float(x), 4) for x in logits.numpy()]}")
    return {"tokens": tokens.numpy(), "attn_cls_head0": attn_weights[0, 0].numpy(), "logits": logits.numpy()}


# === SNIPPET: vit_encoder_and_tiny_model | Kiến trúc MiniViT với Pre-LN Transformer Encoder ===
class MultiHeadSelfAttention(nn.Module):
    """Multi-Head Self-Attention trả về cả tensor đầu ra lẫn ma trận trọng số chú ý."""

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError("d_model phải chia hết cho num_heads.")
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.scale = self.head_dim**-0.5
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.attn_drop = nn.Dropout(dropout)
        self.proj = nn.Linear(d_model, d_model)
        self.proj_drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, seq_len, d_model = x.shape
        qkv = self.qkv(x).reshape(batch_size, seq_len, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn_scores = (q @ k.transpose(-2, -1)) * self.scale
        attn_weights = torch.softmax(attn_scores, dim=-1)
        attn_dropped = self.attn_drop(attn_weights)
        out = (attn_dropped @ v).transpose(1, 2).reshape(batch_size, seq_len, d_model)
        out = self.proj_drop(self.proj(out))
        return out, attn_weights


class TransformerEncoderBlock(nn.Module):
    """Một khối ViT Encoder dùng chuẩn hóa Pre-LN, GELU MLP và kết nối tắt Residual."""

    def __init__(self, d_model: int, num_heads: int, mlp_ratio: float = 2.0, dropout: float = 0.1) -> None:
        super().__init__()
        hidden_dim = int(d_model * mlp_ratio)
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadSelfAttention(d_model, num_heads, dropout=dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        attn_out, attn_weights = self.attn(self.norm1(x))
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x, attn_weights


class MiniViT(nn.Module):
    """Kiến trúc Vision Transformer thu gọn cho ảnh 32x32, hỗ trợ bật/tắt Positional Embedding."""

    def __init__(
        self,
        img_size: int = 32,
        patch_size: int = 8,
        in_channels: int = 3,
        num_classes: int = 4,
        d_model: int = 48,
        depth: int = 2,
        num_heads: int = 4,
        mlp_ratio: float = 2.0,
        dropout: float = 0.1,
        use_pos_embed: bool = True,
    ) -> None:
        super().__init__()
        self.use_pos_embed = use_pos_embed
        self.patch_embed = PatchEmbedding(img_size, patch_size, in_channels, d_model)
        num_patches = self.patch_embed.num_patches
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos_embed = nn.Parameter(torch.zeros(1, 1 + num_patches, d_model))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.5)
        self.pos_drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [TransformerEncoderBlock(d_model, num_heads, mlp_ratio, dropout) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, num_classes)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size = x.size(0)
        tokens = self.patch_embed(x)  # (N, N_p, d_model)
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        tokens = torch.cat([cls_tokens, tokens], dim=1)  # (N, 1 + N_p, d_model)
        if self.use_pos_embed:
            tokens = tokens + self.pos_embed
        tokens = self.pos_drop(tokens)

        last_attn = torch.empty(0)
        for block in self.blocks:
            tokens, last_attn = block(tokens)
        tokens = self.norm(tokens)
        logits = self.head(tokens[:, 0])  # Lấy vector [CLS] tại vị trí 0
        return logits, last_attn


# === SNIPPET: vit_ablation_and_attention | MiniViT có và không PosEmbed, đổi chỗ patch, bẫy BGR và chú ý của [CLS] ===
def generate_quadrant_order_dataset(
    n_per_class: int = 120,
    img_size: int = 32,
    seed: int = SEED,
) -> tuple[np.ndarray, np.ndarray]:
    """Sinh ảnh 32x32 BGR uint8 có hai chấm tròn ở góc trên-trái (patch 0) và dưới-phải (patch 15)."""
    rng = np.random.default_rng(seed)
    images = []
    labels = []
    for cls_idx in range(len(CLASS_NAMES)):
        for _ in range(n_per_class):
            canvas = rng.integers(15, 45, size=(img_size, img_size, 3), dtype=np.uint8)
            c_red = (int(rng.integers(20, 50)), int(rng.integers(20, 50)), int(rng.integers(190, 245)))
            c_blue = (int(rng.integers(190, 245)), int(rng.integers(30, 70)), int(rng.integers(20, 50)))

            if cls_idx == 0:  # same_red
                c_tl, c_br = c_red, c_red
            elif cls_idx == 1:  # same_blue
                c_tl, c_br = c_blue, c_blue
            elif cls_idx == 2:  # red_tl_blue_br
                c_tl, c_br = c_red, c_blue
            else:  # blue_tl_red_br
                c_tl, c_br = c_blue, c_red

            # Đặt tâm hình tròn hoàn toàn nằm trong patch 0 ([0..7, 0..7]) và patch 15 ([24..31, 24..31])
            dx = int(rng.integers(3, 5))
            dy = int(rng.integers(3, 5))
            cv2.circle(canvas, (dx, dy), 3, c_tl, thickness=-1, lineType=cv2.LINE_AA)
            cv2.circle(canvas, (24 + dx, 24 + dy), 3, c_br, thickness=-1, lineType=cv2.LINE_AA)

            noise = rng.normal(0.0, 12.0, size=canvas.shape).astype(np.float32)
            images.append(np.clip(canvas.astype(np.float32) + noise, 0, 255).astype(np.uint8))
            labels.append(cls_idx)

    perm = rng.permutation(len(images))
    return np.stack(images, axis=0)[perm], np.array(labels, dtype=np.int64)[perm]


def train_minivit(
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x_va: torch.Tensor,
    y_va: torch.Tensor,
    use_pos_embed: bool,
    epochs: int = 40,
) -> MiniViT:
    """Huấn luyện MiniViT trên CPU và trả về checkpoint có val loss thấp nhất.

    Chọn theo val loss (số thực) thay vì val accuracy (72 mức) và dùng lr 3e-3: với lr 8e-3 và
    chọn theo accuracy, chỉ đổi số luồng CPU đã đổi checkpoint được chọn và kết quả test.
    """
    torch.manual_seed(SEED)
    model = MiniViT(
        img_size=32,
        patch_size=8,
        num_classes=len(CLASS_NAMES),
        d_model=48,
        depth=2,
        num_heads=4,
        mlp_ratio=2.0,
        dropout=0.0,
        use_pos_embed=use_pos_embed,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    best_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    batch_size = 72

    for _ in range(epochs):
        model.train()
        perm = torch.randperm(x_tr.size(0))
        for start in range(0, x_tr.size(0), batch_size):
            idx = perm[start : start + batch_size]
            optimizer.zero_grad()
            logits, _ = model(x_tr[idx])
            loss = criterion(logits, y_tr[idx])
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_logits, _ = model(x_va)
            val_loss = float(criterion(val_logits, y_va).item())
        if val_loss < best_loss:
            best_loss = val_loss
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()
    return model


def swap_corner_patches(x: torch.Tensor, patch: int = 8) -> torch.Tensor:
    """Đổi chỗ khối patch trên-trái (patch 0) với khối dưới-phải (patch 15) của ảnh 32x32."""
    out = x.clone()
    tl = x[:, :, :patch, :patch].clone()
    out[:, :, :patch, :patch] = x[:, :, -patch:, -patch:]
    out[:, :, -patch:, -patch:] = tl
    return out


def run_experiments() -> dict[str, object]:
    """Ablation Positional Embedding trên MiniViT, phép đổi chỗ patch, bẫy BGR và chú ý từ [CLS]."""
    print("\n=== 4. MiniViT có và không PosEmbed ===")
    x_bgr, y_all = generate_quadrant_order_dataset(n_per_class=90, img_size=32, seed=SEED)
    x_tr_bgr, x_tmp_bgr, y_tr, y_tmp = train_test_split(
        x_bgr, y_all, test_size=0.40, stratify=y_all, random_state=SEED
    )
    x_va_bgr, x_te_bgr, y_va, y_te = train_test_split(
        x_tmp_bgr, y_tmp, test_size=0.50, stratify=y_tmp, random_state=SEED
    )

    # Khóa thống kê mean/std trên tập Train RGB
    x_tr_rgb01 = np.stack([cv2.cvtColor(img, cv2.COLOR_BGR2RGB) for img in x_tr_bgr], axis=0).astype(np.float32) / 255.0
    tr_mean = x_tr_rgb01.mean(axis=(0, 1, 2))
    tr_std = x_tr_rgb01.std(axis=(0, 1, 2))

    x_tr = torch.from_numpy(bgr_uint8_to_nchw_float32(x_tr_bgr, mean=tr_mean, std=tr_std))
    x_va = torch.from_numpy(bgr_uint8_to_nchw_float32(x_va_bgr, mean=tr_mean, std=tr_std))
    x_te = torch.from_numpy(bgr_uint8_to_nchw_float32(x_te_bgr, mean=tr_mean, std=tr_std))
    y_tr_t, y_va_t, y_te_t = torch.from_numpy(y_tr), torch.from_numpy(y_va), torch.from_numpy(y_te)

    vit_with_pos = train_minivit(x_tr, y_tr_t, x_va, y_va_t, use_pos_embed=True)
    vit_no_pos = train_minivit(x_tr, y_tr_t, x_va, y_va_t, use_pos_embed=False)
    print(f"Train {len(x_tr)}, val {len(x_va)}, test {len(x_te)} ảnh 32x32")
    print(f"MiniViT: P=8, 16 patch, d=48, tham số {sum(p.numel() for p in vit_with_pos.parameters()):,}")

    with torch.no_grad():
        logits_pos, attn_pos = vit_with_pos(x_te)
        preds_pos = logits_pos.argmax(dim=1)
        logits_no_pos, _ = vit_no_pos(x_te)
        preds_no_pos = logits_no_pos.argmax(dim=1)

        # Bẫy quên chuyển BGR -> RGB trên tập Test
        x_te_bgr_wrong = np.transpose(x_te_bgr.astype(np.float32) / 255.0, (0, 3, 1, 2))
        x_te_bgr_wrong = (x_te_bgr_wrong - tr_mean.reshape(1, 3, 1, 1)) / tr_std.reshape(1, 3, 1, 1)
        logits_bgr, _ = vit_with_pos(torch.from_numpy(x_te_bgr_wrong))

        # Đổi chỗ patch 0 và patch 15: lớp 2 thành lớp 3 và ngược lại
        x_sw = swap_corner_patches(x_te)
        logits_no_pos_sw, _ = vit_no_pos(x_sw)
        logits_pos_sw, _ = vit_with_pos(x_sw)

    n_te = len(y_te_t)
    print(f"Test có PosEmbed: {int((preds_pos == y_te_t).sum())}/{n_te}")
    print(f"Test không PosEmbed: {int((preds_no_pos == y_te_t).sum())}/{n_te}")
    print(f"Quên BGR->RGB, có PosEmbed: {int((logits_bgr.argmax(dim=1) == y_te_t).sum())}/{n_te}")

    short = ["cùng đỏ", "cùng lam", "đỏ trên, lam dưới", "lam trên, đỏ dưới"]
    per_class = []
    print(f"{'lớp':<20}{'có Pos':<8}không Pos")
    for idx, name in enumerate(short):
        mask = y_te_t == idx
        c_pos = int((preds_pos[mask] == idx).sum())
        c_no = int((preds_no_pos[mask] == idx).sum())
        per_class.append((c_pos, c_no, int(mask.sum())))
        print(f"{idx} {name:<18}{f'{c_pos}/{int(mask.sum())}':<8}{c_no}/{int(mask.sum())}")

    swap_mask = y_te_t >= 2
    flipped = 5 - y_te_t[swap_mask]  # 2 <-> 3
    same_logits = bool(torch.allclose(logits_no_pos, logits_no_pos_sw, atol=1e-5))
    follow = int((logits_pos_sw.argmax(dim=1)[swap_mask] == flipped).sum())
    print("Đổi chỗ patch 0 và patch 15:")
    print(f"không PosEmbed, logits giữ nguyên: {same_logits}")
    print(f"có PosEmbed, nhãn 2 và 3 đổi theo: {follow}/{int(swap_mask.sum())}")

    # Trung bình trọng số chú ý từ [CLS] tới 16 patch ở tầng cuối (trên toàn tập Test và các head)
    cls_to_patches = attn_pos[:, :, 0, 1:].mean(dim=(0, 1)).numpy()
    top2 = sorted(int(i) for i in np.argsort(-cls_to_patches)[:2])
    print(f"Hai patch [CLS] chú ý nhiều nhất: {top2}")
    print(f"Hai patch đó nhận hơn nửa chú ý: {bool(cls_to_patches[top2].sum() > 0.5)}")
    return {
        "x_te_bgr": x_te_bgr,
        "y_te": y_te,
        "per_class": per_class,
        "class_labels": short,
        "cls_attention": cls_to_patches,
    }


# === SNIPPET: torchvision_vit | ViT-B/16 của torchvision: số token, số khối và chỗ thay head ===
def torchvision_vit_check(num_classes: int = 4) -> dict[str, int]:
    """Đọc cấu hình vit_b_16 (weights=None) và kiểm tra đầu ra cho ảnh 224x224."""
    print("\n=== 3. torchvision vit_b_16 (weights=None) ===")
    # Thực tế dùng weights=ViT_B_16_Weights.DEFAULT rồi thay heads.head cho số lớp mới
    vit_ref = tv_models.vit_b_16(weights=None, num_classes=num_classes).eval()
    with torch.no_grad():
        ref_out = vit_ref(torch.zeros(1, 3, 224, 224))
    n_layers = len(vit_ref.encoder.layers)
    n_heads = vit_ref.encoder.layers[0].self_attention.num_heads
    head = vit_ref.heads.head
    print(f"patch {vit_ref.patch_size}, {vit_ref.seq_length} token, d = {vit_ref.hidden_dim}")
    print(f"{n_layers} khối encoder, {n_heads} head mỗi khối")
    print(f"Tham số: {sum(p.numel() for p in vit_ref.parameters()):,}")
    print(f"heads.head: Linear({head.in_features}, {head.out_features})")
    print(f"Ảnh (1, 3, 224, 224) -> logits {tuple(ref_out.shape)}")
    return {"seq_length": vit_ref.seq_length, "layers": n_layers}


# === SNIPPET: main_run | Chạy toàn bộ ví dụ ===
def main() -> None:
    set_seed(SEED)
    demo_patch_embedding_equivalence()
    verify_hand_worked_vit()
    torchvision_vit_check()
    run_experiments()


if __name__ == "__main__":
    main()
