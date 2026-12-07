"""Lời giải bài tập CV-15: Patch Embedding từ ảnh BGR và bước Multi-Head Self-Attention Pre-LN trong ViT."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torchvision.models as tv_models


def bgr_uint8_to_patch_tokens(
    image_bgr: np.ndarray,
    patch_size: int,
    proj_weight: np.ndarray,
    proj_bias: np.ndarray | None = None,
) -> np.ndarray:
    """Chuyển ảnh BGR (H, W, 3) uint8 sang RGB, cắt patch kích thước P x P và chiếu thành (N_p, d_model)."""
    img = np.asarray(image_bgr)
    if img.ndim != 3 or img.shape[0] == 0 or img.shape[1] == 0 or img.shape[2] != 3:
        raise ValueError("image_bgr phải có dạng (H, W, 3) khác rỗng.")
    if img.dtype != np.uint8:
        raise ValueError("image_bgr phải có kiểu uint8 trong đoạn [0, 255].")
    if not isinstance(patch_size, (int, np.integer)) or patch_size < 1:
        raise ValueError("patch_size phải là số nguyên >= 1.")

    h, w, _ = img.shape
    if h % patch_size != 0 or w % patch_size != 0:
        raise ValueError("Chiều cao H và chiều rộng W phải chia hết cho patch_size.")

    patch_dim = 3 * int(patch_size) * int(patch_size)
    w_proj = np.asarray(proj_weight, dtype=np.float32)
    if w_proj.ndim != 2 or w_proj.shape[0] != patch_dim or w_proj.shape[1] < 1:
        raise ValueError(f"proj_weight phải có dạng ({patch_dim}, d_model) với d_model >= 1.")

    d_model = w_proj.shape[1]
    if proj_bias is not None:
        b_proj = np.asarray(proj_bias, dtype=np.float32)
        if b_proj.shape != (d_model,):
            raise ValueError(f"proj_bias phải có dạng ({d_model},).")
    else:
        b_proj = np.zeros((d_model,), dtype=np.float32)

    # Đảo BGR -> RGB, chuẩn hóa [0, 1] float32 và chuyển sang (C, H, W) để khớp quy ước Conv2d PyTorch
    rgb_chw = np.transpose(img[..., ::-1].astype(np.float32) / 255.0, (2, 0, 1))
    gh, gw = h // int(patch_size), w // int(patch_size)
    patches = (
        rgb_chw.reshape(3, gh, int(patch_size), gw, int(patch_size))
        .transpose(1, 3, 0, 2, 4)
        .reshape(gh * gw, patch_dim)
    )
    return (patches @ w_proj + b_proj).astype(np.float32)


def vit_preln_attention_step(
    patch_tokens: np.ndarray,
    cls_token: np.ndarray,
    pos_embed: np.ndarray,
    w_q: np.ndarray,
    w_k: np.ndarray,
    w_v: np.ndarray,
    w_o: np.ndarray,
    num_heads: int,
    eps: float = 1e-5,
) -> dict[str, object]:
    """Ghép [CLS], cộng Positional Embedding, tính Pre-LN Multi-Head Self-Attention và kết nối Residual."""
    p_tok = np.asarray(patch_tokens, dtype=np.float64)
    c_tok = np.asarray(cls_token, dtype=np.float64)
    pos = np.asarray(pos_embed, dtype=np.float64)

    if p_tok.ndim != 2 or p_tok.shape[0] < 1 or p_tok.shape[1] < 1:
        raise ValueError("patch_tokens phải có dạng (N_p, d_model) với N_p >= 1, d_model >= 1.")
    n_patches, d_model = p_tok.shape
    seq_len = 1 + n_patches

    if c_tok.shape != (1, d_model):
        raise ValueError(f"cls_token phải có dạng (1, {d_model}).")
    if pos.shape != (seq_len, d_model):
        raise ValueError(f"pos_embed phải có dạng ({seq_len}, {d_model}).")
    if not isinstance(num_heads, (int, np.integer)) or num_heads < 1 or d_model % int(num_heads) != 0:
        raise ValueError("num_heads phải là số nguyên >= 1 và là ước của d_model.")
    if eps <= 0:
        raise ValueError("eps phải > 0.")

    wq = np.asarray(w_q, dtype=np.float64)
    wk = np.asarray(w_k, dtype=np.float64)
    wv = np.asarray(w_v, dtype=np.float64)
    wo = np.asarray(w_o, dtype=np.float64)
    for mat_name, mat in (("w_q", wq), ("w_k", wk), ("w_v", wv), ("w_o", wo)):
        if mat.shape != (d_model, d_model):
            raise ValueError(f"{mat_name} phải có dạng ({d_model}, {d_model}).")

    tokens = np.vstack([c_tok, p_tok]) + pos  # (1 + N_p, d_model)

    # Pre-LN theo trục đặc trưng cuối
    mean = np.mean(tokens, axis=-1, keepdims=True)
    var = np.var(tokens, axis=-1, keepdims=True)
    normed = (tokens - mean) / np.sqrt(var + eps)

    h = int(num_heads)
    d_k = d_model // h
    q = (normed @ wq).reshape(seq_len, h, d_k).transpose(1, 0, 2)  # (h, T, d_k)
    k = (normed @ wk).reshape(seq_len, h, d_k).transpose(1, 0, 2)
    v = (normed @ wv).reshape(seq_len, h, d_k).transpose(1, 0, 2)

    scores = np.matmul(q, k.transpose(0, 2, 1)) / np.sqrt(float(d_k))
    shifted = scores - np.max(scores, axis=-1, keepdims=True)
    exp_s = np.exp(shifted)
    attn_weights = exp_s / np.sum(exp_s, axis=-1, keepdims=True)  # (h, T, T)

    context = np.matmul(attn_weights, v).transpose(1, 0, 2).reshape(seq_len, d_model)
    mha_out = context @ wo
    out_tokens = tokens + mha_out

    return {
        "out_tokens": np.round(out_tokens, 4).tolist(),
        "cls_attn_weights": np.round(attn_weights[:, 0, :], 4).tolist(),
    }


if __name__ == "__main__":
    img_bgr = np.zeros((4, 4, 3), dtype=np.uint8)
    img_bgr[0, 0] = [0, 0, 255]  # Patch 0: Đỏ (R=1.0)
    img_bgr[0, 2] = [0, 255, 0]  # Patch 1: Lục (G=1.0)
    img_bgr[2, 0] = [255, 0, 0]  # Patch 2: Lam (B=1.0)

    w_e = np.zeros((12, 4), dtype=np.float32)
    w_e[0] = [0.5, 0.5, -0.5, -0.5]
    w_e[4] = [0.5, -0.5, 0.5, -0.5]
    w_e[8] = [-0.5, 0.5, 0.5, -0.5]

    p_tokens = bgr_uint8_to_patch_tokens(img_bgr, patch_size=2, proj_weight=w_e)
    cls_tok = np.array([[0.5, 0.5, -0.5, -0.5]], dtype=np.float64)
    pos_emb = np.array(
        [
            [0.5, 0.5, -0.5, -0.5],
            [0.5, 0.5, -0.5, -0.5],
            [0.5, -0.5, 0.5, -0.5],
            [-0.5, 0.5, 0.5, -0.5],
            [1.0, -1.0, -1.0, 1.0],
        ],
        dtype=np.float64,
    )
    eye4 = np.eye(4, dtype=np.float64)
    res = vit_preln_attention_step(
        p_tokens, cls_tok, pos_emb, w_q=eye4, w_k=eye4, w_v=eye4, w_o=eye4, num_heads=2
    )
    print("patch_tokens_shape:", p_tokens.shape)
    print("patch_tokens:", np.round(p_tokens, 4).tolist())
    print("cls_attn_head0:", res["cls_attn_weights"][0])
    print("cls_out:", res["out_tokens"][0])


def adapt_vit_b16_head_offline(num_classes: int = 5) -> dict[str, object]:
    """Khởi tạo torchvision ViT-B/16 (weights=None), thay model.heads.head và kiểm tra shape đầu ra."""
    vit = tv_models.vit_b_16(weights=None)
    vit.heads.head = nn.Linear(vit.heads.head.in_features, num_classes)
    vit.eval()
    with torch.no_grad():
        logits = vit(torch.zeros((1, 3, 224, 224), dtype=torch.float32))
    total_params = sum(p.numel() for p in vit.parameters())
    return {"logits_shape": tuple(logits.shape), "total_params": int(total_params)}


def compute_vit_sequence_stats(img_h: int, img_w: int, patch_size: int) -> dict[str, int]:
    """Tính số patch token N_p, tổng độ dài chuỗi T (gồm [CLS]) và số phần tử ma trận chú ý T^2."""
    if img_h <= 0 or img_w <= 0 or patch_size <= 0 or img_h % patch_size != 0 or img_w % patch_size != 0:
        raise ValueError("H và W phải dương và chia hết cho patch_size.")
    n_patches = (img_h // patch_size) * (img_w // patch_size)
    seq_len = 1 + n_patches
    return {"n_patches": n_patches, "seq_len": seq_len, "attn_elements_per_head": seq_len * seq_len}


if __name__ == "__main__":
    print("ex2:", adapt_vit_b16_head_offline(num_classes=5))
    print("ex3_224_p16:", compute_vit_sequence_stats(224, 224, 16))
