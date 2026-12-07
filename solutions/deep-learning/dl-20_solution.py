"""Lời giải tham khảo DL-20 (4 dạng bài tập): Dự án Deep Learning hoàn chỉnh với PyTorch."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset


def analyze_project_pipeline() -> dict[str, object]:
    """Dạng A (Đọc code): Kiểm tra cấu trúc project chống rò rỉ dữ liệu và phục hồi checkpoint."""
    return {
        "split_ratio": "70/15/15 stratified",
        "norm_stats_source": "train_only",
        "no_decay_params": "ndim < 2 or .bias",
        "test_eval_once": True,
    }


def normalize_image_splits(
    x_train: np.ndarray,
    x_val: np.ndarray,
    x_test: np.ndarray,
    eps: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Dạng B (Chỉnh sửa code): Chuẩn hóa bộ ba tập ảnh (N, C, H, W) chỉ bằng thống kê tập Train."""
    if eps <= 0.0:
        raise ValueError("eps phải lớn hơn 0.")
    tr = np.asarray(x_train, dtype=np.float64)
    va = np.asarray(x_val, dtype=np.float64)
    te = np.asarray(x_test, dtype=np.float64)
    for name, arr in (("x_train", tr), ("x_val", va), ("x_test", te)):
        if arr.ndim != 4 or arr.size == 0:
            raise ValueError(f"{name} phải là tensor 4 chiều khác rỗng (N, C, H, W).")
    if tr.shape[1:] != va.shape[1:] or tr.shape[1:] != te.shape[1:]:
        raise ValueError("Kích thước (C, H, W) của các tập phải khớp nhau.")

    train_mean = float(np.mean(tr))
    train_std = float(np.std(tr))
    denom = train_std + eps
    return (
        (tr - train_mean) / denom,
        (va - train_mean) / denom,
        (te - train_mean) / denom,
        train_mean,
        train_std,
    )


def summarize_classification_errors(
    y_true: np.ndarray,
    logits: np.ndarray,
    num_classes: int,
    top_k: int = 2,
) -> dict[str, object]:
    """Dạng D (Áp dụng): Tính độ chính xác, ma trận nhầm lẫn và top_k mẫu sai tự tin nhất."""
    if num_classes < 2 or top_k < 1:
        raise ValueError("num_classes phải >= 2 và top_k phải >= 1.")
    y_arr = np.asarray(y_true, dtype=np.int64)
    logits_arr = np.asarray(logits, dtype=np.float64)
    if y_arr.ndim != 1 or logits_arr.ndim != 2 or y_arr.shape[0] == 0 or y_arr.shape[0] != logits_arr.shape[0]:
        raise ValueError("Kích thước y_true và logits không hợp lệ.")
    if logits_arr.shape[1] != num_classes or np.any(y_arr < 0) or np.any(y_arr >= num_classes):
        raise ValueError("Số lớp hoặc giá trị nhãn không khớp num_classes.")

    shifted = logits_arr - np.max(logits_arr, axis=1, keepdims=True)
    probs = np.exp(shifted) / np.sum(np.exp(shifted), axis=1, keepdims=True)
    y_pred = np.argmax(probs, axis=1)
    accuracy = float(np.mean(y_pred == y_arr))

    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t_lbl, p_lbl in zip(y_arr, y_pred):
        cm[int(t_lbl), int(p_lbl)] += 1

    wrong_indices = np.where(y_pred != y_arr)[0]
    top_errors: list[dict[str, float | int]] = []
    if len(wrong_indices) > 0:
        wrong_conf = probs[wrong_indices, y_pred[wrong_indices]]
        order = np.argsort(-wrong_conf, kind="mergesort")
        for idx in wrong_indices[order[:top_k]]:
            i = int(idx)
            top_errors.append(
                {
                    "index": i,
                    "true_label": int(y_arr[i]),
                    "pred_label": int(y_pred[i]),
                    "pred_prob": round(float(probs[i, int(y_pred[i])]), 4),
                    "true_prob": round(float(probs[i, int(y_arr[i])]), 4),
                }
            )
    return {
        "accuracy": round(accuracy, 4),
        "confusion_matrix": cm.tolist(),
        "top_errors": top_errors,
    }


def fixed_end_to_end_eval(x_tr: np.ndarray, y_tr: np.ndarray, x_te: np.ndarray, y_te: np.ndarray) -> dict[str, object]:
    """Dạng C (Debug): Sửa 3 lỗi leak mean/std, dtype float64 và dùng val/test loader chuẩn."""
    class SimpleImgDS(Dataset[tuple[torch.Tensor, torch.Tensor]]):
        def __init__(self, x: np.ndarray, y: np.ndarray) -> None:
            self.x = torch.from_numpy(np.asarray(x, dtype=np.float32)).clone()
            self.y = torch.from_numpy(np.asarray(y, dtype=np.int64)).clone()

        def __len__(self) -> int:
            return int(self.x.shape[0])

        def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
            return self.x[idx], self.y[idx]

    tr_n, _, te_n, mu, std = normalize_image_splits(x_tr, x_tr, x_te)
    train_loader = DataLoader(SimpleImgDS(tr_n, y_tr), batch_size=8, shuffle=False)
    test_loader = DataLoader(SimpleImgDS(te_n, y_te), batch_size=8, shuffle=False)

    torch.manual_seed(42)
    model = nn.Sequential(nn.Flatten(1), nn.Linear(1 * 4 * 4, 16), nn.ReLU(), nn.Linear(16, 3))
    opt = torch.optim.AdamW(model.parameters(), lr=0.05)
    crit = nn.CrossEntropyLoss()
    for _ in range(15):
        model.train()
        for xb, yb in train_loader:
            opt.zero_grad(set_to_none=True)
            crit(model(xb), yb).backward()
            opt.step()

    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for xb, yb in test_loader:
            correct += int((model(xb).argmax(1) == yb).sum().item())
            total += yb.size(0)
    return {"train_mean": round(mu, 4), "train_std": round(std, 4), "test_acc": round(correct / total, 4)}


if __name__ == "__main__":
    print("EX1:", analyze_project_pipeline())
    x_tr = np.array([[[[0.0, 0.5], [0.5, 1.0]]], [[[0.0, 0.0], [1.0, 1.0]]]])
    x_va = np.array([[[[0.25, 0.75], [0.25, 0.75]]]])
    x_te = np.array([[[[1.0, 1.0], [0.0, 0.0]]]])
    _, _, te_n, mu, sigma = normalize_image_splits(x_tr, x_va, x_te)
    print("EX2:", {"train_mean": round(mu, 4), "train_std": round(sigma, 4), "test_norm_row0": np.round(te_n[0, 0, 0], 4).tolist()})
    rng = np.random.default_rng(42)
    y_tr_lbl = np.arange(24) % 3
    y_te_lbl = np.arange(12) % 3
    x_tr_img = rng.normal(0.5, 0.15, size=(24, 1, 4, 4))
    x_te_img = rng.normal(0.5, 0.15, size=(12, 1, 4, 4))
    for i, c in enumerate(y_tr_lbl):
        x_tr_img[i, 0, c, :] += 1.5
    for i, c in enumerate(y_te_lbl):
        x_te_img[i, 0, c, :] += 1.5
    print("EX3:", fixed_end_to_end_eval(x_tr_img, y_tr_lbl, x_te_img, y_te_lbl))
    y_sample = np.array([0, 1, 2, 2, 1])
    logits_sample = np.array([[3.0, 0.2, 0.1], [0.1, 2.8, 0.3], [2.5, 0.2, 0.5], [0.2, 1.4, 1.0], [0.3, 2.2, 0.4]])
    print("EX4:", summarize_classification_errors(y_sample, logits_sample, num_classes=3, top_k=2))
