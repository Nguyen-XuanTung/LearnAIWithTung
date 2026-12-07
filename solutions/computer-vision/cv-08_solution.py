"""Lời giải bài tập CV-08: Chuẩn hóa ảnh BGR->RGB và đánh giá Top-k, Macro-F1, phân tích sai số."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def bgr_uint8_to_nchw_float32(
    images_bgr: np.ndarray,
    mean: tuple[float, float, float] | np.ndarray = (0.485, 0.456, 0.406),
    std: tuple[float, float, float] | np.ndarray = (0.229, 0.224, 0.225),
) -> np.ndarray:
    """Chuyển ảnh BGR (H, W, 3) hoặc (N, H, W, 3) uint8 sang tensor RGB (N, 3, H, W) float32."""
    arr = np.asarray(images_bgr)
    if arr.ndim == 3:
        arr = arr[np.newaxis, ...]
    if arr.ndim != 4 or arr.shape[0] == 0 or arr.shape[1] == 0 or arr.shape[2] == 0 or arr.shape[-1] != 3:
        raise ValueError("images_bgr phải có dạng (H, W, 3) hoặc (N, H, W, 3) khác rỗng.")
    if arr.dtype != np.uint8:
        raise ValueError("images_bgr phải có kiểu uint8 trong đoạn [0, 255].")

    mean_arr = np.asarray(mean, dtype=np.float32)
    std_arr = np.asarray(std, dtype=np.float32)
    if mean_arr.shape != (3,) or std_arr.shape != (3,) or np.any(std_arr <= 0):
        raise ValueError("mean và std phải có dạng (3,) và mọi phần tử std > 0.")

    # Đảo thứ tự kênh từ BGR sang RGB mà không phụ thuộc vị trí hàm ngoài
    rgb_float = arr[..., ::-1].astype(np.float32) / 255.0
    nchw = np.transpose(rgb_float, (0, 3, 1, 2))
    return (nchw - mean_arr.reshape(1, 3, 1, 1)) / std_arr.reshape(1, 3, 1, 1)


def evaluate_topk_and_errors(
    logits: np.ndarray,
    targets: np.ndarray,
    k: int = 2,
    top_errors: int = 3,
) -> dict[str, object]:
    """Tính Cross-Entropy, Top-1, Top-k, Confusion Matrix, Macro-F1 và lọc mẫu sai tự tin cao."""
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(targets, dtype=np.int64)

    if z.ndim != 2 or z.shape[0] == 0 or z.shape[1] < 2:
        raise ValueError("logits phải có dạng (N, C) với N >= 1 và C >= 2.")
    n_samples, n_classes = z.shape
    if y.shape != (n_samples,) or np.any(y < 0) or np.any(y >= n_classes):
        raise ValueError("targets phải là vector 1 chiều độ dài N nằm trong [0, C - 1].")
    if not (1 <= k <= n_classes):
        raise ValueError("k phải thỏa mãn 1 <= k <= C.")
    if top_errors < 0:
        raise ValueError("top_errors phải >= 0.")

    shifted = z - np.max(z, axis=1, keepdims=True)
    exp_z = np.exp(shifted)
    probs = exp_z / np.sum(exp_z, axis=1, keepdims=True)
    log_probs = shifted - np.log(np.sum(exp_z, axis=1, keepdims=True))
    ce_loss = float(-np.mean(log_probs[np.arange(n_samples), y]))

    preds = np.argmax(probs, axis=1)
    top1_acc = float(np.mean(preds == y))

    topk_indices = np.argsort(-probs, axis=1, kind="stable")[:, :k]
    topk_hits = np.any(topk_indices == y[:, np.newaxis], axis=1)
    topk_acc = float(np.mean(topk_hits))

    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    for true_lbl, pred_lbl in zip(y, preds):
        cm[true_lbl, pred_lbl] += 1

    f1_scores = []
    for c in range(n_classes):
        tp = cm[c, c]
        fp = int(np.sum(cm[:, c]) - tp)
        fn = int(np.sum(cm[c, :]) - tp)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        f1_scores.append(float(f1))
    macro_f1 = float(np.mean(f1_scores))

    wrong_indices = np.where(preds != y)[0]
    errors_sorted = sorted(
        (
            {
                "index": int(idx),
                "true": int(y[idx]),
                "pred": int(preds[idx]),
                "pred_prob": round(float(probs[idx, preds[idx]]), 4),
                "true_prob": round(float(probs[idx, y[idx]]), 4),
            }
            for idx in wrong_indices
        ),
        key=lambda item: (-item["pred_prob"], item["index"]),
    )

    return {
        "loss": round(ce_loss, 4),
        "top1_acc": round(top1_acc, 4),
        "topk_acc": round(topk_acc, 4),
        "macro_f1": round(macro_f1, 4),
        "confusion_matrix": cm.tolist(),
        "top_errors": errors_sorted[:top_errors],
    }


if __name__ == "__main__":
    patch_bgr = np.full((5, 5, 3), fill_value=[120, 60, 30], dtype=np.uint8)
    patch_bgr[1:4, 1:4] = np.array([20, 40, 220], dtype=np.uint8)
    tensor_out = bgr_uint8_to_nchw_float32(patch_bgr)

    logits_sample = np.array(
        [
            [2.0, 1.0, 0.0],
            [1.0, 3.0, 0.0],
            [2.0, 0.0, 1.0],
            [0.0, 1.0, 2.0],
            [3.0, 1.0, 0.0],
        ],
        dtype=np.float64,
    )
    targets_sample = np.array([0, 1, 2, 1, 2], dtype=np.int64)
    metrics = evaluate_topk_and_errors(logits_sample, targets_sample, k=2, top_errors=2)

    print("nchw_shape:", tensor_out.shape)
    print("center_rgb_norm:", [round(float(v), 4) for v in tensor_out[0, :, 2, 2]])
    print("top1_acc:", metrics["top1_acc"])
    print("topk_acc:", metrics["topk_acc"])
    print("macro_f1:", metrics["macro_f1"])
    print("top_errors:", metrics["top_errors"])


def analyze_confusion_matrix_errors(
    cm: np.ndarray,
    class_names: list[str],
) -> dict[str, object]:
    """Tính Precision/Recall/F1 từng lớp từ ma trận nhầm lẫn và tìm cặp lớp nhầm nhau nhiều nhất."""
    mat = np.asarray(cm, dtype=np.int64)
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1] or mat.shape[0] != len(class_names):
        raise ValueError("Ma trận nhầm lẫn phải vuông và khớp độ dài class_names.")
    f1s: dict[str, float] = {}
    for i, name in enumerate(class_names):
        tp = int(mat[i, i])
        fp = int(mat[:, i].sum() - tp)
        fn = int(mat[i, :].sum() - tp)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1s[name] = round((2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0, 4)

    off_diag = mat.copy()
    np.fill_diagonal(off_diag, -1)
    r_idx, c_idx = np.unravel_index(int(np.argmax(off_diag)), off_diag.shape)
    return {
        "per_class_f1": f1s,
        "macro_f1": round(float(np.mean(list(f1s.values()))), 4),
        "worst_confusion": (class_names[int(r_idx)], class_names[int(c_idx)], int(off_diag[r_idx, c_idx])),
    }


def fixed_classification_eval_step(
    logits_np: np.ndarray,
    targets_np: np.ndarray,
) -> dict[str, float]:
    """Sửa lỗi đưa Softmax vào CrossEntropyLoss: truyền thẳng raw logits và đánh giá Top-1."""
    z = torch.tensor(logits_np, dtype=torch.float32)
    y = torch.tensor(targets_np, dtype=torch.long)
    ce_loss = float(F.cross_entropy(z, y).item())
    top1 = float((z.argmax(dim=1) == y).float().mean().item())
    return {"ce_loss": round(ce_loss, 4), "top1_acc": round(top1, 4)}


if __name__ == "__main__":
    cm_ex2 = np.array([[11, 0, 10], [0, 18, 2], [13, 0, 7]], dtype=np.int64)
    print("ex2:", analyze_confusion_matrix_errors(cm_ex2, ["red_circle", "blue_circle", "red_square"]))
    print("ex3:", fixed_classification_eval_step(logits_sample, targets_sample))
