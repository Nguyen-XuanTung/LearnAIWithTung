"""Lời giải tham khảo DL-05 (4 dạng bài tập): Hàm mất mát PyTorch."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]


def analyze_loss_contracts() -> dict[str, object]:
    """Dạng A (Đọc code): Kiểm tra hợp đồng dtype, shape và ignore_index của hàm loss PyTorch."""
    return {
        "ce_target_dtype": "torch.long",
        "ce_target_shape": "(N,)",
        "pad_ignore_index": -100,
        "needs_softmax_before_ce": False,
    }


def compute_weighted_bce_and_seq_ce(
    logits_bin: torch.Tensor,
    targets_bin: torch.Tensor,
    seq_logits: torch.Tensor,
    seq_targets: torch.Tensor,
) -> dict[str, float]:
    """Dạng B (Chỉnh sửa code): Tính BCEWithLogitsLoss có pos_weight và CrossEntropyLoss có ignore_index."""
    n_pos = float((targets_bin == 1.0).sum().item())
    n_neg = float((targets_bin == 0.0).sum().item())
    pos_weight = torch.tensor([n_neg / max(n_pos, 1.0)], dtype=torch.float32)

    bce_val = float(nn.BCEWithLogitsLoss(pos_weight=pos_weight)(logits_bin, targets_bin).item())
    num_classes = seq_logits.shape[-1]
    ce_val = float(
        nn.CrossEntropyLoss(ignore_index=-100, label_smoothing=0.1)(
            seq_logits.reshape(-1, num_classes),
            seq_targets.reshape(-1),
        ).item()
    )
    return {
        "pos_weight": round(float(pos_weight.item()), 4),
        "weighted_bce": round(bce_val, 4),
        "seq_ce_smooth": round(ce_val, 4),
    }


def fixed_loss_bugs(
    logits_mc: torch.Tensor,
    y_mc: np.ndarray,
    logits_bin: torch.Tensor,
    y_bin: np.ndarray,
) -> dict[str, float]:
    """Dạng C (Debug): Sửa 3 lỗi target dtype, lệch shape BCE và Double Softmax."""
    # 1. CrossEntropyLoss yêu cầu nhãn 1D torch.long và nhận raw logits trực tiếp
    y_mc_t = torch.from_numpy(np.asarray(y_mc, dtype=np.int64)).reshape(-1)
    ce_loss = float(nn.CrossEntropyLoss()(logits_mc, y_mc_t).item())

    # 2. BCEWithLogitsLoss yêu cầu target float32 cùng shape (N, 1) với logits
    y_bin_t = torch.from_numpy(np.asarray(y_bin, dtype=np.float32)).reshape(-1, 1)
    bce_loss = float(nn.BCEWithLogitsLoss()(logits_bin, y_bin_t).item())
    return {
        "ce_loss": round(ce_loss, 4),
        "bce_loss": round(bce_loss, 4),
    }


def compare_regression_losses_insurance(df: pd.DataFrame) -> dict[str, float]:
    """Dạng D (So sánh): So sánh MSE, L1 và SmoothL1 trên dự đoán mẫu có thêm 1 điểm ngoại lai."""
    y_true = torch.from_numpy(df["charges_million"].to_numpy(dtype=np.float32)[:20])
    torch.manual_seed(42)
    y_pred = y_true + torch.randn_like(y_true) * 1.5
    y_pred_outlier = y_pred.clone()
    y_pred_outlier[0] += 25.0  # Giả lập 1 ca chi phí y tế dự đoán lệch mạnh

    return {
        "mse_outlier": round(float(nn.MSELoss()(y_pred_outlier, y_true).item()), 4),
        "l1_outlier": round(float(nn.L1Loss()(y_pred_outlier, y_true).item()), 4),
        "smooth_l1_outlier": round(float(nn.SmoothL1Loss(beta=1.0)(y_pred_outlier, y_true).item()), 4),
    }


if __name__ == "__main__":
    print("EX1:", analyze_loss_contracts())
    print(
        "EX2:",
        compute_weighted_bce_and_seq_ce(
            torch.tensor([[1.2], [-0.5], [0.3], [-1.8], [-0.9]]),
            torch.tensor([[1.0], [0.0], [0.0], [0.0], [0.0]]),
            torch.tensor([[[2.0, 0.5, -1.0], [0.1, 2.0, 0.2], [5.0, 5.0, 5.0]]]),
            torch.tensor([[0, 1, -100]], dtype=torch.long),
        ),
    )
    print(
        "EX3:",
        fixed_loss_bugs(
            torch.tensor([[2.0, 0.5, -0.5], [0.2, 1.8, 0.1]]),
            np.array([0, 1], dtype=np.float64),
            torch.tensor([[1.5], [-2.0]]),
            np.array([1, 0], dtype=np.int64),
        ),
    )
    df_ins = pd.read_csv(ROOT / "datasets" / "medical_insurance.csv")
    print("EX4:", compare_regression_losses_insurance(df_ins))
