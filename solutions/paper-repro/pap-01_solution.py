"""Lời giải tham khảo PAP-01 (Dạng A-D): Đọc paper 3 lượt, kiểm định bảng SNR và biểu đồ cắt trục."""

from __future__ import annotations

import numpy as np
import pandas as pd


def audit_paper_table_row(
    prop_mean: float,
    prop_std: float,
    base_mean: float,
    base_std: float,
) -> dict[str, object]:
    """Dạng B/D: Tính biên độ cải thiện, SNR = margin / sqrt(s1^2 + s2^2) và gắn cờ đỏ nếu thiếu std."""
    if prop_std <= 0.0 or base_std <= 0.0:
        return {"margin": round(prop_mean - base_mean, 3), "snr": None, "verdict": "RED_FLAG_NO_STD"}
    margin = prop_mean - base_mean
    comb_std = float(np.sqrt(prop_std ** 2 + base_std ** 2))
    snr = margin / comb_std
    verdict = "SIGNIFICANT_GAIN" if snr >= 1.0 else "WITHIN_NOISE"
    return {"margin": round(margin, 3), "snr": round(snr, 2), "verdict": verdict}


def measure_truncated_axis_distortion(
    val_base: float,
    val_prop: float,
    y_min_truncated: float,
) -> dict[str, float]:
    """Dạng A/D: Đo tỷ lệ phóng đại thị giác khi biểu đồ cắt trục tung tại y_min_truncated."""
    if y_min_truncated >= val_base:
        raise ValueError("y_min_truncated phải nhỏ hơn val_base.")
    true_gain_pct = 100.0 * (val_prop - val_base) / val_base
    visual_ratio = (val_prop - y_min_truncated) / (val_base - y_min_truncated)
    return {
        "true_diff_pp": round(val_prop - val_base, 2),
        "true_gain_pct": round(true_gain_pct, 2),
        "visual_bar_ratio": round(visual_ratio, 2),
    }


def summarize_multiseed_scores(seed_scores: list[float]) -> dict[str, float]:
    """Dạng C: Tránh chọn cherry-pick max(seed_scores); báo cáo mean, std và khoảng dao động."""
    arr = np.asarray(seed_scores, dtype=np.float64)
    return {
        "mean": round(float(np.mean(arr)), 4),
        "std": round(float(np.std(arr)), 4),
        "cherrypick_bias": round(float(np.max(arr) - np.mean(arr)), 4),
    }


if __name__ == "__main__":
    print("EX1_noise:", audit_paper_table_row(84.8, 0.7, 84.5, 0.5))
    print("EX1_sig:", audit_paper_table_row(86.9, 0.4, 84.5, 0.5))
    print("EX1_nostd:", audit_paper_table_row(85.1, 0.0, 84.5, 0.5))
    print("EX2_chart:", measure_truncated_axis_distortion(84.2, 85.4, 83.0))
    print("EX3_seeds:", summarize_multiseed_scores([0.826, 0.8311, 0.8205, 0.827, 0.8259]))
