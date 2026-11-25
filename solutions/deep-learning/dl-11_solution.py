"""Lời giải bài tập DL-11: Tính độ lệch chuẩn khởi tạo Xavier/He và cắt chuẩn L2 cho gradient."""

from __future__ import annotations

import numpy as np


def compute_init_std(fan_in: int, fan_out: int, mode: str = "he") -> float:
    """Tính độ lệch chuẩn lý thuyết cho phân phối chuẩn theo quy tắc Xavier hoặc He."""
    if isinstance(fan_in, bool) or isinstance(fan_out, bool) or not isinstance(fan_in, int) or not isinstance(fan_out, int) or fan_in <= 0 or fan_out <= 0:
        raise ValueError("fan_in và fan_out phải là số nguyên dương >= 1.")

    normalized_mode = mode.strip().lower()
    if normalized_mode == "xavier":
        # Cân bằng phương sai lượt xuôi (1/fan_in) và lượt ngược (1/fan_out)
        std = float(np.sqrt(2.0 / (fan_in + fan_out)))
    elif normalized_mode == "he":
        # Bù hệ số 2 cho hàm ReLU do một nửa đầu vào âm bị cắt về 0
        std = float(np.sqrt(2.0 / fan_in))
    else:
        raise ValueError(f"Chế độ khởi tạo '{mode}' không hợp lệ. Chỉ nhận 'xavier' hoặc 'he'.")

    return round(std, 6)


def clip_gradients_l2(
    grads: list[np.ndarray], max_norm: float = 1.0
) -> tuple[list[np.ndarray], float, float]:
    """Cắt gradient theo chuẩn L2 toàn cục để ngăn bùng nổ gradient nhưng giữ nguyên hướng."""
    if max_norm <= 0.0:
        raise ValueError("max_norm phải lớn hơn 0.")
    if not isinstance(grads, (list, tuple)) or len(grads) == 0:
        raise ValueError("grads phải là danh sách không rỗng các mảng NumPy.")

    arrays = [np.asarray(g, dtype=np.float64) for g in grads]
    if any(arr.size == 0 for arr in arrays):
        raise ValueError("Không được chứa mảng gradient rỗng trong grads.")

    total_norm = float(np.sqrt(sum(float(np.sum(arr ** 2)) for arr in arrays)))

    if total_norm > max_norm:
        scale = max_norm / total_norm
        clipped = [arr * scale for arr in arrays]
    else:
        clipped = [arr.copy() for arr in arrays]

    new_norm = float(np.sqrt(sum(float(np.sum(arr ** 2)) for arr in clipped)))
    rounded_clipped = [np.round(arr, 6) for arr in clipped]
    return rounded_clipped, round(total_norm, 6), round(new_norm, 6)


if __name__ == "__main__":
    print("std_xavier(128, 64) =", compute_init_std(128, 64, mode="xavier"))
    print("std_he(128, 64) =", compute_init_std(128, 64, mode="he"))

    g1 = np.array([[3.0, 0.0], [0.0, 4.0]])
    g2 = np.array([12.0])
    clipped_list, norm_before, norm_after = clip_gradients_l2([g1, g2], max_norm=2.6)
    print(f"norm_before = {norm_before} | norm_after = {norm_after}")
    print("clipped[0] =", clipped_list[0].tolist())
    print("clipped[1] =", clipped_list[1].tolist())
