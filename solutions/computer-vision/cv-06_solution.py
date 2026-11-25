"""Lời giải bài tập CV-06: Đáp ứng góc Harris 5x5 và đối khớp theo tỷ lệ Lowe."""

from __future__ import annotations

import numpy as np


def harris_center_response(
    patch_5x5: np.ndarray, k: float = 0.04
) -> tuple[float, float, float, float]:
    """Tính Sxx, Syy, Sxy và đáp ứng Harris R tại cửa sổ 3x3 trung tâm của patch 5x5."""
    arr = np.asarray(patch_5x5, dtype=np.float64)
    if arr.ndim != 2 or arr.shape != (5, 5):
        raise ValueError("patch_5x5 phải là ma trận 2 chiều kích thước (5, 5).")
    if not (0.0 < float(k) < 0.25):
        raise ValueError("Tham số Harris k phải nằm trong khoảng (0.0, 0.25).")

    # Đạo hàm sai phân trung tâm trên vùng 3x3 bên trong (hàng 1..3, cột 1..3)
    ix = 0.5 * (arr[1:4, 2:5] - arr[1:4, 0:3])
    iy = 0.5 * (arr[2:5, 1:4] - arr[0:3, 1:4])

    sxx = float(np.sum(ix * ix))
    syy = float(np.sum(iy * iy))
    sxy = float(np.sum(ix * iy))

    det_m = sxx * syy - sxy * sxy
    trace_m = sxx + syy
    response_r = det_m - float(k) * (trace_m ** 2)
    return round(sxx, 6), round(syy, 6), round(sxy, 6), round(response_r, 6)


def lowe_ratio_match(
    desc_query: np.ndarray,
    desc_train: np.ndarray,
    metric: str = "l2",
    ratio: float = 0.75,
) -> list[tuple[int, int, float]]:
    """Đối khớp đặc trưng bằng 2 láng giềng gần nhất và kiểm tra tỷ lệ Lowe d1 < ratio * d2."""
    q_arr = np.asarray(desc_query)
    t_arr = np.asarray(desc_train)

    if q_arr.ndim != 2 or t_arr.ndim != 2:
        raise ValueError("desc_query và desc_train phải là mảng 2 chiều.")
    if q_arr.shape[0] < 1 or t_arr.shape[0] < 2:
        raise ValueError("Cần ít nhất 1 vector truy vấn và 2 vector tham chiếu để kiểm tra tỷ lệ Lowe.")
    if q_arr.shape[1] != t_arr.shape[1] or q_arr.shape[1] == 0:
        raise ValueError("Số chiều đặc trưng của desc_query và desc_train phải bằng nhau và > 0.")
    if not (0.0 < float(ratio) < 1.0):
        raise ValueError("Ngưỡng tỷ lệ Lowe phải nằm trong khoảng (0.0, 1.0).")

    if metric == "l2":
        q_f = q_arr.astype(np.float64)
        t_f = t_arr.astype(np.float64)
        diff = q_f[:, None, :] - t_f[None, :, :]
        dists = np.sqrt(np.sum(diff * diff, axis=2))
    elif metric == "hamming":
        if not (np.all((q_arr == 0) | (q_arr == 1)) and np.all((t_arr == 0) | (t_arr == 1))):
            raise ValueError("Với metric='hamming', các phần tử mô tả chỉ được chứa giá trị nhị phân 0 hoặc 1.")
        dists = np.sum(q_arr[:, None, :] != t_arr[None, :, :], axis=2).astype(np.float64)
    else:
        raise ValueError("metric chỉ hỗ trợ 'l2' hoặc 'hamming'.")

    order = np.argsort(dists, axis=1, kind="stable")
    matches: list[tuple[int, int, float]] = []
    for q_idx in range(q_arr.shape[0]):
        best_idx = int(order[q_idx, 0])
        second_idx = int(order[q_idx, 1])
        d1 = float(dists[q_idx, best_idx])
        d2 = float(dists[q_idx, second_idx])
        if d1 < float(ratio) * d2:
            matches.append((q_idx, best_idx, round(d1, 6)))
    return matches


if __name__ == "__main__":
    corner_5x5 = np.array(
        [
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
            [0, 0, 10, 10, 10],
            [0, 0, 10, 10, 10],
            [0, 0, 10, 10, 10],
        ],
        dtype=np.float64,
    )
    print("Harris corner:", harris_center_response(corner_5x5, k=0.04))

    q_bits = np.array([[1, 0, 1, 1, 0, 1, 0, 0], [0, 0, 1, 0, 1, 1, 0, 1]], dtype=np.uint8)
    t_bits = np.array(
        [
            [0, 1, 1, 1, 0, 0, 1, 0],
            [1, 0, 1, 1, 0, 0, 0, 0],
            [0, 0, 1, 0, 1, 1, 1, 1],
            [0, 0, 1, 0, 1, 0, 0, 1],
        ],
        dtype=np.uint8,
    )
    print("Hamming matches:", lowe_ratio_match(q_bits, t_bits, metric="hamming", ratio=0.75))
