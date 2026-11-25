"""Lời giải bài tập DL-12: Cài đặt Inverted Dropout hai chiều (forward và backward) bằng NumPy."""

from __future__ import annotations

import numpy as np

SEED = 42


def inverted_dropout_step(
    H: np.ndarray,
    grad_out: np.ndarray,
    p: float,
    mask: np.ndarray | None = None,
    training: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Tính đầu ra lượt xuôi và gradient lượt ngược của Inverted Dropout.

    Tham số:
        H: Tensor đầu vào có ít nhất 1 phần tử.
        grad_out: Gradient ngược dòng từ tầng sau, cùng kích thước với H.
        p: Xác suất bỏ qua (drop) từng phần tử, thỏa 0.0 <= p < 1.0.
        mask: Mặt nạ nhị phân {0, 1} tùy chọn cùng kích thước với H.
        training: Nếu False hoặc p == 0.0, giữ nguyên H và grad_out.
    """
    if not (0.0 <= p < 1.0):
        raise ValueError(f"Xác suất drop p phải nằm trong [0, 1), nhận được p={p}.")

    H_arr = np.asarray(H, dtype=np.float64)
    grad_arr = np.asarray(grad_out, dtype=np.float64)
    if H_arr.size == 0:
        raise ValueError("Tensor đầu vào H không được rỗng.")
    if grad_arr.shape != H_arr.shape:
        raise ValueError(f"Kích thước grad_out {grad_arr.shape} phải khớp H {H_arr.shape}.")
    if mask is not None:
        mask_arr = np.asarray(mask, dtype=np.float64)
        if mask_arr.shape != H_arr.shape:
            raise ValueError(f"Kích thước mask {mask_arr.shape} phải khớp H {H_arr.shape}.")
    else:
        mask_arr = None

    if not training or p == 0.0:
        return np.round(H_arr.copy(), 6), np.round(grad_arr.copy(), 6)

    keep_prob = 1.0 - p
    if mask_arr is None:
        rng = np.random.default_rng(SEED)
        mask_arr = (rng.random(H_arr.shape) < keep_prob).astype(np.float64)

    # Nhân hệ số 1/(1 - p) ngay ở lượt huấn luyện để bảo toàn kỳ vọng và tránh nhân lại khi suy luận
    scale = 1.0 / keep_prob
    H_out = H_arr * mask_arr * scale
    grad_in = grad_arr * mask_arr * scale
    return np.round(H_out, 6), np.round(grad_in, 6)


if __name__ == "__main__":
    H_sample = np.array([[2.0, 0.0, 4.0, 1.0], [1.0, 3.0, 0.0, 2.0]])
    grad_sample = np.array([[0.5, 1.0, -0.5, 2.0], [1.5, -1.0, 0.5, 1.0]])
    mask_sample = np.array([[1, 0, 1, 0], [0, 1, 1, 0]])

    H_train, grad_H = inverted_dropout_step(H_sample, grad_sample, p=0.5, mask=mask_sample, training=True)
    H_eval, _ = inverted_dropout_step(H_sample, grad_sample, p=0.5, mask=mask_sample, training=False)

    print("H_train =", H_train.tolist())
    print("grad_H =", grad_H.tolist())
    print("H_eval =", H_eval.tolist())
