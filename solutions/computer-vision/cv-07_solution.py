"""Lời giải bài tập CV-07: Ước lượng Homography bằng Normalized DLT và chiếu điểm phối cảnh."""

from __future__ import annotations

import numpy as np


def _normalize_points_2d(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Chuẩn hóa Hartley: dịch tâm về (0, 0) và co giãn để khoảng cách trung bình bằng sqrt(2)."""
    centroid = np.mean(pts, axis=0)
    shifted = pts - centroid
    mean_dist = float(np.mean(np.linalg.norm(shifted, axis=1)))
    if mean_dist <= 1e-12:
        raise ValueError("Tập điểm đầu vào suy biến (trùng nhau), không thể chuẩn hóa.")
    scale = np.sqrt(2.0) / mean_dist
    T = np.array(
        [
            [scale, 0.0, -scale * centroid[0]],
            [0.0, scale, -scale * centroid[1]],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    pts_h = np.hstack([pts, np.ones((pts.shape[0], 1), dtype=np.float64)])
    pts_norm = (pts_h @ T.T)[:, :2]
    return pts_norm, T


def compute_homography_dlt(src_pts: np.ndarray, dst_pts: np.ndarray) -> np.ndarray:
    """Ước lượng ma trận Homography 3x3 từ N >= 4 cặp điểm (N, 2) bằng Normalized DLT."""
    src_arr = np.asarray(src_pts, dtype=np.float64)
    dst_arr = np.asarray(dst_pts, dtype=np.float64)

    if src_arr.ndim != 2 or dst_arr.ndim != 2 or src_arr.shape != dst_arr.shape or src_arr.shape[1] != 2:
        raise ValueError("src_pts và dst_pts phải là mảng 2D cùng kích thước (N, 2).")
    if src_arr.shape[0] < 4:
        raise ValueError("Cần ít nhất 4 cặp điểm tương ứng để ước lượng Homography.")
    if not (np.all(np.isfinite(src_arr)) and np.all(np.isfinite(dst_arr))):
        raise ValueError("Tọa độ điểm phải là số hữu hạn.")

    src_norm, T_src = _normalize_points_2d(src_arr)
    dst_norm, T_dst = _normalize_points_2d(dst_arr)

    n = src_arr.shape[0]
    A = np.zeros((2 * n, 9), dtype=np.float64)
    for i in range(n):
        x, y = src_norm[i]
        xp, yp = dst_norm[i]
        A[2 * i] = [-x, -y, -1.0, 0.0, 0.0, 0.0, xp * x, xp * y, xp]
        A[2 * i + 1] = [0.0, 0.0, 0.0, -x, -y, -1.0, yp * x, yp * y, yp]

    _, s_vals, vt = np.linalg.svd(A, full_matrices=True)
    H_norm = vt[-1].reshape(3, 3)
    if s_vals[7] < 1e-10 or abs(float(np.linalg.det(H_norm))) < 1e-10:
        raise ValueError("Cấu hình điểm suy biến (có từ 3 điểm thẳng hàng trở lên), không xác định duy nhất H.")
    H = np.linalg.inv(T_dst) @ H_norm @ T_src

    if abs(H[2, 2]) > 1e-12:
        H = H / H[2, 2]
    else:
        norm_h = float(np.linalg.norm(H))
        if norm_h <= 1e-12:
            raise ValueError("Không thể chuẩn hóa ma trận Homography gần 0.")
        H = H / norm_h
    return H


def project_points(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Chiếu tập điểm 2D (N, 2) qua ma trận Homography H (3, 3) bằng tọa độ đồng nhất."""
    H_arr = np.asarray(H, dtype=np.float64)
    pts_arr = np.asarray(pts, dtype=np.float64)
    if H_arr.shape != (3, 3):
        raise ValueError("Ma trận Homography H phải có kích thước (3, 3).")
    if pts_arr.ndim != 2 or pts_arr.shape[1] != 2 or pts_arr.shape[0] == 0:
        raise ValueError("pts phải là mảng 2D khác rỗng có kích thước (N, 2).")

    pts_h = np.hstack([pts_arr, np.ones((pts_arr.shape[0], 1), dtype=np.float64)])
    proj_h = pts_h @ H_arr.T
    w = proj_h[:, 2:3]
    if np.any(np.abs(w) <= 1e-12):
        raise ValueError("Điểm sau chiếu rơi ra vô cực (w gần bằng 0).")
    return proj_h[:, :2] / w


if __name__ == "__main__":
    src_corners = np.array([[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0]])
    dst_corners = np.array([[0.0, 0.0], [4.0, 0.0], [3.0, 4.0], [1.0, 4.0]])
    H_est = compute_homography_dlt(src_corners, dst_corners)
    mid_projected = project_points(H_est, np.array([[2.0, 2.0]]))
    print("H_est:\n", np.round(H_est, 4))
    print("projected_mid:", np.round(mid_projected, 4).tolist())
