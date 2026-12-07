"""Lời giải bài tập CV-07: Ước lượng Homography bằng Normalized DLT và chiếu điểm phối cảnh."""

from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn.functional as F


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


def evaluate_homography_inliers(
    H: np.ndarray,
    src_pts: np.ndarray,
    dst_pts: np.ndarray,
    threshold: float = 3.0,
) -> dict[str, object]:
    """Tính sai số tái chiếu từng điểm qua H và phân tách inliers theo ngưỡng."""
    H_arr = np.asarray(H, dtype=np.float64)
    src = np.asarray(src_pts, dtype=np.float64)
    dst = np.asarray(dst_pts, dtype=np.float64)
    if H_arr.shape != (3, 3) or src.ndim != 2 or src.shape != dst.shape or src.shape[1] != 2 or threshold <= 0.0:
        raise ValueError("H phải là (3, 3), src_pts/dst_pts cùng shape (N, 2) và threshold > 0.")
    pts_h = np.hstack([src, np.ones((src.shape[0], 1), dtype=np.float64)])
    proj_h = pts_h @ H_arr.T
    if np.any(np.abs(proj_h[:, 2]) < 1e-12):
        raise ValueError("Điểm chiếu rơi ra vô cực.")
    pred = proj_h[:, :2] / proj_h[:, 2:3]
    errs = np.linalg.norm(dst - pred, axis=1)
    mask = errs < threshold
    inlier_rmse = float(np.sqrt(np.mean(errs[mask] ** 2))) if np.any(mask) else float("inf")
    return {
        "inlier_count": int(mask.sum()),
        "inlier_mask": mask.tolist(),
        "inlier_rmse": round(inlier_rmse, 4),
        "max_error": round(float(errs.max()), 4),
    }


def fixed_rectify_opencv_and_pytorch(
    camera_bgr: np.ndarray,
    tilted_corners: np.ndarray,
    target_wh: tuple[int, int],
) -> dict[str, object]:
    """Chỉnh phẳng tài liệu bằng cv2.warpPerspective (W, H) và PyTorch F.grid_sample."""
    arr = np.asarray(camera_bgr)
    corners = np.asarray(tilted_corners, dtype=np.float32)
    w_out, h_out = target_wh
    if arr.ndim != 3 or arr.shape[2] != 3 or arr.dtype != np.uint8:
        raise ValueError("camera_bgr phải có shape (H, W, 3) kiểu uint8.")
    if corners.shape != (4, 2) or w_out <= 1 or h_out <= 1:
        raise ValueError("tilted_corners phải có shape (4, 2) và target_wh > (1, 1).")
    flat_corners = np.array(
        [[0.0, 0.0], [w_out - 1.0, 0.0], [w_out - 1.0, h_out - 1.0], [0.0, h_out - 1.0]],
        dtype=np.float32,
    )
    H = cv2.getPerspectiveTransform(corners, flat_corners)
    rect_cv_bgr = cv2.warpPerspective(arr, H, (w_out, h_out), flags=cv2.INTER_LINEAR)
    cam_rgb_f32 = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    t_in = torch.from_numpy(cam_rgb_f32).permute(2, 0, 1).unsqueeze(0)
    H_inv = np.linalg.inv(H.astype(np.float64))
    xs, ys = np.meshgrid(np.arange(w_out, dtype=np.float64), np.arange(h_out, dtype=np.float64))
    dst_h = np.column_stack([xs.ravel(), ys.ravel(), np.ones(w_out * h_out, dtype=np.float64)])
    src_h = dst_h @ H_inv.T
    src_xy = src_h[:, :2] / src_h[:, 2:3]
    h_in, w_in = arr.shape[:2]
    norm_x = 2.0 * (src_xy[:, 0] / (w_in - 1.0)) - 1.0
    norm_y = 2.0 * (src_xy[:, 1] / (h_in - 1.0)) - 1.0
    grid = torch.from_numpy(np.stack([norm_x, norm_y], axis=-1).reshape(1, h_out, w_out, 2).astype(np.float32))
    rect_pt = F.grid_sample(t_in, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
    cv_rgb_f32 = cv2.cvtColor(rect_cv_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    pt_hwc = rect_pt.squeeze(0).permute(1, 2, 0).numpy()
    mean_diff = float(np.mean(np.abs(pt_hwc - cv_rgb_f32)))
    return {
        "cv_shape": rect_cv_bgr.shape,
        "pt_shape": tuple(rect_pt.shape),
        "mean_diff_le_1e3": bool(mean_diff <= 1e-3),
    }


if __name__ == "__main__":
    H_test = np.array([[1.0, 0.5, 0.0], [0.0, 2.0, 0.0], [0.0, 0.25, 1.0]], dtype=np.float64)
    src_p = np.array([[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0], [2.0, 2.0], [1.0, 1.0]], dtype=np.float64)
    dst_p = np.array([[0.0, 0.0], [4.0, 0.0], [3.0, 4.0], [1.0, 4.0], [2.0, 2.7], [50.0, 60.0]], dtype=np.float64)
    print("ex2:", evaluate_homography_inliers(H_test, src_p, dst_p, threshold=3.0))

    flat_doc = np.full((40, 60, 3), 230, dtype=np.uint8)
    cv2.rectangle(flat_doc, (8, 8), (24, 20), (20, 30, 220), -1)
    src_c = np.array([[0, 0], [59, 0], [59, 39], [0, 39]], dtype=np.float32)
    tilt_c = np.array([[12, 10], [66, 14], [72, 52], [8, 46]], dtype=np.float32)
    H_t = cv2.getPerspectiveTransform(src_c, tilt_c)
    cam_bgr = cv2.warpPerspective(flat_doc, H_t, (80, 60), flags=cv2.INTER_LINEAR)
    print("ex3:", fixed_rectify_opencv_and_pytorch(cam_bgr, tilt_c, (60, 40)))
