"""CV-07: Hình học ảnh và phép biến đổi Homography (Từ DLT, RANSAC đến Inverse Warping)."""

from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn.functional as F

SEED = 42


# === SNIPPET: dlt_homography | Cài đặt Normalized DLT từ đầu và đối chiếu với OpenCV ===
def to_homogeneous(pts: np.ndarray) -> np.ndarray:
    """Chuyển mảng điểm 2D kích thước (N, 2) sang tọa độ đồng nhất (N, 3)."""
    arr = np.asarray(pts, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError("pts phải có kích thước (N, 2).")
    ones = np.ones((arr.shape[0], 1), dtype=np.float64)
    return np.hstack([arr, ones])


def from_homogeneous(pts_h: np.ndarray) -> np.ndarray:
    """Khử tọa độ đồng nhất (N, 3) về tọa độ Euclid (N, 2) bằng cách chia cho w."""
    arr = np.asarray(pts_h, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError("pts_h phải có kích thước (N, 3).")
    w = arr[:, 2:3]
    if np.any(np.abs(w) < 1e-12):
        raise ValueError("Tồn tại điểm ở vô cực (w gần bằng 0), không thể chia đồng nhất.")
    return arr[:, :2] / w


def apply_homography(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Chiếu các điểm 2D (N, 2) qua ma trận Homography H (3, 3)."""
    H_arr = np.asarray(H, dtype=np.float64)
    if H_arr.shape != (3, 3):
        raise ValueError("Ma trận Homography H phải có kích thước (3, 3).")
    pts_h = to_homogeneous(pts)
    projected_h = pts_h @ H_arr.T
    return from_homogeneous(projected_h)


def reprojection_errors(H: np.ndarray, src_pts: np.ndarray, dst_pts: np.ndarray) -> np.ndarray:
    """Tính sai số tái chiếu Euclidean từng điểm ||x'_i - proj(H x_i)||_2."""
    pred = apply_homography(H, src_pts)
    return np.linalg.norm(np.asarray(dst_pts, dtype=np.float64) - pred, axis=1)


def normalize_points_2d(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Chuẩn hóa Hartley: dịch tâm về gốc và co giãn để khoảng cách trung bình là sqrt(2)."""
    arr = np.asarray(pts, dtype=np.float64)
    centroid = np.mean(arr, axis=0)
    shifted = arr - centroid
    mean_dist = float(np.mean(np.linalg.norm(shifted, axis=1)))
    if mean_dist < 1e-12:
        raise ValueError("Các điểm đầu vào bị trùng nhau, không thể chuẩn hóa.")
    scale = np.sqrt(2.0) / mean_dist
    T = np.array(
        [
            [scale, 0.0, -scale * centroid[0]],
            [0.0, scale, -scale * centroid[1]],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    pts_norm = apply_homography(T, arr)
    return pts_norm, T


def build_dlt_matrix(src_pts: np.ndarray, dst_pts: np.ndarray) -> np.ndarray:
    """Xây dựng ma trận A kích thước (2N, 9) cho hệ phương trình A h = 0."""
    n = src_pts.shape[0]
    A = np.zeros((2 * n, 9), dtype=np.float64)
    for i in range(n):
        x, y = src_pts[i]
        xp, yp = dst_pts[i]
        A[2 * i] = [-x, -y, -1.0, 0.0, 0.0, 0.0, xp * x, xp * y, xp]
        A[2 * i + 1] = [0.0, 0.0, 0.0, -x, -y, -1.0, yp * x, yp * y, yp]
    return A


def estimate_homography_dlt(
    src_pts: np.ndarray,
    dst_pts: np.ndarray,
    normalize: bool = True,
) -> np.ndarray:
    """Ước lượng ma trận Homography 3x3 bằng DLT và phân rã SVD."""
    src_arr = np.asarray(src_pts, dtype=np.float64)
    dst_arr = np.asarray(dst_pts, dtype=np.float64)
    if src_arr.ndim != 2 or dst_arr.ndim != 2 or src_arr.shape != dst_arr.shape or src_arr.shape[1] != 2:
        raise ValueError("src_pts và dst_pts phải có cùng kích thước (N, 2).")
    if src_arr.shape[0] < 4:
        raise ValueError("Cần ít nhất 4 cặp điểm để ước lượng Homography.")

    if normalize:
        src_used, T_src = normalize_points_2d(src_arr)
        dst_used, T_dst = normalize_points_2d(dst_arr)
    else:
        src_used, dst_used = src_arr, dst_arr
        T_src = np.eye(3, dtype=np.float64)
        T_dst = np.eye(3, dtype=np.float64)

    A = build_dlt_matrix(src_used, dst_used)
    _, s_vals, vt = np.linalg.svd(A, full_matrices=True)
    H_norm = vt[-1].reshape(3, 3)
    if s_vals[7] < 1e-10 or abs(float(np.linalg.det(H_norm))) < 1e-10:
        raise ValueError("Cấu hình điểm suy biến (có từ 3 điểm thẳng hàng trở lên), không xác định duy nhất H.")

    if normalize:
        H = np.linalg.inv(T_dst) @ H_norm @ T_src
    else:
        H = H_norm

    if abs(H[2, 2]) > 1e-12:
        H = H / H[2, 2]
    else:
        norm_f = float(np.linalg.norm(H))
        if norm_f > 1e-12:
            H = H / norm_f
    return H


def warp_perspective_numpy_bilinear(
    img: np.ndarray,
    H: np.ndarray,
    dsize: tuple[int, int],
) -> np.ndarray:
    """Biến đổi phối cảnh bằng ánh xạ ngược (H^-1) và nội suy song tuyến tính."""
    width_out, height_out = dsize
    H_inv = np.linalg.inv(H)

    xs = np.arange(width_out, dtype=np.float64)
    ys = np.arange(height_out, dtype=np.float64)
    grid_x, grid_y = np.meshgrid(xs, ys)
    dst_coords = np.column_stack([grid_x.ravel(), grid_y.ravel()])
    src_h = to_homogeneous(dst_coords) @ H_inv.T
    w_src = src_h[:, 2]
    valid_w = (np.abs(w_src) >= 1e-12).reshape(height_out, width_out)
    safe_w = np.where(np.abs(w_src) >= 1e-12, w_src, 1.0)
    sx = (src_h[:, 0] / safe_w).reshape(height_out, width_out)
    sy = (src_h[:, 1] / safe_w).reshape(height_out, width_out)

    h_in, w_in = img.shape[:2]
    is_2d = img.ndim == 2
    img_3d = img[:, :, None] if is_2d else img
    # Đệm 1 pixel 0 ở biên để khớp quy ước BORDER_CONSTANT khi nội suy song tuyến tính
    padded = np.pad(img_3d.astype(np.float64), ((1, 1), (1, 1), (0, 0)), mode="constant", constant_values=0.0)

    sx_p = sx + 1.0
    sy_p = sy + 1.0
    x0 = np.floor(sx_p).astype(np.int64)
    y0 = np.floor(sy_p).astype(np.int64)
    x1 = x0 + 1
    y1 = y0 + 1

    valid = valid_w & (sx_p >= 0.0) & (sx_p <= w_in + 1.0) & (sy_p >= 0.0) & (sy_p <= h_in + 1.0)
    x0_c = np.clip(x0, 0, w_in + 1)
    x1_c = np.clip(x1, 0, w_in + 1)
    y0_c = np.clip(y0, 0, h_in + 1)
    y1_c = np.clip(y1, 0, h_in + 1)

    wx3 = (sx_p - x0)[..., None]
    wy3 = (sy_p - y0)[..., None]
    out = (
        (1.0 - wy3) * (1.0 - wx3) * padded[y0_c, x0_c]
        + (1.0 - wy3) * wx3 * padded[y0_c, x1_c]
        + wy3 * (1.0 - wx3) * padded[y1_c, x0_c]
        + wy3 * wx3 * padded[y1_c, x1_c]
    )
    out = np.where(valid[..., None], out, 0.0)
    if is_2d:
        out = out[:, :, 0]
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def verify_hand_worked_example() -> dict[str, np.ndarray]:
    """Kiểm chứng ví dụ tính bằng tay: hình vuông thành hình thang, ánh xạ ngược trên ảnh 5x5, đối chiếu OpenCV."""
    print("=== 1. Hình vuông thành hình thang ===")
    src_4 = np.array([[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0]], dtype=np.float64)
    dst_4 = np.array([[0.0, 0.0], [4.0, 0.0], [3.0, 4.0], [1.0, 4.0]], dtype=np.float64)

    H_true = np.array([[1.0, 0.5, 0.0], [0.0, 2.0, 0.0], [0.0, 0.25, 1.0]], dtype=np.float64)
    H_dlt = estimate_homography_dlt(src_4, dst_4, normalize=True)
    H_cv = cv2.getPerspectiveTransform(src_4.astype(np.float32), dst_4.astype(np.float32))

    print("H từ 4 cặp điểm:")
    for row in np.round(H_dlt, 4) + 0.0:  # cộng 0.0 để -0.0 in thành 0.0
        print(f"  {row.tolist()}")
    print(f"DLT khớp H tính tay: {np.allclose(H_dlt, H_true, atol=1e-9)}")
    print(f"DLT khớp getPerspectiveTransform: {np.allclose(H_dlt, H_cv, atol=1e-9)}")

    A_pair2 = build_dlt_matrix(src_4[2:3], dst_4[2:3])
    print("Hai hàng của A cho cặp (4, 4) -> (3, 4):")
    for row in A_pair2.astype(int).tolist():
        print(f"  {row}")

    mid_proj = apply_homography(H_dlt, np.array([[2.0, 2.0]]))[0]
    print(f"Tâm (2, 2) đi tới ({mid_proj[0]:.4f}, {mid_proj[1]:.4f})")

    H_inv = np.linalg.inv(H_dlt)
    inv_mid = apply_homography(H_inv, np.array([[2.0, 2.0]]))[0]
    print(f"Ô đích (2, 2) lấy từ nguồn ({inv_mid[0]:.4f}, {inv_mid[1]:.4f})")

    img_5x5 = np.array(
        [
            [10, 20, 30, 40, 50],
            [20, 60, 80, 60, 20],
            [30, 90, 120, 90, 30],
            [40, 120, 160, 120, 40],
            [50, 150, 200, 150, 50],
        ],
        dtype=np.uint8,
    )
    warped_np = warp_perspective_numpy_bilinear(img_5x5, H_dlt, (5, 5))
    warped_cv = cv2.warpPerspective(img_5x5, H_dlt, (5, 5), flags=cv2.INTER_LINEAR)
    print("Ảnh 5x5 sau warp:")
    for row in warped_np.tolist():
        print(f"  {row}")
    print(f"NumPy và cv2.warpPerspective trùng: {np.array_equal(warped_np, warped_cv)}")
    return {"H": H_dlt, "src": src_4, "dst": dst_4, "img": img_5x5, "warped": warped_np}


# === SNIPPET: ransac_homography | Ước lượng Homography bền vững với RANSAC và khử ngoại lai ===
def _is_collinear_triple(pts4: np.ndarray, tol: float = 1e-6) -> bool:
    """Kiểm tra có 3 điểm nào trong 4 điểm gần thẳng hàng hay không."""
    triples = [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)]
    for i, j, k in triples:
        v1 = pts4[j] - pts4[i]
        v2 = pts4[k] - pts4[i]
        area2 = abs(float(v1[0] * v2[1] - v1[1] * v2[0]))
        if area2 < tol:
            return True
    return False


def ransac_homography(
    src_pts: np.ndarray,
    dst_pts: np.ndarray,
    threshold: float = 3.0,
    max_iters: int = 500,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Tìm Homography bền vững trước ngoại lai bằng RANSAC và tinh chỉnh trên inliers."""
    if rng is None:
        rng = np.random.default_rng(SEED)
    n = src_pts.shape[0]
    if n < 4:
        raise ValueError("RANSAC cần ít nhất 4 cặp điểm.")

    best_mask = np.zeros(n, dtype=bool)
    best_count = 0
    best_err_sum = float("inf")

    for _ in range(max_iters):
        idx = rng.choice(n, size=4, replace=False)
        s_sub = src_pts[idx]
        d_sub = dst_pts[idx]
        if _is_collinear_triple(s_sub) or _is_collinear_triple(d_sub):
            continue
        try:
            H_cand = estimate_homography_dlt(s_sub, d_sub, normalize=True)
            errs = reprojection_errors(H_cand, src_pts, dst_pts)
        except (ValueError, np.linalg.LinAlgError):
            continue

        mask = errs < threshold
        count = int(np.sum(mask))
        err_sum = float(np.sum(errs[mask] ** 2)) if count > 0 else float("inf")
        if count > best_count or (count == best_count and err_sum < best_err_sum):
            best_count = count
            best_err_sum = err_sum
            best_mask = mask

    if best_count < 4:
        raise RuntimeError("RANSAC không tìm được đủ 4 inliers hợp lệ.")

    H_refined = estimate_homography_dlt(src_pts[best_mask], dst_pts[best_mask], normalize=True)
    final_mask = reprojection_errors(H_refined, src_pts, dst_pts) < threshold
    return H_refined, final_mask


def run_ransac_experiment() -> dict[str, np.ndarray]:
    """Thử nghiệm RANSAC với 16 cặp điểm đúng (có nhiễu) và 8 cặp ngoại lai."""
    print("\n=== 2. Ước lượng Homography bền vững với RANSAC ===")
    rng = np.random.default_rng(SEED)

    H_gt = np.array(
        [
            [0.92, -0.18, 28.0],
            [0.14, 0.96, 16.0],
            [0.0008, -0.0005, 1.0],
        ],
        dtype=np.float64,
    )

    n_inliers = 16
    n_outliers = 8
    src_in = rng.uniform(low=[20.0, 20.0], high=[220.0, 180.0], size=(n_inliers, 2))
    dst_in_clean = apply_homography(H_gt, src_in)
    dst_in = dst_in_clean + rng.normal(scale=0.4, size=dst_in_clean.shape)

    src_out = rng.uniform(low=[20.0, 20.0], high=[220.0, 180.0], size=(n_outliers, 2))
    dst_out = rng.uniform(low=[10.0, 10.0], high=[260.0, 220.0], size=(n_outliers, 2))

    src_all = np.vstack([src_in, src_out])
    dst_all = np.vstack([dst_in, dst_out])

    H_naive = estimate_homography_dlt(src_all, dst_all, normalize=True)
    naive_in_rmse = float(np.sqrt(np.mean(reprojection_errors(H_naive, src_in, dst_in) ** 2)))

    H_ransac, mask_scratch = ransac_homography(src_all, dst_all, threshold=3.0, max_iters=500, rng=rng)
    ransac_in_rmse = float(np.sqrt(np.mean(reprojection_errors(H_ransac, src_in, dst_in) ** 2)))

    H_cv, mask_cv = cv2.findHomography(src_all, dst_all, cv2.RANSAC, ransacReprojThreshold=3.0)
    cv_in_rmse = float(np.sqrt(np.mean(reprojection_errors(H_cv, src_in, dst_in) ** 2)))
    mask_cv_bool = mask_cv.ravel().astype(bool)

    print(f"{len(src_all)} cặp: {n_inliers} cặp đúng có nhiễu, {n_outliers} cặp ngẫu nhiên")
    # RMSE và sai số lớn nhất đo trên 16 cặp đúng, đơn vị pixel
    print("  cách        giữ  RMSE    max")
    for name, kept, H_est, rmse in [
        ("DLT 24 cặp", len(src_all), H_naive, naive_in_rmse),
        ("RANSAC", int(mask_scratch.sum()), H_ransac, ransac_in_rmse),
        ("cv2 RANSAC", int(mask_cv_bool.sum()), H_cv, cv_in_rmse),
    ]:
        worst = float(np.max(reprojection_errors(H_est, src_in, dst_in)))
        print(f"  {name:<12}{kept:<5}{rmse:<8.2f}{worst:.2f}")
    print(f"RANSAC giữ {int(np.sum(mask_scratch[:n_inliers]))}/{n_inliers} cặp đúng")
    print(f"  và {int(np.sum(mask_scratch[n_inliers:]))}/{n_outliers} cặp sai")

    # Chuẩn hóa Hartley đưa tọa độ về quanh 0 để các cột của A cùng cỡ; đo số điều kiện sigma_1 / sigma_8
    def cond8(A: np.ndarray) -> float:
        sv = np.linalg.svd(A, compute_uv=False)
        return float(sv[0] / sv[7])

    src_n, _ = normalize_points_2d(src_in)
    dst_n, _ = normalize_points_2d(dst_in)
    k_raw, k_norm = cond8(build_dlt_matrix(src_in, dst_in)), cond8(build_dlt_matrix(src_n, dst_n))
    rmse_raw, rmse_norm = (
        float(np.sqrt(np.mean(reprojection_errors(estimate_homography_dlt(src_in, dst_in, normalize=nm), src_in, dst_in) ** 2)))
        for nm in (False, True)
    )
    print("DLT trên 16 cặp đúng, không và có chuẩn hóa:")
    print(f"  số điều kiện {k_raw:.2g} và {k_norm:.2g}")
    print(f"  RMSE {rmse_raw:.3f} và {rmse_norm:.3f} px")
    return {"src": src_all, "dst": dst_all, "H_gt": H_gt, "H_naive": H_naive, "H_ransac": H_ransac,
            "mask": mask_scratch, "n_inliers": np.array(n_inliers)}


# === SNIPPET: warp_perspective_pytorch | Biến đổi phối cảnh ảnh (H, W, C) BGR/RGB và đối chiếu PyTorch (N, C, H, W) ===
def warp_perspective_pytorch_grid_sample(
    tensor_nchw: torch.Tensor,
    H_src_to_dst: np.ndarray,
    dsize: tuple[int, int],
) -> torch.Tensor:
    """Áp dụng Homography lên tensor PyTorch (N, C, H, W) float32 qua F.grid_sample."""
    width_out, height_out = dsize
    _, _, h_in, w_in = tensor_nchw.shape
    H_inv = np.linalg.inv(H_src_to_dst)

    xs = np.arange(width_out, dtype=np.float64)
    ys = np.arange(height_out, dtype=np.float64)
    gx, gy = np.meshgrid(xs, ys)
    dst_coords = np.column_stack([gx.ravel(), gy.ravel()])
    src_coords = apply_homography(H_inv, dst_coords)

    # align_corners=True ánh xạ tọa độ pixel [0, W-1] về [-1, 1] và [0, H-1] về [-1, 1]
    norm_x = 2.0 * (src_coords[:, 0] / (w_in - 1.0)) - 1.0
    norm_y = 2.0 * (src_coords[:, 1] / (h_in - 1.0)) - 1.0
    grid = np.stack([norm_x, norm_y], axis=-1).reshape(1, height_out, width_out, 2)
    grid_t = torch.from_numpy(grid.astype(np.float32)).expand(tensor_nchw.shape[0], -1, -1, -1)

    return F.grid_sample(
        tensor_nchw,
        grid_t,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    )


def run_rectification_and_tensor_demo() -> dict[str, np.ndarray]:
    """Minh họa chỉnh phẳng ảnh BGR (H, W, C) uint8 và chuyển sang PyTorch (N, C, H, W) float32."""
    print("\n=== 3. Chỉnh phẳng ảnh chụp nghiêng ===")
    # Tạo tài liệu phẳng kích thước W=100, H=80 hệ màu BGR uint8
    flat_bgr = np.full((80, 100, 3), 240, dtype=np.uint8)
    for y in range(10, 71, 15):
        cv2.line(flat_bgr, (10, y), (90, y), (180, 180, 180), 1)
    for x in range(10, 91, 20):
        cv2.line(flat_bgr, (x, 10), (x, 70), (180, 180, 180), 1)
    # Vẽ hình chữ nhật ĐỎ theo chuẩn BGR (B=20, G=30, R=220) ở góc trên trái tài liệu
    cv2.rectangle(flat_bgr, (12, 12), (40, 32), (20, 30, 220), -1)
    # Vẽ hình tròn XANH DƯƠNG theo chuẩn BGR (B=220, G=60, R=20) ở góc dưới phải
    cv2.circle(flat_bgr, (74, 54), 10, (220, 60, 20), -1)

    # Giả lập chụp nghiêng vào khung ảnh (H=120, W=160, C=3)
    flat_corners = np.array([[0, 0], [99, 0], [99, 79], [0, 79]], dtype=np.float32)
    tilted_corners = np.array([[32, 18], [134, 24], [148, 106], [18, 96]], dtype=np.float32)
    H_tilt = cv2.getPerspectiveTransform(flat_corners, tilted_corners)
    camera_bgr = cv2.warpPerspective(flat_bgr, H_tilt, (160, 120), flags=cv2.INTER_LINEAR)

    # Chỉnh phẳng lại về kích thước (100, 80) bằng DLT tự cài đặt và OpenCV
    H_rectify = estimate_homography_dlt(tilted_corners, flat_corners, normalize=True)
    rect_cv_bgr = cv2.warpPerspective(camera_bgr, H_rectify, (100, 80), flags=cv2.INTER_LINEAR)
    rect_np_bgr = warp_perspective_numpy_bilinear(camera_bgr, H_rectify, (100, 80))

    # Chuyển ảnh OpenCV (H, W, C) uint8 BGR -> (H, W, C) RGB -> PyTorch (N, C, H, W) float32 [0, 1]
    camera_rgb = cv2.cvtColor(camera_bgr, cv2.COLOR_BGR2RGB)
    cam_tensor_nchw = torch.from_numpy(camera_rgb).permute(2, 0, 1).unsqueeze(0).to(torch.float32) / 255.0
    rect_pt_nchw = warp_perspective_pytorch_grid_sample(cam_tensor_nchw, H_rectify, (100, 80))

    rect_cv_rgb_f32 = cv2.cvtColor(rect_cv_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    rect_pt_hwc = rect_pt_nchw.squeeze(0).permute(1, 2, 0).numpy()

    # Kiểm tra màu tại tâm ô đỏ (x=25, y=22) để đối chứng BGR vs RGB
    bgr_pixel = rect_cv_bgr[22, 25].tolist()
    rgb_pixel = cv2.cvtColor(rect_cv_bgr, cv2.COLOR_BGR2RGB)[22, 25].tolist()
    print(f"Ảnh chụp {camera_bgr.shape} {camera_bgr.dtype}")
    print(f"Tensor {tuple(cam_tensor_nchw.shape)} {cam_tensor_nchw.dtype}")
    print(f"Ô đỏ (x 25, y 22): BGR {bgr_pixel}")
    print(f"  RGB {rgb_pixel}")
    print(f"NumPy và cv2.warpPerspective trùng: {np.array_equal(rect_np_bgr, rect_cv_bgr)}")
    # OpenCV làm tròn về uint8, grid_sample giữ số thực: chênh nhau dưới một mức xám là do làm tròn
    max_levels = float(np.max(np.abs(rect_pt_hwc - rect_cv_rgb_f32))) * 255.0
    print(f"grid_sample lệch cv2 dưới 1 mức: {max_levels < 1.0}")
    return {"flat": flat_bgr, "camera": camera_bgr, "rect": rect_cv_bgr, "corners": tilted_corners}


# === SNIPPET: main_run | Chạy toàn bộ ví dụ ===
def main() -> None:
    verify_hand_worked_example()
    run_ransac_experiment()
    run_rectification_and_tensor_demo()


if __name__ == "__main__":
    main()
