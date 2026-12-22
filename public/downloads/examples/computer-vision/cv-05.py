"""CV-05: Phân ngưỡng (Global, Otsu, Adaptive) và Hình thái học (Erosion, Dilation, Opening, Closing)."""

from __future__ import annotations

import cv2
import numpy as np

SEED = 42


def set_seed(seed: int = SEED) -> np.random.Generator:
    """Thiết lập seed cố định cho NumPy."""
    return np.random.default_rng(seed)


def compute_iou_and_dice(pred_mask: np.ndarray, gt_mask: np.ndarray) -> tuple[float, float]:
    """Tính IoU và Dice cho hai mặt nạ nhị phân cùng kích thước (H, W)."""
    pred = pred_mask > 0
    gt = gt_mask > 0
    intersection = int(np.logical_and(pred, gt).sum())
    union = int(np.logical_or(pred, gt).sum())
    denom_dice = int(pred.sum() + gt.sum())
    iou = 1.0 if union == 0 else intersection / union
    dice = 1.0 if denom_dice == 0 else (2.0 * intersection) / denom_dice
    return float(iou), float(dice)


def make_synthetic_uneven_lighting_bgr(rng: np.random.Generator, size: int = 128) -> tuple[np.ndarray, np.ndarray]:
    """Tạo ảnh BGR (H, W, 3) uint8 có chiếu sáng không đều, nhiễu muối tiêu và mặt nạ chuẩn."""
    yy, xx = np.mgrid[0:size, 0:size]
    gt_mask = np.zeros((size, size), dtype=np.uint8)

    # Các vật thể hình học dạng thanh và vòng tròn rỗng (độ dày nét ~10-14 px)
    dist_c = np.sqrt((xx - 40) ** 2 + (yy - 42) ** 2)
    gt_mask[(dist_c >= 14) & (dist_c <= 25)] = 255
    gt_mask[24:36, 72:112] = 255
    gt_mask[76:88, 20:64] = 255
    gt_mask[72:108, 82:94] = 255
    gt_mask[96:108, 70:110] = 255

    # Trường chiếu sáng nghiêng mạnh từ 25 (trái trên) đến 185 (phải dưới)
    illumination = 25.0 + 160.0 * (0.55 * (xx / (size - 1)) + 0.45 * (yy / (size - 1)))
    gray_clean = illumination.copy()
    gray_clean[gt_mask == 255] = np.clip(illumination[gt_mask == 255] + 62.0, 0, 255)

    # Thêm nhiễu Gaussian nhẹ và nhiễu muối tiêu (lỗ đen trên vật thể, đốm trắng trên nền)
    noisy = gray_clean + rng.normal(0.0, 4.0, size=(size, size))
    salt = rng.random((size, size)) < 0.012
    pepper = rng.random((size, size)) < 0.012
    noisy[salt] = 248.0
    noisy[pepper] = 8.0
    gray_u8 = np.clip(np.round(noisy), 0, 255).astype(np.uint8)

    # Tạo ảnh BGR 3 kênh (OpenCV dùng thứ tự kênh B, G, R)
    bgr_img = np.stack([gray_u8, np.clip(gray_u8.astype(np.int16) - 4, 0, 255).astype(np.uint8), gray_u8], axis=-1)
    return bgr_img, gt_mask


# === SNIPPET: otsu_thresholding | Tự cài đặt phân ngưỡng Otsu và đối chiếu OpenCV ===
def between_class_variance(gray: np.ndarray) -> np.ndarray:
    """Phương sai giữa hai nhóm sigma_B^2(t) cho mọi ngưỡng t từ 0 tới 255; nhóm tối là các mức <= t."""
    if gray.ndim != 2 or gray.size == 0 or gray.dtype != np.uint8:
        raise ValueError("Ảnh đầu vào phải là mảng 2D kiểu uint8 khác rỗng.")

    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    total = float(gray.size)
    probs = hist / total
    levels = np.arange(256, dtype=np.float64)

    w0 = np.cumsum(probs)
    w1 = 1.0 - w0
    cum_mean = np.cumsum(probs * levels)
    mu_total = cum_mean[-1]

    # Tính phương sai liên lớp sigma_B^2(t) = w0 * w1 * (mu0 - mu1)^2 cho mọi t in [0, 255]
    valid = (w0 > 0.0) & (w1 > 0.0)
    sigma_b2 = np.zeros(256, dtype=np.float64)
    mu0 = np.zeros(256, dtype=np.float64)
    mu1 = np.zeros(256, dtype=np.float64)
    mu0[valid] = cum_mean[valid] / w0[valid]
    mu1[valid] = (mu_total - cum_mean[valid]) / w1[valid]
    sigma_b2[valid] = w0[valid] * w1[valid] * (mu0[valid] - mu1[valid]) ** 2
    return sigma_b2


def otsu_threshold_numpy(gray: np.ndarray) -> tuple[int, np.ndarray, float]:
    """Ngưỡng Otsu t* làm sigma_B^2 lớn nhất (t nhỏ nhất nếu hòa), trả về (t*, mask uint8, sigma_B^2)."""
    sigma_b2 = between_class_variance(gray)
    best_t = int(np.argmax(sigma_b2))
    best_var = float(sigma_b2[best_t])
    binary_mask = np.where(gray > best_t, np.uint8(255), np.uint8(0))
    return best_t, binary_mask, best_var


def count_regions(mask: np.ndarray) -> tuple[int, int]:
    """Số vùng trắng (8 lân cận) và số vùng đen (4 lân cận, kể cả nền ngoài) của một mặt nạ."""
    white = cv2.connectedComponents((mask > 0).astype(np.uint8), connectivity=8)[0] - 1
    black = cv2.connectedComponents((mask == 0).astype(np.uint8), connectivity=4)[0] - 1
    return int(white), int(black)


def verify_otsu_demo(bgr_img: np.ndarray, gt_mask: np.ndarray) -> dict[str, np.ndarray]:
    """Otsu tính tay trên ảnh 4x4, rồi so ngưỡng cố định, Otsu và ngưỡng thích nghi trên ảnh 128x128."""
    print("=== 1. Otsu trên ảnh 4x4 ===")
    hand_4x4 = np.array(
        [
            [10, 10, 20, 20],
            [10, 20, 20, 10],
            [80, 80, 90, 90],
            [80, 90, 90, 80],
        ],
        dtype=np.uint8,
    )
    sigma = between_class_variance(hand_4x4)
    print("sigma_B^2 theo ngưỡng t:")
    for t in (10, 20, 79, 80):
        print(f"  t = {t}: {sigma[t]:.1f}")
    t_np, mask_np, var_np = otsu_threshold_numpy(hand_4x4)
    ties = np.flatnonzero(np.isclose(sigma, sigma.max()))
    print(f"Cực đại {var_np:.1f} khi t từ {ties[0]} tới {ties[-1]}")
    print(f"  Otsu chọn t = {t_np}")
    t_cv, mask_cv = cv2.threshold(hand_4x4, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    print(f"cv2 THRESH_OTSU: t = {int(t_cv)}, khớp: {np.array_equal(mask_np, mask_cv)}")

    print("\n=== 2. Ba cách phân ngưỡng ảnh 128x128 ===")
    # Chuyển (H, W, 3) BGR sang ảnh xám (H, W) uint8 bằng cv2.cvtColor
    gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)

    _, mask_global = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
    t_otsu, mask_otsu, _ = otsu_threshold_numpy(gray)
    t_otsu_cv, mask_otsu_cv = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Ngưỡng tại mỗi pixel = trung bình Gaussian trong cửa sổ 45x45 trừ C; C = -16 nghĩa là phải sáng hơn 16 mức
    mask_adapt = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        blockSize=45,
        C=-16,
    )

    fg = gt_mask > 0
    print("  cách          IoU    nền sai  vật mất")
    for name, m in [("cố định 127", mask_global), (f"Otsu t = {t_otsu}", mask_otsu), ("thích nghi", mask_adapt)]:
        iou, _ = compute_iou_and_dice(m, gt_mask)
        bg_wrong = float(np.mean(m[~fg] > 0))
        fg_lost = float(np.mean(m[fg] == 0))
        print(f"  {name:<14}{iou:.3f}  {bg_wrong:<9.0%}{fg_lost:.0%}")
    print(f"Otsu NumPy khớp cv2 (t = {int(t_otsu_cv)}): {np.array_equal(mask_otsu, mask_otsu_cv)}")
    return {"gray": gray, "gt": gt_mask, "mask_global": mask_global, "mask_otsu": mask_otsu,
            "mask_adapt": mask_adapt, "t_otsu": np.array(t_otsu)}


# === SNIPPET: binary_morphology | Phép co, giãn, Opening và Closing trên ma trận 5x5 ===
def erode_binary_numpy(mask: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    """Phép co nhị phân (Erosion) với đệm 0 ở biên và phần tử cấu trúc vuông toàn 1."""
    if mask.ndim != 2 or kernel_size < 3 or kernel_size % 2 == 0:
        raise ValueError("mask phải là mảng 2D và kernel_size phải là số nguyên lẻ >= 3.")
    pad = kernel_size // 2
    binary_01 = (mask > 0).astype(np.uint8)
    padded = np.pad(binary_01, pad_width=pad, mode="constant", constant_values=0)
    windows = np.lib.stride_tricks.sliding_window_view(padded, (kernel_size, kernel_size))
    eroded = np.all(windows == 1, axis=(-2, -1))
    return (eroded.astype(np.uint8)) * 255


def dilate_binary_numpy(mask: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    """Phép giãn nhị phân (Dilation) với đệm 0 ở biên và phần tử cấu trúc vuông toàn 1."""
    if mask.ndim != 2 or kernel_size < 3 or kernel_size % 2 == 0:
        raise ValueError("mask phải là mảng 2D và kernel_size phải là số nguyên lẻ >= 3.")
    pad = kernel_size // 2
    binary_01 = (mask > 0).astype(np.uint8)
    padded = np.pad(binary_01, pad_width=pad, mode="constant", constant_values=0)
    windows = np.lib.stride_tricks.sliding_window_view(padded, (kernel_size, kernel_size))
    dilated = np.any(windows == 1, axis=(-2, -1))
    return (dilated.astype(np.uint8)) * 255


def opening_numpy(mask: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    """Phép mở (Opening): Co trước, Giãn sau để xóa nhiễu đốm trắng nhỏ."""
    return dilate_binary_numpy(erode_binary_numpy(mask, kernel_size), kernel_size)


def closing_numpy(mask: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    """Phép đóng (Closing): Giãn trước, Co sau để lấp lỗ đen nhỏ bên trong vật thể."""
    return erode_binary_numpy(dilate_binary_numpy(mask, kernel_size), kernel_size)


def verify_morphology_5x5() -> None:
    """Kiểm chứng ví dụ tính tay 5x5 và đối chiếu biên OpenCV."""
    print("\n=== 3. Co, giãn, mở, đóng trên mặt nạ 5x5 ===")

    gt_5x5 = np.array(
        [
            [0, 0, 0, 0, 0],
            [0, 1, 1, 1, 0],
            [0, 1, 1, 1, 0],
            [0, 1, 1, 1, 0],
            [0, 0, 0, 0, 0],
        ],
        dtype=np.uint8,
    ) * 255

    # Trường hợp A: có 1 đốm nhiễu cô lập ở góc (0, 4) -> dùng Opening để xóa
    m_noisy = gt_5x5.copy()
    m_noisy[0, 4] = 255
    eroded_a = erode_binary_numpy(m_noisy, kernel_size=3)
    opened_a = opening_numpy(m_noisy, kernel_size=3)
    cv_opened_a = cv2.morphologyEx(
        m_noisy, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0
    )
    print(f"Đốm lẻ ở (0, 4): sau co còn {(eroded_a > 0).sum()} px")
    print(f"  mở xong trùng mặt nạ đúng: {np.array_equal(opened_a, gt_5x5)}")

    # Trường hợp B: có 1 lỗ trống ở tâm (2, 2) -> dùng Closing (biên đệm 0) để lấp
    m_hole = gt_5x5.copy()
    m_hole[2, 2] = 0
    dilated_b = dilate_binary_numpy(m_hole, kernel_size=3)
    closed_b = closing_numpy(m_hole, kernel_size=3)
    cv_closed_zero = cv2.morphologyEx(
        m_hole, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0
    )
    cv_closed_default = cv2.morphologyEx(m_hole, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    print(f"Lỗ ở (2, 2): sau giãn có {(dilated_b > 0).sum()} px")
    print(f"  đóng xong trùng mặt nạ đúng: {np.array_equal(closed_b, gt_5x5)}")
    same_cv = np.array_equal(opened_a, cv_opened_a) and np.array_equal(closed_b, cv_closed_zero)
    print(f"cv2 khi đệm 0 cho cùng kết quả: {same_cv}")
    print(f"cv2 với biên mặc định: đóng cho {int((cv_closed_default > 0).sum())}/25 px")


# === SNIPPET: morphology_pipeline | Làm sạch mặt nạ, đo IoU/Dice và chuyển sang mảng NCHW chuẩn PyTorch ===
def run_cleanup_and_tensor_bridge(bgr_img: np.ndarray, mask_adapt: np.ndarray, gt_mask: np.ndarray) -> dict[str, np.ndarray]:
    """So hai thứ tự mở và đóng trên mặt nạ thích nghi, rồi chuyển ảnh và mặt nạ sang bố cục PyTorch."""
    print("\n=== 4. Làm sạch mặt nạ thích nghi ===")

    variants = {
        "mặt nạ đúng": gt_mask,
        "thô": mask_adapt,
        "mở rồi đóng": closing_numpy(opening_numpy(mask_adapt, 3), 3),
        "đóng rồi mở": opening_numpy(closing_numpy(mask_adapt, 3), 3),
        "trung vị 3x3": cv2.medianBlur(mask_adapt, 3),
    }
    print("  cách          IoU    trắng  đen")
    for name, m in variants.items():
        iou, _ = compute_iou_and_dice(m, gt_mask)
        white, black = count_regions(m)
        print(f"  {name:<14}{iou:.3f}  {white:<7}{black}")
    cleaned = variants["đóng rồi mở"]

    # Chuyển ảnh OpenCV (H, W, 3) BGR uint8 -> RGB -> bố cục (N, C, H, W) float32 [0, 1] sẵn sàng cho torch.from_numpy
    rgb_img = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
    img_nchw = np.transpose(rgb_img, (2, 0, 1))[np.newaxis, ...].astype(np.float32) / 255.0
    mask_nchw_float = (cleaned > 0).astype(np.float32)[np.newaxis, np.newaxis, ...]
    mask_nhw_long = (cleaned > 0).astype(np.int64)[np.newaxis, ...]

    print(f"Ảnh {img_nchw.shape} {img_nchw.dtype}")
    print(f"Mặt nạ cho BCE {mask_nchw_float.shape} {mask_nchw_float.dtype}")
    print(f"Mặt nạ cho CE {mask_nhw_long.shape} {mask_nhw_long.dtype}")
    return variants


# === SNIPPET: main_run | Chạy toàn bộ ví dụ ===
def main() -> None:
    rng = set_seed(SEED)
    bgr_img, gt_mask = make_synthetic_uneven_lighting_bgr(rng, size=128)
    outputs = verify_otsu_demo(bgr_img, gt_mask)
    verify_morphology_5x5()
    run_cleanup_and_tensor_bridge(bgr_img, outputs["mask_adapt"], gt_mask)


if __name__ == "__main__":
    main()
