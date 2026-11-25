"""CV-05: Phân ngưỡng (Global, Otsu, Adaptive) và Hình thái học (Erosion, Dilation, Opening, Closing)."""

from __future__ import annotations

import os

os.environ.setdefault("MPLBACKEND", "Agg")

import cv2
import numpy as np
import torch

SEED = 42


def set_seed(seed: int = SEED) -> np.random.Generator:
    """Thiết lập seed cố định cho NumPy và PyTorch CPU."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    return rng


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
def otsu_threshold_numpy(gray: np.ndarray) -> tuple[int, np.ndarray, float]:
    """Tìm ngưỡng Otsu t* tối đa hóa phương sai liên lớp và trả về (t*, mask uint8, sigma_B^2)."""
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

    best_t = int(np.argmax(sigma_b2))
    best_var = float(sigma_b2[best_t])
    binary_mask = np.where(gray > best_t, np.uint8(255), np.uint8(0))
    return best_t, binary_mask, best_var


def verify_otsu_demo(bgr_img: np.ndarray, gt_mask: np.ndarray) -> dict[str, np.ndarray]:
    """Kiểm chứng Otsu trên ma trận 4x4 tính tay và so sánh Global/Otsu/Adaptive trên ảnh 128x128."""
    print("=== 1. Phân ngưỡng Otsu và so sánh các phương pháp phân ngưỡng ===")

    hand_4x4 = np.array(
        [
            [10, 10, 20, 20],
            [10, 20, 20, 10],
            [80, 80, 90, 90],
            [80, 90, 90, 80],
        ],
        dtype=np.uint8,
    )
    t_np, mask_np, var_np = otsu_threshold_numpy(hand_4x4)
    t_cv, mask_cv = cv2.threshold(hand_4x4, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    print(f"Ví dụ 4x4 -> Otsu NumPy: t*={t_np}, sigma_B^2={var_np:.1f} | OpenCV: t*={int(t_cv)}, khớp={np.array_equal(mask_np, mask_cv)}")

    # Chuyển (H, W, 3) BGR sang ảnh xám (H, W) uint8 bằng cv2.cvtColor
    gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)

    _, mask_global = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
    t_otsu, mask_otsu, _ = otsu_threshold_numpy(gray)
    t_otsu_cv, mask_otsu_cv = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask_adapt = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        blockSize=45,
        C=-16,
    )

    for name, m in [
        ("Global (T=127)", mask_global),
        (f"Otsu (t*={t_otsu}, cv={int(t_otsu_cv)})", mask_otsu),
        ("Adaptive Gaussian (45, C=-16)", mask_adapt),
    ]:
        iou, dice = compute_iou_and_dice(m, gt_mask)
        print(f"{name:<32} -> IoU={iou:.4f} | Dice={dice:.4f}")

    assert np.array_equal(mask_otsu, mask_otsu_cv), "Otsu NumPy phải khớp hoàn toàn với OpenCV"
    return {"gray": gray, "mask_otsu": mask_otsu, "mask_adapt": mask_adapt}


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
    print("\n=== 2. Kiểm chứng hình thái học trên mặt nạ 5x5 ===")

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
    iou_before_a, dice_before_a = compute_iou_and_dice(m_noisy, gt_5x5)
    iou_after_a, dice_after_a = compute_iou_and_dice(opened_a, gt_5x5)
    print(f"M_noisy -> Số pixel sau Erosion={(eroded_a > 0).sum()}, khớp OpenCV Opening={np.array_equal(opened_a, cv_opened_a)}")
    print(f"M_noisy -> IoU: {iou_before_a:.4f} -> {iou_after_a:.4f} | Dice: {dice_before_a:.4f} -> {dice_after_a:.4f}")

    # Trường hợp B: có 1 lỗ trống ở tâm (2, 2) -> dùng Closing (biên đệm 0) để lấp
    m_hole = gt_5x5.copy()
    m_hole[2, 2] = 0
    dilated_b = dilate_binary_numpy(m_hole, kernel_size=3)
    closed_b = closing_numpy(m_hole, kernel_size=3)
    cv_closed_zero = cv2.morphologyEx(
        m_hole, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0
    )
    cv_closed_default = cv2.morphologyEx(m_hole, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    iou_before_b, dice_before_b = compute_iou_and_dice(m_hole, gt_5x5)
    iou_after_b, dice_after_b = compute_iou_and_dice(closed_b, gt_5x5)
    print(f"M_hole  -> Số pixel sau Dilation={(dilated_b > 0).sum()}, khớp OpenCV Closing(borderValue=0)={np.array_equal(closed_b, cv_closed_zero)}")
    print(f"M_hole  -> IoU: {iou_before_b:.4f} -> {iou_after_b:.4f} | Dice: {dice_before_b:.4f} -> {dice_after_b:.4f}")
    print(f"Lưu ý biên OpenCV mặc định trên lưới 5x5 -> Số pixel foreground={int((cv_closed_default > 0).sum())}/25")


# === SNIPPET: morphology_pipeline | Làm sạch mặt nạ, đo IoU/Dice và chuyển sang PyTorch tensor ===
def run_cleanup_and_tensor_bridge(bgr_img: np.ndarray, mask_adapt: np.ndarray, gt_mask: np.ndarray) -> None:
    """Áp dụng Opening + Closing trên mặt nạ Adaptive và chuyển sang tensor PyTorch (N, C, H, W)."""
    print("\n=== 3. Làm sạch mặt nạ thực tế và chuyển đổi sang PyTorch tensor ===")

    iou_raw, dice_raw = compute_iou_and_dice(mask_adapt, gt_mask)
    opened = opening_numpy(mask_adapt, kernel_size=3)
    iou_open, dice_open = compute_iou_and_dice(opened, gt_mask)
    cleaned = closing_numpy(opened, kernel_size=3)
    iou_clean, dice_clean = compute_iou_and_dice(cleaned, gt_mask)

    print(f"Trước hình thái học (Adaptive) : IoU={iou_raw:.4f} | Dice={dice_raw:.4f}")
    print(f"Sau Opening (xóa nhiễu muối)   : IoU={iou_open:.4f} | Dice={dice_open:.4f}")
    print(f"Sau Closing (lấp lỗ tiêu)      : IoU={iou_clean:.4f} | Dice={dice_clean:.4f}")

    # Chuyển ảnh OpenCV (H, W, 3) BGR uint8 -> RGB -> PyTorch (N, C, H, W) float32 [0, 1]
    rgb_img = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
    img_tensor = torch.from_numpy(rgb_img).permute(2, 0, 1).unsqueeze(0).to(torch.float32) / 255.0
    mask_tensor_float = torch.from_numpy((cleaned > 0).astype(np.float32)).unsqueeze(0).unsqueeze(0)
    mask_tensor_long = torch.from_numpy((cleaned > 0).astype(np.int64)).unsqueeze(0)

    print(
        f"Ảnh BGR NumPy: shape={bgr_img.shape}, dtype={bgr_img.dtype} | "
        f"PyTorch img: shape={tuple(img_tensor.shape)}, dtype={img_tensor.dtype}, "
        f"range=[{img_tensor.min().item():.2f}, {img_tensor.max().item():.2f}]"
    )
    print(
        f"Mặt nạ NumPy: shape={cleaned.shape}, dtype={cleaned.dtype} | "
        f"PyTorch BCE mask={tuple(mask_tensor_float.shape)} ({mask_tensor_float.dtype}), "
        f"CE mask={tuple(mask_tensor_long.shape)} ({mask_tensor_long.dtype})"
    )


def main() -> None:
    rng = set_seed(SEED)
    bgr_img, gt_mask = make_synthetic_uneven_lighting_bgr(rng, size=128)
    outputs = verify_otsu_demo(bgr_img, gt_mask)
    verify_morphology_5x5()
    run_cleanup_and_tensor_bridge(bgr_img, outputs["mask_adapt"], gt_mask)


if __name__ == "__main__":
    main()
