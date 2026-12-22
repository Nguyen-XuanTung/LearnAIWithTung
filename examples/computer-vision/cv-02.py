"""CV-02: Không gian màu (RGB/BGR, Grayscale, HSV) và biến đổi hình học Affine."""

from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn.functional as F

SEED = 42


def set_seed(seed: int = SEED) -> np.random.Generator:
    """Thiết lập seed cho NumPy và PyTorch CPU."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    return rng


# === SNIPPET: color_spaces_scratch | Chuyển đổi không gian màu RGB/BGR sang Grayscale và HSV từ đầu ===
def bgr_to_rgb(img_bgr: np.ndarray) -> np.ndarray:
    """Hoán đổi thứ tự kênh màu từ OpenCV BGR sang RGB chuẩn trên ảnh (H, W, 3)."""
    if img_bgr.ndim != 3 or img_bgr.shape[2] != 3:
        raise ValueError("Ảnh đầu vào phải có dạng (H, W, 3).")
    return img_bgr[..., ::-1].copy()


def rgb_to_grayscale_scratch(img_rgb: np.ndarray) -> np.ndarray:
    """Chuyển ảnh RGB uint8 (H, W, 3) sang ảnh xám (H, W) theo chuẩn BT.601."""
    if img_rgb.ndim != 3 or img_rgb.shape[2] != 3:
        raise ValueError("Ảnh RGB phải có dạng (H, W, 3).")
    rgb_f = img_rgb.astype(np.float64)
    gray = 0.299 * rgb_f[..., 0] + 0.587 * rgb_f[..., 1] + 0.114 * rgb_f[..., 2]
    return np.clip(np.round(gray), 0, 255).astype(np.uint8)


def rgb_to_hsv_opencv_scratch(img_rgb: np.ndarray) -> np.ndarray:
    """Chuyển ảnh RGB uint8 (H, W, 3) sang HSV uint8 theo thang OpenCV (H in [0,179], S,V in [0,255])."""
    if img_rgb.ndim != 3 or img_rgb.shape[2] != 3:
        raise ValueError("Ảnh RGB phải có dạng (H, W, 3).")
    rgb_f = img_rgb.astype(np.float64) / 255.0
    r, g, b = rgb_f[..., 0], rgb_f[..., 1], rgb_f[..., 2]

    c_max = np.max(rgb_f, axis=-1)
    c_min = np.min(rgb_f, axis=-1)
    delta = c_max - c_min

    hue_deg = np.zeros_like(c_max)
    nz = delta > 0.0
    mask_r = nz & (c_max == r)
    mask_g = nz & (c_max == g) & ~mask_r
    mask_b = nz & ~mask_r & ~mask_g

    hue_deg[mask_r] = 60.0 * (((g[mask_r] - b[mask_r]) / delta[mask_r]) % 6.0)
    hue_deg[mask_g] = 60.0 * (((b[mask_g] - r[mask_g]) / delta[mask_g]) + 2.0)
    hue_deg[mask_b] = 60.0 * (((r[mask_b] - g[mask_b]) / delta[mask_b]) + 4.0)
    hue_deg = np.where(hue_deg < 0.0, hue_deg + 360.0, hue_deg)

    sat = np.divide(delta, c_max, out=np.zeros_like(c_max), where=c_max > 0.0)
    val = c_max

    h_u8 = (np.round(hue_deg / 2.0).astype(np.int32) % 180).astype(np.uint8)
    s_u8 = np.clip(np.round(sat * 255.0), 0, 255).astype(np.uint8)
    v_u8 = np.clip(np.round(val * 255.0), 0, 255).astype(np.uint8)
    return np.stack([h_u8, s_u8, v_u8], axis=-1)


def demo_color_spaces() -> dict[str, np.ndarray]:
    """Kiểm chứng công thức tính tay, đối chiếu OpenCV và phân vùng màu bền vững theo HSV."""
    print("=== 1. RGB, ảnh xám và HSV ===")
    # Pixel cam chuẩn RGB=(204, 102, 51), tương ứng OpenCV BGR=(51, 102, 204)
    pixel_rgb = np.array([[[204, 102, 51]]], dtype=np.uint8)
    pixel_bgr = pixel_rgb[..., ::-1].copy()

    gray_np = rgb_to_grayscale_scratch(pixel_rgb)
    gray_cv = cv2.cvtColor(pixel_bgr, cv2.COLOR_BGR2GRAY)
    hsv_np = rgb_to_hsv_opencv_scratch(pixel_rgb)
    hsv_cv = cv2.cvtColor(pixel_bgr, cv2.COLOR_BGR2HSV)
    # Lỗi phổ biến: truyền nhầm ảnh RGB vào cờ COLOR_BGR2HSV
    hsv_wrong = cv2.cvtColor(pixel_rgb, cv2.COLOR_BGR2HSV)

    print(f"Pixel RGB {pixel_rgb[0,0].tolist()}")
    print(f"  xám: tự tính {int(gray_np[0,0])}, OpenCV {int(gray_cv[0,0])}")
    print(f"  HSV tự tính: {hsv_np[0,0].tolist()}")
    print(f"  HSV OpenCV: {hsv_cv[0,0].tolist()}")
    print(f"  đưa RGB vào BGR2HSV: {hsv_wrong[0,0].tolist()}")
    # Cùng một màu, OpenCV có ba thang cho H: uint8 (độ / 2), _FULL (độ * 255 / 360) và float32 (độ)
    h_full = int(cv2.cvtColor(pixel_bgr, cv2.COLOR_BGR2HSV_FULL)[0, 0, 0])
    h_f32 = float(cv2.cvtColor(pixel_bgr.astype(np.float32) / 255.0, cv2.COLOR_BGR2HSV)[0, 0, 0])
    print(f"  H: uint8 {int(hsv_cv[0, 0, 0])}, _FULL {h_full}, float32 {h_f32:.1f}")

    # Tạo ảnh BGR tổng hợp gồm 2 vùng cam (sáng mạnh và bóng râm) cùng nền xanh lá
    scene_rgb = np.zeros((32, 64, 3), dtype=np.uint8)
    scene_rgb[:, :] = [40, 140, 60]        # Nền xanh lá
    scene_rgb[6:26, 6:26] = [230, 115, 55]  # Vật thể cam dưới ánh sáng mạnh
    scene_rgb[6:26, 38:58] = [100, 50, 24]  # Cùng vật thể cam nhưng trong bóng râm
    scene_bgr = scene_rgb[..., ::-1].copy()

    # Phân ngưỡng trên RGB (chỉ bắt được vùng sáng nếu đặt ngưỡng R > 180)
    rgb_mask = (scene_rgb[..., 0] > 180) & (scene_rgb[..., 1] < 140)
    # Phân ngưỡng trên HSV: chỉ cần lọc theo sắc độ Hue (5 <= H <= 18) và Saturation >= 120
    scene_hsv = cv2.cvtColor(scene_bgr, cv2.COLOR_BGR2HSV)
    hsv_mask = (
        (scene_hsv[..., 0] >= 5)
        & (scene_hsv[..., 0] <= 18)
        & (scene_hsv[..., 1] >= 120)
        & (scene_hsv[..., 2] >= 40)
    )
    gt_orange = np.zeros((32, 64), dtype=bool)
    gt_orange[6:26, 6:26] = True
    gt_orange[6:26, 38:58] = True

    rgb_recall = float(np.sum(rgb_mask & gt_orange) / np.sum(gt_orange))
    hsv_recall = float(np.sum(hsv_mask & gt_orange) / np.sum(gt_orange))
    for name, (yy, xx) in [("Cam dưới đèn", (10, 10)), ("Cam trong bóng râm", (10, 42))]:
        print(f"{name}: RGB {scene_rgb[yy, xx].tolist()} -> HSV {scene_hsv[yy, xx].tolist()}")
    print(f"Nền xanh lá: HSV {scene_hsv[0, 0].tolist()}")
    print(f"Recall vật cam: ngưỡng RGB {rgb_recall:.2f}, ngưỡng HSV {hsv_recall:.2f}")
    return {"scene_rgb": scene_rgb, "scene_hsv": scene_hsv, "rgb_mask": rgb_mask, "hsv_mask": hsv_mask}


# === SNIPPET: affine_bilinear_scratch | Ma trận biến đổi Affine 2D và nội suy song tuyến tính (Bilinear) ===
def build_rotation_affine_matrix(
    center: tuple[float, float],
    angle_deg: float,
    scale: float = 1.0,
    tx: float = 0.0,
    ty: float = 0.0,
) -> np.ndarray:
    """Tạo ma trận Affine 2x3 theo quy ước trục y hướng xuống của OpenCV."""
    cx, cy = center
    theta = np.deg2rad(angle_deg)
    alpha = scale * float(np.cos(theta))
    beta = scale * float(np.sin(theta))
    return np.array(
        [
            [alpha, beta, (1.0 - alpha) * cx - beta * cy + tx],
            [-beta, alpha, beta * cx + (1.0 - alpha) * cy + ty],
        ],
        dtype=np.float64,
    )


def warp_affine_scratch(
    img: np.ndarray,
    M: np.ndarray,
    out_hw: tuple[int, int],
    mode: str = "bilinear",
) -> np.ndarray:
    """Biến đổi Affine bằng ánh xạ ngược (inverse mapping) cho ảnh 2D (H, W) hoặc 3D (H, W, C)."""
    if mode not in {"nearest", "bilinear"}:
        raise ValueError("mode phải là 'nearest' hoặc 'bilinear'.")
    arr = np.asarray(img, dtype=np.float64)
    if arr.ndim not in {2, 3}:
        raise ValueError("Ảnh đầu vào phải có dạng (H, W) hoặc (H, W, C).")
    m_mat = np.asarray(M, dtype=np.float64)
    if m_mat.shape != (2, 3):
        raise ValueError("Ma trận Affine M phải có kích thước (2, 3).")

    h_in, w_in = arr.shape[:2]
    h_out, w_out = out_hw
    if h_out <= 0 or w_out <= 0:
        raise ValueError("out_hw phải có chiều cao và chiều rộng dương.")

    m_full = np.vstack([m_mat, [0.0, 0.0, 1.0]])
    if abs(float(np.linalg.det(m_full))) < 1e-12:
        raise ValueError("Ma trận Affine M suy biến, không thể nghịch đảo.")
    m_inv = np.linalg.inv(m_full)

    ys, xs = np.meshgrid(
        np.arange(h_out, dtype=np.float64),
        np.arange(w_out, dtype=np.float64),
        indexing="ij",
    )
    src_x = m_inv[0, 0] * xs + m_inv[0, 1] * ys + m_inv[0, 2]
    src_y = m_inv[1, 0] * xs + m_inv[1, 1] * ys + m_inv[1, 2]

    def sample_pixel(px: np.ndarray, py: np.ndarray) -> np.ndarray:
        valid = (px >= 0) & (px < w_in) & (py >= 0) & (py < h_in)
        cx = np.clip(px, 0, w_in - 1)
        cy = np.clip(py, 0, h_in - 1)
        vals = arr[cy, cx]
        if arr.ndim == 3:
            return np.where(valid[..., None], vals, 0.0)
        return np.where(valid, vals, 0.0)

    if mode == "nearest":
        nx = np.round(src_x).astype(np.int64)
        ny = np.round(src_y).astype(np.int64)
        return sample_pixel(nx, ny).astype(np.float32)

    x0 = np.floor(src_x).astype(np.int64)
    y0 = np.floor(src_y).astype(np.int64)
    x1 = x0 + 1
    y1 = y0 + 1
    ax = src_x - x0
    ay = src_y - y0
    if arr.ndim == 3:
        ax = ax[..., None]
        ay = ay[..., None]

    out = (
        (1.0 - ax) * (1.0 - ay) * sample_pixel(x0, y0)
        + ax * (1.0 - ay) * sample_pixel(x1, y0)
        + (1.0 - ax) * ay * sample_pixel(x0, y1)
        + ax * ay * sample_pixel(x1, y1)
    )
    return out.astype(np.float32)


def demo_affine_and_interpolation() -> dict[str, np.ndarray]:
    """Kiểm chứng ví dụ 5x5 tính tay và so sánh Nearest vs Bilinear vs Bicubic."""
    print("\n=== 2. Affine 5x5 và nội suy song tuyến tính ===")
    img_5x5 = (np.arange(1, 26, dtype=np.float32).reshape(5, 5)) * 10.0
    m_shift = np.array([[1.0, 0.0, 0.75], [0.0, 1.0, -0.5]], dtype=np.float64)

    warped_scratch = warp_affine_scratch(img_5x5, m_shift, (5, 5), mode="bilinear")
    warped_cv = cv2.warpAffine(
        img_5x5, m_shift, (5, 5), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0
    )
    print(f"Ô (2, 2): tự tính {warped_scratch[2, 2]:.2f}, OpenCV {warped_cv[2, 2]:.2f}")
    print(f"Cả ảnh 5x5 khớp OpenCV: {bool(np.allclose(warped_scratch, warped_cv, atol=1e-4))}")

    # Kiểm chứng ma trận xoay 30 độ quanh tâm (2, 2)
    m_rot_scratch = build_rotation_affine_matrix(center=(2.0, 2.0), angle_deg=30.0, scale=1.0)
    m_rot_cv = cv2.getRotationMatrix2D((2.0, 2.0), 30.0, 1.0)
    print("Ma trận xoay 30 độ quanh (2, 2):")
    print(np.round(m_rot_cv, 4))
    print(f"Khớp cv2.getRotationMatrix2D: {bool(np.allclose(m_rot_scratch, m_rot_cv, atol=1e-12))}")

    # So sánh sai số tái tạo khi xoay +30 độ rồi xoay ngược -30 độ trên ảnh 64x64 mượt
    yy, xx = np.meshgrid(np.linspace(-1.0, 1.0, 64), np.linspace(-1.0, 1.0, 64), indexing="ij")
    pattern = ((np.sin(6.0 * xx) * np.cos(6.0 * yy) + 1.0) * 127.5).astype(np.float32)
    m_fwd = cv2.getRotationMatrix2D((31.5, 31.5), 30.0, 1.0)
    m_bwd = cv2.getRotationMatrix2D((31.5, 31.5), -30.0, 1.0)

    inner = slice(16, 48)
    back: dict[str, np.ndarray] = {}
    print("Xoay 30 độ rồi xoay ngược, vùng tâm 32x32:")
    print("  cách     MAE     max     pixel trùng")
    for label, flag in [
        ("INTER_NEAREST", cv2.INTER_NEAREST),
        ("INTER_LINEAR", cv2.INTER_LINEAR),
        ("INTER_CUBIC", cv2.INTER_CUBIC),
    ]:
        rot_1 = cv2.warpAffine(pattern, m_fwd, (64, 64), flags=flag)
        rot_back = cv2.warpAffine(rot_1, m_bwd, (64, 64), flags=flag)
        err = np.abs(pattern[inner, inner] - rot_back[inner, inner])
        back[label] = rot_back
        name = label.replace("INTER_", "")
        print(f"  {name:<9}{err.mean():<8.4f}{err.max():<8.2f}{np.mean(err == 0):.1%}")
    return {"pattern": pattern, "back": back}


# === SNIPPET: cv_to_pytorch_tensor | Chuyển đổi (H, W, C) uint8 BGR sang (N, C, H, W) float32 cho PyTorch ===
def bgr_uint8_to_pytorch_nchw(images_bgr: list[np.ndarray], out_hw: tuple[int, int] = (32, 32)) -> torch.Tensor:
    """Chuẩn hóa danh sách ảnh OpenCV BGR (H, W, C) uint8 thành tensor PyTorch (N, C, H, W) float32."""
    tensors: list[torch.Tensor] = []
    target_w, target_h = out_hw[1], out_hw[0]
    for img_bgr in images_bgr:
        if img_bgr.ndim != 3 or img_bgr.shape[2] != 3 or img_bgr.dtype != np.uint8:
            raise ValueError("Mỗi ảnh phải có dạng (H, W, 3) kiểu uint8.")
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(img_rgb, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
        img_f32 = resized.astype(np.float32) / 255.0
        chw = torch.from_numpy(img_f32).permute(2, 0, 1).contiguous()
        tensors.append(chw)
    return torch.stack(tensors, dim=0)


def demo_pytorch_pipeline() -> None:
    """Minh họa chuyển đổi (H, W, C) uint8 -> (N, C, H, W) float32 và F.grid_sample trên CPU."""
    print("\n=== 3. Từ OpenCV sang PyTorch ===")
    rng = set_seed(SEED)
    img1_bgr = rng.integers(0, 256, size=(48, 64, 3), dtype=np.uint8)
    img2_bgr = rng.integers(0, 256, size=(40, 40, 3), dtype=np.uint8)

    batch_nchw = bgr_uint8_to_pytorch_nchw([img1_bgr, img2_bgr], out_hw=(32, 32))
    print(f"Hai ảnh BGR {img1_bgr.shape} và {img2_bgr.shape}")
    print(f"  -> batch {tuple(batch_nchw.shape)} {batch_nchw.dtype}")
    print(f"  giá trị trong [{batch_nchw.min():.3f}, {batch_nchw.max():.3f}]")

    # Biến đổi Affine khả vi trong PyTorch: theta của F.affine_grid là ánh xạ NGƯỢC (đích -> nguồn) trên lưới chuẩn hóa [-1, 1];
    # dùng ảnh vuông (32, 32) để phép xoay trực giao không bị méo tỷ lệ khung hình H != W
    theta = torch.tensor(
        [
            [[0.866, 0.5, 0.0], [-0.5, 0.866, 0.0]],
            [[1.0, 0.0, 0.25], [0.0, 1.0, -0.15]],
        ],
        dtype=torch.float32,
    )
    grid = F.affine_grid(theta, size=list(batch_nchw.shape), align_corners=False)
    warped_batch = F.grid_sample(batch_nchw, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    print(f"F.grid_sample: {tuple(warped_batch.shape)}, trung bình {warped_batch.mean():.4f}")


# === SNIPPET: main_run | Chạy toàn bộ ví dụ ===
def main() -> None:
    demo_color_spaces()
    demo_affine_and_interpolation()
    demo_pytorch_pipeline()


if __name__ == "__main__":
    main()
