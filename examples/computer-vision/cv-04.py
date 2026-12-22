"""CV-04: Phát hiện biên cạnh (Edge Detection) với Sobel, Laplacian và Canny."""

from __future__ import annotations

from collections import deque

import cv2
import numpy as np
import torch
import torch.nn.functional as F

SEED = 42


def set_seed(seed: int = SEED) -> np.random.Generator:
    """Thiết lập seed cố định cho NumPy và PyTorch CPU."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    return rng


# === SNIPPET: hand_5x5_sobel_laplacian | Ví dụ tính tay 5x5 với Sobel, Laplacian và lỗi uint8 ===
def demo_hand_worked_5x5() -> np.ndarray:
    """Đối chiếu phép tính tay Sobel, Laplacian và sự cố tràn số uint8 trên mảng 5x5."""
    print("=== 1. Sobel và Laplace trên ảnh 5x5 ===")
    patch_5x5 = np.array(
        [
            [20, 20, 120, 120, 20],
            [20, 20, 120, 120, 20],
            [20, 60, 120, 80, 20],
            [20, 120, 120, 20, 20],
            [20, 120, 60, 20, 20],
        ],
        dtype=np.uint8,
    )

    # Tích chập/tương quan Sobel thủ công tại phần lõi 3x3 (chỉ số hàng, cột từ 1..3)
    kx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)
    ky = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float64)
    k_lap4 = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float64)

    patch_f = patch_5x5.astype(np.float64)
    for r, c in [(2, 1), (2, 2), (2, 3)]:
        win = patch_f[r - 1 : r + 2, c - 1 : c + 2]
        gx = float(np.sum(win * kx))
        gy = float(np.sum(win * ky))
        mag = float(np.hypot(gx, gy))
        l1_mag = abs(gx) + abs(gy)
        angle_deg = float(np.degrees(np.arctan2(gy, gx)))
        lap4 = float(np.sum(win * k_lap4))
        print(f"Ô ({r}, {c}), I = {patch_5x5[r, c]}: Gx {gx:.0f}, Gy {gy:.0f}")
        print(f"  |G| {mag:.2f}, |Gx|+|Gy| {l1_mag:.0f}")
        print(f"  góc {angle_deg:.2f} độ, Laplace {lap4:.0f}")

    # Đối chiếu trực tiếp với cv2.Sobel dùng ddepth=CV_64F vs sai lầm dùng ddepth=CV_8U
    gx_cv_f64 = cv2.Sobel(patch_5x5, cv2.CV_64F, 1, 0, ksize=3)
    gy_cv_f64 = cv2.Sobel(patch_5x5, cv2.CV_64F, 0, 1, ksize=3)
    gx_cv_u8 = cv2.Sobel(patch_5x5, cv2.CV_8U, 1, 0, ksize=3)
    # cv2.Laplacian ksize=1 dùng trực tiếp K_Lap4 [[0,1,0],[1,-4,1],[0,1,0]]; ksize=3 dùng bộ lọc Sobel bậc 2 cỡ 3x3
    lap_cv_f64 = cv2.Laplacian(patch_5x5, cv2.CV_64F, ksize=1)

    print("cv2.Sobel:")
    print(f"  CV_64F: Gx(2, 1) = {gx_cv_f64[2, 1]:.0f}, Gx(2, 3) = {gx_cv_f64[2, 3]:.0f}")
    print(f"  CV_8U: Gx(2, 1) = {gx_cv_u8[2, 1]}, Gx(2, 3) = {gx_cv_u8[2, 3]}")
    print(f"cv2.Laplacian: (2, 1) = {lap_cv_f64[2, 1]:.0f}, (2, 2) = {lap_cv_f64[2, 2]:.0f}")
    return patch_5x5


# === SNIPPET: color_ordering_and_tensors | Kênh màu BGR vs RGB và PyTorch F.conv2d ===
def demo_color_and_pytorch_tensors() -> None:
    """Minh họa ảnh hưởng thứ tự kênh RGB/BGR và quy ước (H,W,C) uint8 vs (N,C,H,W) float32."""
    print("\n=== 2. Thứ tự kênh và tensor PyTorch ===")
    # Tạo ảnh màu chuẩn RGB kích thước (H=64, W=64, C=3) uint8
    img_rgb = np.zeros((64, 64, 3), dtype=np.uint8)
    img_rgb[:, :] = [20, 40, 180]  # Nền xanh dương đậm (R=20, G=40, B=180)
    img_rgb[16:48, 16:48] = [220, 30, 30]  # Ô vuông đỏ (R=220, G=30, B=30)

    # OpenCV dùng thứ tự BGR: chuyển đổi đúng vs lỗi đọc nhầm RGB như BGR
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    gray_from_rgb = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    gray_from_bgr = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    gray_swapped = cv2.cvtColor(img_rgb, cv2.COLOR_BGR2GRAY)  # Lỗi nhầm RGB thành BGR

    same = int(np.max(np.abs(gray_from_rgb.astype(int) - gray_from_bgr.astype(int)))) == 0
    print(f"RGB2GRAY(RGB) = BGR2GRAY(BGR): {same}")
    print(f"Ô đỏ: xám đúng {gray_from_rgb[32, 32]}, nhầm kênh {gray_swapped[32, 32]}")
    print(f"Nền lam: xám đúng {gray_from_rgb[8, 8]}, nhầm kênh {gray_swapped[8, 8]}")

    # Chuyển từ NumPy (H, W) uint8 sang PyTorch (N=1, C=1, H, W) float32 chuẩn hóa [0, 1]
    gray_f32 = gray_from_rgb.astype(np.float32) / 255.0
    tensor_nchw = torch.from_numpy(gray_f32).unsqueeze(0).unsqueeze(0)  # (1, 1, 64, 64)

    sobel_x_kernel = torch.tensor(
        [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
        dtype=torch.float32,
    ).view(1, 1, 3, 3)

    # Đệm reflect-101 để khớp chính xác quy ước biên mặc định của cv2.Sobel
    padded = F.pad(tensor_nchw, (1, 1, 1, 1), mode="reflect")
    gx_torch = F.conv2d(padded, sobel_x_kernel).squeeze().numpy()
    gx_cv = cv2.Sobel(gray_f32, cv2.CV_32F, 1, 0, ksize=3, borderType=cv2.BORDER_REFLECT_101)

    print(f"Tensor {tuple(tensor_nchw.shape)} {tensor_nchw.dtype}")
    print(f"F.conv2d khớp cv2.Sobel: {bool(np.allclose(gx_torch, gx_cv, atol=1e-6))}")


# === SNIPPET: canny_pipeline_from_scratch | Cài đặt Canny 4 bước bằng NumPy và đối chiếu OpenCV ===
def gaussian_kernel_2d(ksize: int = 5, sigma: float = 1.0) -> np.ndarray:
    """Tạo bộ lọc Gaussian 2D chuẩn hóa tổng bằng 1."""
    if ksize % 2 == 0 or ksize < 3:
        raise ValueError("ksize phải là số lẻ >= 3.")
    if sigma <= 0:
        raise ValueError("sigma phải > 0.")
    half = ksize // 2
    ax = np.arange(-half, half + 1, dtype=np.float64)
    xx, yy = np.meshgrid(ax, ax)
    kernel = np.exp(-(xx**2 + yy**2) / (2.0 * sigma**2))
    return kernel / np.sum(kernel)


def correlate2d_reflect(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Tính tương quan chéo 2D với đệm phản xạ ở biên."""
    kh, kw = kernel.shape
    ph, pw = kh // 2, kw // 2
    padded = np.pad(image.astype(np.float64), ((ph, ph), (pw, pw)), mode="reflect")
    out = np.zeros_like(image, dtype=np.float64)
    for dr in range(kh):
        for dc in range(kw):
            out += kernel[dr, dc] * padded[dr : dr + image.shape[0], dc : dc + image.shape[1]]
    return out


def non_maximum_suppression(mag: np.ndarray, angle_rad: np.ndarray) -> np.ndarray:
    """Làm mảnh biên dọc theo 4 hướng lượng tử hóa (0, 45, 90, 135 độ)."""
    h, w = mag.shape
    suppressed = np.zeros((h, w), dtype=np.float64)
    # Quy góc về [0, 180) độ vì hướng biên đối xứng 180 độ
    angle_deg = np.degrees(angle_rad) % 180.0

    for r in range(1, h - 1):
        for c in range(1, w - 1):
            ang = angle_deg[r, c]
            if (0.0 <= ang < 22.5) or (157.5 <= ang < 180.0):
                q, p = mag[r, c + 1], mag[r, c - 1]
            elif 22.5 <= ang < 67.5:
                q, p = mag[r + 1, c + 1], mag[r - 1, c - 1]
            elif 67.5 <= ang < 112.5:
                q, p = mag[r + 1, c], mag[r - 1, c]
            else:
                q, p = mag[r + 1, c - 1], mag[r - 1, c + 1]

            if mag[r, c] >= q and mag[r, c] >= p:
                suppressed[r, c] = mag[r, c]
    return suppressed


def hysteresis_thresholding(nms: np.ndarray, low_thresh: float, high_thresh: float) -> np.ndarray:
    """Lọc hai ngưỡng và nối biên yếu kề biên mạnh bằng tìm kiếm theo chiều rộng (BFS)."""
    h, w = nms.shape
    strong = nms >= high_thresh
    weak = (nms >= low_thresh) & (~strong)
    edges = np.zeros((h, w), dtype=np.uint8)
    edges[strong] = 255

    queue: deque[tuple[int, int]] = deque(zip(*np.where(strong)))
    while queue:
        r, c = queue.popleft()
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                nr, nc = r + dr, c + dc
                if 0 <= nr < h and 0 <= nc < w and weak[nr, nc] and edges[nr, nc] == 0:
                    edges[nr, nc] = 255
                    queue.append((nr, nc))
    return edges


def canny_numpy(gray_u8: np.ndarray, low_thresh: float, high_thresh: float, sigma: float = 1.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pipeline Canny 4 bước bằng NumPy: Gaussian -> Sobel -> NMS -> Hysteresis."""
    smoothed = correlate2d_reflect(gray_u8, gaussian_kernel_2d(5, sigma=sigma))
    kx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)
    ky = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float64)
    gx = correlate2d_reflect(smoothed, kx)
    gy = correlate2d_reflect(smoothed, ky)
    mag = np.hypot(gx, gy)
    angle = np.arctan2(gy, gx)
    nms = non_maximum_suppression(mag, angle)
    edges = hysteresis_thresholding(nms, low_thresh=low_thresh, high_thresh=high_thresh)
    return mag, nms, edges


def demo_canny_comparison() -> dict[str, np.ndarray]:
    """Canny từng bước trên ảnh 96x96 có nhiễu, so ngưỡng đơn với ngưỡng kép và đối chiếu cv2.Canny."""
    print("\n=== 3. Canny từng bước trên ảnh 96x96 có nhiễu ===")
    rng = set_seed(SEED)

    # Hình chữ nhật sáng dần sang tối (200 -> 55) trên nền 30: cạnh bên trái mạnh, bên phải yếu
    clean = np.full((96, 96), 30, dtype=np.uint8)
    clean[14:53, 12:45] = np.linspace(200.0, 55.0, 33).astype(np.uint8)[None, :]
    cv2.circle(clean, (68, 34), 16, 220, thickness=-1)
    cv2.line(clean, (14, 78), (82, 62), 230, thickness=3)

    noise = rng.normal(loc=0.0, scale=8.0, size=clean.shape)
    noisy = np.clip(clean.astype(np.float64) + noise, 0, 255).astype(np.uint8)
    low, high = 40.0, 150.0

    mag_smooth, nms_map, edges_numpy = canny_numpy(noisy, low_thresh=low, high_thresh=high, sigma=1.0)
    _, _, edges_clean = canny_numpy(clean, low_thresh=low, high_thresh=high, sigma=1.0)
    blurred_cv = cv2.GaussianBlur(noisy, (5, 5), sigmaX=1.0)
    # Cùng hai ngưỡng và cùng độ lớn gradient L2 thì mới so được với bản NumPy
    edges_cv = cv2.Canny(blurred_cv, threshold1=low, threshold2=high, L2gradient=True)

    # Laplace nhạy nhiễu: đếm pixel |Laplace| > 60 trước và sau khi làm mượt (ksize=3 dùng mặt nạ bậc 2 cỡ 3x3)
    lap_raw = np.abs(cv2.Laplacian(noisy, cv2.CV_64F, ksize=3))
    lap_smooth = np.abs(cv2.Laplacian(blurred_cv, cv2.CV_64F, ksize=3))
    print(f"|Laplace| > 60 trên ảnh nhiễu: {int(np.sum(lap_raw > 60))} px")
    print(f"  làm mượt Gaussian trước: {int(np.sum(lap_smooth > 60))} px")
    print(f"|G| >= {low:.0f}: {int(np.sum(mag_smooth >= low))} px, sau NMS {int(np.sum(nms_map >= low))} px")

    # So ngưỡng đơn với ngưỡng kép; "thừa" là pixel cách mọi cạnh thật hơn 1 px, "sót" là cạnh thật không được phủ
    true_edges = edges_clean > 0
    near_true = cv2.dilate(true_edges.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    print(f"Cạnh của ảnh sạch: {int(true_edges.sum())} px")
    print("  cách        px   thừa  sót")
    variants = {"chỉ 150": nms_map >= high, "chỉ 40": nms_map >= low, "kép 40/150": edges_numpy > 0}
    for name, m in variants.items():
        near_m = cv2.dilate(m.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        extra = int(np.sum(m & ~near_true))
        missed = int(np.sum(true_edges & ~near_m))
        print(f"  {name:<12}{int(m.sum()):<5}{extra:<6}{missed}")

    n_np, n_cv = int(np.sum(edges_numpy > 0)), int(np.sum(edges_cv > 0))
    shared = int(np.sum((edges_numpy > 0) & (edges_cv > 0)))
    print(f"Canny NumPy {n_np} px, cv2.Canny {n_cv} px")
    print(f"  chung {shared} px")
    a_mask, b_mask = edges_numpy > 0, edges_cv > 0
    near_a = cv2.dilate(a_mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    near_b = cv2.dilate(b_mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    off_by_one = bool(np.all(near_b[a_mask & ~b_mask]) and np.all(near_a[b_mask & ~a_mask]))
    print(f"Pixel lệch đều sát biên bản kia: {off_by_one}")
    # cv2.Canny không tự làm mượt: gọi thẳng trên ảnh nhiễu thì nhiễu thành biên
    edges_cv_raw = cv2.Canny(noisy, threshold1=low, threshold2=high, L2gradient=True)
    print(f"cv2.Canny trên ảnh chưa làm mượt: {int(np.sum(edges_cv_raw > 0))} px")
    return {"clean": clean, "noisy": noisy, "mag": mag_smooth, "nms": nms_map, "edges": edges_numpy,
            "edges_cv": edges_cv, "variants": variants}


# === SNIPPET: main_run | Chạy toàn bộ ví dụ ===
def main() -> None:
    set_seed(SEED)
    demo_hand_worked_5x5()
    demo_color_and_pytorch_tensors()
    demo_canny_comparison()


if __name__ == "__main__":
    main()
