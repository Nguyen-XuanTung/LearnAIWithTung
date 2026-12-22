"""CV-03: Lọc ảnh và tích chập không gian từ NumPy đến OpenCV và PyTorch."""

from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn.functional as F

SEED = 42


def set_seed(seed: int = SEED) -> np.random.Generator:
    """Khởi tạo bộ sinh số ngẫu nhiên cố định cho NumPy và PyTorch CPU."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    return rng


def pad_image_2d(image: np.ndarray, pad_h: int, pad_w: int, border: str) -> np.ndarray:
    """Đệm biên cho ảnh 2D (H, W) theo ba chế độ chuẩn OpenCV."""
    if pad_h < 0 or pad_w < 0:
        raise ValueError("pad_h và pad_w phải >= 0.")
    if pad_h == 0 and pad_w == 0:
        return image
    pad_width = ((pad_h, pad_h), (pad_w, pad_w))
    if border == "zero":
        return np.pad(image, pad_width, mode="constant", constant_values=0.0)
    if border == "replicate":
        return np.pad(image, pad_width, mode="edge")
    if border == "reflect101":
        # Reflect kiểu OpenCV BORDER_REFLECT_101: không lặp lại pixel ngoài cùng (dcb|abcd|cba)
        return np.pad(image, pad_width, mode="reflect")
    raise ValueError(f"Chế độ biên không hỗ trợ: {border}")


# === SNIPPET: conv_scratch_and_5x5 | Tương quan chéo, tích chập, ví dụ 5x5 và quy ước BGR/RGB ===
def spatial_filter_2d_numpy(
    image: np.ndarray,
    kernel: np.ndarray,
    mode: str = "correlation",
    border: str = "reflect101",
) -> np.ndarray:
    """Lọc tuyến tính 2D (H, W) hoặc 3D (H, W, C) bằng NumPy với float64."""
    img = np.asarray(image, dtype=np.float64)
    ker = np.asarray(kernel, dtype=np.float64)
    if ker.ndim != 2 or ker.shape[0] % 2 == 0 or ker.shape[1] % 2 == 0:
        raise ValueError("Kernel phải là ma trận 2D có kích thước lẻ (K_h, K_w).")
    if mode not in {"correlation", "convolution"}:
        raise ValueError("mode phải là 'correlation' hoặc 'convolution'.")

    eff_ker = np.flip(ker, axis=(0, 1)) if mode == "convolution" else ker
    k_h, k_w = eff_ker.shape
    pad_h, pad_w = k_h // 2, k_w // 2

    if img.ndim == 2:
        padded = pad_image_2d(img, pad_h, pad_w, border)
        h_out, w_out = img.shape
        out = np.zeros((h_out, w_out), dtype=np.float64)
        for y in range(h_out):
            for x in range(w_out):
                patch = padded[y : y + k_h, x : x + k_w]
                out[y, x] = float(np.sum(patch * eff_ker))
        return out

    if img.ndim == 3:
        channels = [
            spatial_filter_2d_numpy(img[:, :, c], eff_ker, mode="correlation", border=border)
            for c in range(img.shape[2])
        ]
        return np.stack(channels, axis=2)

    raise ValueError("Ảnh đầu vào phải có 2 chiều (H, W) hoặc 3 chiều (H, W, C).")


def median_filter_2d_numpy(
    image: np.ndarray,
    kernel_size: int = 3,
    border: str = "replicate",
) -> np.ndarray:
    """Bộ lọc trung vị phi tuyến cho ảnh 2D (H, W) hoặc 3D (H, W, C)."""
    if kernel_size <= 0 or kernel_size % 2 == 0:
        raise ValueError("kernel_size phải là số nguyên dương lẻ.")
    img = np.asarray(image)
    pad = kernel_size // 2

    if img.ndim == 2:
        padded = pad_image_2d(img.astype(np.float64), pad, pad, border)
        h_out, w_out = img.shape
        out = np.zeros((h_out, w_out), dtype=np.float64)
        for y in range(h_out):
            for x in range(w_out):
                window = padded[y : y + kernel_size, x : x + kernel_size]
                out[y, x] = float(np.median(window))
        return out.astype(img.dtype)

    if img.ndim == 3:
        channels = [
            median_filter_2d_numpy(img[:, :, c], kernel_size=kernel_size, border=border)
            for c in range(img.shape[2])
        ]
        return np.stack(channels, axis=2)

    raise ValueError("Ảnh đầu vào phải có 2 chiều (H, W) hoặc 3 chiều (H, W, C).")


def verify_5x5_and_tensor_conventions() -> dict[str, np.ndarray]:
    """Kiểm chứng ví dụ 5x5 tính tay, đối chiếu correlation vs convolution và BGR/RGB/NCHW."""
    print("=== 1. Ảnh 5x5: cạnh dọc 10|80 và một điểm nhiễu 255 ===")
    img_5x5 = np.array(
        [
            [10, 10, 10, 80, 80],
            [10, 10, 10, 80, 80],
            [10, 10, 255, 80, 80],
            [10, 10, 10, 80, 80],
            [10, 10, 10, 80, 80],
        ],
        dtype=np.uint8,
    )
    box_3x3 = np.ones((3, 3), dtype=np.float64) / 9.0
    gauss_3x3 = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], dtype=np.float64) / 16.0

    box_zero = spatial_filter_2d_numpy(img_5x5, box_3x3, mode="correlation", border="zero")
    box_rep = spatial_filter_2d_numpy(img_5x5, box_3x3, mode="correlation", border="replicate")
    gauss_rep = spatial_filter_2d_numpy(img_5x5, gauss_3x3, mode="correlation", border="replicate")
    med_rep = median_filter_2d_numpy(img_5x5, kernel_size=3, border="replicate")

    print(f"Box ở góc (0, 0): đệm 0 cho {box_zero[0, 0]:.2f}, lặp biên cho {box_rep[0, 0]:.2f}")
    print("Ô (2, 2), gốc 255:")
    print(f"  Box {box_rep[2, 2]:.2f}, Gaussian {gauss_rep[2, 2]:.2f}, Median {med_rep[2, 2]}")
    print("Ô (2, 3), gốc 80, sát cạnh:")
    print(f"  Box {box_rep[2, 3]:.2f}, Gaussian {gauss_rep[2, 3]:.2f}, Median {med_rep[2, 3]}")
    print(f"Median 3x3, hàng 2: {med_rep[2].tolist()}")

    # Đối chiếu correlation vs convolution với kernel bất đối xứng
    asym_ker = np.array([[1, 0, -1], [2, 0, -2], [1, 0, -1]], dtype=np.float64)
    np_corr = spatial_filter_2d_numpy(img_5x5, asym_ker, mode="correlation", border="zero")
    np_conv = spatial_filter_2d_numpy(img_5x5, asym_ker, mode="convolution", border="zero")
    cv_corr = cv2.filter2D(
        img_5x5.astype(np.float64),
        ddepth=cv2.CV_64F,
        kernel=asym_ker,
        borderType=cv2.BORDER_CONSTANT,
    )
    print("Kernel không đối xứng [[1, 0, -1], [2, 0, -2], [1, 0, -1]]:")
    print(f"  cv2.filter2D trùng tương quan: {bool(np.allclose(np_corr, cv_corr))}")
    print(f"  tương quan ô (2, 2): {np_corr[2, 2]:.0f}, tích chập: {np_conv[2, 2]:.0f}")

    # Quy ước RGB vs OpenCV BGR và (H, W, C) uint8 vs PyTorch (N, C, H, W) float32
    bgr_hwc = np.zeros((5, 5, 3), dtype=np.uint8)
    bgr_hwc[:, :, 2] = 200  # Kênh R (chỉ số 2 trong BGR) = 200
    bgr_hwc[:, :, 0] = 30   # Kênh B (chỉ số 0 trong BGR) = 30
    rgb_hwc = cv2.cvtColor(bgr_hwc, cv2.COLOR_BGR2RGB)
    tensor_nchw = torch.from_numpy(rgb_hwc.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)

    # Lọc Gaussian 3x3 bằng OpenCV (BGR -> RGB) và PyTorch F.conv2d (depthwise groups=3)
    cv_gauss_bgr = cv2.filter2D(
        bgr_hwc.astype(np.float32) / 255.0,
        ddepth=cv2.CV_32F,
        kernel=gauss_3x3.astype(np.float32),
        borderType=cv2.BORDER_CONSTANT,
    )
    cv_gauss_rgb = cv2.cvtColor(cv_gauss_bgr, cv2.COLOR_BGR2RGB)
    w_pt = torch.from_numpy(gauss_3x3.astype(np.float32)).view(1, 1, 3, 3).repeat(3, 1, 1, 1)
    pt_gauss = F.conv2d(tensor_nchw, w_pt, padding=1, groups=3)
    pt_gauss_hwc = pt_gauss.squeeze(0).permute(1, 2, 0).numpy()

    print(f"Ảnh BGR {bgr_hwc.shape} -> tensor {tuple(tensor_nchw.shape)}")
    print(f"  Gaussian của cv2.filter2D và F.conv2d khớp: {bool(np.allclose(cv_gauss_rgb, pt_gauss_hwc, atol=1e-6))}")
    return {"img": img_5x5, "box": box_rep, "gauss": gauss_rep, "median": med_rep}


# === SNIPPET: separable_gaussian_benchmark | Bộ lọc Gaussian tách rời 2D -> hai lượt 1D ===
def gaussian_kernel_1d(ksize: int, sigma: float) -> np.ndarray:
    """Tạo vector trọng số Gaussian 1D chuẩn hóa có tổng bằng 1."""
    if ksize <= 0 or ksize % 2 == 0 or sigma <= 0:
        raise ValueError("ksize phải là số nguyên dương lẻ và sigma > 0.")
    radius = ksize // 2
    coords = np.arange(-radius, radius + 1, dtype=np.float64)
    weights = np.exp(-(coords ** 2) / (2.0 * sigma ** 2))
    return weights / np.sum(weights)


def gaussian_kernel_2d(ksize: int, sigma: float) -> np.ndarray:
    """Tạo kernel Gaussian 2D bằng tích ngoài của hai vector 1D."""
    g1d = gaussian_kernel_1d(ksize, sigma)
    return np.outer(g1d, g1d)


def separable_conv2d_numpy(image: np.ndarray, k1d: np.ndarray, border: str = "reflect101") -> np.ndarray:
    """Thực hiện tích chập 2D tách rời thành lọc ngang 1D rồi lọc dọc 1D."""
    img = np.asarray(image, dtype=np.float64)
    k = len(k1d)
    pad = k // 2
    padded_h = pad_image_2d(img, 0, pad, border)
    h, w = img.shape
    horiz = np.zeros((h, w), dtype=np.float64)
    for x in range(w):
        horiz[:, x] = padded_h[:, x : x + k] @ k1d

    padded_v = pad_image_2d(horiz, pad, 0, border)
    out = np.zeros((h, w), dtype=np.float64)
    for y in range(h):
        out[y, :] = k1d @ padded_v[y : y + k, :]
    return out


def benchmark_separable_gaussian() -> None:
    """So sánh độ chính xác và chi phí tính toán giữa Gaussian 2D trực tiếp và tách rời 1D."""
    print("\n=== 2. Tách rời bộ lọc Gaussian 2D thành hai lượt 1D ===")
    rng = set_seed(SEED)
    img = rng.uniform(0.0, 255.0, size=(128, 128))
    ksize = 11
    sigma = 2.0

    k1d = gaussian_kernel_1d(ksize, sigma)
    k2d = gaussian_kernel_2d(ksize, sigma)

    out_2d = spatial_filter_2d_numpy(img, k2d, mode="correlation", border="reflect101")
    out_sep = separable_conv2d_numpy(img, k1d, border="reflect101")

    out_cv = cv2.sepFilter2D(img, ddepth=cv2.CV_64F, kernelX=k1d, kernelY=k1d, borderType=cv2.BORDER_REFLECT_101)
    ops_2d = ksize * ksize
    ops_sep = 2 * ksize

    print(f"Kernel {ksize}x{ksize}, sigma {sigma}: nhân-cộng mỗi pixel {ops_2d} và {ops_sep}")
    print(f"Kernel 2D bằng tích ngoài hai kernel 1D: {bool(np.allclose(k2d, np.outer(k1d, k1d)))}")
    print(f"Lọc 2D và hai lượt 1D khớp: {bool(np.allclose(out_2d, out_sep))}")
    print(f"Khớp cv2.sepFilter2D: {bool(np.allclose(out_sep, out_cv))}")


# === SNIPPET: denoising_comparison | So sánh Box, Gaussian, Median, Bilateral và làm nét ảnh ===
def build_synthetic_bgr_scene(size: int = 128) -> np.ndarray:
    """Tạo ảnh màu BGR (size, size, 3) uint8 có nền chuyển sắc và cạnh hình học sắc nét."""
    y_grid, x_grid = np.mgrid[0:size, 0:size]
    bg_b = (30 + 60 * (x_grid / size)).astype(np.uint8)
    bg_g = (45 + 40 * (y_grid / size)).astype(np.uint8)
    bg_r = np.full((size, size), 35, dtype=np.uint8)
    img_bgr = np.stack([bg_b, bg_g, bg_r], axis=2)

    cv2.rectangle(img_bgr, (14, 18), (62, 74), color=(30, 190, 230), thickness=-1)
    cv2.circle(img_bgr, center=(92, 46), radius=24, color=(235, 160, 40), thickness=-1)
    cv2.line(img_bgr, (18, 108), (112, 86), color=(240, 240, 240), thickness=4)
    return img_bgr


def compute_psnr(clean: np.ndarray, restored: np.ndarray) -> float:
    """Tính PSNR (dB) giữa ảnh gốc và ảnh đã lọc trong dải [0, 255]."""
    mse = float(np.mean((clean.astype(np.float64) - restored.astype(np.float64)) ** 2))
    if mse == 0.0:
        return float("inf")
    return 10.0 * np.log10((255.0 ** 2) / mse)


def compare_denoisers_and_sharpening() -> dict[str, object]:
    """Đánh giá bốn bộ lọc trên nhiễu Gaussian và nhiễu muối tiêu, minh họa lỗi tràn uint8 khi làm nét."""
    print("\n=== 3. Lọc hai loại nhiễu, rồi làm nét ===")
    rng = set_seed(SEED)
    clean_bgr = build_synthetic_bgr_scene(128)

    # Kịch bản A: Nhiễu Gaussian cộng tính (sigma = 18)
    gauss_noise = rng.normal(loc=0.0, scale=18.0, size=clean_bgr.shape)
    noisy_gauss = np.clip(clean_bgr.astype(np.float64) + gauss_noise, 0, 255).astype(np.uint8)

    # Kịch bản B: Nhiễu muối tiêu (8% pixel bị gán 0 hoặc 255 độc lập theo từng pixel)
    noisy_sp = clean_bgr.copy()
    sp_mask = rng.random(size=clean_bgr.shape[:2])
    noisy_sp[sp_mask < 0.04] = 0
    noisy_sp[(sp_mask >= 0.04) & (sp_mask < 0.08)] = 255

    results: dict[str, dict[str, np.ndarray]] = {}
    for label, noisy_img in [("Nhiễu Gaussian sigma 18", noisy_gauss), ("Nhiễu muối tiêu 8%", noisy_sp)]:
        box_out = cv2.blur(noisy_img, ksize=(3, 3))
        gauss_out = cv2.GaussianBlur(noisy_img, ksize=(5, 5), sigmaX=1.1)
        med_out = cv2.medianBlur(noisy_img, ksize=3)
        bilat_out = cv2.bilateralFilter(noisy_img, d=5, sigmaColor=45, sigmaSpace=2.0)

        print(f"{label}, PSNR trước lọc {compute_psnr(clean_bgr, noisy_img):.2f} dB")
        print("  bộ lọc         PSNR   MAE")
        outs = {"nhiễu": noisy_img}
        for fname, out_img in [
            ("Box 3x3", box_out),
            ("Gaussian 5x5", gauss_out),
            ("Median 3x3", med_out),
            ("Bilateral d=5", bilat_out),
        ]:
            psnr = compute_psnr(clean_bgr, out_img)
            mae = float(np.mean(np.abs(clean_bgr.astype(np.float64) - out_img.astype(np.float64))))
            print(f"  {fname:<15}{psnr:<7.2f}{mae:.2f}")
            outs[fname] = out_img
        results[label] = outs

    # Làm nét: giá trị thật có thể vượt 255, nên tính trên float32 rồi mới cắt về [0, 255]
    k_sharp = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)
    blurred_bgr = cv2.GaussianBlur(clean_bgr, ksize=(5, 5), sigmaX=1.0)
    sharp_float = cv2.filter2D(blurred_bgr.astype(np.float32), ddepth=cv2.CV_32F, kernel=k_sharp)
    sharp_safe = np.clip(sharp_float, 0, 255).astype(np.uint8)
    sharp_cv_u8 = cv2.filter2D(blurred_bgr, ddepth=-1, kernel=k_sharp)  # OpenCV bão hòa về [0, 255]
    yy, xx, cc = np.unravel_index(int(np.argmax(sharp_float)), sharp_float.shape)
    p = blurred_bgr[..., cc]
    nbrs = [int(p[yy - 1, xx]), int(p[yy + 1, xx]), int(p[yy, xx - 1]), int(p[yy, xx + 1])]
    with np.errstate(over="ignore"):
        wrap_u8 = np.uint8(5) * p[yy, xx] - p[yy - 1, xx] - p[yy + 1, xx] - p[yy, xx - 1] - p[yy, xx + 1]
    print(f"Làm nét: {int((sharp_float > 255).sum())} giá trị vượt 255")
    print(f"Ô ({yy}, {xx}) kênh R: tâm {int(p[yy, xx])}, lân cận {nbrs}")
    print(f"  float32 {sharp_float[yy, xx, cc]:.0f}, cắt {sharp_safe[yy, xx, cc]}")
    print(f"  cv2 uint8 {sharp_cv_u8[yy, xx, cc]}, NumPy uint8 {int(wrap_u8)}")
    return {"clean": clean_bgr, "results": results}


# === SNIPPET: main_run | Chạy toàn bộ ví dụ ===
def main() -> None:
    verify_5x5_and_tensor_conventions()
    benchmark_separable_gaussian()
    compare_denoisers_and_sharpening()


if __name__ == "__main__":
    main()
