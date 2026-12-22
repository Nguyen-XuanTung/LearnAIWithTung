"""CV-01: Ảnh số và biểu diễn tensor ảnh (RGB vs BGR, HWC vs NCHW, tọa độ ảnh và chuẩn hóa)."""

from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision.transforms import v2

SEED = 42


def set_seed(seed: int = SEED) -> None:
    """Thiết lập hạt giống ngẫu nhiên cho NumPy và PyTorch trên CPU."""
    np.random.seed(seed)
    torch.manual_seed(seed)


# === SNIPPET: hand_5x5_rgb_bgr | Kiểm chứng ví dụ ảnh 5x5, RGB vs BGR và ảnh xám BT.601 ===
def verify_5x5_image_and_channels() -> np.ndarray:
    """Tạo ảnh RGB 5x5, đối chiếu với BGR của OpenCV, ảnh xám BT.601 và tràn số uint8."""
    print("=== 1. VÍ DỤ ẢNH 5x5: RGB vs OPENCV BGR & ẢNH XÁM BT.601 ===")

    # Tạo ảnh RGB kích thước (H=5, W=5, C=3) kiểu uint8
    # Nền xanh dương dịu [20, 60, 200], tâm 3x3 màu đỏ cam [220, 40, 20]
    img_rgb = np.zeros((5, 5, 3), dtype=np.uint8)
    img_rgb[:, :] = np.array([20, 60, 200], dtype=np.uint8)
    img_rgb[1:4, 1:4] = np.array([220, 40, 20], dtype=np.uint8)

    print(f"Ảnh RGB: shape={img_rgb.shape}, dtype={img_rgb.dtype}, nbytes={img_rgb.nbytes} bytes")
    print(f"Pixel góc (r=0, c=0) RGB: {img_rgb[0, 0].tolist()}")
    print(f"Pixel tâm (r=2, c=2) RGB: {img_rgb[2, 2].tolist()}")

    # Mô phỏng đọc/ghi qua OpenCV bằng bộ nhớ đệm (không ghi file ra đĩa)
    # OpenCV mặc định dùng hệ màu BGR khi encode/decode và imread
    img_bgr_for_encode = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    ok, png_buf = cv2.imencode(".png", img_bgr_for_encode)
    assert ok, "Không thể nén ảnh PNG trong bộ nhớ."
    img_bgr_decoded = cv2.imdecode(png_buf, cv2.IMREAD_COLOR)
    img_rgb_restored = cv2.cvtColor(img_bgr_decoded, cv2.COLOR_BGR2RGB)

    print(f"Pixel tâm (r=2, c=2) khi đọc bằng OpenCV (BGR): {img_bgr_decoded[2, 2].tolist()}")
    print(f"Khớp hoàn toàn sau cvtColor(BGR2RGB): {bool(np.array_equal(img_rgb, img_rgb_restored))}")

    # Đối chiếu công thức ảnh xám BT.601: Y = 0.299*R + 0.587*G + 0.114*B
    r_ch = img_rgb[:, :, 0].astype(np.float64)
    g_ch = img_rgb[:, :, 1].astype(np.float64)
    b_ch = img_rgb[:, :, 2].astype(np.float64)
    gray_manual_float = 0.299 * r_ch + 0.587 * g_ch + 0.114 * b_ch
    gray_manual_u8 = np.rint(gray_manual_float).astype(np.uint8)
    gray_cv2 = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)

    print(
        f"Ảnh xám (r=0, c=0): tính tay={gray_manual_float[0, 0]:.2f} -> uint8={int(gray_manual_u8[0, 0])}, "
        f"cv2={int(gray_cv2[0, 0])}"
    )
    print(
        f"Ảnh xám (r=2, c=2): tính tay={gray_manual_float[2, 2]:.2f} -> uint8={int(gray_manual_u8[2, 2])}, "
        f"cv2={int(gray_cv2[2, 2])}"
    )
    print(f"Độ lệch tối đa giữa tính tay và cv2.COLOR_RGB2GRAY: {int(np.max(np.abs(gray_manual_u8.astype(np.int16) - gray_cv2.astype(np.int16))))}")

    # Kiểm chứng tràn số uint8 (modulo 256) vs bão hòa (saturation) trên ma trận ảnh (1, 1)
    val_a = np.array([[220]], dtype=np.uint8)
    val_b = np.array([[60]], dtype=np.uint8)
    wrap_sum = val_a + val_b
    sat_sum = np.clip(val_a.astype(np.int32) + val_b.astype(np.int32), 0, 255).astype(np.uint8)
    cv_sat_sum = cv2.add(val_a, val_b)
    print(
        f"Cộng uint8: 220 + 60 -> NumPy wrap-around={int(wrap_sum[0, 0])}, "
        f"np.clip={int(sat_sum[0, 0])}, cv2.add={int(cv_sat_sum[0, 0])}"
    )
    return img_rgb


# === SNIPPET: hwc_to_nchw_tensor | Chuyển đổi (H, W, C) uint8 sang PyTorch (N, C, H, W) float32 ===
def to_nchw(img_rgb: np.ndarray) -> torch.Tensor:
    """Cách đúng: đưa trục kênh lên trước bằng permute, giữ nguyên thứ tự không gian."""
    return torch.from_numpy(img_rgb).permute(2, 0, 1).unsqueeze(0).float() / 255.0


def wrong_reshape_nchw(img_rgb: np.ndarray) -> torch.Tensor:
    """Cách sai: reshape chỉ cắt lại dãy số theo thứ tự bộ nhớ, trộn R, G, B của các pixel liền nhau."""
    h, w, c = img_rgb.shape
    return torch.from_numpy(np.ascontiguousarray(img_rgb)).float().reshape(1, c, h, w) / 255.0


def convert_hwc_to_nchw_and_verify(img_rgb: np.ndarray) -> None:
    """Chuyển ảnh (H, W, C) uint8 sang (N, C, H, W) float32 và chỉ ra lỗi sai khi dùng reshape."""
    print("\n=== 2. CHUYỂN ĐỔI (H, W, C) uint8 SANG PYTORCH (N, C, H, W) float32 ===")

    # Cách đúng: giữ nguyên thứ tự không gian, chỉ đưa trục kênh C lên trước (permute/transpose)
    tensor_nchw = to_nchw(img_rgb)
    np_chw = np.transpose(img_rgb, (2, 0, 1)).astype(np.float32) / 255.0

    print(f"Tensor PyTorch đúng: shape={tuple(tensor_nchw.shape)}, dtype={tensor_nchw.dtype}, range=[{float(tensor_nchw.min()):.4f}, {float(tensor_nchw.max()):.4f}]")
    print(f"Khớp với NumPy transpose(2, 0, 1): {bool(np.allclose(tensor_nchw.squeeze(0).numpy(), np_chw))}")

    ch_means = tensor_nchw.mean(dim=(0, 2, 3))
    print(f"Trung bình chuẩn hóa [0, 1] theo kênh (R, G, B): {[round(float(m), 4) for m in ch_means]}")

    # Cách sai kinh điển: dùng reshape(1, 3, H, W) làm trộn lẫn 3 kênh màu theo từng hàng
    wrong_reshape = wrong_reshape_nchw(img_rgb)
    print(f"reshape(1, 3, 5, 5) có bằng permute đúng không? {bool(torch.equal(tensor_nchw, wrong_reshape))}")
    print("Hàng 0 kênh 0, permute (toàn R nền = 20/255):")
    print([round(float(v), 4) for v in tensor_nchw[0, 0, 0]])
    print("Hàng 0 kênh 0, reshape sai (lẫn R, G, B):")
    print([round(float(v), 4) for v in wrong_reshape[0, 0, 0]])

    # Chuẩn hóa mean/std theo từng kênh bằng Broadcasting (1, 3, 1, 1) và chạy thử Conv2d
    mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)
    tensor_norm = (tensor_nchw - mean) / std

    # Kiểm chứng tương đương với torchvision.transforms.v2 (ToImage -> ToDtype -> Normalize)
    v2_pipe = v2.Compose(
        [
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    tensor_v2 = v2_pipe(img_rgb)
    v2_match = bool(torch.allclose(tensor_v2, tensor_norm.squeeze(0), atol=1e-6))

    conv = nn.Conv2d(in_channels=3, out_channels=4, kernel_size=3, padding=1)
    with torch.no_grad():
        out_feat = conv(tensor_norm)
    print(f"Đầu vào chuẩn hóa shape={tuple(tensor_norm.shape)} -> Conv2d(3, 4, k=3, p=1) out shape={tuple(out_feat.shape)}")
    print(f"torchvision.transforms.v2 (ToImage->ToDtype->Normalize) khớp thủ công: {v2_match}")


# === SNIPPET: coords_roi_batch | Hệ tọa độ ảnh, cắt ROI (view vs copy) và chuẩn hóa batch ===
def demo_coords_roi_and_batch() -> None:
    """Minh họa quy ước tọa độ (r, c) vs (width, height), cắt ROI (view/copy) và đóng gói batch."""
    print("\n=== 3. TỌA ĐỘ ẢNH, CẮT ROI (VIEW vs COPY) VÀ ĐÓNG GÓI BATCH ===")
    rng = np.random.default_rng(SEED)

    # Tạo ảnh tổng hợp (H=64, W=96, C=3) theo hệ RGB có nhiễu nền nhẹ
    canvas_rgb = rng.integers(10, 25, size=(64, 96, 3), dtype=np.uint8)
    # Vẽ hình chữ nhật theo tọa độ OpenCV (x=cột, y=hàng): hai đầu mút (20, 10) và (59, 41) là INCLUSIVE (gồm cả pixel 59 và 41)
    cv2.rectangle(canvas_rgb, (20, 10), (59, 41), color=(230, 80, 40), thickness=-1)
    cv2.circle(canvas_rgb, center=(75, 45), radius=10, color=(40, 200, 120), thickness=-1)

    # Cắt ROI theo lát cắt NumPy [y1:y2, x1:x2]: chỉ số kết thúc EXCLUSIVE nên dùng [10:42, 20:60] để lấy đúng 32x40 pixel
    roi_view = canvas_rgb[10:42, 20:60]
    roi_copy = canvas_rgb[10:42, 20:60].copy()
    print(f"Canvas shape (H, W, C)={canvas_rgb.shape} | ROI shape={roi_view.shape}")
    print(f"roi_view dùng chung bộ nhớ với ảnh: {np.shares_memory(canvas_rgb, roi_view)}")
    print(f"roi_copy dùng chung bộ nhớ với ảnh: {np.shares_memory(canvas_rgb, roi_copy)}")

    # Lưu ý thứ tự kích thước của cv2.resize là (width, height), ngược với (H, W)
    resized = cv2.resize(canvas_rgb, (48, 32), interpolation=cv2.INTER_AREA)
    print(f"cv2.resize(canvas_rgb, (W=48, H=32)) -> shape mới (H, W, C)={resized.shape}")

    # Tạo mini-batch N=8 ảnh (8, 32, 32, 3) uint8 -> (8, 3, 32, 32) float32
    batch_nhwc = rng.integers(0, 256, size=(8, 32, 32, 3), dtype=np.uint8)
    batch_nchw = torch.from_numpy(batch_nhwc).permute(0, 3, 1, 2).float() / 255.0
    print(f"Batch NumPy (N, H, W, C)={batch_nhwc.shape} -> PyTorch (N, C, H, W)={tuple(batch_nchw.shape)}, dtype={batch_nchw.dtype}")


# === SNIPPET: main_run | Chạy cả bài ===
def main() -> None:
    set_seed(SEED)
    img_rgb = verify_5x5_image_and_channels()
    convert_hwc_to_nchw_and_verify(img_rgb)
    demo_coords_roi_and_batch()


if __name__ == "__main__":
    main()
