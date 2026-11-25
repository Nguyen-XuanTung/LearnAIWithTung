"""CV-06: Phát hiện và đối khớp đặc trưng (Harris, SIFT, ORB và Lowe Ratio Test)."""

from __future__ import annotations

import os
import time

os.environ.setdefault("MPLBACKEND", "Agg")

import cv2
import numpy as np
import torch

SEED = 42


def create_textured_scene(size: int = 160, seed: int = SEED) -> np.ndarray:
    """Tạo ảnh màu BGR (H, W, 3) uint8 tổng hợp giàu góc và họa tiết đa tỷ lệ."""
    rng = np.random.default_rng(seed)
    img = np.full((size, size, 3), 28, dtype=np.uint8)

    # Bàn cờ nhỏ ở góc trên trái tạo nhiều góc vuông rõ nét
    cell = 10
    for r in range(6):
        for c in range(6):
            if (r + c) % 2 == 0:
                y0, x0 = 18 + r * cell, 18 + c * cell
                img[y0 : y0 + cell, x0 : x0 + cell] = (230, 210, 180)

    # Đa giác và hình chữ nhật xoay ở góc trên phải
    pts_poly = np.array([[96, 22], [140, 32], [134, 72], [90, 58]], dtype=np.int32)
    cv2.fillPoly(img, [pts_poly], (70, 185, 235))
    cv2.polylines(img, [pts_poly], isClosed=True, color=(255, 255, 255), thickness=2)

    # Cụm hình tròn đồng tâm và chữ thập ở góc dưới trái
    cv2.circle(img, (48, 118), 26, (60, 130, 220), -1)
    cv2.circle(img, (48, 118), 14, (240, 240, 240), 2)
    cv2.line(img, (24, 118), (72, 118), (20, 40, 60), 2)
    cv2.line(img, (48, 94), (48, 142), (20, 40, 60), 2)

    # Ngôi sao 4 cánh và vạch chéo ở góc dưới phải
    star = np.array(
        [[118, 86], [125, 108], [146, 115], [125, 122], [118, 144], [111, 122], [90, 115], [111, 108]],
        dtype=np.int32,
    )
    cv2.fillPoly(img, [star], (110, 225, 140))
    cv2.rectangle(img, (94, 88), (142, 142), (210, 210, 210), 1)

    # Làm mịn nhẹ và thêm nhiễu cảm biến nhẹ có SEED cố định
    blurred = cv2.GaussianBlur(img, (3, 3), sigmaX=0.6)
    noise = rng.normal(0.0, 1.5, size=blurred.shape)
    return np.clip(blurred.astype(np.float32) + noise, 0, 255).astype(np.uint8)


# === SNIPPET: color_and_tensor_conventions | Quy ước BGR/RGB (H, W, C) uint8 và tensor PyTorch (N, C, H, W) float32 ===
def inspect_image_and_tensor_conventions(bgr_img: np.ndarray) -> np.ndarray:
    """Minh họa sự khác biệt BGR vs RGB, chuyển ảnh xám và đóng gói tensor (N, C, H, W)."""
    rgb_img = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
    gray_from_bgr = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
    gray_wrong_rgb = cv2.cvtColor(bgr_img, cv2.COLOR_RGB2GRAY)

    # Chuyển từ (H, W, C) uint8 RGB sang batch PyTorch (N, C, H, W) float32 chuẩn hóa [0, 1]
    tensor_nchw = (
        torch.from_numpy(rgb_img).permute(2, 0, 1).unsqueeze(0).to(dtype=torch.float32) / 255.0
    )

    mean_diff = float(np.mean(np.abs(gray_from_bgr.astype(np.float32) - gray_wrong_rgb.astype(np.float32))))
    print("=== 1. Quy ước kênh màu và Tensor ===")
    print(f"BGR shape={bgr_img.shape}, dtype={bgr_img.dtype}, pixel[35,115] BGR={bgr_img[35, 115].tolist()} vs RGB={rgb_img[35, 115].tolist()}")
    print(f"Sai khác trung bình khi nhầm COLOR_RGB2GRAY trên ảnh BGR: {mean_diff:.2f} mức xám")
    print(f"Gray shape={gray_from_bgr.shape}, dtype={gray_from_bgr.dtype} | PyTorch NCHW shape={tuple(tensor_nchw.shape)}, dtype={tensor_nchw.dtype}")
    return gray_from_bgr


# === SNIPPET: harris_5x5_scratch | Tính Harris Corner trên ma trận 5x5 bằng tay và đối chiếu OpenCV ===
def harris_center_response(patch_5x5: np.ndarray, k: float = 0.04) -> tuple[float, float, float, float]:
    """Tính Sxx, Syy, Sxy và đáp ứng Harris R tại cửa sổ 3x3 ở tâm của patch 5x5."""
    arr = np.asarray(patch_5x5, dtype=np.float64)
    if arr.shape != (5, 5):
        raise ValueError("patch_5x5 phải có kích thước (5, 5).")

    # Đạo hàm sai phân trung tâm tại 3x3 điểm bên trong (hàng 1..3, cột 1..3)
    ix = 0.5 * (arr[1:4, 2:5] - arr[1:4, 0:3])
    iy = 0.5 * (arr[2:5, 1:4] - arr[0:3, 1:4])

    sxx = float(np.sum(ix * ix))
    syy = float(np.sum(iy * iy))
    sxy = float(np.sum(ix * iy))

    det_m = sxx * syy - sxy * sxy
    trace_m = sxx + syy
    response_r = det_m - k * (trace_m ** 2)
    return round(sxx, 6), round(syy, 6), round(sxy, 6), round(response_r, 6)


def run_harris_verification(gray_scene: np.ndarray) -> None:
    """Kiểm chứng tính tay Harris 5x5 (góc vs cạnh vs nền phẳng) và chạy cv2.cornerHarris."""
    corner_5x5 = np.array(
        [
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
            [0, 0, 10, 10, 10],
            [0, 0, 10, 10, 10],
            [0, 0, 10, 10, 10],
        ],
        dtype=np.float64,
    )
    edge_5x5 = np.array(
        [
            [0, 0, 10, 10, 10],
            [0, 0, 10, 10, 10],
            [0, 0, 10, 10, 10],
            [0, 0, 10, 10, 10],
            [0, 0, 10, 10, 10],
        ],
        dtype=np.float64,
    )
    flat_5x5 = np.zeros((5, 5), dtype=np.float64)

    print("\n=== 2. Kiểm chứng Harris Corner trên ma trận 5x5 ===")
    for name, patch in [("Góc vuông", corner_5x5), ("Cạnh dọc", edge_5x5), ("Vùng phẳng", flat_5x5)]:
        sxx, syy, sxy, r_val = harris_center_response(patch, k=0.04)
        print(f"{name:10s} -> Sxx={sxx:6.1f}, Syy={syy:6.1f}, Sxy={sxy:5.1f}, R={r_val:9.1f}")

    # OpenCV yêu cầu ảnh đầu vào kiểu float32 cho cornerHarris
    harris_map = cv2.cornerHarris(gray_scene.astype(np.float32), blockSize=2, ksize=3, k=0.04)
    # Non-maximum suppression đơn giản bằng phép giãn nở 3x3 để đếm đỉnh cục bộ
    local_max = cv2.dilate(harris_map, np.ones((3, 3), dtype=np.uint8))
    corner_mask = (harris_map == local_max) & (harris_map > 0.02 * float(harris_map.max()))
    num_corners = int(np.sum(corner_mask))
    print(f"OpenCV cornerHarris trên ảnh {gray_scene.shape}: max_R={float(harris_map.max()):.2e}, số đỉnh góc (>2% max)={num_corners}")


# === SNIPPET: sift_orb_matching | Đối khớp SIFT (L2) và ORB (Hamming) với kiểm tra tỷ lệ Lowe ===
def warp_with_known_transform(
    bgr_img: np.ndarray, angle_deg: float, scale: float, brightness_scale: float = 0.9, brightness_shift: float = 12.0
) -> tuple[np.ndarray, np.ndarray]:
    """Xoay, thu phóng và thay đổi độ sáng ảnh đồng thời trả về ma trận biến đổi chuẩn 2x3."""
    h, w = bgr_img.shape[:2]
    center = (w / 2.0, h / 2.0)
    m_gt = cv2.getRotationMatrix2D(center, angle_deg, scale)
    warped = cv2.warpAffine(bgr_img, m_gt, (w, h), flags=cv2.INTER_LINEAR, borderValue=(28, 28, 28))
    adjusted = np.clip(warped.astype(np.float32) * brightness_scale + brightness_shift, 0, 255).astype(np.uint8)
    return adjusted, m_gt


def evaluate_detector_matching(
    gray_a: np.ndarray,
    gray_b: np.ndarray,
    m_gt: np.ndarray,
    method: str = "sift",
    ratio_thresh: float = 0.75,
    inlier_px: float = 3.0,
) -> dict[str, object]:
    """Chạy SIFT hoặc ORB, đối khớp BFMatcher knnMatch(k=2), lọc Lowe và đo tỷ lệ inlier."""
    t0 = time.perf_counter()
    if method == "sift":
        detector = cv2.SIFT_create(nfeatures=400)
        norm_type = cv2.NORM_L2
    elif method == "orb":
        detector = cv2.ORB_create(nfeatures=400)
        norm_type = cv2.NORM_HAMMING
    else:
        raise ValueError("method phải là 'sift' hoặc 'orb'.")

    kp_a, desc_a = detector.detectAndCompute(gray_a, None)
    kp_b, desc_b = detector.detectAndCompute(gray_b, None)

    if desc_a is None or desc_b is None or len(kp_b) < 2:
        return {
            "method": method.upper(),
            "kp_a": len(kp_a),
            "kp_b": len(kp_b),
            "desc_shape": None,
            "desc_dtype": None,
            "raw_matches": 0,
            "good_matches": 0,
            "inliers": 0,
            "precision": 0.0,
            "ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    # crossCheck=False là bắt buộc khi dùng knnMatch(k=2) để áp dụng Lowe ratio test
    matcher = cv2.BFMatcher(norm_type, crossCheck=False)
    knn_matches = matcher.knnMatch(desc_a, desc_b, k=2)

    good_matches = []
    for pair in knn_matches:
        if len(pair) < 2:
            continue
        m1, m2 = pair
        if m1.distance < ratio_thresh * m2.distance:
            good_matches.append(m1)

    inliers = 0
    for m in good_matches:
        pt_a = np.array([kp_a[m.queryIdx].pt[0], kp_a[m.queryIdx].pt[1], 1.0], dtype=np.float64)
        pred_b = m_gt @ pt_a
        pt_b = np.array(kp_b[m.trainIdx].pt, dtype=np.float64)
        if float(np.linalg.norm(pred_b - pt_b)) <= inlier_px:
            inliers += 1

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    precision = round(inliers / len(good_matches), 4) if good_matches else 0.0
    return {
        "method": method.upper(),
        "kp_a": len(kp_a),
        "kp_b": len(kp_b),
        "desc_shape": tuple(desc_a.shape),
        "desc_dtype": str(desc_a.dtype),
        "raw_matches": len(knn_matches),
        "good_matches": len(good_matches),
        "inliers": inliers,
        "precision": precision,
        "ms": elapsed_ms,
    }


def run_matching_comparison(bgr_scene: np.ndarray, gray_scene: np.ndarray) -> None:
    """Kiểm chứng ví dụ Hamming + Lowe ratio test và so sánh SIFT vs ORB ở góc xoay 25 độ, tỷ lệ 0.9."""
    # Khởi tạo trước bảng tra của SIFT/ORB để phép đo thời gian phản ánh đúng chi phí suy luận
    _ = cv2.SIFT_create(nfeatures=50).detectAndCompute(gray_scene, None)
    _ = cv2.ORB_create(nfeatures=50).detectAndCompute(gray_scene, None)

    # Ví dụ tính tay Hamming trên 8-bit và kiểm tra tỷ lệ Lowe
    q_bits = np.array([1, 0, 1, 1, 0, 1, 0, 0], dtype=np.uint8)
    m1_bits = np.array([1, 0, 1, 1, 0, 0, 0, 0], dtype=np.uint8)
    m2_bits = np.array([0, 1, 1, 1, 0, 0, 1, 0], dtype=np.uint8)
    d1 = int(np.sum(q_bits ^ m1_bits))
    d2 = int(np.sum(q_bits ^ m2_bits))
    print("\n=== 3. Đối khớp đặc trưng và kiểm tra tỷ lệ Lowe ===")
    print(f"Ví dụ Hamming 8-bit: d1={d1}, d2={d2}, tỷ lệ d1/d2={d1 / d2:.2f} (< 0.75 -> {'Giữ' if d1 < 0.75 * d2 else 'Loại'})")

    bgr_target, m_gt = warp_with_known_transform(bgr_scene, angle_deg=25.0, scale=0.9)
    gray_target = cv2.cvtColor(bgr_target, cv2.COLOR_BGR2GRAY)

    for method in ("sift", "orb"):
        res = evaluate_detector_matching(gray_scene, gray_target, m_gt, method=method)
        print(
            f"{res['method']:4s} | kp=({res['kp_a']}, {res['kp_b']}) | desc={res['desc_shape']} {res['desc_dtype']:7s} "
            f"| qua Lowe={res['good_matches']:3d}/{res['raw_matches']:3d} | inliers={res['inliers']:3d} "
            f"(precision={res['precision']:.2%}) | {res['ms']:.2f} ms"
        )


# === SNIPPET: invariance_benchmark | So sánh độ bền xoay và thu phóng của SIFT và ORB ===
def run_invariance_benchmark(bgr_scene: np.ndarray, gray_scene: np.ndarray) -> None:
    """Khảo sát số cặp điểm khớp đúng (inliers) qua các góc xoay và tỷ lệ khác nhau."""
    print("\n=== 4. Thử nghiệm độ bền qua biến đổi xoay và tỷ lệ ===")
    configs = [
        ("Xoay 0°, tỷ lệ 1.00", 0.0, 1.0),
        ("Xoay 15°, tỷ lệ 0.90", 15.0, 0.90),
        ("Xoay 35°, tỷ lệ 0.80", 35.0, 0.80),
        ("Xoay 60°, tỷ lệ 0.65", 60.0, 0.65),
    ]
    for label, angle, scale in configs:
        bgr_t, m_gt = warp_with_known_transform(bgr_scene, angle_deg=angle, scale=scale)
        gray_t = cv2.cvtColor(bgr_t, cv2.COLOR_BGR2GRAY)
        sift_res = evaluate_detector_matching(gray_scene, gray_t, m_gt, method="sift")
        orb_res = evaluate_detector_matching(gray_scene, gray_t, m_gt, method="orb")
        print(
            f"{label:22s} | SIFT: {sift_res['inliers']:3d}/{sift_res['good_matches']:3d} ({sift_res['ms']:5.2f} ms) "
            f"| ORB: {orb_res['inliers']:3d}/{orb_res['good_matches']:3d} ({orb_res['ms']:5.2f} ms)"
        )


def main() -> None:
    bgr_scene = create_textured_scene(size=160)
    gray_scene = inspect_image_and_tensor_conventions(bgr_scene)
    run_harris_verification(gray_scene)
    run_matching_comparison(bgr_scene, gray_scene)
    run_invariance_benchmark(bgr_scene, gray_scene)


if __name__ == "__main__":
    main()
