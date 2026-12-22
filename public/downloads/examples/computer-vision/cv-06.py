"""CV-06: Phát hiện và đối khớp đặc trưng (Harris, SIFT, ORB và Lowe Ratio Test)."""

from __future__ import annotations

import cv2
import numpy as np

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


# === SNIPPET: color_and_tensor_conventions | Quy ước BGR/RGB (H, W, C) uint8 và bố cục NCHW (N, C, H, W) float32 ===
def inspect_image_and_tensor_conventions(bgr_img: np.ndarray) -> np.ndarray:
    """Minh họa sự khác biệt BGR vs RGB, chuyển ảnh xám và đóng gói bố cục (N, C, H, W) float32."""
    rgb_img = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
    gray_from_bgr = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
    gray_wrong_rgb = cv2.cvtColor(bgr_img, cv2.COLOR_RGB2GRAY)

    # Chuyển từ (H, W, C) uint8 RGB sang bố cục NCHW (N, C, H, W) float32 chuẩn hóa [0, 1] sẵn sàng cho PyTorch
    tensor_nchw = np.transpose(rgb_img, (2, 0, 1))[np.newaxis, ...].astype(np.float32) / 255.0

    mean_diff = float(np.mean(np.abs(gray_from_bgr.astype(np.float32) - gray_wrong_rgb.astype(np.float32))))
    print("=== 1. Kênh màu và tensor ===")
    print(f"Pixel (35, 115): BGR {bgr_img[35, 115].tolist()}")
    print(f"  RGB {rgb_img[35, 115].tolist()}")
    print(f"Nhầm RGB2GRAY: lệch trung bình {mean_diff:.2f} mức")
    print(f"Tensor {tensor_nchw.shape} {tensor_nchw.dtype}")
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


def run_harris_verification(gray_scene: np.ndarray) -> dict[str, np.ndarray]:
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

    print("\n=== 2. Harris trên ba ảnh 5x5, k = 0.04 ===")
    print("  vùng   Sxx  Syy  Sxy  R")
    for name, patch in [("góc", corner_5x5), ("cạnh", edge_5x5), ("phẳng", flat_5x5)]:
        sxx, syy, sxy, r_val = harris_center_response(patch, k=0.04)
        print(f"  {name:<7}{sxx:<5.0f}{syy:<5.0f}{sxy:<5.0f}{r_val:.0f}")

    # OpenCV yêu cầu ảnh đầu vào kiểu float32 cho cornerHarris
    harris_map = cv2.cornerHarris(gray_scene.astype(np.float32), blockSize=2, ksize=3, k=0.04)
    # Non-maximum suppression đơn giản bằng phép giãn nở 3x3 để đếm đỉnh cục bộ
    local_max = cv2.dilate(harris_map, np.ones((3, 3), dtype=np.uint8))
    corner_mask = (harris_map == local_max) & (harris_map > 0.02 * float(harris_map.max()))
    num_corners = int(np.sum(corner_mask))
    print(f"cornerHarris trên ảnh 160x160: {num_corners} đỉnh")
    return {"harris": harris_map, "corners": corner_mask}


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
    """Chạy SIFT hoặc ORB, đối khớp BFMatcher knnMatch(k=2), lọc Lowe và đếm cặp đúng theo phép biến đổi đã biết."""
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
            "pairs": [],
            "knn": [],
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

    def is_correct(m: cv2.DMatch) -> bool:
        # Đúng nếu điểm ở ảnh B nằm trong inlier_px pixel quanh chỗ phép biến đổi thật đưa điểm ở ảnh A tới
        pt_a = np.array([kp_a[m.queryIdx].pt[0], kp_a[m.queryIdx].pt[1], 1.0], dtype=np.float64)
        pt_b = np.array(kp_b[m.trainIdx].pt, dtype=np.float64)
        return float(np.linalg.norm(m_gt @ pt_a - pt_b)) <= inlier_px

    pairs = [(kp_a[m.queryIdx].pt, kp_b[m.trainIdx].pt, is_correct(m)) for m in good_matches]
    inliers = sum(ok for _, _, ok in pairs)
    # Mỗi cặp ứng viên: (khoảng cách gần nhất, khoảng cách thứ hai, cặp gần nhất có đúng không), để thử ngưỡng Lowe khác
    knn = [(p[0].distance, p[1].distance, is_correct(p[0])) for p in knn_matches if len(p) == 2]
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
        "pairs": pairs,
        "knn": knn,
    }


def run_matching_comparison(bgr_scene: np.ndarray, gray_scene: np.ndarray) -> dict[str, dict[str, object]]:
    """Tính tay Hamming và Lowe, so SIFT với ORB ở góc xoay 25 độ, tỷ lệ 0.9, rồi thử nhiều ngưỡng Lowe."""
    # Ví dụ tính tay Hamming trên 8-bit và kiểm tra tỷ lệ Lowe
    q_bits = np.array([1, 0, 1, 1, 0, 1, 0, 0], dtype=np.uint8)
    m1_bits = np.array([1, 0, 1, 1, 0, 0, 0, 0], dtype=np.uint8)
    m2_bits = np.array([0, 1, 1, 1, 0, 0, 1, 0], dtype=np.uint8)
    d1 = int(np.sum(q_bits ^ m1_bits))
    d2 = int(np.sum(q_bits ^ m2_bits))
    print("\n=== 3. Đối khớp và kiểm tra tỷ lệ Lowe ===")
    print(f"Hamming: d1 = {d1}, d2 = {d2}, d1/d2 = {d1 / d2:.2f}")
    print(f"  giữ theo ngưỡng 0.75: {d1 < 0.75 * d2}")

    bgr_target, m_gt = warp_with_known_transform(bgr_scene, angle_deg=25.0, scale=0.9)
    gray_target = cv2.cvtColor(bgr_target, cv2.COLOR_BGR2GRAY)

    results = {m: evaluate_detector_matching(gray_scene, gray_target, m_gt, method=m) for m in ("sift", "orb")}
    print("Xoay 25 độ, tỷ lệ 0.9, đổi độ sáng:")
    print("  cách  điểm A  điểm B  mô tả")
    for res in results.values():
        d_shape, d_type = res["desc_shape"], res["desc_dtype"]
        print(f"  {res['method']:<6}{res['kp_a']:<8}{res['kp_b']:<8}{d_shape[1]} {d_type}")
    print("  cách  qua Lowe  đúng  tỷ lệ")
    for res in results.values():
        passed = f"{res['good_matches']}/{res['raw_matches']}"
        print(f"  {res['method']:<6}{passed:<10}{res['inliers']:<6}{res['precision']:.0%}")

    # Bàn cờ nằm ở hàng và cột 18 tới 77: mọi góc ở đó trông như nhau
    on_board = [
        sum(18 <= pa[0] < 78 and 18 <= pa[1] < 78 for pa, _, ok in res["pairs"] if not ok) for res in results.values()
    ]
    wrong = [res["good_matches"] - res["inliers"] for res in results.values()]
    print("Cặp sai có điểm A trên bàn cờ:")
    print(f"  SIFT {on_board[0]}/{wrong[0]}, ORB {on_board[1]}/{wrong[1]}")

    print("Ngưỡng Lowe, giữ / đúng:")
    print("  rho    SIFT       ORB")
    for rho in (0.6, 0.75, 0.9, None):
        cells = []
        for res in results.values():
            kept = [ok for d1_, d2_, ok in res["knn"] if rho is None or d1_ < rho * d2_]
            cells.append(f"{len(kept)} / {sum(kept)}")
        name = "không" if rho is None else f"{rho:.2f}"
        print(f"  {name:<7}{cells[0]:<11}{cells[1]}")

    # crossCheck=True chỉ dùng được với k=1: knnMatch(k=2) dừng bằng lỗi assertion
    sift = cv2.SIFT_create(nfeatures=400)
    _, desc_a = sift.detectAndCompute(gray_scene, None)
    _, desc_b = sift.detectAndCompute(gray_target, None)
    try:
        cv2.BFMatcher(cv2.NORM_L2, crossCheck=True).knnMatch(desc_a, desc_b, k=2)
        raised = False
    except cv2.error:
        raised = True
    print(f"crossCheck=True với k=2 báo lỗi: {raised}")
    return {"results": results, "target": bgr_target}


# === SNIPPET: invariance_benchmark | So sánh độ bền xoay và thu phóng của SIFT và ORB ===
def run_invariance_benchmark(bgr_scene: np.ndarray, gray_scene: np.ndarray) -> dict[str, list[int]]:
    """Đếm cặp đúng sau lọc Lowe khi ảnh đích bị xoay và thu nhỏ dần."""
    print("\n=== 4. Xoay và thu nhỏ dần, đúng / qua Lowe ===")
    configs = [(0.0, 1.0), (15.0, 0.90), (35.0, 0.80), (60.0, 0.65)]
    print("  xoay, tỷ lệ  SIFT     ORB")
    correct: dict[str, list[int]] = {"sift": [], "orb": []}
    for angle, scale in configs:
        bgr_t, m_gt = warp_with_known_transform(bgr_scene, angle_deg=angle, scale=scale)
        gray_t = cv2.cvtColor(bgr_t, cv2.COLOR_BGR2GRAY)
        cells = []
        for method in ("sift", "orb"):
            res = evaluate_detector_matching(gray_scene, gray_t, m_gt, method=method)
            correct[method].append(int(res["inliers"]))
            cells.append(f"{res['inliers']}/{res['good_matches']}")
        label = f"{angle:.0f}°, {scale:.2f}"
        print(f"  {label:<13}{cells[0]:<9}{cells[1]}")
    return correct


# === SNIPPET: main_run | Chạy toàn bộ ví dụ ===
def main() -> None:
    bgr_scene = create_textured_scene(size=160)
    gray_scene = inspect_image_and_tensor_conventions(bgr_scene)
    run_harris_verification(gray_scene)
    run_matching_comparison(bgr_scene, gray_scene)
    run_invariance_benchmark(bgr_scene, gray_scene)


if __name__ == "__main__":
    main()
