"""Lời giải bài tập CV-06: Đáp ứng góc Harris 5x5 và đối khớp theo tỷ lệ Lowe."""

from __future__ import annotations

import cv2
import numpy as np


def harris_center_response(
    patch_5x5: np.ndarray, k: float = 0.04
) -> tuple[float, float, float, float]:
    """Tính Sxx, Syy, Sxy và đáp ứng Harris R tại cửa sổ 3x3 trung tâm của patch 5x5."""
    arr = np.asarray(patch_5x5, dtype=np.float64)
    if arr.ndim != 2 or arr.shape != (5, 5):
        raise ValueError("patch_5x5 phải là ma trận 2 chiều kích thước (5, 5).")
    if not (0.0 < float(k) < 0.25):
        raise ValueError("Tham số Harris k phải nằm trong khoảng (0.0, 0.25).")

    # Đạo hàm sai phân trung tâm trên vùng 3x3 bên trong (hàng 1..3, cột 1..3)
    ix = 0.5 * (arr[1:4, 2:5] - arr[1:4, 0:3])
    iy = 0.5 * (arr[2:5, 1:4] - arr[0:3, 1:4])

    sxx = float(np.sum(ix * ix))
    syy = float(np.sum(iy * iy))
    sxy = float(np.sum(ix * iy))

    det_m = sxx * syy - sxy * sxy
    trace_m = sxx + syy
    response_r = det_m - float(k) * (trace_m ** 2)
    return round(sxx, 6), round(syy, 6), round(sxy, 6), round(response_r, 6)


def lowe_ratio_match(
    desc_query: np.ndarray,
    desc_train: np.ndarray,
    metric: str = "l2",
    ratio: float = 0.75,
) -> list[tuple[int, int, float]]:
    """Đối khớp đặc trưng bằng 2 láng giềng gần nhất và kiểm tra tỷ lệ Lowe d1 < ratio * d2."""
    q_arr = np.asarray(desc_query)
    t_arr = np.asarray(desc_train)

    if q_arr.ndim != 2 or t_arr.ndim != 2:
        raise ValueError("desc_query và desc_train phải là mảng 2 chiều.")
    if q_arr.shape[0] < 1 or t_arr.shape[0] < 2:
        raise ValueError("Cần ít nhất 1 vector truy vấn và 2 vector tham chiếu để kiểm tra tỷ lệ Lowe.")
    if q_arr.shape[1] != t_arr.shape[1] or q_arr.shape[1] == 0:
        raise ValueError("Số chiều đặc trưng của desc_query và desc_train phải bằng nhau và > 0.")
    if not (0.0 < float(ratio) < 1.0):
        raise ValueError("Ngưỡng tỷ lệ Lowe phải nằm trong khoảng (0.0, 1.0).")

    if metric == "l2":
        q_f = q_arr.astype(np.float64)
        t_f = t_arr.astype(np.float64)
        diff = q_f[:, None, :] - t_f[None, :, :]
        dists = np.sqrt(np.sum(diff * diff, axis=2))
    elif metric == "hamming":
        if not (np.all((q_arr == 0) | (q_arr == 1)) and np.all((t_arr == 0) | (t_arr == 1))):
            raise ValueError("Với metric='hamming', các phần tử mô tả chỉ được chứa giá trị nhị phân 0 hoặc 1.")
        dists = np.sum(q_arr[:, None, :] != t_arr[None, :, :], axis=2).astype(np.float64)
    else:
        raise ValueError("metric chỉ hỗ trợ 'l2' hoặc 'hamming'.")

    order = np.argsort(dists, axis=1, kind="stable")
    matches: list[tuple[int, int, float]] = []
    for q_idx in range(q_arr.shape[0]):
        best_idx = int(order[q_idx, 0])
        second_idx = int(order[q_idx, 1])
        d1 = float(dists[q_idx, best_idx])
        d2 = float(dists[q_idx, second_idx])
        if d1 < float(ratio) * d2:
            matches.append((q_idx, best_idx, round(d1, 6)))
    return matches


if __name__ == "__main__":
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
    print("Harris corner:", harris_center_response(corner_5x5, k=0.04))

    q_bits = np.array([[1, 0, 1, 1, 0, 1, 0, 0], [0, 0, 1, 0, 1, 1, 0, 1]], dtype=np.uint8)
    t_bits = np.array(
        [
            [0, 1, 1, 1, 0, 0, 1, 0],
            [1, 0, 1, 1, 0, 0, 0, 0],
            [0, 0, 1, 0, 1, 1, 1, 1],
            [0, 0, 1, 0, 1, 0, 0, 1],
        ],
        dtype=np.uint8,
    )
    print("Hamming matches:", lowe_ratio_match(q_bits, t_bits, metric="hamming", ratio=0.75))


def classify_harris_patches(
    patches: dict[str, np.ndarray],
    k: float = 0.04,
    threshold: float = 1000.0,
) -> dict[str, tuple[float, str]]:
    """Phân loại vùng corner, edge hoặc flat dựa trên đáp ứng Harris R."""
    if not (0.0 < k < 0.25) or threshold <= 0.0:
        raise ValueError("Tham số k phải thuộc (0, 0.25) và threshold > 0.")
    out: dict[str, tuple[float, str]] = {}
    for name, patch in patches.items():
        arr = np.asarray(patch, dtype=np.float64)
        if arr.shape != (5, 5):
            raise ValueError("Mỗi patch phải có kích thước (5, 5).")
        ix = 0.5 * (arr[1:4, 2:5] - arr[1:4, 0:3])
        iy = 0.5 * (arr[2:5, 1:4] - arr[0:3, 1:4])
        sxx = float(np.sum(ix * ix))
        syy = float(np.sum(iy * iy))
        sxy = float(np.sum(ix * iy))
        r_val = (sxx * syy - sxy * sxy) - k * ((sxx + syy) ** 2)
        if r_val > threshold:
            label = "corner"
        elif r_val < -threshold / 2.0:
            label = "edge"
        else:
            label = "flat"
        out[name] = (round(r_val, 1), label)
    return out


def fixed_feature_match_count(
    img_a_bgr: np.ndarray,
    img_b_bgr: np.ndarray,
    method: str = "orb",
    ratio: float = 0.75,
) -> dict[str, object]:
    """Đối khớp SIFT (L2) hoặc ORB (Hamming) với crossCheck=False và Lowe Ratio Test."""
    if method not in {"sift", "orb"} or not (0.0 < ratio < 1.0):
        raise ValueError("method phải là 'sift'/'orb' và ratio thuộc (0, 1).")
    gray_a = cv2.cvtColor(img_a_bgr, cv2.COLOR_BGR2GRAY)
    gray_b = cv2.cvtColor(img_b_bgr, cv2.COLOR_BGR2GRAY)
    if method == "sift":
        det = cv2.SIFT_create(nfeatures=200)
        norm = cv2.NORM_L2
    else:
        det = cv2.ORB_create(nfeatures=200)
        norm = cv2.NORM_HAMMING
    kp_a, desc_a = det.detectAndCompute(gray_a, None)
    kp_b, desc_b = det.detectAndCompute(gray_b, None)
    if desc_a is None or desc_b is None or len(kp_b) < 2:
        return {"kp_a": len(kp_a), "desc_dtype": None, "good_matches": 0}
    matcher = cv2.BFMatcher(norm, crossCheck=False)
    knn = matcher.knnMatch(desc_a, desc_b, k=2)
    good = [pair[0] for pair in knn if len(pair) == 2 and pair[0].distance < ratio * pair[1].distance]
    return {"kp_a": len(kp_a), "desc_dtype": str(desc_a.dtype), "good_matches": len(good)}


if __name__ == "__main__":
    c_5 = np.zeros((5, 5), dtype=np.float64)
    c_5[2:, 2:] = 10.0
    e_5 = np.zeros((5, 5), dtype=np.float64)
    e_5[:, 2:] = 10.0
    f_5 = np.full((5, 5), 10.0, dtype=np.float64)
    print("ex2:", classify_harris_patches({"corner": c_5, "edge": e_5, "flat": f_5}, k=0.04, threshold=1000.0))

    scene_a = np.full((128, 128, 3), 28, dtype=np.uint8)
    for r in range(4):
        for c in range(4):
            if (r + c) % 2 == 0:
                scene_a[16 + r * 12 : 28 + r * 12, 16 + c * 12 : 28 + c * 12] = (230, 200, 160)
    cv2.rectangle(scene_a, (70, 20), (112, 62), (70, 185, 235), -1)
    cv2.circle(scene_a, (64, 94), 20, (60, 130, 220), -1)
    m_rot = cv2.getRotationMatrix2D((64.0, 64.0), 15.0, 0.9)
    scene_b = cv2.warpAffine(scene_a, m_rot, (128, 128), borderValue=(28, 28, 28))
    print("ex3_orb:", fixed_feature_match_count(scene_a, scene_b, method="orb", ratio=0.75))
    print("ex3_sift:", fixed_feature_match_count(scene_a, scene_b, method="sift", ratio=0.75))
