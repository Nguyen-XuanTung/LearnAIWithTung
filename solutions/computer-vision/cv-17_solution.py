"""Lời giải bài tập CV-17: Pipeline OCR tiền xử lý/sắp xếp ROI và Image Embeddings Cosine Retrieval."""

from __future__ import annotations

import cv2
import numpy as np
from sklearn.neighbors import NearestNeighbors


# --- Bài 1 (Dạng A - Đọc code): Lọc và sắp xếp bounding box ký tự trái -> phải ---
def analyze_ocr_bboxes_and_order(
    bboxes: list[tuple[int, int, int, int]],
    min_w: int = 3,
    min_h: int = 20,
    max_w: int = 40,
) -> dict[str, object]:
    """Lọc bounding box (x, y, w, h) hợp lệ cho ký tự và sắp xếp từ trái sang phải."""
    if min_w <= 0 or min_h <= 0 or max_w < min_w:
        raise ValueError("Tham số kích thước min_w, min_h > 0 và max_w >= min_w.")
    valid: list[tuple[int, int, int, int]] = []
    for box in bboxes:
        if len(box) != 4:
            raise ValueError("Mỗi bounding box phải có dạng 4 phần tử (x, y, w, h).")
        x, y, w, h = (int(v) for v in box)
        if w >= min_w and w <= max_w and h >= min_h:
            valid.append((x, y, w, h))
    valid.sort(key=lambda item: (item[0], item[1]))
    return {
        "valid_bboxes": valid,
        "char_count": len(valid),
        "sorted_x": [b[0] for b in valid],
    }


# --- Bài 2 (Dạng B - Chỉnh sửa code): Chuẩn hóa L2 và truy vấn Top-k bằng Cosine Similarity ---
def l2_normalize_and_cosine_search(
    gallery_emb: np.ndarray,
    query_emb: np.ndarray,
    k: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """Chuẩn hóa L2 từng hàng vector và trả về (topk_indices, topk_scores) theo tích vô hướng."""
    g = np.asarray(gallery_emb, dtype=np.float64)
    q = np.asarray(query_emb, dtype=np.float64)
    if g.ndim != 2 or q.ndim != 2 or g.shape[0] == 0 or q.shape[0] == 0:
        raise ValueError("gallery_emb và query_emb phải là ma trận 2D khác rỗng.")
    if g.shape[1] != q.shape[1] or g.shape[1] == 0:
        raise ValueError("Số chiều embedding của gallery và query phải bằng nhau và > 0.")
    if not (1 <= k <= g.shape[0]):
        raise ValueError("k phải nằm trong [1, số ảnh gallery].")

    g_norms = np.linalg.norm(g, axis=1, keepdims=True)
    q_norms = np.linalg.norm(q, axis=1, keepdims=True)
    if np.any(g_norms <= 1e-12) or np.any(q_norms <= 1e-12):
        raise ValueError("Không được truyền vector có chuẩn L2 bằng 0.")

    g_hat = g / g_norms
    q_hat = q / q_norms
    sim_matrix = q_hat @ g_hat.T
    order = np.argsort(-sim_matrix, axis=1, kind="stable")[:, :k]
    scores = np.take_along_axis(sim_matrix, order, axis=1)
    return order.astype(np.int64), np.round(scores, 4)


# --- Bài 3 (Dạng C - Sửa lỗi): Khắc phục lỗi ngưỡng toàn cục và thứ tự contour ---
def extract_sorted_char_rois(
    plate_bgr: np.ndarray,
    min_w: int = 3,
    min_h: int = 20,
    max_w: int = 40,
) -> list[tuple[int, int, int, int]]:
    """Tách và sắp xếp ROI ký tự ổn định dưới ánh sáng không đều bằng Adaptive Threshold."""
    arr = np.asarray(plate_bgr)
    if arr.ndim != 3 or arr.shape[2] != 3 or arr.dtype != np.uint8:
        raise ValueError("plate_bgr phải có shape (H, W, 3) kiểu uint8.")
    gray = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (3, 3), sigmaX=0.7)
    adapt = cv2.adaptiveThreshold(
        blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, blockSize=25, C=10
    )
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    clean = cv2.morphologyEx(adapt, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        if min_w <= bw <= max_w and bh >= min_h:
            boxes.append((int(x), int(y), int(bw), int(bh)))
    boxes.sort(key=lambda item: item[0])
    return boxes


# --- Bài 4 (Dạng D - Vận dụng): Đánh giá Precision@k với scikit-learn NearestNeighbors ---
def evaluate_retrieval_precision_at_k(
    gallery_emb: np.ndarray,
    gallery_labels: np.ndarray,
    query_emb: np.ndarray,
    query_labels: np.ndarray,
    k_list: tuple[int, ...] = (1, 3),
) -> dict[str, float]:
    """Chuẩn hóa L2, lập chỉ mục NearestNeighbors(metric='cosine') và tính Precision@k."""
    g = np.asarray(gallery_emb, dtype=np.float64)
    q = np.asarray(query_emb, dtype=np.float64)
    yg = np.asarray(gallery_labels, dtype=np.int64)
    yq = np.asarray(query_labels, dtype=np.int64)
    if g.ndim != 2 or q.ndim != 2 or yg.shape != (g.shape[0],) or yq.shape != (q.shape[0],):
        raise ValueError("Kích thước embedding và nhãn không khớp.")
    if not k_list or max(k_list) > g.shape[0] or min(k_list) < 1:
        raise ValueError("Giá trị k phải nằm trong [1, N_gallery].")

    g_hat = g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-12)
    q_hat = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    nn_idx = NearestNeighbors(n_neighbors=max(k_list), metric="cosine").fit(g_hat)
    _, indices = nn_idx.kneighbors(q_hat)

    out: dict[str, float] = {}
    for k in k_list:
        hits = yg[indices[:, :k]] == yq[:, None]
        out[f"P@{k}"] = round(float(hits.mean()), 4)
    return out


if __name__ == "__main__":
    raw_boxes = [(172, 16, 24, 40), (5, 5, 2, 2), (20, 16, 24, 40), (96, 16, 24, 40)]
    print("ex1:", analyze_ocr_bboxes_and_order(raw_boxes))

    gal = np.array([[6.0, 8.0], [4.0, 3.0], [-1.0, 0.0], [0.0, 5.0]], dtype=np.float64)
    qry = np.array([[3.0, 4.0], [-2.0, 0.0]], dtype=np.float64)
    idx_top, sim_top = l2_normalize_and_cosine_search(gal, qry, k=2)
    print("ex2_idx:", idx_top.tolist(), "ex2_sim:", sim_top.tolist())

    # Tạo biển mẫu 2 vùng chữ sáng/tối nhẹ
    grad = np.linspace(230.0, 130.0, 120, dtype=np.float32).reshape(1, 120)
    plate = np.tile(grad, (60, 1)).astype(np.uint8)
    cv2.rectangle(plate, (18, 12), (34, 46), 30, thickness=3)
    cv2.rectangle(plate, (74, 12), (90, 46), 15, thickness=3)
    plate_bgr = cv2.cvtColor(plate, cv2.COLOR_GRAY2BGR)
    print("ex3:", extract_sorted_char_rois(plate_bgr))

    gal_l = np.array([0, 0, 1, 0], dtype=np.int64)
    qry_l = np.array([0, 1], dtype=np.int64)
    gal_e = np.array([[1.0, 0.1], [0.9, 0.2], [-1.0, 0.0], [0.0, 1.0]])
    qry_e = np.array([[0.95, 0.15], [-0.9, 0.1]])
    print("ex4:", evaluate_retrieval_precision_at_k(gal_e, gal_l, qry_e, qry_l, k_list=(1, 2)))
