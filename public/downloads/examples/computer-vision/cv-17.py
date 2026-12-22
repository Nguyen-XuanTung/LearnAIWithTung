"""CV-17: OCR và Image Embeddings tìm kiếm ảnh tương đồng."""

from __future__ import annotations

import cv2
import numpy as np
from sklearn.neighbors import NearestNeighbors
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models
from torchvision.transforms import v2

SEED = 42
OCR_CHARS = ["0", "1", "2", "4", "7", "9", "A", "F"]
RETRIEVAL_CLASSES = ["circle_warm", "square_cool", "triangle_gold", "cross_teal"]


def set_seed(seed: int = SEED) -> np.random.Generator:
    """Cố định hạt giống ngẫu nhiên cho NumPy và PyTorch trên CPU."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    return rng


# === SNIPPET: ocr_preprocess_and_contours | OCR hai bước: ngưỡng thích nghi, contour, rồi CNN đọc từng ký tự ===
def _draw_segment_char(canvas: np.ndarray, ch: str, x0: int, y0: int, w: int, h: int, color: int, thickness: int = 3) -> None:
    """Vẽ ký tự nét 7 đoạn đơn giản lên ảnh xám để minh họa OCR xác định trên CPU."""
    x1, x2 = x0, x0 + w - 1
    xm = x0 + w // 2
    y1, ym, y2 = y0, y0 + h // 2, y0 + h - 1
    segs = {
        "a": ((x1, y1), (x2, y1)),
        "b": ((x2, y1), (x2, ym)),
        "c": ((x2, ym), (x2, y2)),
        "d": ((x1, y2), (x2, y2)),
        "e": ((x1, ym), (x1, y2)),
        "f": ((x1, y1), (x1, ym)),
        "g": ((x1, ym), (x2, ym)),
        "mid": ((xm, y1), (xm, y2)),
    }
    char_map = {
        "0": ("a", "b", "c", "d", "e", "f"),
        "1": ("mid",),
        "2": ("a", "b", "g", "e", "d"),
        "4": ("f", "g", "b", "c"),
        "7": ("a", "b", "c"),
        "9": ("a", "b", "c", "d", "f", "g"),
        "A": ("a", "b", "c", "e", "f", "g"),
        "F": ("a", "e", "f", "g"),
    }
    for key in char_map[ch]:
        p1, p2 = segs[key]
        cv2.line(canvas, p1, p2, int(color), thickness=thickness, lineType=cv2.LINE_AA)


def _center_pad_roi(roi_bin: np.ndarray, out_size: int = 24) -> np.ndarray:
    """Co giãn giữ tỷ lệ khung hình và căn giữa vùng ký tự nhị phân về kích thước out_size x out_size."""
    h, w = roi_bin.shape
    scale = float(out_size - 6) / float(max(h, w, 1))
    nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    resized = cv2.resize(roi_bin, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((out_size, out_size), dtype=np.float32)
    y_off = (out_size - nh) // 2
    x_off = (out_size - nw) // 2
    canvas[y_off : y_off + nh, x_off : x_off + nw] = resized.astype(np.float32) / 255.0
    return canvas


class TinyCharCNN(nn.Module):
    """Mạng CNN nhỏ phân loại ROI ký tự nhị phân 24x24."""

    def __init__(self, num_classes: int = len(OCR_CHARS)) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 12, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(12),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(12, 24, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((3, 3)),
            nn.Flatten(),
            nn.Linear(24 * 9, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def run_ocr_pipeline_demo(rng: np.random.Generator) -> dict[str, object]:
    """Chạy pipeline OCR hai bước (Detect bằng OpenCV AdaptiveThresh + Contours -> Recognize bằng TinyCharCNN)."""
    print("=== 1. OCR: tách chữ rồi đọc ===")
    # 1. Sinh dữ liệu huấn luyện ký tự đơn 24x24 và huấn luyện TinyCharCNN (<0.4s CPU)
    xs, ys = [], []
    for cls_idx, ch in enumerate(OCR_CHARS):
        for _ in range(36):
            patch = np.zeros((24, 24), dtype=np.uint8)
            dx = int(rng.integers(-1, 2))
            dy = int(rng.integers(-1, 2))
            w = int(rng.integers(10, 14))
            h = int(rng.integers(15, 19))
            _draw_segment_char(patch, ch, 6 + dx, 3 + dy, w, h, color=255, thickness=2)
            if rng.random() < 0.5:
                patch = cv2.GaussianBlur(patch, (3, 3), sigmaX=0.6)
            xs.append((patch.astype(np.float32) / 255.0)[None, :, :])
            ys.append(cls_idx)

    x_char = torch.from_numpy(np.stack(xs, axis=0))
    y_char = torch.tensor(ys, dtype=torch.long)
    char_model = TinyCharCNN(num_classes=len(OCR_CHARS))
    opt = torch.optim.AdamW(char_model.parameters(), lr=8e-3, weight_decay=1e-4)
    for _ in range(12):
        char_model.train()
        perm = torch.randperm(x_char.size(0))
        for start in range(0, x_char.size(0), 48):
            idx = perm[start : start + 48]
            opt.zero_grad()
            loss = F.cross_entropy(char_model(x_char[idx]), y_char[idx])
            loss.backward()
            opt.step()

    # 2. Tạo ảnh biển mã số 72x220 BGR có chiếu sáng không đều (trái sáng, phải tối) + nhiễu
    target_text = "AF429"
    h_img, w_img = 72, 220
    illum_grad = np.linspace(235.0, 125.0, w_img, dtype=np.float32).reshape(1, w_img)
    plate_gray = np.tile(illum_grad, (h_img, 1))
    for k, ch in enumerate(target_text):
        x0 = 22 + k * 38
        ink_val = float(max(15.0, illum_grad[0, x0] - 115.0))
        _draw_segment_char(plate_gray, ch, x0=x0, y0=18, w=20, h=36, color=int(ink_val), thickness=3)
    noise = rng.normal(0.0, 4.0, size=plate_gray.shape).astype(np.float32)
    plate_gray_u8 = np.clip(plate_gray + noise, 0, 255).astype(np.uint8)
    plate_bgr = cv2.cvtColor(plate_gray_u8, cv2.COLOR_GRAY2BGR)

    # 3. Tiền xử lý OpenCV: Grayscale -> Blur -> Adaptive Thresholding vs Global Thresholding
    gray = cv2.cvtColor(plate_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (3, 3), sigmaX=0.7)
    _, global_bin = cv2.threshold(blur, 130, 255, cv2.THRESH_BINARY_INV)
    adapt_bin = cv2.adaptiveThreshold(
        blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, blockSize=25, C=10
    )
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    clean_bin = cv2.morphologyEx(adapt_bin, cv2.MORPH_CLOSE, kernel)

    contours_glob, _ = cv2.findContours(global_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours_adap, _ = cv2.findContours(clean_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Lọc bbox ký tự hợp lệ (chống nhiễu li ti) và sắp xếp từ trái sang phải
    bboxes = []
    for cnt in contours_adap:
        x, y, bw, bh = cv2.boundingRect(cnt)
        if bh >= 20 and bw >= 3 and bw <= 40:
            bboxes.append((x, y, bw, bh))
    raw_order_x = [b[0] for b in bboxes]
    bboxes.sort(key=lambda b: b[0])

    # Cắt từng ROI ký tự và nhận diện bằng TinyCharCNN
    char_model.eval()
    rois = np.stack([_center_pad_roi(clean_bin[y : y + bh, x : x + bw], out_size=24) for x, y, bw, bh in bboxes], axis=0)
    with torch.no_grad():
        logits = char_model(torch.from_numpy(rois[:, None, :, :]))
        probs = F.softmax(logits, dim=1)
        confs, pred_ids = probs.max(dim=1)

    recognized = "".join(OCR_CHARS[int(i)] for i in pred_ids)
    mean_conf = float(confs.mean().item())
    valid_global = sum(1 for c in contours_glob if cv2.boundingRect(c)[3] >= 20)

    # Ngưỡng cục bộ của ADAPTIVE_THRESH_GAUSSIAN_C: trung bình Gaussian 25x25 quanh pixel, trừ C = 10
    local_mean = cv2.GaussianBlur(blur, (25, 25), 0, borderType=cv2.BORDER_REPLICATE | cv2.BORDER_ISOLATED)
    print(f"Ảnh biển số {plate_bgr.shape}, chữ thật {target_text}")
    for name, (yy, xx) in [("Nền trái", (5, 5)), ("Nền phải", (5, 215))]:
        g_val = int(blur[yy, xx])
        t_loc = int(local_mean[yy, xx]) - 10
        g_lab = "chữ" if global_bin[yy, xx] else "nền"
        a_lab = "chữ" if adapt_bin[yy, xx] else "nền"
        print(f"{name} ({yy}, {xx}): xám {g_val}")
        print(f"  ngưỡng 130 -> {g_lab}; cục bộ {t_loc} -> {a_lab}")
    print(f"Ngưỡng 130: {valid_global} vùng cao >= 20 px")
    print(f"Ngưỡng thích nghi + đóng nét: {len(bboxes)} vùng")
    print(f"x theo findContours: {raw_order_x}")
    print(f"x sau khi sắp: {[b[0] for b in bboxes]}")
    print(f"Đọc được {recognized}, đúng: {recognized == target_text}")
    print(f"Độ tự tin: {[round(float(c), 2) for c in confs]}")
    print(f"Độ tự tin trung bình: {mean_conf:.4f}")
    return {
        "plate_bgr": plate_bgr,
        "global_bin": global_bin,
        "clean_bin": clean_bin,
        "bboxes": bboxes,
        "recognized": recognized,
        "confs": [float(c) for c in confs],
    }


# === SNIPPET: l2_embedding_and_resnet_check | Euclid và cosine trên vector 2 chiều, ResNet-18 bỏ fc làm bộ trích embedding ===
def verify_l2_cosine_and_resnet_extractor() -> dict[str, np.ndarray]:
    """Kiểm chứng bằng tay L2-norm + Cosine Similarity và kiểm tra trích xuất 512-d từ ResNet-18 offline."""
    print("\n=== 2. Euclid và cosine ===")
    q = np.array([3.0, 4.0], dtype=np.float64)
    doc_same_dir = np.array([6.0, 8.0], dtype=np.float64)  # Cùng nội dung nhưng biên độ gấp 2x (ví dụ ảnh sáng hơn)
    doc_rotated = np.array([4.0, 3.0], dtype=np.float64)   # Lệch góc so với query

    l2_same = float(np.linalg.norm(q - doc_same_dir))
    l2_rot = float(np.linalg.norm(q - doc_rotated))

    q_hat = q / np.linalg.norm(q)
    a_hat = doc_same_dir / np.linalg.norm(doc_same_dir)
    b_hat = doc_rotated / np.linalg.norm(doc_rotated)

    cos_same = float(np.dot(q_hat, a_hat))
    cos_rot = float(np.dot(q_hat, b_hat))
    l2_sq_unit = float(np.sum((q_hat - b_hat) ** 2))
    identity_rhs = 2.0 * (1.0 - cos_rot)

    print(f"||q - a|| = {l2_same:.4f}, ||q - b|| = {l2_rot:.4f}")
    print(f"cos(q, a) = {cos_same:.4f}, cos(q, b) = {cos_rot:.4f}")
    print(f"||q^ - b^||^2 = {l2_sq_unit:.4f}")
    print(f"bằng 2(1 - cos): {abs(l2_sq_unit - identity_rhs) < 1e-12}")

    # Kiểm chứng extractor Torchvision ResNet-18 offline (bỏ tầng phân loại fc cuối -> vector 512 chiều)
    # Thực tế sản phẩm: dùng tv_models.resnet18(weights=tv_models.ResNet18_Weights.DEFAULT) hoặc CLIP encoder
    extractor = tv_models.resnet18(weights=None)
    extractor.fc = nn.Identity()
    extractor.eval()

    img_u8 = np.full((64, 64, 3), fill_value=120, dtype=np.uint8)
    v2_pipe = v2.Compose(
        [
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    batch_t = torch.stack([v2_pipe(img_u8), v2_pipe(img_u8 // 2)], dim=0)
    with torch.no_grad():
        raw_emb = extractor(batch_t)
        norm_emb = F.normalize(raw_emb, p=2, dim=1)
    norms = torch.linalg.vector_norm(norm_emb, dim=1)
    print(f"ResNet-18 bỏ fc: {tuple(batch_t.shape)} -> {tuple(raw_emb.shape)}")
    print(f"Độ dài sau F.normalize: {[round(float(n), 4) for n in norms]}")
    return {"q": q, "a": doc_same_dir, "b": doc_rotated}


# === SNIPPET: knn_image_retrieval_eval | Tìm ảnh giống bằng cosine kNN của scikit-learn và Precision@k ===
def generate_retrieval_dataset(
    n_gallery_per_class: int = 18,
    n_query_per_class: int = 6,
    img_size: int = 32,
    seed: int = SEED,
) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """Sinh bộ dữ liệu Gallery và Query BGR 32x32 thuộc 4 lớp hình học có biến thiên vị trí và độ sáng."""
    rng = np.random.default_rng(seed + 10)

    def _render(n_per_cls: int) -> tuple[np.ndarray, np.ndarray]:
        imgs, lbls = [], []
        for cls_idx in range(len(RETRIEVAL_CLASSES)):
            for _ in range(n_per_cls):
                bg = rng.integers(20, 55, size=(3,), dtype=np.int32)
                canvas = np.zeros((img_size, img_size, 3), dtype=np.float32) + bg
                cx = int(rng.integers(11, 21))
                cy = int(rng.integers(11, 21))
                r = int(rng.integers(6, 9))
                if cls_idx == 0:  # circle_warm (BGR -> R cao)
                    col = (35, 80, 225)
                    cv2.circle(canvas, (cx, cy), r, col, -1, lineType=cv2.LINE_AA)
                elif cls_idx == 1:  # square_cool (BGR -> B cao)
                    col = (225, 95, 35)
                    cv2.rectangle(canvas, (cx - r + 1, cy - r + 1), (cx + r - 1, cy + r - 1), col, -1)
                elif cls_idx == 2:  # triangle_gold (BGR -> G,R cao)
                    col = (30, 200, 230)
                    pts = np.array([[cx, cy - r], [cx - r, cy + r - 1], [cx + r, cy + r - 1]], dtype=np.int32)
                    cv2.fillPoly(canvas, [pts], col, lineType=cv2.LINE_AA)
                else:  # cross_teal (BGR -> B,G cao)
                    col = (200, 220, 40)
                    cv2.line(canvas, (cx - r, cy), (cx + r, cy), col, thickness=3, lineType=cv2.LINE_AA)
                    cv2.line(canvas, (cx, cy - r), (cx, cy + r), col, thickness=3, lineType=cv2.LINE_AA)

                bright_scale = float(rng.uniform(0.65, 1.35))
                noise = rng.normal(0.0, 12.0, size=canvas.shape).astype(np.float32)
                img_u8 = np.clip(canvas * bright_scale + noise, 0, 255).astype(np.uint8)
                imgs.append(img_u8)
                lbls.append(cls_idx)
        return np.stack(imgs, axis=0), np.array(lbls, dtype=np.int64)

    return _render(n_gallery_per_class), _render(n_query_per_class)


class TinyEmbedNet(nn.Module):
    """Mạng CNN trích xuất embedding 16 chiều chuẩn hóa L2 và đầu phân loại cosine."""

    def __init__(self, emb_dim: int = 16, num_classes: int = len(RETRIEVAL_CLASSES)) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 12, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(12),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(12, 24, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((2, 2)),
            nn.Flatten(),
            nn.Linear(24 * 4, emb_dim),
        )
        self.head = nn.Linear(emb_dim, num_classes)

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.backbone(x), p=2, dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.embed(x))


def _bgr_to_nchw_rgb(imgs_bgr: np.ndarray, swap_bgr_to_rgb: bool = True) -> np.ndarray:
    """Chuyển mảng ảnh (N, H, W, 3) uint8 sang tensor NCHW float32 [0, 1]."""
    arr = imgs_bgr[:, :, :, ::-1].copy() if swap_bgr_to_rgb else imgs_bgr.copy()
    return np.transpose(arr.astype(np.float32) / 255.0, (0, 3, 1, 2))


def _precision_at_k(neighbor_indices: np.ndarray, y_gal: np.ndarray, y_qry: np.ndarray, k: int) -> float:
    """Tính Precision@k trung bình trên toàn bộ tập ảnh truy vấn."""
    retrieved_labels = y_gal[neighbor_indices[:, :k]]
    matches = (retrieved_labels == y_qry[:, None]).astype(np.float64)
    return float(matches.mean())


def run_retrieval_benchmark(rng: np.random.Generator) -> dict[str, object]:
    """So sánh truy vấn L2 pixel thô với Image Embeddings chuẩn hóa L2 dùng sklearn NearestNeighbors."""
    print("\n=== 3. Tìm ảnh giống ===")
    (gal_bgr, y_gal), (qry_bgr, y_qry) = generate_retrieval_dataset()
    x_gal = torch.from_numpy(_bgr_to_nchw_rgb(gal_bgr, swap_bgr_to_rgb=True))
    x_qry = torch.from_numpy(_bgr_to_nchw_rgb(qry_bgr, swap_bgr_to_rgb=True))

    # Chuẩn hóa mean/std theo tập Gallery
    g_mean = x_gal.mean(dim=(0, 2, 3), keepdim=True)
    g_std = torch.clamp(x_gal.std(dim=(0, 2, 3), keepdim=True), min=1e-6)
    x_gal_n = (x_gal - g_mean) / g_std
    x_qry_n = (x_qry - g_mean) / g_std

    embed_net = TinyEmbedNet(emb_dim=16, num_classes=len(RETRIEVAL_CLASSES))
    opt = torch.optim.AdamW(embed_net.parameters(), lr=1e-2, weight_decay=1e-4)
    y_gal_t = torch.from_numpy(y_gal)
    for _ in range(14):
        embed_net.train()
        perm = torch.from_numpy(rng.permutation(x_gal_n.size(0))).long()
        for start in range(0, x_gal_n.size(0), 24):
            idx = perm[start : start + 24]
            opt.zero_grad()
            loss = F.cross_entropy(embed_net(x_gal_n[idx]), y_gal_t[idx])
            loss.backward()
            opt.step()

    embed_net.eval()
    with torch.no_grad():
        gal_emb = embed_net.embed(x_gal_n).numpy()
        qry_emb = embed_net.embed(x_qry_n).numpy()
        x_qry_bgr_wrong = (torch.from_numpy(_bgr_to_nchw_rgb(qry_bgr, swap_bgr_to_rgb=False)) - g_mean) / g_std
        qry_emb_wrong = embed_net.embed(x_qry_bgr_wrong).numpy()

    # Baseline 1: Raw Pixel L2 trên vector phẳng
    raw_nn = NearestNeighbors(n_neighbors=5, metric="euclidean").fit(x_gal.flatten(1).numpy())
    _, raw_idx = raw_nn.kneighbors(x_qry.flatten(1).numpy())

    # Phương pháp chuẩn: Cosine NearestNeighbors trên Image Embeddings đã chuẩn hóa L2
    cos_nn = NearestNeighbors(n_neighbors=5, metric="cosine").fit(gal_emb)
    cos_dists, cos_idx = cos_nn.kneighbors(qry_emb)
    _, wrong_bgr_idx = cos_nn.kneighbors(qry_emb_wrong)

    # Đối chiếu exact matrix dot product Q @ G^T với 1 - cosine_distance
    sim_matrix = qry_emb @ gal_emb.T
    topk_dot = np.take_along_axis(sim_matrix, cos_idx, axis=1)
    dot_match = bool(np.allclose(1.0 - cos_dists, topk_dot, atol=1e-5))

    p1_raw = _precision_at_k(raw_idx, y_gal, y_qry, k=1)
    p5_raw = _precision_at_k(raw_idx, y_gal, y_qry, k=5)
    p1_emb = _precision_at_k(cos_idx, y_gal, y_qry, k=1)
    p5_emb = _precision_at_k(cos_idx, y_gal, y_qry, k=5)
    p1_bgr = _precision_at_k(wrong_bgr_idx, y_gal, y_qry, k=1)
    p5_bgr = _precision_at_k(wrong_bgr_idx, y_gal, y_qry, k=5)

    print(f"Kho {len(gal_emb)} ảnh, {len(qry_emb)} ảnh hỏi, embedding {gal_emb.shape[1]} chiều")
    print(f"sklearn cosine khớp Q @ G.T: {dot_match}")
    print(f"{'cách':<17}{'P@1':<8}P@5")
    print(f"{'pixel + Euclid':<17}{p1_raw:<8.4f}{p5_raw:.4f}")
    print(f"{'embedding + cos':<17}{p1_emb:<8.4f}{p5_emb:.4f}")
    print(f"{'quên BGR':<17}{p1_bgr:<8.4f}{p5_bgr:.4f}")
    q0_sims = [round(float(s), 4) for s in (1.0 - cos_dists[0, :3])]
    q0_same = all(int(y_gal[i]) == int(y_qry[0]) for i in cos_idx[0, :3])
    print(f"Ảnh hỏi 0 ({RETRIEVAL_CLASSES[int(y_qry[0])]}): top-3 cùng lớp {q0_same}")
    print(f"cosine top-3: {q0_sims}")
    return {
        "gal_bgr": gal_bgr,
        "qry_bgr": qry_bgr,
        "y_gal": y_gal,
        "y_qry": y_qry,
        "raw_idx": raw_idx,
        "cos_idx": cos_idx,
        "cos_sims": 1.0 - cos_dists,
    }


# === SNIPPET: main_run | Chạy toàn bộ ví dụ ===
def main() -> None:
    rng = set_seed(SEED)
    run_ocr_pipeline_demo(rng)
    verify_l2_cosine_and_resnet_extractor()
    run_retrieval_benchmark(rng)


if __name__ == "__main__":
    main()
