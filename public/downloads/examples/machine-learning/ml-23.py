"""ML-23: Phân cụm phân cấp (Agglomerative Clustering) và DBSCAN."""

from __future__ import annotations

import os
from collections import deque

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
from scipy.cluster.hierarchy import cophenet, fcluster, linkage
from scipy.spatial.distance import pdist
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.datasets import make_blobs, make_moons
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

SEED = 42


# === SNIPPET: dbscan_scratch | Cài đặt thuật toán DBSCAN từ đầu bằng NumPy ===
def dbscan_from_scratch(
    X: np.ndarray,
    eps: float,
    min_samples: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Phân cụm theo mật độ DBSCAN.

    Trả về:
        labels: mảng (n,) chứa nhãn cụm 0, 1, ... hoặc -1 cho điểm nhiễu.
        core_mask: mảng bool (n,) đánh dấu các điểm lõi.
    """
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim != 2 or X_arr.shape[0] == 0:
        raise ValueError("X phải là ma trận 2 chiều (n, d) với n >= 1.")
    if eps <= 0.0:
        raise ValueError("Bán kính lân cận eps phải dương (> 0).")
    if min_samples < 1:
        raise ValueError("Tham số min_samples phải >= 1.")

    n = X_arr.shape[0]
    # Tính ma trận khoảng cách Euclid đôi một bằng chuẩn hóa bình phương có vector hóa
    diff = X_arr[:, np.newaxis, :] - X_arr[np.newaxis, :, :]
    dist_matrix = np.sqrt(np.sum(diff * diff, axis=2))

    # Lân cận bán kính eps bao gồm cả chính điểm đang xét (khoảng cách = 0 <= eps)
    adj = dist_matrix <= eps
    neighbor_counts = np.sum(adj, axis=1)
    core_mask = neighbor_counts >= min_samples

    labels = np.full(n, -1, dtype=np.int64)
    cluster_id = 0

    for i in range(n):
        # Chỉ khởi tạo cụm mới từ điểm lõi chưa được gán nhãn
        if labels[i] != -1 or not core_mask[i]:
            continue

        labels[i] = cluster_id
        queue: deque[int] = deque([i])

        while queue:
            curr = queue.popleft()
            # Chỉ điểm lõi mới được phép mở rộng cụm sang láng giềng của nó
            if not core_mask[curr]:
                continue
            neighbors = np.flatnonzero(adj[curr])
            for nb in neighbors:
                if labels[nb] == -1:
                    labels[nb] = cluster_id
                    if core_mask[nb]:
                        queue.append(int(nb))

        cluster_id += 1

    return labels, core_mask


# === SNIPPET: hand_worked_check | Kiểm chứng ví dụ tính bằng tay (Linkage và DBSCAN) ===
def verify_hand_worked_example() -> None:
    """Kiểm chứng bằng Python từng bước tính tay HAC và DBSCAN trên 7 điểm 2D."""
    print("=== 1. KIỂM CHỨNG VÍ DỤ TÍNH BẰNG TAY (7 ĐIỂM 2D) ===")
    X_hand = np.array(
        [
            [0.0, 0.0],  # P0
            [1.0, 0.0],  # P1
            [0.0, 1.4],  # P2
            [3.0, 0.0],  # P3
            [3.0, 1.5],  # P4
            [4.2, 0.0],  # P5
            [7.0, 4.0],  # P6 (ngoại lai)
        ],
        dtype=np.float64,
    )

    for method in ["single", "complete", "average", "ward"]:
        Z = linkage(X_hand, method=method, metric="euclidean")
        coph_corr, _ = cophenet(Z, pdist(X_hand))
        print(f"\nLinkage = {method:<8} | Cophenetic r = {coph_corr:.4f}")
        for step, row in enumerate(Z, start=1):
            c1, c2, dist, size = int(row[0]), int(row[1]), float(row[2]), int(row[3])
            print(f"  Bước {step}: hợp nhất cụm ({c1}, {c2}) -> khoảng cách = {dist:.4f}, kích thước = {size}")
        labels_k3 = fcluster(Z, t=3, criterion="maxclust") - 1
        print(f"  Cắt dendrogram tại K=3: labels = {labels_k3.tolist()}")

    # Kiểm chứng công thức Ward bằng tay tại bước hợp nhất {P0, P1, P2} và {P3, P4, P5}
    a_pts = X_hand[[0, 1, 2]]
    b_pts = X_hand[[3, 4, 5]]
    mu_a = np.mean(a_pts, axis=0)
    mu_b = np.mean(b_pts, axis=0)
    delta_sse = (len(a_pts) * len(b_pts) / (len(a_pts) + len(b_pts))) * float(
        np.sum((mu_a - mu_b) ** 2)
    )
    ward_dist = float(np.sqrt(2.0 * delta_sse))
    print(f"\nKiểm chứng Ward({{P0,P1,P2}}, {{P3,P4,P5}}): Delta_SSE={delta_sse:.4f}, D_ward={ward_dist:.4f}")

    # Kiểm chứng DBSCAN với eps=1.6, min_samples=3
    labels_scratch, core_mask = dbscan_from_scratch(X_hand, eps=1.6, min_samples=3)
    sk_db = DBSCAN(eps=1.6, min_samples=3).fit(X_hand)
    assert np.array_equal(labels_scratch, sk_db.labels_), "Nhãn DBSCAN tự viết phải khớp scikit-learn"
    core_indices = np.flatnonzero(core_mask).tolist()
    assert core_indices == sk_db.core_sample_indices_.tolist()

    roles = []
    for idx in range(len(X_hand)):
        if core_mask[idx]:
            roles.append(f"P{idx}:Core(c={labels_scratch[idx]})")
        elif labels_scratch[idx] != -1:
            roles.append(f"P{idx}:Border(c={labels_scratch[idx]})")
        else:
            roles.append(f"P{idx}:Noise(-1)")
    print("DBSCAN (eps=1.6, MinPts=3):", ", ".join(roles))


# === SNIPPET: clustering_comparison | So sánh K-Means, Agglomerative và DBSCAN ===
def evaluate_clustering_result(
    name: str,
    X_scaled: np.ndarray,
    labels: np.ndarray,
    y_inlier_true: np.ndarray,
    inlier_count: int,
) -> None:
    """In bảng tóm tắt số cụm, số điểm nhiễu, ARI trên dữ liệu sạch và Silhouette."""
    n_noise = int(np.sum(labels == -1))
    unique_clusters = [c for c in np.unique(labels) if c != -1]
    n_clusters = len(unique_clusters)

    ari_inliers = float(adjusted_rand_score(y_inlier_true, labels[:inlier_count]))

    non_noise_mask = labels != -1
    if len(np.unique(labels[non_noise_mask])) >= 2:
        sil = float(silhouette_score(X_scaled[non_noise_mask], labels[non_noise_mask]))
        sil_str = f"{sil:.4f}"
    else:
        sil_str = "N/A   "

    outlier_detected = int(np.sum(labels[inlier_count:] == -1))
    n_outliers = len(labels) - inlier_count
    print(
        f"{name:<28} | Cụm={n_clusters:<2} | Nhiễu={n_noise:<2} "
        f"(bắt {outlier_detected}/{n_outliers} ngoại lai) | "
        f"ARI(inlier)={ari_inliers:.4f} | Sil(non-noise)={sil_str}"
    )


def compare_methods_on_synthetic_datasets(seed: int = SEED) -> None:
    """So sánh hành vi các thuật toán trên hình trăng khuyết có nhiễu và cụm khác mật độ."""
    rng = np.random.default_rng(seed)

    # Bộ dữ liệu 1: Hai hình trăng khuyết phi lồi kèm 14 ứng viên ngoại lai (lọc còn 6 điểm đủ xa)
    X_moons, y_moons = make_moons(n_samples=260, noise=0.06, random_state=seed)
    outliers_1 = rng.uniform(low=[-1.8, -1.2], high=[2.8, 1.8], size=(14, 2))
    # Giữ các điểm ngoại lai đủ xa hai dải trăng khuyết để đóng vai trò nhiễu rõ ràng
    dists_to_moons = np.min(
        np.linalg.norm(outliers_1[:, None, :] - X_moons[None, :, :], axis=2), axis=1
    )
    outliers_1 = outliers_1[dists_to_moons > 0.45][:10]
    X_1 = np.vstack([X_moons, outliers_1])
    X_1_scaled = StandardScaler().fit_transform(X_1)
    n_inliers_1 = len(X_moons)

    print("\n=== 2. BỘ DỮ LIỆU HAI TRĂNG KHUYẾT PHI LỒI + NGOẠI LAI ===")
    print(f"Shape X_1 = {X_1_scaled.shape} ({n_inliers_1} inliers + {len(outliers_1)} outliers)")

    km_1 = KMeans(n_clusters=2, n_init=10, random_state=seed).fit_predict(X_1_scaled)
    evaluate_clustering_result("K-Means (K=2)", X_1_scaled, km_1, y_moons, n_inliers_1)

    for link in ["ward", "complete", "average", "single"]:
        hac = AgglomerativeClustering(n_clusters=2, linkage=link).fit_predict(X_1_scaled)
        evaluate_clustering_result(f"HAC (K=2, {link})", X_1_scaled, hac, y_moons, n_inliers_1)

    db_1 = DBSCAN(eps=0.30, min_samples=5).fit_predict(X_1_scaled)
    evaluate_clustering_result("DBSCAN (eps=0.30, min=5)", X_1_scaled, db_1, y_moons, n_inliers_1)

    # Bộ dữ liệu 2: 3 cụm lồi khác mật độ để thấy điểm mạnh của Ward và hạn chế của DBSCAN
    X_blobs, y_blobs = make_blobs(
        n_samples=[100, 100, 100],
        centers=[[-4.0, -2.0], [0.0, 2.5], [4.5, -1.5]],
        cluster_std=[0.35, 1.25, 0.55],
        random_state=seed,
    )
    X_2_scaled = StandardScaler().fit_transform(X_blobs)
    print("\n=== 3. BỘ DỮ LIỆU 3 CỤM KHÁC MẬT ĐỘ (ĐỘ LỆCH CHUẨN 0.35, 1.25, 0.55) ===")
    km_2 = KMeans(n_clusters=3, n_init=10, random_state=seed).fit_predict(X_2_scaled)
    evaluate_clustering_result("K-Means (K=3)", X_2_scaled, km_2, y_blobs, len(X_blobs))

    hac_ward_2 = AgglomerativeClustering(n_clusters=3, linkage="ward").fit_predict(X_2_scaled)
    evaluate_clustering_result("HAC (K=3, ward)", X_2_scaled, hac_ward_2, y_blobs, len(X_blobs))

    for eps_val in [0.25, 0.40, 0.65]:
        db_2 = DBSCAN(eps=eps_val, min_samples=6).fit_predict(X_2_scaled)
        evaluate_clustering_result(
            f"DBSCAN (eps={eps_val:.2f}, min=6)", X_2_scaled, db_2, y_blobs, len(X_blobs)
        )


# === SNIPPET: k_distance_tuning | Chọn eps bằng đồ thị k-distance và khảo sát độ nhạy ===
def k_distance_epsilon_analysis(seed: int = SEED) -> None:
    """Tính đường cong k-distance để chọn eps cho DBSCAN trên dữ liệu hai trăng khuyết."""
    rng = np.random.default_rng(seed)
    X_moons, y_moons = make_moons(n_samples=260, noise=0.06, random_state=seed)
    outliers = rng.uniform(low=[-1.8, -1.2], high=[2.8, 1.8], size=(14, 2))
    dists = np.min(np.linalg.norm(outliers[:, None, :] - X_moons[None, :, :], axis=2), axis=1)
    outliers = outliers[dists > 0.45][:10]
    X_all = StandardScaler().fit_transform(np.vstack([X_moons, outliers]))

    min_samples = 5
    # Cột index (min_samples - 1) chính là khoảng cách tới láng giềng thứ min_samples (tính cả chính nó)
    nn = NearestNeighbors(n_neighbors=min_samples, metric="euclidean").fit(X_all)
    knn_dists, _ = nn.kneighbors(X_all)
    k_dists = np.sort(knn_dists[:, min_samples - 1])

    print("\n=== 4. PHÂN TÍCH ĐƯỜNG CONG K-DISTANCE ĐỂ CHỌN EPS (MinPts=5) ===")
    for q in [50, 80, 90, 95, 97, 99, 100]:
        val = float(np.percentile(k_dists, q))
        print(f"  Phân vị {q:>3}% của k-distance: {val:.4f}")

    print("\nKhảo sát độ nhạy DBSCAN theo eps (giữ cố định min_samples=5):")
    for eps_val in [0.15, 0.22, 0.30, 0.42, 0.75]:
        labels = DBSCAN(eps=eps_val, min_samples=min_samples).fit_predict(X_all)
        n_clusters = len([c for c in np.unique(labels) if c != -1])
        n_noise = int(np.sum(labels == -1))
        ari = float(adjusted_rand_score(y_moons, labels[: len(X_moons)]))
        print(f"  eps={eps_val:.2f} -> cụm={n_clusters:<2} | nhiễu={n_noise:<3} | ARI(inlier)={ari:.4f}")


def main() -> None:
    verify_hand_worked_example()
    compare_methods_on_synthetic_datasets(seed=SEED)
    k_distance_epsilon_analysis(seed=SEED)


if __name__ == "__main__":
    main()
