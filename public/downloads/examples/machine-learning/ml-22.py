"""ML-22: Phân cụm K-Means (Lloyd từ đầu, khởi tạo k-means++, chuẩn hóa đặc trưng và chọn K)."""

from __future__ import annotations

import os

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs, make_moons
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

SEED = 42


# === SNIPPET: kmeans_scratch | Cài đặt thuật toán K-Means bằng NumPy ===
def init_kmeans_pp(X: np.ndarray, n_clusters: int, rng: np.random.Generator) -> np.ndarray:
    """Khởi tạo tâm cụm theo thuật toán k-means++ với xác suất tỷ lệ bình phương khoảng cách."""
    n_samples = X.shape[0]
    centroids = np.empty((n_clusters, X.shape[1]), dtype=np.float64)
    first_idx = int(rng.integers(0, n_samples))
    centroids[0] = X[first_idx]

    # Duy trì bình phương khoảng cách nhỏ nhất từ mỗi điểm tới các tâm đã chọn
    closest_dist_sq = np.sum((X - centroids[0]) ** 2, axis=1)
    for k in range(1, n_clusters):
        total = float(np.sum(closest_dist_sq))
        if total <= 1e-12:
            next_idx = int(rng.integers(0, n_samples))
        else:
            probs = closest_dist_sq / total
            next_idx = int(rng.choice(n_samples, p=probs))
        centroids[k] = X[next_idx]
        dist_sq_new = np.sum((X - centroids[k]) ** 2, axis=1)
        closest_dist_sq = np.minimum(closest_dist_sq, dist_sq_new)
    return centroids


def kmeans_scratch(
    X: np.ndarray,
    n_clusters: int,
    init: str = "k-means++",
    initial_centroids: np.ndarray | None = None,
    max_iter: int = 100,
    tol: float = 1e-6,
    seed: int = SEED,
) -> dict[str, object]:
    """Cài đặt thuật toán Lloyd cho K-Means bằng vector hóa NumPy."""
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim != 2 or X_arr.shape[0] < 1:
        raise ValueError("X phải là ma trận 2 chiều (n, d) với n >= 1.")
    n_samples, n_features = X_arr.shape
    if not (1 <= n_clusters <= n_samples):
        raise ValueError("n_clusters phải thỏa 1 <= K <= n.")
    if max_iter < 1 or tol < 0.0:
        raise ValueError("max_iter phải >= 1 và tol phải >= 0.")

    rng = np.random.default_rng(seed)
    if initial_centroids is not None:
        centroids = np.asarray(initial_centroids, dtype=np.float64).copy()
        if centroids.shape != (n_clusters, n_features):
            raise ValueError("initial_centroids phải có shape (K, d).")
    elif init == "k-means++":
        centroids = init_kmeans_pp(X_arr, n_clusters, rng)
    elif init == "random":
        idx = rng.choice(n_samples, size=n_clusters, replace=False)
        centroids = X_arr[idx].copy()
    else:
        raise ValueError("init chỉ hỗ trợ 'k-means++' hoặc 'random'.")

    inertia_history: list[float] = []
    first_assign_inertia = 0.0
    labels = np.zeros(n_samples, dtype=np.int64)
    n_iter = 0

    for step in range(1, max_iter + 1):
        # Bước 1 (Gán cụm): tính ma trận bình phương khoảng cách (n, K) bằng broadcasting
        diff = X_arr[:, None, :] - centroids[None, :, :]
        dist_sq = np.sum(diff * diff, axis=2)
        new_labels = np.argmin(dist_sq, axis=1)

        # WCSS (Inertia) ngay trước khi cập nhật tâm ở vòng lặp hiện tại
        assign_inertia = float(np.sum(dist_sq[np.arange(n_samples), new_labels]))

        # Bước 2 (Cập nhật tâm): trung bình cộng các điểm trong từng cụm
        new_centroids = centroids.copy()
        for k in range(n_clusters):
            mask = new_labels == k
            if np.any(mask):
                new_centroids[k] = np.mean(X_arr[mask], axis=0)
            else:
                # Xử lý cụm rỗng bằng cách chọn điểm có sai số lớn nhất hiện tại
                farthest_idx = int(np.argmax(dist_sq[np.arange(n_samples), new_labels]))
                new_centroids[k] = X_arr[farthest_idx]

        # WCSS sau khi cập nhật tâm cụm mới
        post_diff = X_arr - new_centroids[new_labels]
        post_inertia = float(np.sum(post_diff * post_diff))
        inertia_history.append(post_inertia)

        shift = float(np.max(np.linalg.norm(new_centroids - centroids, axis=1)))
        labels = new_labels
        centroids = new_centroids
        n_iter = step

        if step == 1:
            first_assign_inertia = assign_inertia

        if shift <= tol:
            break

    return {
        "labels": labels,
        "centroids": centroids,
        "inertia": inertia_history[-1],
        "inertia_history": inertia_history,
        "first_assign_inertia": first_assign_inertia,
        "n_iter": n_iter,
    }


def verify_hand_worked_example() -> None:
    """Kiểm chứng ví dụ tính bằng tay trên 6 điểm 2D và đối chiếu với scikit-learn."""
    print("=== 1. KIỂM CHỨNG VÍ DỤ TÍNH BẰNG TAY (6 ĐIỂM, K=2) ===")
    X_hand = np.array([
        [1.0, 1.0],
        [1.0, 3.0],
        [4.0, 2.0],
        [7.0, 6.0],
        [8.0, 8.0],
        [9.0, 7.0],
    ])
    init_c = np.array([[1.0, 1.0], [4.0, 2.0]])

    res = kmeans_scratch(X_hand, n_clusters=2, initial_centroids=init_c, max_iter=20, tol=1e-9)
    print(f"Inertia gán cụm vòng 1 (trước cập nhật tâm): {res['first_assign_inertia']:.4f}")
    print(f"Lịch sử Inertia sau mỗi bước cập nhật tâm: {[round(v, 4) for v in res['inertia_history']]}")
    print(f"Số vòng lặp hội tụ: {res['n_iter']}")
    print(f"Nhãn cụm cuối: {res['labels'].tolist()}")
    print(f"Tâm cụm cuối: {np.round(res['centroids'], 4).tolist()}")

    sk = KMeans(n_clusters=2, init=init_c, n_init=1, random_state=SEED).fit(X_hand)
    print(f"Scikit-learn Inertia: {sk.inertia_:.4f} | Tâm cụm: {np.round(sk.cluster_centers_, 4).tolist()}")

    # Kiểm chứng Silhouette cho điểm x^(3) = [4.0, 2.0] (index 2)
    labels = res["labels"]
    x3 = X_hand[2]
    d_same = [float(np.linalg.norm(x3 - X_hand[j])) for j in [0, 1]]
    d_other = [float(np.linalg.norm(x3 - X_hand[j])) for j in [3, 4, 5]]
    a_x3 = float(np.mean(d_same))
    b_x3 = float(np.mean(d_other))
    s_x3 = (b_x3 - a_x3) / max(a_x3, b_x3)
    sil_avg = float(silhouette_score(X_hand, labels))
    print(f"Silhouette của x^(3)=[4,2]: a={a_x3:.4f}, b={b_x3:.4f}, s={s_x3:.4f}")
    print(f"Silhouette trung bình cả 6 điểm: {sil_avg:.4f}")


# === SNIPPET: init_comparison | So sánh khởi tạo Random với k-means++ trên nhiều lần chạy ===
def compare_initializations(seed: int = SEED) -> None:
    """So sánh độ ổn định của khởi tạo ngẫu nhiên và k-means++ qua 30 lần chạy độc lập."""
    print("\n=== 2. SO SÁNH KHỞI TẠO RANDOM VS K-MEANS++ (n_init=1, 30 THỬ NGHIỆM) ===")
    # Tạo 4 cụm có mật độ và khoảng cách chênh lệch để thấy rõ bẫy cực tiểu địa phương
    centers_true = np.array([[0.0, 0.0], [0.5, 5.0], [8.0, 0.5], [8.5, 5.5]])
    X_blobs, _ = make_blobs(
        n_samples=[300, 80, 80, 80],
        centers=centers_true,
        cluster_std=[0.9, 0.7, 0.7, 0.7],
        random_state=seed,
    )

    for method in ("random", "k-means++"):
        inertias = []
        iters = []
        for trial in range(30):
            res = kmeans_scratch(X_blobs, n_clusters=4, init=method, max_iter=100, seed=seed + trial)
            inertias.append(float(res["inertia"]))
            iters.append(int(res["n_iter"]))
        arr = np.array(inertias)
        # Đếm số lần bị kẹt ở cực tiểu địa phương (Inertia > min * 1.05)
        n_subopt = int(np.sum(arr > np.min(arr) * 1.05))
        print(
            f"init={method:<10} | min={np.min(arr):.2f} | median={np.median(arr):.2f} | "
            f"max={np.max(arr):.2f} | mean_iter={np.mean(iters):.2f} | kẹt cực tiểu phụ={n_subopt}/30"
        )


# === SNIPPET: scaling_and_k_selection | Ảnh hưởng chuẩn hóa thang đo, chọn K và giới hạn phi lồi ===
def demonstrate_scaling_and_k_selection(seed: int = SEED) -> None:
    """Minh họa tác động của StandardScaler, quét K theo Elbow/Silhouette và giới hạn phi lồi."""
    print("\n=== 3. TẦM QUAN TRỌNG CỦA CHUẨN HÓA ĐẶC TRƯNG (SCALING) ===")
    rng = np.random.default_rng(seed)
    # 2 cụm tách biệt theo đặc trưng thứ 2 (tần suất), nhưng đặc trưng 1 có đơn vị rất lớn
    n_per = 150
    f1 = rng.normal(loc=5000.0, scale=1800.0, size=2 * n_per)
    f2_c0 = rng.normal(loc=0.20, scale=0.05, size=n_per)
    f2_c1 = rng.normal(loc=0.80, scale=0.05, size=n_per)
    f2 = np.concatenate([f2_c0, f2_c1])
    X_unscaled = np.column_stack([f1, f2])
    y_true_scale = np.array([0] * n_per + [1] * n_per)

    km_raw = KMeans(n_clusters=2, n_init=10, random_state=seed).fit(X_unscaled)
    ari_raw = float(adjusted_rand_score(y_true_scale, km_raw.labels_))

    X_scaled = StandardScaler().fit_transform(X_unscaled)
    km_scaled = KMeans(n_clusters=2, n_init=10, random_state=seed).fit(X_scaled)
    ari_scaled = float(adjusted_rand_score(y_true_scale, km_scaled.labels_))
    print(f"Chưa chuẩn hóa (thang đo 1800 vs 0.05): ARI = {ari_raw:.4f}")
    print(f"Sau StandardScaler:                    ARI = {ari_scaled:.4f}")

    print("\n=== 4. CHỌN SỐ CỤM K BẰNG ELBOW (WCSS) VÀ SILHOUETTE ===")
    X_4d, y_4d = make_blobs(
        n_samples=600, n_features=4, centers=4, cluster_std=1.1, random_state=seed
    )
    X_4d_s = StandardScaler().fit_transform(X_4d)
    for k in range(2, 8):
        km = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=seed).fit(X_4d_s)
        sil = float(silhouette_score(X_4d_s, km.labels_))
        print(f"K={k} | Inertia (WCSS)={km.inertia_:8.2f} | Silhouette={sil:.4f}")

    print("\n=== 5. GIỚI HẠN CỦA K-MEANS TRÊN DỮ LIỆU PHI LỒI (TWO MOONS) ===")
    X_moons, y_moons = make_moons(n_samples=400, noise=0.06, random_state=seed)
    X_moons_s = StandardScaler().fit_transform(X_moons)
    km_moons = KMeans(n_clusters=2, init="k-means++", n_init=10, random_state=seed).fit(X_moons_s)
    ari_moons = float(adjusted_rand_score(y_moons, km_moons.labels_))
    sil_moons = float(silhouette_score(X_moons_s, km_moons.labels_))
    print(f"Two Moons (K=2): ARI={ari_moons:.4f}, Silhouette={sil_moons:.4f} (ranh giới Voronoi cắt ngang hai hình trăng khuyết)")


def main() -> None:
    verify_hand_worked_example()
    compare_initializations(seed=SEED)
    demonstrate_scaling_and_k_selection(seed=SEED)


if __name__ == "__main__":
    main()
