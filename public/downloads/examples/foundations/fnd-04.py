"""FND-04: Đại số tuyến tính cho AI."""

from __future__ import annotations

import numpy as np

SEED = 42


# === SNIPPET: dot_and_cosine | Chuẩn vector, tích vô hướng và độ tương đồng Cosine ===
def cosine_similarity(u: np.ndarray, v: np.ndarray) -> float:
    """Tính độ tương đồng cosine giữa hai vector 1 chiều khác không."""
    if u.ndim != 1 or v.ndim != 1 or u.shape != v.shape:
        raise ValueError("u và v phải là hai vector 1 chiều có cùng kích thước.")
    norm_u = float(np.linalg.norm(u, ord=2))
    norm_v = float(np.linalg.norm(v, ord=2))
    # Chặn vector không để tránh phép chia cho 0 gây NaN
    if norm_u == 0.0 or norm_v == 0.0:
        raise ValueError("Vector đầu vào phải có chuẩn L2 khác 0.")
    return float(np.dot(u, v) / (norm_u * norm_v))


# === SNIPPET: linear_layer | Phép biến đổi tuyến tính theo batch ===
def linear_forward(X: np.ndarray, W: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Tính đầu ra lớp tuyến tính Z = X @ W.T + b cho cả batch mẫu."""
    # Quy ước X có shape (n, d), W có shape (m, d) giống nn.Linear(d, m)
    if X.ndim != 2 or W.ndim != 2:
        raise ValueError("X và W phải là ma trận 2 chiều.")
    if X.shape[1] != W.shape[1]:
        raise ValueError(
            f"Số đặc trưng không khớp: X có {X.shape[1]}, W có {W.shape[1]}."
        )
    if b.shape != (W.shape[0],):
        raise ValueError(f"Vector bias phải có shape ({W.shape[0]},).")
    return X @ W.T + b


# === SNIPPET: eigen_and_solve | Định thức, trị riêng và giải hệ tuyến tính ===
def analyze_square_matrix(A: np.ndarray, y: np.ndarray) -> dict[str, object]:
    """Phân tích ma trận vuông đối xứng và giải hệ Ax = y không cần nghịch đảo tường minh."""
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("A phải là ma trận vuông 2 chiều.")
    if not np.allclose(A, A.T):
        raise ValueError("A phải là ma trận đối xứng để sử dụng np.linalg.eigh.")
    if y.shape != (A.shape[0],):
        raise ValueError(f"Vector y phải có shape ({A.shape[0]},).")
    det_a = float(np.linalg.det(A))
    rank_a = int(np.linalg.matrix_rank(A))
    if rank_a < A.shape[0]:
        raise ValueError("Ma trận suy biến (không đủ hạng đầy đủ), không khả nghịch.")
    # Dùng eigh cho ma trận đối xứng để đảm bảo trị riêng thực và ổn định số học
    eigvals, eigvecs = np.linalg.eigh(A)
    # Ưu tiên linalg.solve thay cho inv(A) @ y để tránh sai số làm tròn lớn
    x_sol = np.linalg.solve(A, y)
    return {
        "det": det_a,
        "rank": rank_a,
        "eigvals": eigvals,
        "eigvecs": eigvecs,
        "solution": x_sol,
    }


def main() -> None:
    rng = np.random.default_rng(SEED)

    # 1. Ví dụ vector, chuẩn L1/L2, tích vô hướng và cosine similarity
    u = np.array([3.0, 4.0])
    v = np.array([4.0, 3.0])
    q = np.array([-4.0, 3.0])

    print("=== 1. Vector, chuẩn và tích vô hướng ===")
    print(f"u = {u.tolist()}, ||u||_1 = {np.linalg.norm(u, ord=1):.1f}, ||u||_2 = {np.linalg.norm(u, ord=2):.1f}")
    print(f"Tích vô hướng u . v = {float(np.dot(u, v)):.1f}, cosine(u, v) = {cosine_similarity(u, v):.4f}")
    print(f"Tích vô hướng u . q = {float(np.dot(u, q)):.1f}, cosine(u, q) = {cosine_similarity(u, q):.4f}")

    # 2. Ví dụ nhân ma trận cho batch dữ liệu (khớp ví dụ tính bằng tay)
    X = np.array([[1.0, 2.0, 0.0], [3.0, 1.0, 2.0]])
    W = np.array([[2.0, -1.0, 3.0], [0.0, 4.0, 1.0]])
    b = np.array([1.0, -2.0])
    Z = linear_forward(X, W, b)

    print("\n=== 2. Lớp tuyến tính trên batch ===")
    print(f"Shape X: {X.shape}, W: {W.shape}, b: {b.shape} -> Z: {Z.shape}")
    print("Kết quả Z =", Z.tolist())

    # 3. Định thức, trị riêng và giải hệ phương trình tuyến tính
    A = np.array([[2.0, 1.0], [1.0, 2.0]])
    x_true = np.array([2.0, 1.0])
    y = A @ x_true
    report = analyze_square_matrix(A, y)

    print("\n=== 3. Phân tích ma trận biến đổi 2x2 ===")
    print(f"det(A) = {report['det']:.4f}, rank(A) = {report['rank']}")
    print("Trị riêng của A:", np.round(report["eigvals"], 4).tolist())
    print("Vector y = A @ x_true:", y.tolist())
    print("Nghiệm từ linalg.solve(A, y):", np.round(report["solution"], 6).tolist())

    B_singular = np.array([[1.0, 2.0], [2.0, 4.0]])
    print(
        f"Ma trận suy biến B: rank(B) = {int(np.linalg.matrix_rank(B_singular))}, "
        f"det(B) = {float(np.linalg.det(B_singular)):.4f}"
    )

    # 4. Kiểm chứng tính nhất quán shape với batch ngẫu nhiên tái lập theo SEED
    X_rand = rng.normal(loc=0.0, scale=1.0, size=(5, 3))
    Z_rand = linear_forward(X_rand, W, b)
    print("\n=== 4. Kiểm chứng batch ngẫu nhiên ===")
    print(f"X_rand shape: {X_rand.shape} -> Z_rand shape: {Z_rand.shape}")
    print("Chuẩn L2 của mẫu đầu tiên trong Z_rand:", round(float(np.linalg.norm(Z_rand[0])), 4))


if __name__ == "__main__":
    main()
