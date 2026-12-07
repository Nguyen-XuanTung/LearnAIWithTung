"""FND-07: Tối ưu hóa cơ bản và thuật toán Gradient Descent."""

from __future__ import annotations

from typing import Callable
import numpy as np

SEED = 42


# === SNIPPET: gd_1d | Thuật toán Gradient Descent cho hàm một biến ===
def gradient_descent_1d(
    loss_fn: Callable[[float], float],
    grad_fn: Callable[[float], float],
    w0: float,
    lr: float,
    n_steps: int,
    tol: float = 1e-8,
) -> dict[str, object]:
    """Chạy Gradient Descent trên hàm 1 biến và lưu lại lịch sử từng bước."""
    if lr <= 0.0:
        raise ValueError("Tốc độ học (lr) phải lớn hơn 0.")
    if n_steps < 1:
        raise ValueError("Số bước lặp phải lớn hơn hoặc bằng 1.")

    w = float(w0)
    history: list[dict[str, float]] = []
    diverged = False

    for step in range(n_steps + 1):
        loss_val = float(loss_fn(w))
        grad_val = float(grad_fn(w))
        history.append({"step": float(step), "w": w, "loss": loss_val, "grad": grad_val})

        # Dừng sớm khi độ lớn đạo hàm đủ nhỏ (đã tiệm cận điểm dừng)
        if abs(grad_val) < tol:
            break
        if step == n_steps:
            break

        w_next = w - lr * grad_val
        # Ngăn tràn số khi tốc độ học quá lớn gây phân kỳ ra vô cực
        if not np.isfinite(w_next) or abs(w_next) > 1e12:
            diverged = True
            break
        w = w_next

    return {
        "w_final": w,
        "loss_final": float(loss_fn(w)),
        "steps_run": len(history) - 1,
        "diverged": diverged,
        "history": history,
    }


# === SNIPPET: gd_nd | Gradient Descent tổng quát cho vector tham số ===
def gradient_descent_nd(
    loss_fn: Callable[[np.ndarray], float],
    grad_fn: Callable[[np.ndarray], np.ndarray],
    w0: np.ndarray,
    lr: float,
    n_steps: int,
    tol: float = 1e-8,
) -> dict[str, object]:
    """Chạy Gradient Descent cho vector tham số nhiều chiều trong R^d."""
    if lr <= 0.0:
        raise ValueError("Tốc độ học (lr) phải lớn hơn 0.")
    if n_steps < 1:
        raise ValueError("Số bước lặp phải lớn hơn hoặc bằng 1.")
    w = np.asarray(w0, dtype=np.float64).copy()
    if w.ndim != 1 or w.size == 0:
        raise ValueError("Vector tham số khởi tạo phải là mảng 1 chiều khác rỗng.")

    trajectory = [w.copy()]
    losses = [float(loss_fn(w))]
    grad_norms: list[float] = []
    diverged = False

    for _ in range(n_steps):
        grad = np.asarray(grad_fn(w), dtype=np.float64)
        if grad.shape != w.shape:
            raise ValueError(f"Gradient phải có shape {w.shape}, nhận được {grad.shape}.")
        g_norm = float(np.linalg.norm(grad, ord=2))
        grad_norms.append(g_norm)
        if g_norm < tol:
            break
        w_next = w - lr * grad
        if not np.all(np.isfinite(w_next)) or float(np.linalg.norm(w_next)) > 1e12:
            diverged = True
            break
        w = w_next
        trajectory.append(w.copy())
        losses.append(float(loss_fn(w)))

    return {
        "w_final": w,
        "loss_final": losses[-1],
        "diverged": diverged,
        "trajectory": np.array(trajectory),
        "losses": np.array(losses),
        "grad_norms": np.array(grad_norms),
    }


# === SNIPPET: hessian_check | Phân loại điểm dừng bằng ma trận Hessian ===
def classify_critical_point(hessian: np.ndarray, eps: float = 1e-9) -> dict[str, object]:
    """Dùng trị riêng ma trận Hessian đối xứng để phân loại cực tiểu, cực đại hay yên ngựa."""
    H = np.asarray(hessian, dtype=np.float64)
    if H.ndim != 2 or H.shape[0] == 0 or H.shape[0] != H.shape[1]:
        raise ValueError("Ma trận Hessian phải là ma trận vuông khác rỗng.")
    if not np.allclose(H, H.T, atol=1e-9):
        raise ValueError("Ma trận Hessian phải đối xứng.")
    eigvals = np.linalg.eigvalsh(H)
    min_ev = float(np.min(eigvals))
    max_ev = float(np.max(eigvals))

    if min_ev > eps:
        kind = "Cực tiểu địa phương chặt (lồi chặt tại điểm xét)"
        cond_number = max_ev / min_ev
        max_stable_lr = 2.0 / max_ev
    elif max_ev < -eps:
        kind = "Cực đại địa phương chặt (lõm chặt tại điểm xét)"
        cond_number = float("inf")
        max_stable_lr = 0.0
    elif min_ev < -eps and max_ev > eps:
        kind = "Điểm yên ngựa (saddle point)"
        cond_number = float("inf")
        max_stable_lr = 0.0
    else:
        kind = "Chưa kết luận được (có trị riêng bằng 0)"
        cond_number = float("inf")
        max_stable_lr = 0.0

    return {
        "eigvals": eigvals,
        "kind": kind,
        "condition_number": cond_number,
        "max_stable_lr": max_stable_lr,
    }


def main() -> None:
    rng = np.random.default_rng(SEED)

    # 1. Thử nghiệm 1D: L(w) = (w - 3)^2 + 1 (khớp ví dụ tính bằng tay)
    def loss_1d(w: float) -> float:
        return (w - 3.0) ** 2 + 1.0

    def grad_1d(w: float) -> float:
        return 2.0 * (w - 3.0)

    print("=== 1. Gradient Descent 1D: L(w) = (w - 3)^2 + 1 ===")
    res_good = gradient_descent_1d(loss_1d, grad_1d, w0=8.0, lr=0.2, n_steps=10)
    for row in res_good["history"][:4]:  # type: ignore[index]
        print(
            f"Bước {int(row['step'])}: w = {row['w']:.4f}, "
            f"L(w) = {row['loss']:.4f}, L'(w) = {row['grad']:.4f}"
        )
    print(f"Sau 10 bước (lr=0.2): w = {res_good['w_final']:.6f}, L(w) = {res_good['loss_final']:.6f}")

    # So sánh ảnh hưởng của tốc độ học
    for lr_test in (0.02, 0.5, 1.1):
        res_lr = gradient_descent_1d(loss_1d, grad_1d, w0=8.0, lr=lr_test, n_steps=5)
        w1 = res_lr["history"][1]["w"]  # type: ignore[index]
        l1 = res_lr["history"][1]["loss"]  # type: ignore[index]
        print(
            f"lr = {lr_test:<4}: w_1 = {w1:.4f}, L(w_1) = {l1:.4f}, "
            f"sau {res_lr['steps_run']} bước -> w = {res_lr['w_final']:.4f}, L = {res_lr['loss_final']:.4f}"
        )

    # 2. Thử nghiệm 2D dị hướng: L(w1, w2) = 0.5 * (w1^2 + 9 * w2^2)
    def loss_2d(w: np.ndarray) -> float:
        return float(0.5 * (w[0] ** 2 + 9.0 * (w[1] ** 2)))

    def grad_2d(w: np.ndarray) -> np.ndarray:
        return np.array([w[0], 9.0 * w[1]], dtype=np.float64)
    w0_2d = np.array([4.0, 2.0])

    print("\n=== 2. Gradient Descent 2D: L(w) = 0.5 * (w1^2 + 9 * w2^2) ===")
    res_2d_smooth = gradient_descent_nd(loss_2d, grad_2d, w0=w0_2d, lr=0.1, n_steps=15)
    traj_smooth = res_2d_smooth["trajectory"]  # type: ignore[assignment]
    losses_smooth = res_2d_smooth["losses"]  # type: ignore[assignment]
    for step in range(3):
        print(
            f"Bước {step} (lr=0.1): w = [{traj_smooth[step, 0]:.4f}, {traj_smooth[step, 1]:.4f}], "
            f"L(w) = {losses_smooth[step]:.4f}"
        )
    print(
        f"Sau 15 bước (lr=0.1): w = {np.round(res_2d_smooth['w_final'], 6).tolist()}, "
        f"L(w) = {res_2d_smooth['loss_final']:.6f}"
    )

    res_2d_zig = gradient_descent_nd(loss_2d, grad_2d, w0=w0_2d, lr=0.2, n_steps=4)
    traj_zig = res_2d_zig["trajectory"]  # type: ignore[assignment]
    print("Quỹ đạo zig-zag với lr=0.2 (4 bước):", np.round(traj_zig, 4).tolist())

    # 3. Phân tích Hessian cho hàm lồi và điểm yên ngựa
    print("\n=== 3. Kiểm tra lồi và điểm yên ngựa qua Hessian ===")
    H_convex = np.array([[1.0, 0.0], [0.0, 9.0]])
    info_convex = classify_critical_point(H_convex)
    print(
        f"H_convex: eigvals = {info_convex['eigvals'].tolist()}, "  # type: ignore[union-attr]
        f"kappa = {info_convex['condition_number']:.1f}, "
        f"lr tối đa ổn định = {info_convex['max_stable_lr']:.4f} -> {info_convex['kind']}"
    )

    H_saddle = np.array([[2.0, 0.0], [0.0, -2.0]])
    info_saddle = classify_critical_point(H_saddle)
    print(
        f"H_saddle: eigvals = {info_saddle['eigvals'].tolist()} -> {info_saddle['kind']}"  # type: ignore[union-attr]
    )

    # 4. Ứng dụng trực tiếp: Tối ưu MSE cho hồi quy tuyến tính 1 biến bằng GD
    x_data = rng.uniform(-2.0, 2.0, size=40)
    noise = rng.normal(0.0, 0.2, size=40)
    y_data = 2.5 * x_data - 1.0 + noise

    def mse_loss(theta: np.ndarray) -> float:
        preds = theta[0] * x_data + theta[1]
        return float(np.mean((preds - y_data) ** 2))

    def mse_grad(theta: np.ndarray) -> np.ndarray:
        err = (theta[0] * x_data + theta[1]) - y_data
        dw = float(2.0 * np.mean(err * x_data))
        db = float(2.0 * np.mean(err))
        return np.array([dw, db], dtype=np.float64)

    res_lin = gradient_descent_nd(mse_loss, mse_grad, w0=np.array([0.0, 0.0]), lr=0.1, n_steps=80)
    print("\n=== 4. Ứng dụng tối ưu MSE Hồi quy tuyến tính (n=40) ===")
    print(
        f"Loss ban đầu: {res_lin['losses'][0]:.4f} -> Loss sau 80 bước: {res_lin['loss_final']:.4f}"  # type: ignore[index]
    )
    print("Tham số học được [w, b]:", np.round(res_lin["w_final"], 4).tolist())


if __name__ == "__main__":
    main()
