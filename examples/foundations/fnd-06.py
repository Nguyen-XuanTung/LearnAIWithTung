"""FND-06: Xác suất và thống kê cho Machine Learning."""

from __future__ import annotations

import math
import numpy as np

SEED = 42


# === SNIPPET: bayes_theorem | Cập nhật xác suất hậu nghiệm theo định lý Bayes ===
def bayes_posterior(
    prior: float,
    likelihood_pos: float,
    likelihood_neg: float,
) -> tuple[float, float, float]:
    """Tính P(Y=1 | X=1), P(Y=0 | X=1) và xác suất biên P(X=1)."""
    for name, val in (
        ("prior", prior),
        ("likelihood_pos", likelihood_pos),
        ("likelihood_neg", likelihood_neg),
    ):
        if not (0.0 <= val <= 1.0):
            raise ValueError(f"Xác suất {name}={val} phải nằm trong đoạn [0, 1].")

    # Quy tắc xác suất toàn phần gộp hai trường hợp Y=1 và Y=0 để tính mẫu số P(X=1)
    evidence = likelihood_pos * prior + likelihood_neg * (1.0 - prior)
    if evidence <= 0.0:
        raise ValueError("Xác suất biên P(X=1) bằng 0, không thể chuẩn hóa hậu nghiệm.")

    posterior_pos = (likelihood_pos * prior) / evidence
    posterior_neg = (likelihood_neg * (1.0 - prior)) / evidence
    return posterior_pos, posterior_neg, evidence


# === SNIPPET: moments_cov | Kỳ vọng, phương sai, hiệp phương sai và tương quan ===
def discrete_moments(values: np.ndarray, probs: np.ndarray) -> tuple[float, float, float]:
    """Tính kỳ vọng, phương sai và độ lệch chuẩn của biến ngẫu nhiên rời rạc."""
    if values.ndim != 1 or probs.ndim != 1 or values.shape != probs.shape:
        raise ValueError("values và probs phải là mảng 1D có cùng kích thước.")
    if np.any(probs < 0.0) or not np.isclose(probs.sum(), 1.0, atol=1e-6):
        raise ValueError("Phân phối xác suất phải không âm và có tổng bằng 1.")

    expectation = float(np.sum(values * probs))
    # Tính trực tiếp E[(Z - E[Z])^2] để tránh sai số làm tròn khi số lớn
    variance = float(np.sum(((values - expectation) ** 2) * probs))
    std_dev = float(math.sqrt(variance))
    return expectation, variance, std_dev


def sample_covariance_and_corr(
    x: np.ndarray,
    y: np.ndarray,
) -> tuple[float, float, float, float]:
    """Tính phương sai mẫu, hiệp phương sai mẫu (ddof=1) và tương quan Pearson."""
    if x.ndim != 1 or y.ndim != 1 or x.shape != y.shape:
        raise ValueError("x và y phải là vector 1D có cùng số phần tử.")
    if x.shape[0] < 2:
        raise ValueError("Cần ít nhất 2 mẫu để tính hiệp phương sai hiệu chỉnh (n - 1).")

    n = x.shape[0]
    x_centered = x - x.mean()
    y_centered = y - y.mean()

    # Chia cho (n - 1) theo hiệu chỉnh Bessel để ước lượng không chệch
    var_x = float(np.sum(x_centered ** 2) / (n - 1))
    var_y = float(np.sum(y_centered ** 2) / (n - 1))
    cov_xy = float(np.sum(x_centered * y_centered) / (n - 1))

    denom = math.sqrt(var_x * var_y)
    if denom == 0.0:
        raise ValueError("Không thể tính tương quan khi một biến có phương sai bằng 0.")
    corr_xy = cov_xy / denom
    return var_x, var_y, cov_xy, corr_xy


# === SNIPPET: gaussian_sampling | Mật độ chuẩn Gaussian và mô phỏng Monte Carlo ===
def gaussian_pdf(x: np.ndarray, mu: float, sigma: float) -> np.ndarray:
    """Tính hàm mật độ xác suất (PDF) của phân phối chuẩn N(mu, sigma^2)."""
    if sigma <= 0.0:
        raise ValueError("Độ lệch chuẩn sigma phải lớn hơn 0.")
    coeff = 1.0 / (math.sqrt(2.0 * math.pi) * sigma)
    exponent = -0.5 * ((x - mu) / sigma) ** 2
    return coeff * np.exp(exponent)


def simulate_lln(
    mu: float,
    sigma: float,
    sample_sizes: tuple[int, ...],
) -> list[tuple[int, float, float]]:
    """Mô phỏng Luật số lớn bằng cách lấy mẫu ngẫu nhiên từ N(mu, sigma^2)."""
    rng = np.random.default_rng(SEED)
    results: list[tuple[int, float, float]] = []
    for n in sample_sizes:
        samples = rng.normal(loc=mu, scale=sigma, size=n)
        emp_mean = float(samples.mean())
        emp_var = float(samples.var(ddof=1))
        results.append((n, emp_mean, emp_var))
    return results


def main() -> None:
    # 1. Ví dụ định lý Bayes cho bộ lọc thư rác
    post_spam, post_ham, evidence = bayes_posterior(
        prior=0.20,
        likelihood_pos=0.75,
        likelihood_neg=0.10,
    )
    print("=== Định lý Bayes (Bộ lọc thư rác) ===")
    print(f"P(X=1) = {evidence:.4f}")
    print(f"P(Spam | X=1) = {post_spam:.6f} ({post_spam * 100:.2f}%)")
    print(f"P(Normal | X=1) = {post_ham:.6f} ({post_ham * 100:.2f}%)")

    # Kiểm chứng hiện tượng Base-rate fallacy khi tỷ lệ thư rác rất thấp (2%)
    low_prior_post, _, low_ev = bayes_posterior(
        prior=0.02,
        likelihood_pos=0.75,
        likelihood_neg=0.10,
    )
    print(f"Khi prior=0.02 -> P(X=1)={low_ev:.4f}, P(Spam | X=1)={low_prior_post:.6f}")

    # 2. Kỳ vọng và phương sai của biến ngẫu nhiên rời rạc Z
    z_vals = np.array([0.0, 1.0, 2.0])
    z_probs = np.array([0.5, 0.3, 0.2])
    ez, var_z, std_z = discrete_moments(z_vals, z_probs)
    print("\n=== Kỳ vọng và phương sai biến rời rạc Z ===")
    print(f"E[Z] = {ez:.4f}, Var(Z) = {var_z:.4f}, std(Z) = {std_z:.6f}")

    # 3. Hiệp phương sai và hệ số tương quan Pearson (khớp ví dụ tính tay)
    x = np.array([1.0, 2.0, 3.0, 4.0])
    y = np.array([2.0, 4.0, 5.0, 9.0])
    var_x, var_y, cov_xy, corr_xy = sample_covariance_and_corr(x, y)
    cov_matrix = np.cov(x, y, ddof=1)
    corr_matrix = np.corrcoef(x, y)

    if not np.isclose(cov_xy, cov_matrix[0, 1]) or not np.isclose(corr_xy, corr_matrix[0, 1]):
        raise AssertionError("Kết quả tự tính không khớp với np.cov / np.corrcoef.")

    print("\n=== Hiệp phương sai và tương quan mẫu (ddof=1) ===")
    print(f"mean(x) = {x.mean():.2f}, mean(y) = {y.mean():.2f}")
    print(f"Var(x) = {var_x:.6f}, Var(y) = {var_y:.6f}")
    print(f"Cov(x, y) = {cov_xy:.6f}, Pearson r = {corr_xy:.6f}")

    # 4. Mật độ chuẩn N(0, 1) và mô phỏng Luật số lớn cho N(10, 2^2)
    grid = np.array([-1.0, 0.0, 1.0, 2.0])
    pdfs = gaussian_pdf(grid, mu=0.0, sigma=1.0)
    print("\n=== Mật độ chuẩn N(0, 1) tại [-1, 0, 1, 2] ===")
    print([round(float(v), 6) for v in pdfs])

    print("\n=== Mô phỏng Luật số lớn từ N(mu=10.0, sigma^2=4.0) ===")
    for n, emp_mean, emp_var in simulate_lln(mu=10.0, sigma=2.0, sample_sizes=(50, 500, 10_000)):
        print(f"N={n:5d} -> mean_hat = {emp_mean:.4f}, var_hat = {emp_var:.4f}")


if __name__ == "__main__":
    main()
