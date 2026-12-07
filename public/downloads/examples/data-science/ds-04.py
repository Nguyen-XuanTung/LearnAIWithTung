"""DS-04: Thống kê đủ dùng với scipy.stats (Pearson, Spearman, t-test, chi2), Correlation vs Causation và Data Quality Audit."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

SEED = 42
HOUSING_PATH = Path(__file__).resolve().parents[2] / "datasets" / "housing_prices.csv"
HOUSING_URL = "https://raw.githubusercontent.com/Nguyen-XuanTung/LearnAIWithTung/main/datasets/housing_prices.csv"
CHURN_PATH = Path(__file__).resolve().parents[2] / "datasets" / "telecom_churn.csv"
CHURN_URL = "https://raw.githubusercontent.com/Nguyen-XuanTung/LearnAIWithTung/main/datasets/telecom_churn.csv"


def load_csv(local_path: Path, url: str) -> pd.DataFrame:
    return pd.read_csv(local_path if local_path.exists() else url)


# === SNIPPET: correlations | Phân biệt Pearson r (tuyến tính) và Spearman rho (đơn điệu) ===
def analyze_pearson_vs_spearman(df_housing: pd.DataFrame) -> dict[str, object]:
    """Tính pearsonr và spearmanr kèm p-value trên dữ liệu nhà ở và ví dụ phi tuyến đơn điệu."""
    clean = df_housing[["area_m2", "distance_km", "price_billion"]].dropna()
    p_area = stats.pearsonr(clean["area_m2"], clean["price_billion"])
    s_area = stats.spearmanr(clean["area_m2"], clean["price_billion"])

    p_dist = stats.pearsonr(clean["distance_km"], clean["price_billion"])
    s_dist = stats.spearmanr(clean["distance_km"], clean["price_billion"])

    # Ví dụ phi tuyến đơn điệu chặt: y = x^3 trên x = [1..10]
    x_mono = np.arange(1.0, 11.0)
    y_mono = x_mono ** 3
    p_mono = stats.pearsonr(x_mono, y_mono)
    s_mono = stats.spearmanr(x_mono, y_mono)

    return {
        "area_pearson_r": round(float(p_area.statistic), 4),
        "area_pearson_p": float(p_area.pvalue),
        "area_spearman_rho": round(float(s_area.statistic), 4),
        "dist_pearson_r": round(float(p_dist.statistic), 4),
        "dist_spearman_rho": round(float(s_dist.statistic), 4),
        "mono_pearson_r": round(float(p_mono.statistic), 4),
        "mono_spearman_rho": round(float(s_mono.statistic), 4),
    }


# === SNIPPET: hypothesis_tests | Kiểm định Welch t-test và Chi-square với scipy.stats ===
def run_group_hypothesis_tests(df_housing: pd.DataFrame, df_churn: pd.DataFrame) -> dict[str, object]:
    """Kiểm định khác biệt trung bình (Welch t-test) và liên hệ phân loại (Chi-square)."""
    q1_prices = df_housing.loc[df_housing["district"] == "Quan 1", "price_billion"].to_numpy()
    td_prices = df_housing.loc[df_housing["district"] == "Thu Duc", "price_billion"].to_numpy()
    t_res = stats.ttest_ind(q1_prices, td_prices, equal_var=False)

    # Kiểm định Chi-square trên bảng chéo contract_type x churn của telecom_churn.csv
    contingency = pd.crosstab(df_churn["contract_type"], df_churn["churn"])
    chi2_res = stats.chi2_contingency(contingency)
    n_total = int(contingency.to_numpy().sum())
    min_dim = min(contingency.shape) - 1
    cramers_v = float(np.sqrt(chi2_res.statistic / (n_total * max(min_dim, 1))))

    return {
        "q1_mean": round(float(np.mean(q1_prices)), 3),
        "td_mean": round(float(np.mean(td_prices)), 3),
        "t_stat": round(float(t_res.statistic), 4),
        "t_pvalue": float(t_res.pvalue),
        "chi2_stat": round(float(chi2_res.statistic), 4),
        "chi2_pvalue": float(chi2_res.pvalue),
        "chi2_dof": int(chi2_res.dof),
        "cramers_v": round(cramers_v, 4),
        "churn_rate_by_contract": df_churn.groupby("contract_type")["churn"].mean().round(4).to_dict(),
    }


# === SNIPPET: quality_and_causation | Data Quality Audit (5 cổng) và bẫy Confounder ===
def audit_dataframe_quality(df: pd.DataFrame, target_col: str, positive_cols: list[str]) -> dict[str, object]:
    """Kiểm tra chất lượng dữ liệu: null rate, duplicates, biên miền giá trị, shift KS và cảnh báo leakage."""
    null_rates = (df.isna().mean() * 100.0).round(2)
    null_cols = null_rates[null_rates > 0].to_dict()
    dup_rows = int(df.duplicated().sum())

    range_issues = {}
    for col in positive_cols:
        if col in df.columns:
            invalid_cnt = int((df[col].dropna() <= 0).sum())
            range_issues[col] = invalid_cnt

    # Kiểm tra target leakage: cảnh báo nếu cột số nào có |r| >= 0.98 với mục tiêu
    num_df = df.select_dtypes(include=[np.number]).dropna()
    corrs = num_df.corr()[target_col].drop(target_col).abs()
    leakage_suspects = corrs[corrs >= 0.98].round(4).to_dict()

    # Kiểm tra distribution shift bằng Kolmogorov-Smirnov 2 mẫu (split 80/20 ngẫu nhiên vs tập giả lập trượt +25%)
    from sklearn.model_selection import train_test_split
    area_vals = df["area_m2"].dropna().to_numpy()
    tr_area, te_area = train_test_split(area_vals, test_size=0.20, random_state=SEED)
    ks_clean = stats.ks_2samp(tr_area, te_area)
    ks_shifted = stats.ks_2samp(tr_area, te_area * 1.25)

    return {
        "rows": len(df),
        "null_pct": null_cols,
        "duplicate_rows": dup_rows,
        "non_positive_issues": range_issues,
        "leakage_suspects": leakage_suspects,
        "ks_clean_p": round(float(ks_clean.pvalue), 4),
        "ks_shifted_p": float(ks_shifted.pvalue),
    }


def demo_spurious_confounder(seed: int = SEED) -> dict[str, float]:
    """Minh họa tương quan giả giữa biến đại diện (quán cà phê) và giá nhà qua biến ẩn Z (vị trí trung tâm)."""
    rng = np.random.default_rng(seed)
    n = 500
    z_central = rng.normal(0.0, 1.0, size=n)
    x_cafes = 10.0 + 4.0 * z_central + rng.normal(0.0, 1.0, size=n)
    y_price = 7.0 + 2.5 * z_central + rng.normal(0.0, 0.8, size=n)

    raw_r = float(stats.pearsonr(x_cafes, y_price).statistic)
    # Khử tác động của Z bằng phần dư hồi quy tuyến tính (tương quan riêng phần)
    res_x = x_cafes - np.polyval(np.polyfit(z_central, x_cafes, 1), z_central)
    res_y = y_price - np.polyval(np.polyfit(z_central, y_price, 1), z_central)
    partial_r = float(stats.pearsonr(res_x, res_y).statistic)
    return {
        "raw_corr_cafes_price": round(raw_r, 4),
        "partial_corr_given_Z": round(partial_r, 4),
    }


def main() -> None:
    df_housing = load_csv(HOUSING_PATH, HOUSING_URL)
    df_churn = load_csv(CHURN_PATH, CHURN_URL)

    print("=== 1. Pearson r vs Spearman rho (scipy.stats) ===")
    corr_res = analyze_pearson_vs_spearman(df_housing)
    print(
        f"housing area_m2 vs price   : Pearson r = {corr_res['area_pearson_r']} (p={corr_res['area_pearson_p']:.2e}) "
        f"| Spearman rho = {corr_res['area_spearman_rho']}"
    )
    print(
        f"housing distance vs price  : Pearson r = {corr_res['dist_pearson_r']} | Spearman rho = {corr_res['dist_spearman_rho']}"
    )
    print(
        f"Đường cong đơn điệu y = x^3: Pearson r = {corr_res['mono_pearson_r']} | Spearman rho = {corr_res['mono_spearman_rho']}"
    )

    print("\n=== 2. Kiểm định giả thuyết (Welch t-test & Chi-square) ===")
    hyp_res = run_group_hypothesis_tests(df_housing, df_churn)
    print(
        f"Giá nhà Quan 1 ({hyp_res['q1_mean']} tỷ) vs Thu Duc ({hyp_res['td_mean']} tỷ): "
        f"t = {hyp_res['t_stat']}, p-value = {hyp_res['t_pvalue']:.2e}"
    )
    print(
        f"Churn theo loại hợp đồng: {hyp_res['churn_rate_by_contract']}\n"
        f"Chi-square = {hyp_res['chi2_stat']} (dof={hyp_res['chi2_dof']}), "
        f"p-value = {hyp_res['chi2_pvalue']:.2e}, Cramer's V = {hyp_res['cramers_v']}"
    )

    print("\n=== 3. Data Quality Audit trên housing_prices.csv ===")
    audit = audit_dataframe_quality(df_housing, target_col="price_billion", positive_cols=["area_m2", "price_billion"])
    print("Tỷ lệ thiếu (%):", audit["null_pct"], "| Trùng lặp:", audit["duplicate_rows"])
    print("Lỗi giá trị <= 0:", audit["non_positive_issues"], "| Nghi vấn Target Leakage:", audit["leakage_suspects"])
    print(f"KS test phân phối area_m2: Split sạch p = {audit['ks_clean_p']} vs Dữ liệu trượt +25% p = {audit['ks_shifted_p']:.2e}")

    print("\n=== 4. Cảnh báo Tương quan != Nhân quả (Confounder Z) ===")
    conf_res = demo_spurious_confounder()
    print(
        f"Tương quan thô (Quán cà phê vs Giá nhà): r = {conf_res['raw_corr_cafes_price']} -> "
        f"Sau khi kiểm soát vị trí trung tâm Z: r riêng phần = {conf_res['partial_corr_given_Z']}"
    )


if __name__ == "__main__":
    main()
