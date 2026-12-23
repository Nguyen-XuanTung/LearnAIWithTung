"""PAP-01: Đọc paper có hệ thống - Abstract, Method, Bảng kết quả và Biểu đồ."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
DATA_PATH = Path(__file__).resolve().parents[2] / "datasets" / "telecom_churn.csv"
GITHUB_RAW_URL = "https://raw.githubusercontent.com/Nguyen-XuanTung/LearnAIWithTung/main/datasets/telecom_churn.csv"


# === SNIPPET: three_pass_paper_card | Cấu trúc tóm tắt 3 lượt đọc Paper chuẩn mực ===
@dataclass
class PaperCard:
    title: str
    pass1_problem: str
    pass1_core_idea: str
    pass2_input_output_shape: str
    pass2_assumptions: list[str]
    pass3_compute_and_gaps: str


def create_sample_paper_card() -> PaperCard:
    """Mẫu phiếu đọc 3 lượt cho một paper kiến trúc Tabular / Sequence."""
    return PaperCard(
        title="Residual Gated Network for Tabular Classification (Mẫu tổng hợp)",
        pass1_problem="MLP thuần khó học tương tác đặc trưng bảng và dễ mất ổn định gradient khi tăng độ sâu.",
        pass1_core_idea="Dùng khối Pre-LayerNorm + Linear + SiLU + Gating nhân tử kèm kết nối tắt Residual.",
        pass2_input_output_shape="Input X: (B, D_num + D_cat_ohe) float32 -> Output logits: (B, 1) float32",
        pass2_assumptions=[
            "Cột số đã được chuẩn hóa (StandardScaler) chỉ trên tập Train.",
            "Cột phân loại đã xử lý danh mục lạ và không rò rỉ nhãn.",
        ],
        pass3_compute_and_gaps="Độ phức tạp O(B * D^2 * L); cần kiểm tra xem có thắng GBDT/LogReg trên tập N < 1000 hay không.",
    )


# === SNIPPET: audit_benchmark_table | Thẩm định bảng kết quả Paper (sai số chuẩn, độ mạnh và hiệu quả tham số) ===
def audit_paper_benchmark_table(table_df: pd.DataFrame) -> pd.DataFrame:
    """Kiểm tra mức ý nghĩa vượt trội (margin / combined_std) và hiệu quả theo số tham số."""
    df = table_df.copy()
    best_non_bold = df.loc[~df["is_proposed"], "acc_mean"].max()
    best_non_bold_std = df.loc[df["acc_mean"] == best_non_bold, "acc_std"].iloc[0]

    margins = []
    z_ratios = []
    verdicts = []
    for _, row in df.iterrows():
        margin = float(row["acc_mean"] - best_non_bold)
        comb_std = float(np.sqrt(row["acc_std"] ** 2 + best_non_bold_std ** 2))
        z_ratio = margin / comb_std if comb_std > 0 else 0.0
        margins.append(round(margin, 3))
        z_ratios.append(round(z_ratio, 2))
        if not row["is_proposed"]:
            verdicts.append("Baseline")
        elif row["acc_std"] == 0.0:
            verdicts.append("RED_FLAG_NO_STD")
        elif z_ratio < 1.0:
            verdicts.append("WITHIN_NOISE")
        elif row["params_m"] > 3.0 * df.loc[~df["is_proposed"], "params_m"].min() and margin < 0.5:
            verdicts.append("HEAVY_SMALL_GAIN")
        else:
            verdicts.append("SIGNIFICANT_GAIN")

    df["margin_vs_best_base"] = margins
    df["snr_ratio"] = z_ratios
    df["audit_verdict"] = verdicts
    return df


# === SNIPPET: chart_distortion_audit | Phát hiện méo mó thị giác do cắt trục tung (truncated y-axis) ===
def analyze_axis_truncation(val_a: float, val_b: float, y_min_truncated: float) -> dict[str, float]:
    """Đo lường tỷ lệ phóng đại thị giác khi biểu đồ cột cắt trục tung thay vì bắt đầu từ 0."""
    true_rel_diff_pct = 100.0 * (val_b - val_a) / val_a
    visual_height_a = val_a - y_min_truncated
    visual_height_b = val_b - y_min_truncated
    visual_ratio = visual_height_b / max(visual_height_a, 1e-6)
    return {
        "true_diff_pp": round(val_b - val_a, 2),
        "true_relative_gain_pct": round(true_rel_diff_pct, 2),
        "truncated_visual_bar_ratio": round(visual_ratio, 2),
    }


def plot_chart_audit_demo(val_a: float = 84.2, val_b: float = 85.4, y_min: float = 83.0) -> None:
    """Vẽ đối chứng biểu đồ cắt trục tung (gây hiểu nhầm) với biểu đồ chuẩn (từ 0 kèm thanh lỗi)."""
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2))
    labels = ["Baseline", "Proposed"]
    vals = [val_a, val_b]
    stds = [0.6, 0.5]

    axes[0].bar(labels, vals, color=["#94a3b8", "#dc2626"])
    axes[0].set_ylim(y_min, 86.2)
    axes[0].set_title("Cắt trục (y từ 83): phóng đại 2.0x")

    axes[1].bar(labels, vals, yerr=stds, capsize=5, color=["#94a3b8", "#16a34a"])
    axes[1].set_ylim(0, 100)
    axes[1].set_title("Trung thực (y từ 0 + thanh std)")

    plt.tight_layout()
    plt.close(fig)


# === SNIPPET: multi_seed_reality_check | Chứng minh bẫy chọn seed đẹp nhất trên dữ liệu thật ===
def seed_aucs_by_model() -> dict[str, list[float]]:
    """AUC out-of-fold của từng seed (42 đến 46) cho mỗi mô hình trên telecom_churn.csv."""
    src = DATA_PATH if DATA_PATH.exists() else GITHUB_RAW_URL
    df = pd.read_csv(src)
    X = df.drop(columns=["churn"])
    y = df["churn"].to_numpy(dtype=np.int64)

    num_cols = ["tenure_months", "monthly_fee", "usage_gb", "support_tickets", "is_vip"]
    cat_cols = ["contract_type", "payment_method"]

    def make_pipe(est):
        prep = ColumnTransformer(
            [
                ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
                ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat_cols),
            ]
        )
        return Pipeline([("prep", prep), ("clf", est)])

    result: dict[str, list[float]] = {}
    for name, factory in [
        ("LogisticRegression", lambda s: LogisticRegression(max_iter=1000, random_state=s)),
        ("RandomForest(d=6)", lambda s: RandomForestClassifier(n_estimators=80, max_depth=6, random_state=s)),
    ]:
        seed_aucs = []
        for s in range(42, 47):
            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=s)
            oof = np.zeros(len(X), dtype=np.float64)
            for tr, va in skf.split(X, y):
                m = make_pipe(factory(s)).fit(X.iloc[tr], y[tr])
                oof[va] = m.predict_proba(X.iloc[va])[:, 1]
            seed_aucs.append(float(roc_auc_score(y, oof)))
        result[name] = seed_aucs
    return result


def measure_multiseed_variance(aucs: dict[str, list[float]] | None = None) -> pd.DataFrame:
    """Đọc mean, std, seed đẹp nhất và seed tệ nhất từ AUC của 5 seed."""
    aucs = seed_aucs_by_model() if aucs is None else aucs
    rows = []
    for name, seed_aucs in aucs.items():
        rows.append(
            {
                "model": name,
                "mean_auc": round(float(np.mean(seed_aucs)), 4),
                "std_auc": round(float(np.std(seed_aucs)), 4),
                "best_seed_cherrypick": round(float(np.max(seed_aucs)), 4),
                "worst_seed": round(float(np.min(seed_aucs)), 4),
            }
        )
    return pd.DataFrame(rows)


# === SNIPPET: main_run | Chạy toàn bộ ví dụ ===
def main() -> None:
    card = create_sample_paper_card()
    print("=== 1. TÓM TẮT 3 LƯỢT ĐỌC PAPER ===")
    print(f"Title: {card.title}")
    print(f"Pass 1 Problem: {card.pass1_problem}")
    print(f"Pass 2 I/O:     {card.pass2_input_output_shape}")
    print(f"Pass 3 Gaps:    {card.pass3_compute_and_gaps}")

    paper_tbl = pd.DataFrame(
        [
            {"method": "Baseline-A", "acc_mean": 84.2, "acc_std": 0.6, "params_m": 12.0, "is_proposed": False},
            {"method": "Baseline-B", "acc_mean": 84.5, "acc_std": 0.5, "params_m": 18.0, "is_proposed": False},
            {"method": "Method-X (No std)", "acc_mean": 85.1, "acc_std": 0.0, "params_m": 45.0, "is_proposed": True},
            {"method": "Method-Y (Noise)", "acc_mean": 84.8, "acc_std": 0.7, "params_m": 55.0, "is_proposed": True},
            {"method": "Method-Z (Strong)", "acc_mean": 86.9, "acc_std": 0.4, "params_m": 20.0, "is_proposed": True},
        ]
    )
    print("\n=== 2. THẨM ĐỊNH BẢNG KẾT QUẢ PAPER ===")
    print(audit_paper_benchmark_table(paper_tbl).to_string(index=False))

    dist_stats = analyze_axis_truncation(val_a=84.2, val_b=85.4, y_min_truncated=83.0)
    plot_chart_audit_demo()
    print("\n=== 3. PHÁT HIỆN CẮT TRỤC BIỂU ĐỒ ===")
    print(dist_stats)

    print("\n=== 4. KIỂM CHỨNG ĐỘ DAO ĐỘNG MULTI-SEED TRÊN DỮ LIỆU THẬT ===")
    print(measure_multiseed_variance().to_string(index=False))


if __name__ == "__main__":
    main()
