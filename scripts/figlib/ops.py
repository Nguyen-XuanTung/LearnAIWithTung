"""Figures for the MLOps track (ops-01..04). Numbers come from each lesson's verified example, loaded with example(),
and are checked against the recorded stdout where the lesson prints them. Timings are never drawn: they change from
run to run and from machine to machine."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np

from . import BLUE, INK, ORANGE, ROOT, example, figure, new, save

G = "ops"


def recorded_stdout(lesson: str) -> str:
    return json.loads((ROOT / "src" / "generated" / "examples" / f"{lesson}.json").read_text(encoding="utf-8"))["stdout"]


@figure(G)
def ops_missing_district_fig() -> None:
    """ops-01: the same 50 m2 house priced in each known district, in a district the model never saw, and with the
    district missing: None straight into the pipeline, and None after the guard turns it into NaN."""
    import pandas as pd

    ns = example("mlops", "ops-01")
    df = pd.read_csv(ns["DATA_PATH"])
    with tempfile.TemporaryDirectory() as tmp:
        bundle, _, _ = ns["train_and_save_bundle"](df, Path(tmp) / "m.joblib")
    base = {"area_m2": 50.0, "bedrooms": 2, "bathrooms": 2, "distance_km": 4.0, "house_age": 5.0, "floor": 5,
            "district": "Binh Thanh", "condition": "Tot"}
    guard = ns["predict_with_schema_guard"]

    def price(district, through_guard: bool = True) -> float:
        X = pd.DataFrame([{**base, "district": district}])
        return float(guard(bundle, X)[0] if through_guard else bundle["pipeline"].predict(X)[0])

    known = {d: price(d) for d in df["district"].unique()}
    rows = sorted(known.items(), key=lambda kv: kv[1])
    unseen = price("Quan Moi Chua Gap")
    none_raw, none_guard = price(None, through_guard=False), price(None)
    out = recorded_stdout("ops-01")
    assert f"district=None, đi thẳng: {none_raw:.3f} tỷ" in out and f"district=None, qua guard: {none_guard:.3f} tỷ" in out
    most_frequent = df["district"].value_counts().idxmax()
    assert abs(none_guard - known[most_frequent]) < 1e-12
    labels = [d for d, _ in rows] + ["quận chưa gặp", "None, đi thẳng", "None, qua guard"]
    vals = [v for _, v in rows] + [unseen, none_raw, none_guard]
    fig, ax = new(3.6, 3.0)
    ys = np.arange(len(labels))[::-1]
    n = len(rows)
    ax.barh(ys[:n], vals[:n], color=BLUE, height=0.62, label="quận có trong dữ liệu học")
    ax.barh(ys[n:], vals[n:], color=ORANGE, height=0.62, label="quận lạ hoặc thiếu")
    for yv, v in zip(ys, vals):
        ax.text(v + 0.08, yv, f"{v:.2f}".replace(".", ","), va="center", fontsize=8.5, color=INK)
    ax.axhline(ys[len(rows) - 1] - 0.5, color="#c8c3b8", lw=0.8)
    ax.set_yticks(ys, labels, fontsize=9)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(0, 8.2)
    ax.set_xlabel("giá dự đoán (tỷ đồng)")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, fontsize=8.5, handlelength=1.2,
              columnspacing=0.8)
    save(fig, G, "ops-missing-district", known={d: round(v, 3) for d, v in rows}, unseen=round(unseen, 3),
         none_raw=round(none_raw, 3), none_guard=round(none_guard, 3), most_frequent=most_frequent)


@figure(G)
def ops_tier_curve_fig() -> None:
    """ops-02: churn probability returned by the API for the example's high-risk customer as tenure grows, on a
    month-to-month and on a two-year contract, called through TestClient, with the risk tiers of the example
    (LOW below 0.35, HIGH from 0.65) and the will_churn cut at 0.5."""
    from fastapi.testclient import TestClient

    ns = example("mlops", "ops-02")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "b.joblib"
        ns["train_and_export_churn_model"](path)
        client = TestClient(ns["build_ml_api"](path))
    base = {"tenure_months": 2, "monthly_fee": 350.0, "usage_gb": 18.5, "support_tickets": 4, "is_vip": 0,
            "contract_type": "Month-to-month", "payment_method": "E-wallet"}
    first = client.post("/predict", json=base).json()
    assert f"'churn_probability': {first['churn_probability']}" in recorded_stdout("ops-02")
    months = list(range(0, 73, 2))
    curves = {}
    for contract in ("Month-to-month", "Two year"):
        curves[contract] = [client.post("/predict", json={**base, "tenure_months": m, "contract_type": contract})
                            .json()["churn_probability"] for m in months]
    fig, ax = new(3.6, 2.7)
    for y0, y1, name, ty in ((0, 0.35, "LOW", 0.1), (0.35, 0.65, "MEDIUM", 0.6), (0.65, 1.0, "HIGH", 0.9)):
        ax.axhspan(y0, y1, color="#f1eee7" if name == "MEDIUM" else "white", zorder=0)
        ax.text(36, ty, name, fontsize=8.5, color=INK, ha="center", va="center")
    ax.axhline(0.5, color="#c8c3b8", lw=1, ls="--")
    ax.text(14, 0.47, "will_churn từ 0,5", fontsize=8.5, color=INK, va="center")
    ax.plot(months, curves["Month-to-month"], color=BLUE, marker="o", markersize=3, lw=1.6, label="hợp đồng theo tháng")
    ax.plot(months, curves["Two year"], color=ORANGE, marker="s", markersize=3, lw=1.6, label="hợp đồng hai năm")
    ax.set_xlim(0, 72)
    ax.set_ylim(0, 1)
    ax.set_xticks([0, 12, 24, 36, 48, 60, 72])
    ax.set_yticks([0, 0.35, 0.5, 0.65, 1], ["0", "0,35", "0,5", "0,65", "1"])
    ax.set_xlabel("thâm niên (tháng)")
    ax.set_ylabel("churn_probability")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, fontsize=8.5, handlelength=1.4,
              columnspacing=0.8)
    cross = next((m for m, p in zip(months, curves["Month-to-month"]) if p < 0.5), None)
    save(fig, G, "ops-tier-curve", months=months, curves=curves, monthly_below_half_from=cross,
         first=first["churn_probability"])


@figure(G)
def ops_cv_vs_test_fig() -> None:
    """ops-03: cross-validated AUC on 640 rows against test AUC on 160 rows for the four tracked runs, read from the
    example's printed run table. The registry promotes by CV; the test order is the reverse."""
    out = recorded_stdout("ops-03")
    lines = out.split("=== 1.")[1].split("sha256")[0].strip().splitlines()[2:]
    runs = []
    for ln in lines:
        parts = ln.split()
        runs.append((parts[1], float(parts[2]), float(parts[4])))
    assert len(runs) == 4 and runs[0][0] == "logreg_c10"
    fig, ax = new(3.6, 2.5)
    ys = np.arange(len(runs))[::-1]
    for yv, (name, cv, test) in zip(ys, runs):
        ax.plot([cv, test], [yv, yv], color="#c8c3b8", lw=1.2, zorder=1)
    ax.scatter([r[1] for r in runs], ys, color=BLUE, marker="o", s=40, zorder=3, label="CV, 640 dòng")
    ax.scatter([r[2] for r in runs], ys, color=ORANGE, marker="s", s=40, zorder=3, label="test, 160 dòng")
    ax.text(runs[0][1] - 0.004, ys[0] + 0.32, "được chọn", fontsize=8.5, color=INK, ha="center")
    ax.set_yticks(ys, [r[0] for r in runs], fontsize=9.5)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(0.79, 0.88)
    ax.set_xticks([0.80, 0.82, 0.84, 0.86, 0.88], ["0,80", "0,82", "0,84", "0,86", "0,88"])
    ax.set_ylim(-0.6, len(runs) - 0.2)
    ax.set_xlabel("ROC-AUC")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, fontsize=8.5, handlelength=1.2,
              columnspacing=0.8)
    save(fig, G, "ops-cv-vs-test", runs=[{"run": n, "cv_auc": c, "test_auc": t} for n, c, t in runs])
