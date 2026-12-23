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
