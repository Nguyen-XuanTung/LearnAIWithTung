"""Lời giải bài tập PY-04: Debugging Python, môi trường ảo (.venv) và Colab."""

from __future__ import annotations

import importlib.metadata
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


def analyze_traceback_case() -> dict[str, object]:
    return {
        "root_error_type": "ValueError",
        "failing_line_no": 14,
        "read_direction": "bottom_to_top",
        "silent_except_safe": False,
    }


def safe_prepare_and_score(
    df: pd.DataFrame, feature_cols: list[str], weights: np.ndarray
) -> dict[str, int | float]:
    missing_cols = set(feature_cols) - set(df.columns)
    if missing_cols:
        raise ValueError(f"Thiếu cột bắt buộc: {sorted(missing_cols)}")
    X = df[feature_cols].dropna().to_numpy(dtype=np.float64)
    if X.ndim != 2 or X.shape[0] == 0:
        raise ValueError("Ma trận X sau lọc không được rỗng.")
    if weights.ndim != 1 or X.shape[1] != weights.shape[0]:
        raise ValueError(f"Lệch chiều: X có {X.shape[1]} cột, weights có {weights.shape[0]} phần tử.")
    if np.isnan(X).any():
        raise ValueError("X vẫn còn giá trị NaN.")
    preds = X @ weights
    return {"n_rows": int(X.shape[0]), "pred_mean": round(float(preds.mean()), 4)}


def audit_env_and_requirements(req_text: str) -> dict[str, object]:
    in_venv = bool((sys.prefix != sys.base_prefix) or (".venv" in sys.executable.lower()))
    pkgs: list[str] = []
    for raw in req_text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        for sep in ("==", ">=", "<=", "~="):
            if sep in line:
                pkgs.append(line.split(sep, 1)[0].strip())
                break
        else:
            pkgs.append(line)
    all_ok = True
    for pkg in pkgs:
        try:
            importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            all_ok = False
    pandas_major = int(importlib.metadata.version("pandas").split(".")[0])
    return {
        "in_venv": in_venv,
        "parsed_count": len(pkgs),
        "all_installed": all_ok,
        "pandas_major": pandas_major,
    }


if __name__ == "__main__":
    ex1 = analyze_traceback_case()
    df_house = pd.read_csv(ROOT / "datasets" / "housing_prices.csv")
    w = np.array([0.08, 0.25, 0.02], dtype=np.float64)
    ex2 = safe_prepare_and_score(df_house, ["area_m2", "bedrooms", "floor"], w)
    sample_req = "# Core packages\nnumpy>=2.0\npandas>=3.0\nscikit-learn>=1.6\n"
    ex3 = audit_env_and_requirements(sample_req)

    assert ex1 == {
        "root_error_type": "ValueError",
        "failing_line_no": 14,
        "read_direction": "bottom_to_top",
        "silent_except_safe": False,
    }
    assert ex2 == {"n_rows": 600, "pred_mean": 7.2371}
    assert ex3 == {"in_venv": True, "parsed_count": 3, "all_installed": True, "pandas_major": 3}

    print("EX1:", ex1)
    print("EX2:", ex2)
    print("EX3:", ex3)
