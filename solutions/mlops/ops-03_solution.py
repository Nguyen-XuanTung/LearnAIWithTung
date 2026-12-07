"""Lời giải tham khảo OPS-03 (Dạng A-D): SQLite Experiment Tracker và Docker Audit."""

from __future__ import annotations

import json
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path


def run_sqlite_tracker_demo(runs_input: list[dict[str, object]]) -> dict[str, object]:
    """Dạng B/D: Lưu danh sách run vào SQLite trong TemporaryDirectory và truy vấn run tốt nhất."""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "exp.db"
        with closing(sqlite3.connect(db_path)) as conn:
            with conn:
                conn.execute("CREATE TABLE runs (run_name TEXT, params TEXT, cv_auc REAL)")
                for r in runs_input:
                    conn.execute(
                        "INSERT INTO runs VALUES (?, ?, ?)",
                        (str(r["run_name"]), json.dumps(r["params"]), float(r["cv_auc"])),  # type: ignore[arg-type]
                    )
                best = conn.execute("SELECT run_name, cv_auc FROM runs ORDER BY cv_auc DESC LIMIT 1").fetchone()
        return {"total_runs": len(runs_input), "best_run": best[0], "best_cv_auc": round(float(best[1]), 4)}


def audit_dockerfile_security(dockerfile_text: str) -> dict[str, bool]:
    """Dạng A/C: Kiểm tra Dockerfile có đảm bảo multi-stage, --no-cache-dir, non-root và HEALTHCHECK."""
    return {
        "multi_stage": ("AS builder" in dockerfile_text) and ("--from=builder" in dockerfile_text),
        "no_cache_pip": "--no-cache-dir" in dockerfile_text,
        "non_root_user": "USER " in dockerfile_text and "USER root" not in dockerfile_text,
        "has_healthcheck": "HEALTHCHECK" in dockerfile_text,
    }


def fix_dockerfile_and_ignore() -> dict[str, object]:
    """Dạng C: Sửa Dockerfile thiếu bảo mật và tối ưu layer caching."""
    fixed_dockerfile = "\n".join(
        [
            "FROM python:3.11-slim AS builder",
            "WORKDIR /build",
            "COPY requirements.txt .",
            "RUN pip install --no-cache-dir --prefix=/install -r requirements.txt",
            "FROM python:3.11-slim AS runtime",
            "RUN useradd --create-home appuser",
            "WORKDIR /app",
            "COPY --from=builder /install /usr/local",
            "COPY app/ ./app/",
            "USER appuser",
            "HEALTHCHECK CMD python -c \"import urllib.request; urllib.request.urlopen('http://localhost:8000/health')\"",
            'CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]',
        ]
    )
    checks = audit_dockerfile_security(fixed_dockerfile)
    return {"all_passed": all(checks.values()), "checks": checks}


if __name__ == "__main__":
    sample_runs = [
        {"run_name": "logreg_c01", "params": {"C": 0.1}, "cv_auc": 0.8391},
        {"run_name": "logreg_c10", "params": {"C": 1.0}, "cv_auc": 0.8394},
        {"run_name": "lgbm_d4", "params": {"max_depth": 4}, "cv_auc": 0.8041},
    ]
    print("EX1:", run_sqlite_tracker_demo(sample_runs))
    bad_df = "FROM python:3.11\nCOPY . .\nRUN pip install -r requirements.txt\nCMD [\"python\", \"app.py\"]"
    print("EX2_bad:", audit_dockerfile_security(bad_df))
    print("EX3_fixed:", fix_dockerfile_and_ignore())
