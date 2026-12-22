"""Figures for the agent and harness courses. Data comes from src/sims/math/agent.ts, the running example."""

from __future__ import annotations

import re
from collections import defaultdict

import numpy as np

from . import BLUE, INK, ORANGE, ROOT, figure, new, save

G = "harness"


def sales_files() -> dict[str, list[tuple[str, int, int]]]:
    """SALES_FILES of agent.ts: path -> rows (branch, qty, price)."""
    src = (ROOT / "src" / "sims" / "math" / "agent.ts").read_text(encoding="utf-8")
    block = re.search(r"export const SALES_FILES[^=]*= \{(.*?)\n\};", src, re.S).group(1)
    files: dict[str, list[tuple[str, int, int]]] = {}
    for path, body in re.findall(r"'(data/[^']+)': \[(.*?)\]", block, re.S):
        rows = re.findall(r"row\('[^']+', '([^']+)', '[^']+', (\d+), ([\d_]+)\)", body)
        files[path] = [(b, int(q), int(p.replace("_", ""))) for b, q, p in rows]
    return files


def million(vnd: float) -> str:
    """79950000 -> 79,95 (formatMillion without the unit)."""
    m = round(vnd / 1_000_000, 2)
    return f"{m:g}".replace(".", ",")


@figure(G)
def verify_claim_fig() -> None:
    """hns-18: the report the model wrote at turn 8 against the totals the verifier recomputes."""
    files = sales_files()
    report: dict[str, int] = defaultdict(int)  # the model read all four files, October included
    truth: dict[str, int] = defaultdict(int)  # the verifier keeps the November files only
    for path, rows in files.items():
        for branch, qty, price in rows:
            report[branch] += qty * price
            if "2026-11" in path:
                truth[branch] += qty * price
    branches = list(truth)
    total_report, total_truth = sum(report.values()), sum(truth.values())
    # The same numbers as the harness-debugger sim shows (turn 8 of the full harness).
    assert (million(total_report), million(total_truth)) == ("110,95", "79,95"), (total_report, total_truth)

    fig, ax = new(4.6, 3.1)
    y = np.arange(len(branches))[::-1]
    h = 0.36
    ax.barh(y + h / 2, [report[b] / 1e6 for b in branches], height=h, color=ORANGE, label="Báo cáo của mô hình")
    ax.barh(y - h / 2, [truth[b] / 1e6 for b in branches], height=h, color=BLUE, label="Bộ kiểm tra tính lại (tháng 11)")
    for yi, b in zip(y, branches):
        ax.text(report[b] / 1e6 + 0.8, yi + h / 2, million(report[b]), va="center", fontsize=10.5,
                color=INK, fontweight="bold" if report[b] != truth[b] else "normal")
        ax.text(truth[b] / 1e6 + 0.8, yi - h / 2, million(truth[b]), va="center", fontsize=10.5, color=INK)
    ax.set_yticks(y, branches, fontsize=11.5)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 72)
    ax.set_xlabel("Doanh thu, triệu đồng")
    ax.spines["left"].set_visible(False)
    ax.legend(loc="center right", fontsize=10, handlelength=1.2)  # the empty space beside Đà Nẵng
    ax.set_title(f"Tổng: báo cáo {million(total_report)}, tính lại {million(total_truth)}", loc="left", fontsize=12)
    save(fig, G, "verify-claim", report={b: report[b] for b in branches}, truth={b: truth[b] for b in branches},
         total_report=total_report, total_truth=total_truth)


# Input tokens of each model turn in runHarness(FULL_HARNESS), the run the agent-loop and harness-debugger sims show.
# Pinned in tests/unit/agent-sims.test.ts, so a change to the sim fails the test before this copy goes stale.
FULL_RUN_TOKENS_IN = [1620, 1760, 2140, 2520, 2900, 3280, 3400, 3490, 3640, 3730]
# Turns where the scripted model goes wrong: 5 reads the October file, 6 writes to the wrong path, 8 claims done early.
FULL_RUN_WRONG_TURNS = (5, 6, 8)


@figure(G)
def turn_tokens_fig() -> None:
    """Input tokens per model turn of the running example: each turn resends the whole history."""
    from matplotlib.patches import Patch
    toks = np.array(FULL_RUN_TOKENS_IN)
    assert int(toks.sum()) == 28_480 and toks[3] == toks[2] + 60 + 320
    turns = np.arange(1, len(toks) + 1)
    colors = [ORANGE if t in FULL_RUN_WRONG_TURNS else BLUE for t in turns]
    fig, ax = new(3.5, 2.6)
    ax.bar(turns, toks, color=colors, width=0.66)
    for t in (1, 10):
        ax.text(t, toks[t - 1] + 70, f"{toks[t - 1]:,}".replace(",", "."), ha="center", fontsize=9, color=INK)
    ax.set_xticks(turns)
    ax.set_xlabel("vòng gọi mô hình")
    ax.set_ylabel("token gửi vào")
    ax.set_ylim(0, 4600)
    ax.set_yticks([0, 1000, 2000, 3000, 4000], ["0", "1.000", "2.000", "3.000", "4.000"])
    ax.legend(handles=[Patch(color=BLUE, label="vòng bình thường"), Patch(color=ORANGE, label="vòng mô hình làm sai")],
              loc="upper left", frameon=False, fontsize=9)
    save(fig, G, "turn-tokens", tokens_in=FULL_RUN_TOKENS_IN, total=int(toks.sum()), wrong_turns=list(FULL_RUN_WRONG_TURNS))
