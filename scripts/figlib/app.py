"""Figures for the Xây ứng dụng với LLM course (llm-apps). Numbers come from the lessons' stated assumptions
or from the sims' own data, never from a model run."""

from __future__ import annotations

import numpy as np

from . import BLUE, BLUE_TINT, INK, MUTED, ORANGE, figure, new, save

GREY = "#c9c4ba"

G = "app"


@figure(G)
def resend_tokens_fig() -> None:
    """Input tokens of each turn when the whole history is sent again (app-01's assumption: system 500,
    question 100, answer 200)."""
    system, question, answer, turns = 500, 100, 200, 10
    n = np.arange(1, turns + 1)
    history = (question + answer) * (n - 1)
    fig, ax = new(3.5, 2.6)
    ax.bar(n, system, color=GREY, width=0.66, label="hướng dẫn hệ thống")
    ax.bar(n, history, bottom=system, color="#8db8ec", width=0.66, label="các lượt cũ gửi lại")
    ax.bar(n, question, bottom=system + history, color=BLUE, width=0.66, label="câu hỏi mới")
    totals = system + history + question
    for x in (1, turns):
        ax.text(x, totals[x - 1] + 60, f"{totals[x - 1]:,}".replace(",", "."), ha="center", fontsize=9, color=INK)
    ax.set_xticks([1, 4, 7, 10])
    ax.set_xlabel("lượt hội thoại")
    ax.set_ylabel("token đầu vào")
    ax.set_ylim(0, 3800)
    ax.set_yticks([0, 1000, 2000, 3000], ["0", "1.000", "2.000", "3.000"])
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    assert int(totals.sum()) == 19_500
    save(fig, G, "resend-tokens", system=system, question=question, answer=answer,
         per_turn=[int(t) for t in totals], total_in=int(totals.sum()), total_out=answer * turns)


@figure(G)
def budget_tokens_fig() -> None:
    """Input tokens per turn, whole history resent vs a fixed budget (app-06's table: instructions and tools
    1.500, student 100, rules 2.500, question 100, history capped at 1.500; assumed 400 tokens per old turn)."""
    fixed, per_turn, cap, turns = 1500 + 100 + 2500 + 100, 400, 1500, 20
    n = np.arange(1, turns + 1)
    full = fixed + per_turn * (n - 1)
    budget = fixed + np.minimum(cap, per_turn * (n - 1))
    fig, ax = new(3.5, 2.6)
    ax.plot(n, full, color=BLUE, marker="o", ms=3.5, label="gửi lại toàn bộ lịch sử")
    ax.plot(n, budget, color=ORANGE, marker="s", ms=3.5, label="có ngân sách")
    for arr, dy in ((full, 350), (budget, -900)):
        ax.text(turns, arr[-1] + dy, f"{arr[-1]:,}".replace(",", "."), ha="center", fontsize=9, color=INK)
    ax.set_xticks([1, 5, 10, 15, 20])
    ax.set_xlabel("lượt hội thoại")
    ax.set_ylabel("token đầu vào")
    ax.set_ylim(0, 14000)
    ax.set_yticks([0, 4000, 8000, 12000], ["0", "4.000", "8.000", "12.000"])
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    assert int(full[-1]) == 11_800 and int(budget[-1]) == 5_700
    assert int(full.sum()) == 160_000 and int(budget.sum()) == 110_400
    save(fig, G, "budget-tokens", fixed=fixed, per_turn=per_turn, cap=cap, full=[int(t) for t in full],
         budget=[int(t) for t in budget], full_total=int(full.sum()), budget_total=int(budget.sum()))


def rrf(rankings: list[list[str]], k: int = 60) -> dict[str, float]:
    """Reciprocal rank fusion (Cormack, Clarke and Büttcher 2009): sum of 1/(k + rank) over the lists that hold d."""
    score: dict[str, float] = {}
    for ranking in rankings:
        for r, d in enumerate(ranking, start=1):
            score[d] = score.get(d, 0.0) + 1.0 / (k + r)
    return score


@figure(G)
def rrf_merge_fig() -> None:
    """app-07's made-up question: keyword search ranks B, A, C (D has none of the words); vector search ranks
    A, D, C, B. Lines join each chunk across the two lists and the fused order."""
    keyword, vector = ["B", "A", "C"], ["A", "D", "C", "B"]
    score = rrf([keyword, vector])
    fused = sorted(score, key=lambda d: -score[d])
    assert fused == ["A", "B", "C", "D"]
    assert [round(score[d], 4) for d in fused] == [0.0325, 0.032, 0.0317, 0.0161]
    cols = [("từ khóa", keyword), ("vector", vector), ("sau khi gộp", fused)]
    fig, ax = new(3.5, 2.6)
    ax.set_xlim(-0.55, 2.75)
    ax.set_ylim(4.5, -0.1)
    ax.axis("off")
    pos = {}
    for x, (title, ranking) in enumerate(cols):
        ax.text(x, 0.15, title, ha="center", va="center", fontsize=9, color=MUTED)
        for r, d in enumerate(ranking, start=1):
            pos[(x, d)] = r
            hi = d == "A"
            ax.text(x, r, d, ha="center", va="center", fontsize=10, color=INK, zorder=3,
                    bbox=dict(boxstyle="round,pad=0.35", fc=BLUE_TINT if hi else "white", ec=BLUE if hi else MUTED, lw=1))
            if x == 2:
                ax.text(x + 0.3, r, f"{score[d]:.4f}".replace(".", ","), ha="left", va="center", fontsize=8.5, color=INK)
    for d in "ABCD":
        for x in (0, 1):
            if (x, d) in pos and (x + 1, d) in pos:
                ax.plot([x + 0.17, x + 0.83], [pos[(x, d)], pos[(x + 1, d)]], color=BLUE if d == "A" else "#c9c4ba",
                        lw=1.6 if d == "A" else 1.1, zorder=1)
    save(fig, G, "rrf-merge", k=60, keyword=keyword, vector=vector, fused=fused,
         score={d: round(score[d], 6) for d in fused})
