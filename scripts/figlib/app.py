"""Figures for the Xây ứng dụng với LLM course (llm-apps). Numbers come from the lessons' stated assumptions
or from the sims' own data, never from a model run."""

from __future__ import annotations

import numpy as np

from . import BLUE, INK, MUTED, ORANGE, figure, new, save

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
