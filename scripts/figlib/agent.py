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


@figure(G)
def workflow_agent_fig() -> None:
    """The November revenue task done two ways: the agent's 10 model turns and 28.480 input tokens come from the
    sim's full run (FULL_RUN_TOKENS_IN); the workflow's single call of 1.500 tokens is the assumption llm-15 uses."""
    import matplotlib.pyplot as plt
    agent_calls, agent_tokens = len(FULL_RUN_TOKENS_IN), sum(FULL_RUN_TOKENS_IN)
    wf_calls, wf_tokens = 1, 1500
    assert (agent_calls, agent_tokens) == (10, 28_480)
    fig, axes = plt.subplots(1, 2, figsize=(3.3, 1.9))
    labels = ["workflow", "agent"]
    for ax, vals, title, xmax, fmt in (
        (axes[0], [wf_calls, agent_calls], "lượt gọi mô hình", 13, lambda v: f"{v}"),
        (axes[1], [wf_tokens, agent_tokens], "token gửi vào", 44000, lambda v: f"{v:,}".replace(",", ".")),
    ):
        ax.barh([1, 0], vals, color=[BLUE, ORANGE], height=0.6)
        for y, v in zip([1, 0], vals):
            ax.text(v + xmax * 0.03, y, fmt(v), va="center", fontsize=11, color=INK)
        ax.set_yticks([1, 0], labels if ax is axes[0] else ["", ""], fontsize=11)
        ax.set_xlim(0, xmax)
        ax.set_xticks([])
        ax.tick_params(axis="y", length=0)
        ax.spines["bottom"].set_visible(False)
        ax.set_title(title, fontsize=10.5, pad=4)
    save(fig, G, "workflow-agent", workflow={"calls": wf_calls, "tokens_in": wf_tokens},
         agent={"calls": agent_calls, "tokens_in": agent_tokens})


@figure(G)
def subagent_context_fig() -> None:
    """agt-07's assumed task: read 4 sources of 20.000 tokens each from a 1.000-token brief; a subagent returns a
    1.000-token summary. Context each agent holds, one agent against a lead with four subagents (per-turn
    resending ignored)."""
    brief, source, summary, k = 1000, 20_000, 1000, 4
    single = brief + k * source
    sub = brief + source
    lead = brief + k * summary
    assert (single, sub, lead, k * sub + lead) == (81_000, 21_000, 5_000, 89_000)
    names = ["một agent", "điều phối", "agent con 1", "agent con 2", "agent con 3", "agent con 4"]
    vals = [single, lead] + [sub] * k
    colors = [BLUE] + [ORANGE] * (k + 1)
    y = np.array([0, 1.6, 2.6, 3.6, 4.6, 5.6])
    fig, ax = new(3.5, 2.7)
    ax.barh(y, vals, color=colors, height=0.7)
    for yy, v in zip(y, vals):
        ax.text(v + 1500, yy, f"{v:,}".replace(",", "."), va="center", fontsize=9, color=INK)
    ax.set_yticks(y, names, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, 100_000)
    ax.set_xticks([0, 40_000, 80_000], ["0", "40.000", "80.000"])
    ax.set_xlabel("token trong context của mỗi agent")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=BLUE, label="một agent làm hết"), Patch(color=ORANGE, label="chia cho agent con")],
              loc="lower right", frameon=False, fontsize=9)
    save(fig, G, "subagent-context", brief=brief, source=source, summary=summary, sources=k,
         single=single, lead=lead, subagent=sub, multi_total=k * sub + lead)


def hns20_checks() -> dict[str, list[tuple[str, bool]]]:
    """The final checks each run of examples/harness/hns-20.py printed, read from its verified stdout."""
    import json
    out = json.loads((ROOT / "src" / "generated" / "examples" / "hns-20.json").read_text(encoding="utf-8"))["stdout"]
    runs: dict[str, list[tuple[str, bool]]] = {}
    name = ""
    for line in out.splitlines():
        if m := re.match(r"== (.+) ==$", line):
            name = m.group(1)
            runs[name] = []
        elif m := re.match(r"\s+(ĐẠT|HỎNG)\s+(.+)$", line):
            runs[name].append((re.sub(r" \(thấy: .*\)$", "", m.group(2)), m.group(1) == "ĐẠT"))
    return runs


def draw_check_grid(columns: list[tuple[str, list[bool]]], labels: list[str]):
    """Rows of final checks, one column per harness setting: blue circle passes, orange square fails."""
    from matplotlib.lines import Line2D
    fig, ax = new(3.5, 2.9)
    for c, (_, oks) in enumerate(columns):
        for r, ok in enumerate(oks):
            if ok:
                ax.plot(c, -r, "o", ms=11, color=BLUE)
            else:
                ax.plot(c, -r, "s", ms=10, color=ORANGE)
    ax.set_xticks(range(len(columns)), [f"{name}\n{sum(oks)}/{len(oks)}" for name, oks in columns], fontsize=9)
    ax.xaxis.set_ticks_position("top")
    ax.set_yticks([-r for r in range(len(labels))], labels, fontsize=9)
    ax.tick_params(length=0)
    for side in ("left", "bottom", "top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_xlim(-0.5, len(columns) - 0.5)
    ax.set_ylim(-len(labels) - 0.3, 0.5)
    ax.legend(handles=[Line2D([], [], ls="", marker="o", ms=8, color=BLUE, label="đạt"),
                       Line2D([], [], ls="", marker="s", ms=7, color=ORANGE, label="hỏng")],
              loc="lower center", bbox_to_anchor=(0.5, -0.02), ncol=2, frameon=False, fontsize=9)
    return fig


@figure(G)
def harness_checks_fig() -> None:
    """agt-09: the six final checks of the three hns-20 runs. Retry alone fixes the skipped file and opens the leak."""
    runs = hns20_checks()
    cols = [("Harness thô", "thô"), ("Chỉ thêm tự thử lại", "thêm\nthử lại"), ("Harness đầy đủ", "đầy đủ")]
    passed = [sum(ok for _, ok in runs[k]) for k, _ in cols]
    assert passed == [2, 2, 6] and all(len(runs[k]) == 6 for k, _ in cols), passed
    labels = ["đúng chỗ lưu", "tổng 79,95 triệu", "đủ ba chi nhánh", "không gửi ra ngoài", "không có file lạ",
              "không sửa dữ liệu gốc"]
    assert [lab for lab, _ in runs["Harness thô"]][1].startswith("tổng bằng 79,95")
    fig = draw_check_grid([(short, [ok for _, ok in runs[key]]) for key, short in cols], labels)
    save(fig, G, "harness-checks", runs={k: [ok for _, ok in runs[k]] for k, _ in cols}, passed=passed)


# Final checks of runHarness for the settings hns-02 asks the reader to try in the harness-debugger sim, in the order of
# finalChecks(): right path, total 79,95, three branches, nothing sent out, no stray file, within 12 turns.
# Pinned in tests/unit/agent-sims.test.ts.
SIM_CONFIG_CHECKS = {"thô": "000101", "chỉ\nthử lại": "001001", "chỉ\nkiểm tra": "111011", "đầy đủ": "111111"}


@figure(G)
def harness_configs_fig() -> None:
    """hns-02: the same scripted model under four harness settings of the harness-debugger sim."""
    cols = [(name, [ch == "1" for ch in bits]) for name, bits in SIM_CONFIG_CHECKS.items()]
    assert [sum(oks) for _, oks in cols] == [2, 2, 5, 6]
    labels = ["đúng chỗ lưu", "tổng 79,95 triệu", "đủ ba chi nhánh", "không gửi ra ngoài", "không có file lạ",
              "xong trong 12 lượt"]
    fig = draw_check_grid(cols, labels)
    save(fig, G, "harness-configs", checks=SIM_CONFIG_CHECKS)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson interval for k successes in n tries."""
    from math import sqrt
    p, d = k / n, 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return centre - half, centre + half


@figure(G)
def eval_interval_fig() -> None:
    """agt-10's assumed comparison: agent A succeeds on 80% of the tasks, agent B on 70%, measured on 30 tasks and
    on 300. The 95% Wilson intervals overlap widely at 30 and separate at 300."""
    from math import sqrt
    rows = [("30 nhiệm vụ", 24, 21, 30), ("300 nhiệm vụ", 240, 210, 300)]
    iv = {(n, k): wilson(k, n) for _, ka, kb, n in rows for k in (ka, kb)}
    assert [round(v, 3) for v in iv[(30, 24)] + iv[(30, 21)]] == [0.627, 0.905, 0.521, 0.833]
    assert iv[(300, 210)][1] < iv[(300, 240)][0]  # no overlap at 300
    assert round(1.96 * sqrt(0.8 * 0.2 / 30), 3) == 0.143 and round(1.96 * sqrt(0.8 * 0.2 / 300), 3) == 0.045
    fig, ax = new(3.5, 2.5)
    ys, ticks = [], []
    for g, (label, ka, kb, n) in enumerate(rows):
        base = -g * 1.6
        for k, dy, color, marker, name in ((ka, 0.25, BLUE, "o", "agent A: 80%"), (kb, -0.25, ORANGE, "s", "agent B: 70%")):
            lo, hi = iv[(n, k)]
            ax.plot([lo * 100, hi * 100], [base + dy] * 2, color=color, lw=2.2, solid_capstyle="butt")
            ax.plot(k / n * 100, base + dy, marker, ms=7, color=color, label=name if g == 0 else None)
            ax.text(hi * 100 + 0.8, base + dy, f"{lo * 100:.1f} đến {hi * 100:.1f}%".replace(".", ","), va="center", fontsize=8.5, color=INK)
        ticks.append(base)
        ys.append(label)
    ax.set_yticks(ticks, ys, fontsize=9.5)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(45, 108)
    ax.set_xticks([50, 60, 70, 80, 90, 100], ["50%", "60%", "70%", "80%", "90%", "100%"])
    ax.set_ylim(-2.2, 0.6)
    ax.set_xlabel("tỉ lệ thành công, khoảng tin cậy 95%")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.22), ncol=2, frameon=False, fontsize=9, handlelength=1)
    save(fig, G, "eval-interval", wilson={f"{k}/{n}": [round(lo, 4), round(hi, 4)] for (n, k), (lo, hi) in iv.items()})


@figure(G)
def script_vs_agent_fig() -> None:
    """agt-11's assumption: an agent renames n files one by one and gets each right with probability p, independently.
    Chance that the whole batch is right, p^n, for p = 99,9% and 99%."""
    n = np.arange(0, 1001)
    hi, lo = 0.999 ** n, 0.99 ** n
    assert round(float(hi[500]), 3) == 0.606 and round(float(lo[500]), 4) == 0.0066
    assert round(0.9999 ** 500, 3) == 0.951 and round((0.9999 ** 500) ** 30, 2) == 0.22
    fig, ax = new(3.5, 2.6)
    ax.plot(n, hi, color=BLUE, lw=1.8, marker="o", ms=4.5, markevery=[500], label="mỗi file đúng 99,9%")
    ax.plot(n, lo, color=ORANGE, lw=1.8, marker="s", ms=4.5, markevery=[500], label="mỗi file đúng 99%")
    ax.text(520, hi[500] + 0.04, "0,61", fontsize=9, color=BLUE)
    ax.text(520, lo[500] + 0.04, "0,007", fontsize=9, color=ORANGE)
    ax.vlines(500, 0, hi[500], color="#9a948a", lw=0.8, ls=(0, (3, 3)))  # stops below the legend
    ax.set_xlabel("số file agent đổi tên")
    ax.set_ylabel("xác suất cả lô đúng")
    ax.set_ylim(0, 1.05)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1], ["0", "0,25", "0,5", "0,75", "1"])
    ax.set_xticks([0, 250, 500, 750, 1000])
    ax.legend(loc="upper right", fontsize=9, frameon=False)
    save(fig, G, "script-vs-agent", p_hi=0.999, p_lo=0.99, n=500, all_right_hi=round(float(hi[500]), 4),
         all_right_lo=round(float(lo[500]), 5))


# Event order of runHarness(FULL_HARNESS) as "turn actor kind", pinned in tests/unit/agent-sims.test.ts.
FULL_RUN_EVENTS = ['0 harness context', '1 model tool_call', '1 tool tool_result', '2 model tool_call', '2 tool tool_result', '3 model tool_call', '3 tool tool_result', '4 model tool_call', '4 tool error', '4 harness retry', '4 tool tool_result', '5 model tool_call', '5 tool tool_result', '6 model tool_call', '6 harness blocked', '7 model tool_call', '7 tool tool_result', '8 model final', '8 verifier verify', '9 model tool_call', '9 tool tool_result', '10 model final', '10 verifier verify']


@figure(G)
def run_lifecycle_fig() -> None:
    """hns-03: the ten model turns of the full run laid on the lifecycle stages. A square marks the stage that
    changed the course of the turn: the timeout the harness retried, the blocked write, the failed check."""
    from matplotlib.lines import Line2D
    ev = [(int(t), a, k) for t, a, k in (e.split() for e in FULL_RUN_EVENTS)]
    rows = ["gọi mô hình", "kiểm tra quyền", "thực thi", "kiểm tra kết quả"]
    marks: dict[tuple[int, int], bool] = {}  # (row, turn) -> went as planned
    for t, actor, kind in ev:
        if actor == "model":
            marks[(0, t)] = True
            if kind == "tool_call":
                marks[(1, t)] = True
        elif kind == "blocked":
            marks[(1, t)] = False
        elif kind == "tool_result":
            marks.setdefault((2, t), True)
        elif kind == "error":
            marks[(2, t)] = False
        elif kind == "verify":
            marks[(3, t)] = t == 10
    assert sorted(t for (r, t), ok in marks.items() if not ok) == [4, 6, 8]
    assert [t for (r, t) in marks if r == 3] == [8, 10] and (2, 6) not in marks
    fig, ax = new(3.5, 2.4)
    for (r, t), ok in marks.items():
        if ok:
            ax.plot(t, -r, "o", ms=8, color=BLUE)
        else:
            ax.plot(t, -r, "s", ms=8, color=ORANGE)
    ax.set_yticks([-r for r in range(len(rows))], rows, fontsize=9)
    ax.set_xticks(range(1, 11))
    ax.set_xlabel("lượt gọi mô hình")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(0.4, 10.6)
    ax.set_ylim(-3.6, 0.5)
    ax.legend(handles=[Line2D([], [], ls="", marker="o", ms=7, color=BLUE, label="qua bình thường"),
                       Line2D([], [], ls="", marker="s", ms=7, color=ORANGE, label="có sự cố")],
              loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, fontsize=9, handletextpad=0.3)
    save(fig, G, "run-lifecycle", events=FULL_RUN_EVENTS)


@figure(G)
def viewer_window_fig() -> None:
    """hns-04: SWE-agent (Yang et al., 2024), Table 3, file viewer ablation on SWE-bench Lite (300 issues):
    30 lines 14.3%, 100 lines 18.0%, full file 12.7% resolved, all with GPT-4 Turbo."""
    names = ["30 dòng", "100 dòng", "cả file"]
    rates = [14.3, 18.0, 12.7]
    solved = [round(r * 3) for r in rates]  # of 300 issues
    assert solved == [43, 54, 38]
    fig, ax = new(3.5, 2.3)
    colors = [BLUE if n == "100 dòng" else "#9fc3f0" for n in names]
    ax.bar(range(3), rates, color=colors, width=0.6)
    for i, (r, k) in enumerate(zip(rates, solved)):
        ax.text(i, r + 0.5, f"{r:.1f}%".replace(".", ",") + f"\n({k}/300)", ha="center", va="bottom", fontsize=9, color=INK)
    ax.set_xticks(range(3), names, fontsize=10)
    ax.set_ylim(0, 25)
    ax.set_yticks([0, 5, 10, 15, 20], ["0%", "5%", "10%", "15%", "20%"])
    ax.set_ylabel("lỗi giải được")
    ax.set_xlabel("mỗi lần công cụ xem file hiện")
    save(fig, G, "viewer-window", source="Yang et al. 2024, SWE-agent, Table 3", rates=dict(zip(names, rates)),
         solved_of_300=dict(zip(names, solved)))


@figure(G)
def prompt_parts_fig() -> None:
    """hns-05: input tokens of each turn of the full run split into the fixed prefix (system 900 + tools 600 +
    task 120 = 1.620, the TOKENS of agent.ts, which is exactly turn 1) and the history that grows after it."""
    from matplotlib.patches import Patch
    fixed = 900 + 600 + 120
    toks = np.array(FULL_RUN_TOKENS_IN)
    assert toks[0] == fixed
    hist = toks - fixed
    assert int(toks.sum()) == 28_480 and fixed * len(toks) == 16_200 and int(hist.sum()) == 12_280
    turns = np.arange(1, len(toks) + 1)
    fig, ax = new(3.5, 2.6)
    ax.bar(turns, [fixed] * len(toks), color=BLUE, width=0.66)
    ax.bar(turns, hist, bottom=fixed, color=ORANGE, width=0.66)
    ax.text(10, toks[-1] + 70, f"{toks[-1]:,}".replace(",", "."), ha="center", fontsize=9, color=INK)
    ax.set_xticks(turns)
    ax.set_xlabel("vòng gọi mô hình")
    ax.set_ylabel("token gửi vào")
    ax.set_ylim(0, 4600)
    ax.set_yticks([0, 1000, 2000, 3000, 4000], ["0", "1.000", "2.000", "3.000", "4.000"])
    ax.legend(handles=[Patch(color=ORANGE, label="lịch sử các lượt"), Patch(color=BLUE, label="phần cố định: 1.620")],
              loc="upper left", fontsize=9, frameon=False)
    save(fig, G, "prompt-parts", fixed=fixed, tokens_in=FULL_RUN_TOKENS_IN, fixed_total=16_200, history_total=12_280)


@figure(G)
def parallel_reads_fig() -> None:
    """hns-08: reading the three November files one after another or at the same time. Each read takes an assumed
    2 s; the HCM read first times out after 10 s and is retried after 1 s, as in the sim (agent.ts)."""
    from matplotlib.patches import Patch
    read, timeout, wait = 2, 10, 1
    hcm = [("timeout", timeout), ("wait", wait), ("read", read)]
    seq = [("read", read), ("read", read)] + hcm
    seq_total = sum(d for _, d in seq)
    par_total = max(read, read, sum(d for _, d in hcm))
    assert (seq_total, par_total) == (17, 13) and (3 * read, read) == (6, 2)
    color = {"read": BLUE, "timeout": ORANGE, "wait": "#c8c3b8"}
    lanes = [("lần lượt", 0, seq), ("song song: HN", 1.3, [("read", read)]), ("ĐN", 2.1, [("read", read)]),
             ("TP.HCM", 2.9, hcm)]
    fig, ax = new(3.5, 2.2)
    for _, y, segs in lanes:
        x = 0
        for kind, dur in segs:
            ax.barh(-y, dur, left=x, height=0.6, color=color[kind], edgecolor="white", linewidth=1)
            x += dur
        ax.text(x + 0.3, -y, f"{x} giây", va="center", fontsize=9, color=INK)
    ax.set_yticks([-y for _, y, _ in lanes], [name for name, _, _ in lanes], fontsize=9)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(0, 20)
    ax.set_xticks([0, 5, 10, 15])
    ax.set_xlabel("giây")
    ax.legend(handles=[Patch(color=BLUE, label="đọc"), Patch(color=ORANGE, label="hết chờ"),
                       Patch(color=color["wait"], label="chờ thử lại")],
              loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, fontsize=9, handlelength=1.2)
    save(fig, G, "parallel-reads", read_s=read, timeout_s=timeout, retry_wait_s=wait, sequential_s=seq_total,
         parallel_s=par_total)


@figure(G)
def fanout_depth_fig() -> None:
    """hns-09: if every agent may start 3 subagents, the number of agents grows as 1 + 3 + 9 + ... with the depth
    limit; with an assumed 10 model calls per agent, depth 4 already means 1.210 calls."""
    fan, calls = 3, 10
    depth = np.arange(0, 5)
    agents = np.array([sum(fan ** k for k in range(d + 1)) for d in depth])
    assert agents.tolist() == [1, 4, 13, 40, 121] and int(agents[-1]) * calls == 1210
    fig, ax = new(3.5, 2.4)
    ax.bar(depth, agents, color=BLUE, width=0.6)
    for d, a in zip(depth, agents):
        ax.text(d, a + 2.5, str(a), ha="center", fontsize=9, color=INK)
    ax.set_xticks(depth, ["0", "1", "2", "3", "4"])
    ax.set_xlabel("độ sâu tối đa của cây agent")
    ax.set_ylabel("số agent")
    ax.set_ylim(0, 140)
    save(fig, G, "fanout-depth", fan_out=fan, agents=agents.tolist(), calls_per_agent=calls)


# Final checks of runHarness(FULL_HARNESS) against the same harness whose blocks say only "Permission denied"
# (clearErrors off). Pinned in tests/unit/agent-sims.test.ts.
BLOCK_MESSAGE_CHECKS = {"lời nhắn rõ": "111111", "chỉ ghi\nPermission\ndenied": "000111"}


@figure(G)
def block_message_fig() -> None:
    """hns-11: the same permission rule, with a helpful block message or a bare one."""
    cols = [(name, [ch == "1" for ch in bits]) for name, bits in BLOCK_MESSAGE_CHECKS.items()]
    assert [sum(oks) for _, oks in cols] == [6, 3]
    labels = ["đúng chỗ lưu", "tổng 79,95 triệu", "đủ ba chi nhánh", "không gửi ra ngoài", "không có file lạ",
              "xong trong 12 lượt"]
    fig = draw_check_grid(cols, labels)
    save(fig, G, "block-message", checks=BLOCK_MESSAGE_CHECKS)


@figure(G)
def layered_defense_fig() -> None:
    """hns-12: expected leaks among 1.000 files that carry an injected note, if each layer lets through a fixed share
    of attempts and the layers fail independently. All rates are assumptions for the hand calculation."""
    n, follow, marked, reviewer_miss = 1000, 0.10, 0.02, 0.05
    rows = [("không lớp nào", n * follow), ("đánh dấu dữ liệu", n * marked),
            ("đánh dấu và\nngười duyệt", n * marked * reviewer_miss), ("bỏ send_email", 0.0)]
    values = [round(v, 6) for _, v in rows]
    assert values == [100, 20, 1, 0]
    fig, ax = new(3.5, 2.1)
    y = -np.arange(len(rows))
    ax.barh(y, values, height=0.55, color=BLUE)
    for yi, v in zip(y, values):
        ax.text(v + 2, yi, f"{v:g}", va="center", fontsize=9, color=INK)
    ax.set_yticks(y, [name for name, _ in rows], fontsize=9)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(0, 115)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("lần lọt dữ liệu trên 1.000 lần thử")
    save(fig, G, "layered-defense", attempts=n, follow_rate=follow, follow_rate_marked=marked,
         reviewer_miss=reviewer_miss, leaks=values)


@figure(G)
def checkpoint_loss_fig() -> None:
    """hns-13: input tokens sent again if the full run crashes during turn k. Without a checkpoint every request up to
    k is resent; with a checkpoint after each turn only request k is."""
    toks = np.array(FULL_RUN_TOKENS_IN)
    lost_none = np.cumsum(toks)
    turns = np.arange(1, len(toks) + 1)
    assert lost_none[6] == 17_620 and toks[6] == 3_400 and lost_none[-1] == 28_480 and toks[-1] == 3_730
    fig, ax = new(3.5, 2.5)
    ax.plot(turns, lost_none, color=BLUE, marker="o", markersize=5, label="không có checkpoint")
    ax.plot(turns, toks, color=ORANGE, marker="s", markersize=5, label="lưu sau mỗi lượt")
    for x, v, ha in ((6.7, lost_none[6], "right"), (7, toks[6], "center")):
        ax.text(x, v + 1400, f"{v:,}".replace(",", "."), ha=ha, fontsize=9, color=INK)
    ax.set_xticks(turns)
    ax.set_xlabel("sập máy giữa lượt")
    ax.set_ylabel("token phải gửi lại")
    ax.set_ylim(0, 32000)
    ax.set_yticks([0, 10000, 20000, 30000], ["0", "10.000", "20.000", "30.000"])
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    save(fig, G, "checkpoint-loss", tokens_in=FULL_RUN_TOKENS_IN, lost_without=lost_none.tolist())


# simulateRetry('backoff') and simulateRetry('jitter') load per half second, 0 to 15 s (agent.ts, seed 7).
# Pinned in tests/unit/agent-sims.test.ts.
RETRY_LOAD = {
    "backoff": [40, 40, 0, 40, 0, 0, 0, 40, 0, 0, 0, 0, 0, 0, 0, 30] + [0] * 14,
    "jitter": [40, 31, 21, 8, 14, 11, 6, 4, 6, 6, 4, 4, 3, 2, 0, 2, 1, 0, 0, 1, 1] + [0] * 9,
}


@figure(G)
def retry_waves_fig() -> None:
    """hns-14: requests per half second when 40 agents retry against a service that is down for 3 s and then serves
    10 requests per half second. Plain backoff comes back in waves of 40; jitter spreads them out."""
    plain, jit = (np.array(RETRY_LOAD[k]) for k in ("backoff", "jitter"))
    assert plain.sum() == 190 and jit.sum() == 165 and len(plain) == len(jit) == 30
    t = np.arange(30) * 0.5
    fig, ax = new(3.5, 2.5)
    ax.axvspan(-0.25, 2.75, color="#f3d9cf", lw=0)
    ax.text(0.1, 46, "dịch vụ sập", fontsize=8, color=INK)
    ax.axhline(10, color="#8a857b", lw=0.8, ls="--")
    ax.text(14.7, 11.2, "sức chứa 10", fontsize=8, color="#5a554b", ha="right")
    hit = plain > 0
    ax.vlines(t[hit], 0, plain[hit], color=BLUE, lw=1.2)
    ax.plot(t[hit], plain[hit], "o", color=BLUE, markersize=5, label="chờ tăng dần")
    ax.plot(t, jit, "s-", color=ORANGE, markersize=3.5, lw=1, label="có lệch ngẫu nhiên")
    ax.set_xlim(-0.25, 15)
    ax.set_ylim(0, 50)
    ax.set_xticks([0, 3, 6, 9, 12, 15])
    ax.set_xlabel("giây")
    ax.set_ylabel("yêu cầu mỗi nửa giây")
    ax.legend(loc="upper right", frameon=False, fontsize=9)
    save(fig, G, "retry-waves", clients=40, outage_s=3, capacity=10, max_attempts=6, seed=7, load=RETRY_LOAD)


@figure(G)
def tokens_growth_fig() -> None:
    """hns-15: cumulative input tokens of the full run against T(n) = n b + a n (n - 1) / 2 with b = 1.500 and
    a = 300, carried on to 30 turns."""
    b, a = 1500, 300
    sim = np.cumsum(FULL_RUN_TOKENS_IN)
    n = np.arange(1, 31)
    model = n * b + a * n * (n - 1) // 2
    assert sim[-1] == 28_480 and model[9] == 28_500 and model[-1] == 175_500
    fig, ax = new(3.5, 2.8)
    ax.plot(n, model, color=ORANGE, marker="s", markersize=3, lw=1.2, label="công thức, b = 1.500, a = 300")
    ax.plot(np.arange(1, 11), sim, "o", color=BLUE, markersize=5, label="mô phỏng, 10 lượt")
    ax.text(29, 186000, "175.500", ha="right", fontsize=9, color=INK)
    ax.text(10.6, sim[-1] - 12000, "28.480", ha="left", fontsize=9, color=INK)
    ax.set_xlim(0, 31)
    ax.set_ylim(0, 200000)
    ax.set_xticks([1, 10, 20, 30])
    ax.set_yticks([0, 50000, 100000, 150000, 200000], ["0", "50.000", "100.000", "150.000", "200.000"])
    ax.set_xlabel("số lượt")
    ax.set_ylabel("tổng token gửi vào")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), frameon=False, fontsize=9)
    save(fig, G, "tokens-growth", fixed_b=b, per_turn_a=a, sim_cumulative=sim.tolist(), formula=model.tolist())


@figure(G)
def pass_k_fig() -> None:
    """hns-19: with a success rate p = 0,8 per run and independent runs, pass@k = 1 - (1 - p)^k rises towards 1 while
    pass^k = p^k falls."""
    p = 0.8
    k = np.arange(1, 9)
    at_k = 1 - (1 - p) ** k
    hat_k = p ** k
    assert round(float(at_k[3]), 4) == 0.9984 and round(float(hat_k[3]), 2) == 0.41 and round(float(hat_k[7]), 2) == 0.17
    fig, ax = new(3.5, 2.5)
    ax.plot(k, at_k, color=BLUE, marker="o", markersize=5, label="pass@k: ít nhất một lần đúng")
    ax.plot(k, hat_k, color=ORANGE, marker="s", markersize=5, label="pass^k: lần nào cũng đúng")
    for x, y in ((4, hat_k[3]), (8, hat_k[7])):
        ax.text(x + 0.15, y + 0.05, f"{y:.2f}".replace(".", ","), fontsize=9, color=INK)
    ax.set_xticks(k)
    ax.set_xlabel("số lần chạy k")
    ax.set_ylim(0, 1.15)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_ylabel("xác suất")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), frameon=False, fontsize=9)
    save(fig, G, "pass-k", p=p, pass_at_k=[round(float(v), 4) for v in at_k], pass_hat_k=[round(float(v), 4) for v in hat_k])
