"""Figures for the Xây ứng dụng với LLM course (llm-apps). Numbers come from the lessons' stated assumptions
or from the sims' own data, never from a model run."""

from __future__ import annotations

import math
import re
import unicodedata

import numpy as np

from . import BLUE, BLUE_TINT, GREEN, INK, MUTED, ORANGE, ROOT, figure, new, save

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


def rag_data() -> tuple[list[str], list[str], set[str]]:
    """RAG_DOCS (as "title. text", like the sim), their titles and RAG_STOPWORDS from llmData.ts."""
    src = (ROOT / "src" / "sims" / "data" / "llmData.ts").read_text(encoding="utf-8")
    block = src[src.index("export const RAG_DOCS"):src.index("export const RAG_QUERIES")]
    pairs = re.findall(r"title: '([^']*)',\s*text: '([^']*)'", block)
    stop = src[src.index("export const RAG_STOPWORDS"):]
    stop = stop[:stop.index("]);")]
    return [f"{t}. {x}" for t, x in pairs], [t for t, _ in pairs], set(re.findall(r"'([^']+)'", stop))


def syllables(text: str) -> list[str]:
    """Mirror of syllables() in src/sims/math/llm.ts."""
    text = unicodedata.normalize("NFC", text).lower()
    return [t for t in re.sub(r"[^\w\s]|_", " ", text).split() if t]


def tfidf_rank(docs: list[str], query: str, stopwords: set[str]) -> list[tuple[int, float, list[str]]]:
    """Mirror of tfidfRank() in src/sims/math/llm.ts: cosine of TF-IDF vectors, idf = ln(N / df) + 1."""
    toks = [[t for t in syllables(d) if t not in stopwords] for d in docs]
    n, df = len(docs), {}
    for ts in toks:
        for t in set(ts):
            df[t] = df.get(t, 0) + 1

    def vec(ts: list[str]) -> dict[str, float]:
        tf: dict[str, int] = {}
        for t in ts:
            tf[t] = tf.get(t, 0) + 1
        return {t: c * (math.log(n / df[t]) + 1) for t, c in tf.items() if t in df}

    q = vec([t for t in syllables(query) if t not in stopwords])
    qn = math.sqrt(sum(x * x for x in q.values()))
    out = []
    for i, ts in enumerate(toks):
        d = vec(ts)
        dot = sum(w * d[t] for t, w in q.items() if t in d)
        dn = math.sqrt(sum(x * x for x in d.values()))
        out.append((i, dot / (qn * dn) if qn and dn else 0.0, [t for t in q if t in d]))
    return sorted(out, key=lambda r: (-r[1], r[0]))


@figure(G)
def rag_scores_fig() -> None:
    """Scores of the six handbook sections for the rag-pipeline sim's first question; top-k = 2 go to the prompt."""
    docs, titles, stop = rag_data()
    ranked = tfidf_rank(docs, "Điểm dưới bao nhiêu thì phải thi lại?", stop)
    scores = {titles[i]: sc for i, sc, _ in ranked}
    assert [titles[i] for i, _, _ in ranked[:2]] == ["Thi lại", "Học bổng khuyến khích"]
    assert round(ranked[0][1], 4) == 0.7559 and round(ranked[1][1], 4) == 0.1818
    fig, ax = new(3.3, 2.6)
    names = [titles[i] for i, _, _ in ranked][::-1]
    vals = [scores[t] for t in names]
    colors = [BLUE if t in ("Thi lại", "Học bổng khuyến khích") else "#c9c4ba" for t in names]
    ax.barh(range(len(names)), vals, color=colors, height=0.62)
    for y, v in enumerate(vals):
        ax.text(v + 0.015, y, f"{v:.2f}".replace(".", ","), va="center", fontsize=10, color=INK)
    short = {"Học bổng khuyến khích": "Học bổng"}
    ax.set_yticks(range(len(names)), [short.get(t, t) for t in names], fontsize=10)
    ax.set_xlim(0, 0.85)
    ax.set_xticks([0, 0.25, 0.5, 0.75], ["0", "0,25", "0,5", "0,75"])
    ax.set_xlabel("điểm khớp từ khóa")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=BLUE, label="vào prompt, top-k = 2"), Patch(color="#c9c4ba", label="bị bỏ")],
              loc="lower right", frameon=False, fontsize=9)
    save(fig, G, "rag-scores", query="Điểm dưới bao nhiêu thì phải thi lại?", top_k=2,
         scores={t: round(v, 4) for t, v in scores.items()}, matched={titles[i]: m for i, _, m in ranked})


@figure(G)
def mcp_links_fig() -> None:
    """app-09's count: 5 AI apps and 8 services need 5 x 8 = 40 pairwise connectors, or 5 + 8 = 13 parts that
    each speak one shared protocol (the middle band is the protocol, not a broker)."""
    import matplotlib.pyplot as plt
    apps, services = 5, 8
    ya = np.linspace(0.9, 0.1, apps)
    ys = np.linspace(0.95, 0.05, services)
    fig, axes = plt.subplots(1, 2, figsize=(3.6, 2.3))
    links = []
    for ax, title in zip(axes, ("nối từng cặp", "giao thức chung")):
        ax.set_xlim(-0.12, 1.12)
        ax.set_ylim(-0.02, 1.08)
        ax.axis("off")
        ax.set_title(title, fontsize=9, color=MUTED, pad=2)
    n = 0
    for a in ya:
        for b in ys:
            axes[0].plot([0, 1], [a, b], color="#c9c4ba", lw=0.7, zorder=1)
            n += 1
    links.append(n)
    axes[1].axvspan(0.42, 0.58, ymin=0.02, ymax=0.98, color=BLUE_TINT, zorder=0)
    axes[1].text(0.5, 0.5, "MCP", rotation=90, ha="center", va="center", fontsize=9, color=BLUE)
    n = 0
    for a in ya:
        axes[1].plot([0, 0.42], [a, a], color="#c9c4ba", lw=0.9, zorder=1)
        n += 1
    for b in ys:
        axes[1].plot([0.58, 1], [b, b], color="#c9c4ba", lw=0.9, zorder=1)
        n += 1
    links.append(n)
    assert links == [apps * services, apps + services] == [40, 13]
    for ax, count in zip(axes, links):
        ax.scatter(np.zeros(apps), ya, s=30, color=BLUE, zorder=3, label="ứng dụng AI")
        ax.scatter(np.ones(services), ys, s=26, marker="s", color=ORANGE, zorder=3, label="dịch vụ")
        ax.text(0.5, -0.02, f"{count} phần", ha="center", va="top", fontsize=10, color=INK, transform=ax.transData)
    axes[0].legend(loc="upper center", bbox_to_anchor=(1.05, -0.12), ncol=2, frameon=False, fontsize=9)
    save(fig, G, "mcp-links", apps=apps, services=services, pairwise=links[0], shared=links[1])


@figure(G)
def cache_cost_fig() -> None:
    """app-10's numbers: a 20.000-token prefix, assumed 3 USD per million input tokens, 5-minute cache writes at
    1,25x and reads at 0,1x (Anthropic's pricing page, standard multipliers). Cumulative cost of the prefix over
    100 questions: no cache, cache hits (questions under 5 minutes apart), and a cache that expires before each
    question (10 minutes apart), so every call writes."""
    prefix, price, n = 20_000, 3.0, 100
    base = prefix * price / 1e6
    q = np.arange(1, n + 1)
    none = base * q
    hits = base * 1.25 + base * 0.1 * (q - 1)
    expired = base * 1.25 * q
    assert round(none[-1], 3) == 6.0 and round(hits[-1], 3) == 0.669 and round(expired[-1], 3) == 7.5
    fig, ax = new(3.5, 2.6)
    ax.plot(q, expired, color=GREEN, marker="^", ms=4, markevery=list(range(9, n, 10)), label="cache hết hạn mỗi lần")
    ax.plot(q, none, color=BLUE, marker="o", ms=3.5, markevery=list(range(9, n, 10)), label="không cache")
    ax.plot(q, hits, color=ORANGE, marker="s", ms=3.5, markevery=list(range(9, n, 10)), label="cache trúng")
    for arr, dy in ((expired, 0.25), (none, -0.75), (hits, 0.25)):
        ax.text(n, arr[-1] + dy, f"{arr[-1]:.2f}".replace(".", ","), ha="center", fontsize=9, color=INK)
    ax.set_xticks([1, 25, 50, 75, 100])
    ax.set_xlabel("số câu hỏi")
    ax.set_ylabel("USD cộng dồn")
    ax.set_ylim(0, 8.6)
    ax.set_yticks([0, 2, 4, 6, 8])
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    save(fig, G, "cache-cost", prefix=prefix, price=price, write=1.25, read=0.1,
         totals={"none": round(float(none[-1]), 4), "hits": round(float(hits[-1]), 4), "expired": round(float(expired[-1]), 4)})


@figure(G)
def monthly_bill_fig() -> None:
    """app-11's assumed prices (3 USD per million input tokens, 15 per million output), 2.000 questions a day for
    30 days: the monthly bill split into input and output for the lesson's question (3.000 in, 300 out) and for
    two levers, fewer document tokens (2.000 in) and shorter answers (150 out)."""
    days, per_day, p_in, p_out = 30, 2000, 3.0, 15.0
    cases = [("hiện tại", 3000, 300), ("2.000\ntoken vào", 2000, 300), ("150\ntoken ra", 3000, 150), ("cả hai", 2000, 150)]
    n = days * per_day
    inp = np.array([n * t_in * p_in / 1e6 for _, t_in, _ in cases])
    out = np.array([n * t_out * p_out / 1e6 for _, _, t_out in cases])
    assert [round(float(x)) for x in inp + out] == [810, 630, 675, 495]
    fig, ax = new(3.5, 2.6)
    x = np.arange(len(cases))
    ax.bar(x, inp, color=BLUE, width=0.6, label="token vào")
    ax.bar(x, out, bottom=inp, color=ORANGE, width=0.6, label="token ra")
    for i, total in enumerate(inp + out):
        ax.text(i, total + 18, f"{total:.0f}", ha="center", fontsize=9, color=INK)
    ax.set_xticks(x, [c[0] for c in cases], fontsize=8.5)
    ax.set_ylabel("USD mỗi tháng")
    ax.set_ylim(0, 1000)
    ax.set_yticks([0, 250, 500, 750])
    ax.legend(loc="upper right", frameon=False, fontsize=9)
    save(fig, G, "monthly-bill", days=days, per_day=per_day, price_in=p_in, price_out=p_out,
         cases={c[0].replace("\n", " "): {"in": round(float(a), 2), "out": round(float(b), 2)} for c, a, b in zip(cases, inp, out)})


@figure(G)
def routing_cost_fig() -> None:
    """app-12's assumed prices: a request costs 0,006 USD on the large model and 0,0005 on the small one; 10.000
    requests a day. Daily cost against the share s handled by the small model, for a perfect classifier
    (s small + (1 - s) large) and for a cascade (everything tries the small model first, (1 - s) go up)."""
    n, large, small = 10_000, 0.006, 0.0005
    s = np.linspace(0, 1, 101)
    router = n * (s * small + (1 - s) * large)
    cascade = n * (small + (1 - s) * large)
    pick = {70: (21.5, 23.0)}  # only the lesson's worked point; the self-checks (40% and 80%) stay unmarked
    for pct, (r, c) in {**pick, 40: (38.0, 41.0), 80: (16.0, 17.0)}.items():
        assert round(float(router[pct]), 3) == r and round(float(cascade[pct]), 3) == c
    fig, ax = new(3.5, 2.6)
    ax.plot(s * 100, cascade, color=ORANGE, lw=1.8, marker="s", ms=5, markevery=list(pick), label="bậc thang")
    ax.plot(s * 100, router, color=BLUE, lw=1.8, marker="o", ms=5, markevery=list(pick), label="bộ phân loại hoàn hảo")
    for pct, (r, c) in pick.items():
        ax.text(pct - 2, r - 6, f"{r:g}".replace(".", ","), ha="right", fontsize=9, color=BLUE)
        ax.text(pct + 2, c + 1.5, f"{c:g}".replace(".", ","), ha="left", fontsize=9, color=ORANGE)
    ax.set_xlabel("% yêu cầu xong ở mô hình nhỏ")
    ax.set_ylabel("USD mỗi ngày")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 70)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.legend(loc="upper right", frameon=False, fontsize=9)
    save(fig, G, "routing-cost", requests=n, large=large, small=small,
         points={str(k): {"router": v[0], "cascade": v[1]} for k, v in pick.items()})


@figure(G)
def eval_grid_fig() -> None:
    """app-13's comparison: old prompt 42/50, new prompt 44/50, the new one fixes 5 and breaks 3. One square per
    test question, coloured by what happened to it."""
    from math import comb

    from matplotlib.patches import Patch
    total, old_right, fixed, broken = 50, 42, 5, 3
    both_right = old_right - broken
    both_wrong = total - both_right - fixed - broken
    assert (both_right, both_right + fixed, both_wrong) == (39, 44, 3)
    # sign test on the 8 changed questions: chance of at least 5 going one way if the prompts were equal
    tail = sum(comb(8, k) for k in range(5, 9))
    assert tail == 93
    kinds = [("cùng đúng", both_right, "#d9d4ca"), ("bản mới sửa được", fixed, BLUE),
             ("bản mới làm hỏng", broken, ORANGE), ("cùng sai", both_wrong, "#5f5a52")]
    fig, ax = new(3.5, 2.35)
    i = 0
    for _, count, color in kinds:
        for _ in range(count):
            r, c = divmod(i, 10)
            ax.add_patch(rounded_square((c, -r), color))
            i += 1
    ax.set_xlim(-0.2, 10.1)
    ax.set_ylim(-4.25, 1.1)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.legend(handles=[Patch(color=col, label=f"{name}: {n}") for name, n, col in kinds], loc="upper center",
              bbox_to_anchor=(0.5, 0.02), ncol=2, frameon=False, fontsize=9)
    save(fig, G, "eval-grid", total=total, old=old_right, new=both_right + fixed, fixed=fixed, broken=broken,
         both_wrong=both_wrong, sign_test_tail=f"{tail}/256")


def rounded_square(xy: tuple[float, float], color: str):
    from matplotlib.patches import FancyBboxPatch
    return FancyBboxPatch(xy, 0.82, 0.82, boxstyle="round,pad=0,rounding_size=0.12", fc=color, ec="none")


@figure(G)
def injection_odds_fig() -> None:
    """app-14's assumption: each injected email fools the model with probability p, independently. Chance that
    at least one of n emails succeeds, 1 - (1 - p)^n, for p = 1% and p = 0,1%."""
    n = np.arange(0, 1001)
    hi, lo = 1 - (1 - 0.01) ** n, 1 - (1 - 0.001) ** n
    assert round(float(hi[200]), 3) == 0.866 and round(float(lo[200]), 3) == 0.181 and round(float(lo[1000]), 3) == 0.632
    fig, ax = new(3.5, 2.6)
    ax.plot(n, hi, color=BLUE, lw=1.8, marker="o", ms=4.5, markevery=[200], label="mỗi lần lọt 1%")
    ax.plot(n, lo, color=ORANGE, lw=1.8, marker="s", ms=4.5, markevery=[200], label="mỗi lần lọt 0,1%")
    ax.text(215, hi[200] - 0.1, "0,87", fontsize=9, color=BLUE)
    ax.text(215, lo[200] - 0.1, "0,18", fontsize=9, color=ORANGE)
    ax.axvline(200, color=MUTED, lw=0.8, ls=(0, (3, 3)))
    ax.set_xlabel("số email chứa chỉ dẫn cài sẵn")
    ax.set_ylabel("xác suất đã bị lọt")
    ax.set_xlim(0, 1000)
    ax.set_ylim(0, 1.05)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1], ["0", "0,25", "0,5", "0,75", "1"])
    ax.set_xticks([0, 200, 400, 600, 800, 1000], ["0", "200", "400", "600", "800", "1.000"])
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    save(fig, G, "injection-odds", p=[0.01, 0.001], at200=[round(float(hi[200]), 4), round(float(lo[200]), 4)])


@figure(G)
def chain_success_fig() -> None:
    """app-15's illustration: if every step of a chain is right with probability q, independently and with no
    check or retry, the whole chain is right with probability q^n. The 10 steps marked are the model turns of
    the harness sim's full run (runHarness(FULL_HARNESS), pinned in agent-sims.test.ts)."""
    n = np.arange(1, 21)
    a, b = 0.99 ** n, 0.95 ** n
    assert round(float(a[9]), 3) == 0.904 and round(float(b[9]), 3) == 0.599 and round(float(b[4]), 3) == 0.774
    fig, ax = new(3.5, 2.6)
    ax.plot(n, a, color=BLUE, lw=1.8, marker="o", ms=3.5, label="mỗi bước đúng 99%")
    ax.plot(n, b, color=ORANGE, lw=1.8, marker="s", ms=3.5, label="mỗi bước đúng 95%")
    ax.axvline(10, color=MUTED, lw=0.8, ls=(0, (3, 3)))
    ax.text(10.4, a[9] + 0.03, "0,90", fontsize=9, color=BLUE)
    ax.text(9.6, b[9] - 0.1, "0,60", ha="right", fontsize=9, color=ORANGE)
    ax.set_xlabel("số bước nối tiếp")
    ax.set_ylabel("xác suất cả chuỗi đúng")
    ax.set_xlim(0.5, 20.5)
    ax.set_ylim(0, 1.05)
    ax.set_xticks([1, 5, 10, 15, 20])
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1], ["0", "0,25", "0,5", "0,75", "1"])
    ax.legend(loc="lower left", frameon=False, fontsize=9)
    save(fig, G, "chain-success", q=[0.99, 0.95], at10=[round(float(a[9]), 4), round(float(b[9]), 4)])
