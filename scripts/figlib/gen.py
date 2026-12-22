"""Figures for the GenAI and LLM code track (gen-01 to gen-06). Numbers come from each lesson's example."""

from __future__ import annotations

from matplotlib.patches import Rectangle

from . import BLUE_TINT, INK, MUTED, ORANGE_TINT, example, figure, new, save
from .nlp import assert_recorded

G = "gen"


# ---------------------------------------------------------------- gen-01


@figure(G)
def gen01_checks_fig() -> None:
    """Ten hand-written model outputs checked by json.loads on the raw text, after extracting the block, and by Pydantic."""
    ns = example("genai-llm", "gen-01")
    cases = ns["RAW_CASES"]
    rows = []
    for label, raw in cases:
        raw_ok, block_ok, verdict = ns["check_output"](raw)
        assert_recorded("gen-01", f"{label:16}{'đạt' if raw_ok else 'lỗi':6}{'đạt' if block_ok else 'lỗi':6}{verdict}")
        rows.append((label, raw_ok, block_ok, verdict))
    n = len(rows)
    fig, ax = new(4.7, 3.75)
    ax.set_position([0, 0, 1, 1])
    x0, widths = 1.55, [0.95, 0.95, 1.55]
    top = n + 1.25
    ax.set_xlim(0, x0 + sum(widths) + 0.05)
    ax.set_ylim(-0.1, top + 0.2)
    heads = ["json.loads\nchuỗi thô", "json.loads\nsau khi tách", "Pydantic"]
    xs = [x0, x0 + widths[0], x0 + widths[0] + widths[1]]
    for x, w, h in zip(xs, widths, heads):
        ax.text(x + w / 2, n + 0.55, h, ha="center", va="center", fontsize=8.6, color=INK, weight="bold",
                linespacing=1.1)
    for r, (label, raw_ok, block_ok, verdict) in enumerate(rows):
        y = n - 1 - r
        ax.text(x0 - 0.08, y + 0.5, label, ha="right", va="center", fontsize=8.8, color=INK)
        cells = [("đạt" if raw_ok else "lỗi", raw_ok), ("đạt" if block_ok else "lỗi", block_ok),
                 (verdict, verdict == "đạt")]
        for (txt, ok), x, w in zip(cells, xs, widths):
            ax.add_patch(Rectangle((x + 0.03, y + 0.06), w - 0.06, 0.88, facecolor=BLUE_TINT if ok else ORANGE_TINT,
                                   edgecolor="white", lw=0))
            ax.text(x + w / 2, y + 0.5, txt, ha="center", va="center", fontsize=8.2 if len(txt) > 12 else 8.8,
                    color=INK if ok else "#8a3a12")
    ax.axis("off")
    save(fig, G, "gen-output-checks", source="examples/genai-llm/gen-01.py RAW_CASES, check_output",
         rows=[[lab, bool(a), bool(b), v] for lab, a, b, v in rows])


# ---------------------------------------------------------------- gen-02


@figure(G)
def gen02_chunks_fig() -> None:
    """Where three chunkings cut the delivery document, which chunk is retrieved, and where the answer lies."""
    from . import BLUE, ORANGE

    ns = example("genai-llm", "gen-02")
    docs = ns["get_knowledge_documents"]()
    doc = docs[1]
    text = ns["clean"](doc["text"])
    question, doc_id, sent_idx = ns["QUESTIONS"][3]
    assert doc_id == doc["doc_id"]
    sents = ns["split_sentences"](doc["text"])
    answer = sents[sent_idx]
    a0 = text.index(answer)
    a1 = a0 + len(answer)
    rows = []
    for label, strategy in (("cả tài liệu", "cả tài liệu"), ("150 ký tự", "150 ký tự"), ("từng câu kèm tên", "câu kèm tên")):
        r = ns["evaluate_strategy"](docs, strategy)
        top = r["tops"][3]
        if strategy == "câu kèm tên":
            spans = [(text.index(s), text.index(s) + len(s)) for s in sents]
            body = top.split(". ", 1)[1]
        else:
            spans = []
            pos = 0
            for c in ns["chunk_document"](doc, strategy):
                spans.append((pos, pos + len(c)))
                pos += len(c) + (1 if strategy == "từng câu" else 0)
            body = top
        b0 = text.index(body)
        rows.append((label, spans, (b0, b0 + len(body)), r["hits"][3]))
    assert_recorded("gen-02", f"150 ký tự: «{rows[1][2] and text[rows[1][2][0]:rows[1][2][1]]}»")
    n = len(text)
    fig, ax = new(4.8, 2.15)
    ys = [2.2, 1.3, 0.4]
    for (label, spans, (t0, t1), hit), y in zip(rows, ys):
        for k, (s0, s1) in enumerate(spans):
            chosen = (s0, s1) == (t0, t1) or (s0 <= t0 and t1 <= s1)
            ax.add_patch(Rectangle((s0, y - 0.28), s1 - s0, 0.56, facecolor=BLUE if chosen else BLUE_TINT,
                                   edgecolor="white", lw=1.6))
        ax.text(-6, y, label, ha="right", va="center", fontsize=8.8, color=INK)
        ax.text(n + 6, y, "trọn câu" if hit else "mất phần đầu", ha="left", va="center", fontsize=8.4,
                color=INK if hit else "#8a3a12")
    ax.plot([a0, a0, a1, a1], [2.72, 2.82, 2.82, 2.72], color=ORANGE, lw=1.6, solid_capstyle="butt")
    ax.text((a0 + a1) / 2, 2.92, "câu trả lời", ha="center", va="bottom", fontsize=8.6, color=ORANGE)
    for x in (a0, a1):
        ax.axvline(x, color=ORANGE, lw=0.8, ls=":", ymin=0.02, ymax=0.86)
    ax.set_xlim(-2, n + 2)
    ax.set_ylim(0, 3.3)
    ax.set_yticks([])
    ax.set_xticks([0, 100, 200, n], ["0", "100", "200", str(n)])
    ax.tick_params(axis="x", labelsize=8)
    ax.set_xlabel("vị trí ký tự trong tài liệu Giao hàng", fontsize=8.8)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout(pad=0.3)
    save(fig, G, "gen-chunk-cuts", source="examples/genai-llm/gen-02.py chunk_document, evaluate_strategy",
         question=question, answer_span=[a0, a1], doc_len=n,
         rows=[[lab, [list(s) for s in sp], list(t), bool(h)] for lab, sp, t, h in rows])


# ---------------------------------------------------------------- gen-03


@figure(G)
def gen03_recall_fig() -> None:
    """Recall@k for k = 1..8 of BM25, character n-grams and their RRF fusion on 16 questions."""
    from . import BLUE, GREEN, ORANGE

    ns = example("genai-llm", "gen-03")
    r = ns["run_retrievers"]()
    ranks = r["ranks"]
    n = len(r["queries"])
    for name, rk in ranks.items():
        m = ns["recall_at_k"]
        assert_recorded("gen-03", f"{name:14}{m(rk, 1):>3}/{n}{m(rk, 3):>3}/{n}{m(rk, 5):>3}/{n}{ns['mrr'](rk):>6.2f}")
    ks = list(range(1, 9))
    fig, ax = new(4.4, 2.7)
    styles = {"BM25": (BLUE, "o", 6.5, 0.0), "n-gram ký tự": (ORANGE, "s", 5.5, -0.07), "RRF": (GREEN, "^", 6.0, 0.07)}
    curves = {}
    for name, rk in ranks.items():
        colour, marker, size, dy = styles[name]
        ys = [ns["recall_at_k"](rk, k) for k in ks]
        curves[name] = ys
        ax.plot(ks, [y + dy for y in ys], color=colour, marker=marker, ms=size, lw=1.6, label=name, zorder=3)
    ax.axhline(n, color=MUTED, lw=0.8, ls="--", zorder=1)
    ax.set_xticks(ks)
    ax.set_xlim(0.7, 8.3)
    ax.set_ylim(10.5, 16.8)
    ax.set_yticks([11, 12, 13, 14, 15, 16])
    ax.set_xlabel("k: số đoạn lấy về", fontsize=9)
    ax.set_ylabel("câu có đoạn đúng trong k đoạn", fontsize=8.6)
    ax.tick_params(labelsize=8.4)
    ax.legend(fontsize=8.2, frameon=False, loc="lower right")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout(pad=0.3)
    save(fig, G, "gen-recall-k", source="examples/genai-llm/gen-03.py run_retrievers, recall_at_k",
         ks=ks, curves=curves, n=n)
