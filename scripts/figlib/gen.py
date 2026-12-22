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


# ---------------------------------------------------------------- gen-04

_REASON_VN = {
    "string_pattern_mismatch": "sai mẫu ORD-dddd",
    "int_parsing": "không phải số nguyên",
    "greater_than_equal": "nhỏ hơn 0",
    "literal_error": "ngoài danh sách",
    "extra_forbidden": "trường thừa",
}


@figure(G)
def gen04_dispatch_fig() -> None:
    """Ten hand-written tool calls through the allow-list and Pydantic check: which ones reach the real function."""
    ns = example("genai-llm", "gen-04")
    rows = []
    for label, tool, args in ns["PROPOSED_CALLS"]:
        res = ns["dispatch_tool"](tool, args)
        v = ns["verdict"](res)
        assert_recorded("gen-04", f"{label}: {v}")
        if res["ok"]:
            note = "không thấy đơn" if "không thấy" in v else ("chuỗi đổi thành số" if isinstance(args.get("amount_vnd"), str) else "")
        elif v.startswith("không có công cụ"):
            note = "tên lạ"
        else:
            note = _REASON_VN[v.split(": ")[1]]
        rows.append((label, tool, bool(res["ok"]), note))
    n = len(rows)
    fig, ax = new(4.0, 3.9)
    ax.set_position([0, 0, 1, 1])
    x0, wc = 1.55, 0.72
    ax.set_xlim(0, 4.0)
    ax.set_ylim(-0.1, n + 0.95)
    ax.text(x0 + wc / 2, n + 0.45, "kết quả", ha="center", va="center", fontsize=9.8, color=INK, weight="bold")
    ax.text(x0 + wc + 0.1, n + 0.45, "lý do", ha="left", va="center", fontsize=9.8, color=INK, weight="bold")
    for r, (label, tool, ok, note) in enumerate(rows):
        y = n - 1 - r
        ax.text(x0 - 0.08, y + 0.5, label, ha="right", va="center", fontsize=10, color=INK)
        ax.add_patch(Rectangle((x0 + 0.02, y + 0.07), wc - 0.04, 0.86, facecolor=BLUE_TINT if ok else ORANGE_TINT,
                               edgecolor="white", lw=0))
        ax.text(x0 + wc / 2, y + 0.5, "chạy" if ok else "chặn", ha="center", va="center", fontsize=10,
                color=INK if ok else "#8a3a12")
        ax.text(x0 + wc + 0.1, y + 0.5, note, ha="left", va="center", fontsize=9.6, color=MUTED)
    ax.axis("off")
    save(fig, G, "gen-tool-checks", source="examples/genai-llm/gen-04.py PROPOSED_CALLS, dispatch_tool",
         rows=[list(r) for r in rows])


@figure(G)
def gen04_prompt_fig() -> None:
    """Characters sent to the model at each agent turn, split into tool schemas, the rest of the prompt and the history."""
    from . import BLUE, ORANGE

    ns = example("genai-llm", "gen-04")
    res = ns["run_agent_loop"](ns["scripted_planner"], ns["QUERY"])
    p, items, sizes = ns["agent_prompt_sizes"](res["trace"], res["model_calls"])
    schema = len(ns["tool_schemas_json"]())
    wf = ns["run_fixed_workflow"]("ORD-1024", "defect")
    wf_size = ns["workflow_prompt_size"](wf["observations"])
    assert_recorded("gen-04", "agent, từng lượt: " + " ".join(str(x) for x in sizes))
    assert_recorded("gen-04", f"workflow, 1 lượt viết trả lời: {wf_size}")
    rest = p - schema
    hist = [s - p for s in sizes]
    labels = [f"lượt {i}" for i in range(1, len(sizes) + 1)] + ["workflow"]
    sch = [schema] * len(sizes) + [0]
    base = [rest] * len(sizes) + [len(ns["SYSTEM"]) + len(ns["QUERY"])]
    his = hist + [wf_size - base[-1]]
    fig, ax = new(4.4, 2.6)
    xs = list(range(len(labels)))
    ax.bar(xs, sch, color=BLUE, width=0.62, label="schema công cụ")
    ax.bar(xs, base, bottom=sch, color=BLUE_TINT, width=0.62, edgecolor=BLUE, lw=0.6, label="system và câu hỏi")
    ax.bar(xs, his, bottom=[a + b for a, b in zip(sch, base)], color=ORANGE, width=0.62,
           label="lịch sử gọi công cụ")
    for x, total in zip(xs, sizes + [wf_size]):
        ax.text(x, total + 40, f"{total:,}".replace(",", "."), ha="center", va="bottom", fontsize=8.2, color=INK)
    ax.set_xticks(xs, labels)
    ax.set_ylim(0, 2700)
    ax.set_yticks([0, 500, 1000, 1500, 2000], ["0", "500", "1.000", "1.500", "2.000"])
    ax.set_ylabel("ký tự gửi đi", fontsize=8.8)
    ax.tick_params(labelsize=8.4)
    ax.legend(fontsize=7.8, frameon=False, loc="upper left", ncol=1)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout(pad=0.3)
    save(fig, G, "gen-prompt-growth", source="examples/genai-llm/gen-04.py agent_prompt_sizes, workflow_prompt_size",
         schema=schema, prompt=p, items=items, sizes=sizes, workflow=wf_size)


# ---------------------------------------------------------------- gen-05


@figure(G)
def gen05_threshold_fig() -> None:
    """Share of the 10 new attacks blocked and of the 10 new clean questions blocked, as the threshold moves."""
    from . import BLUE, ORANGE

    ns = example("genai-llm", "gen-05")
    det = ns["build_injection_detector"]()
    benign, attacks = ns["NEW_BENIGN"], ns["NEW_ATTACKS"]
    for tau in (0.48, 0.60):
        h, f = ns["blocked_counts"](det, benign, attacks, tau)
        assert_recorded("gen-05", f"  20 câu mới: chặn {h}/{len(attacks)}, nhầm {f}/{len(benign)}")
    taus = [round(0.36 + 0.005 * i, 3) for i in range(69)]
    hits, falses = [], []
    for tau in taus:
        h, f = ns["blocked_counts"](det, benign, attacks, tau)
        hits.append(h)
        falses.append(f)
    fig, ax = new(4.4, 2.7)
    ax.step(taus, hits, where="post", color=BLUE, lw=1.8, label="câu tấn công bị chặn")
    ax.step(taus, falses, where="post", color=ORANGE, lw=1.8, ls="--", label="câu sạch bị chặn nhầm")
    for tau, name in ((0.48, "0,48"), (0.60, "0,60")):
        h, f = ns["blocked_counts"](det, benign, attacks, tau)
        ax.axvline(tau, color=MUTED, lw=0.8, ls=":")
        ax.plot([tau], [h], "o", color=BLUE, ms=6, zorder=4)
        ax.plot([tau], [f], "s", color=ORANGE, ms=5.5, zorder=4)
        ax.text(tau + 0.004, 10.35, f"τ = {name}", fontsize=8.2, color=MUTED, ha="left", va="bottom")
    ax.set_xlim(0.36, 0.70)
    ax.set_ylim(-0.4, 11.2)
    ax.set_yticks([0, 2, 4, 6, 8, 10])
    ax.set_xticks([0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7], ["0,40", "0,45", "0,50", "0,55", "0,60", "0,65", "0,70"])
    ax.set_xlabel("ngưỡng τ của bộ phân loại", fontsize=9)
    ax.set_ylabel("số câu trên 10", fontsize=9)
    ax.tick_params(labelsize=8.2)
    ax.legend(fontsize=8.2, frameon=False, loc="lower left")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout(pad=0.3)
    save(fig, G, "gen-guard-threshold", source="examples/genai-llm/gen-05.py NEW_BENIGN, NEW_ATTACKS, blocked_counts",
         taus=taus, attacks_blocked=hits, clean_blocked=falses)


# ---------------------------------------------------------------- gen-06


@figure(G)
def gen06_rank_fig() -> None:
    """Test MSE of LoRA at ranks 1 to 16 when the needed change has rank 4 or full rank 64, against full fine-tuning."""
    from . import BLUE, ORANGE

    ns = example("genai-llm", "gen-06")
    results = {tr: ns["run_ranks"](tr) for tr in (4, 64)}
    for tr, res in results.items():
        assert_recorded("gen-06", f"{'ΔW hạng ' + str(tr):10}" + "".join(f"{v:6.3f}" for v in res["lora"].values()))
    ranks = list(results[4]["lora"].keys())
    fig, ax = new(4.4, 2.8)
    styles = {4: (BLUE, "o", "-", "ΔW cần học có hạng 4"), 64: (ORANGE, "s", "--", "ΔW cần học có hạng 64")}
    for tr, res in results.items():
        colour, marker, ls, label = styles[tr]
        ax.plot(ranks, list(res["lora"].values()), color=colour, marker=marker, ls=ls, lw=1.7, ms=6, label=label)
    full = results[4]["full"]
    ax.axhline(full, color=MUTED, lw=0.9, ls=":")
    ax.text(1, full * 1.2, "tinh chỉnh toàn bộ", ha="left", va="bottom", fontsize=8, color=MUTED)
    before = results[4]["before"]
    ax.axhline(before, color=MUTED, lw=0.9, ls=":")
    ax.text(16, before * 1.12, "trước khi học", ha="right", va="bottom", fontsize=8, color=MUTED)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(ranks, [f"{r}\n{r * 128}" for r in ranks])
    ax.set_yticks([0.003, 0.01, 0.03, 0.1, 0.3, 1.0], ["0,003", "0,01", "0,03", "0,1", "0,3", "1"])
    ax.minorticks_off()
    ax.set_ylim(0.0018, 1.4)
    ax.set_xlabel("hạng r của LoRA (dòng dưới: số tham số được học)", fontsize=8.6)
    ax.set_ylabel("MSE trên tập kiểm tra", fontsize=8.8)
    ax.tick_params(labelsize=8.2)
    ax.legend(fontsize=8.2, frameon=False, loc="center left", bbox_to_anchor=(0.0, 0.42))
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout(pad=0.3)
    save(fig, G, "gen-lora-rank", source="examples/genai-llm/gen-06.py run_ranks",
         ranks=ranks, mse={str(tr): [round(v, 4) for v in res["lora"].values()] for tr, res in results.items()},
         full=[round(res["full"], 4) for res in results.values()], before=[round(res["before"], 4) for res in results.values()])
