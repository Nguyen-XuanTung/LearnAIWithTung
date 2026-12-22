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
