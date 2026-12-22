"""Figures for the LLM courses (llm, llm-apps). Data comes from src/sims/data/llmData.ts, as in the sims."""

from __future__ import annotations

import re
from collections import Counter

import numpy as np

from . import BLUE, INK, MUTED, ROOT, figure, new, pct, save

G = "llm"
GREY = "#c9c4ba"


def ngram_sentences() -> list[str]:
    """NGRAM_SENTENCES from llmData.ts, the toy next-word model of the next-token sim."""
    src = (ROOT / "src" / "sims" / "data" / "llmData.ts").read_text(encoding="utf-8")
    block = re.search(r"export const NGRAM_SENTENCES = \[(.*?)\];", src, re.S).group(1)
    return re.findall(r"'([^']*)'", block)


def next_counts(context: tuple[str, str]) -> list[tuple[str, int]]:
    """Words that follow a two-word context, most frequent first, ties in alphabetical order."""
    counts: Counter[str] = Counter()
    for sentence in ngram_sentences():
        words = re.findall(r"[^\s.?!,]+", sentence)
        for a, b, c in zip(words, words[1:], words[2:]):
            if (a, b) == context:
                counts[c] += 1
    return sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))


def with_temperature(p: np.ndarray, t: float) -> np.ndarray:
    """p_i^(1/T), renormalised: the formula of withTemperature in src/sims/math/llm.ts."""
    q = p ** (1 / t)
    return q / q.sum()


def bars(ax, tokens, probs, colours, title):
    y = np.arange(len(tokens))[::-1]
    ax.barh(y, probs, height=0.62, color=colours)
    for yi, v in zip(y, probs):
        ax.text(v + 0.012, yi, pct(v), va="center", ha="left", fontsize=11, color=INK if v > 0 else MUTED)
    ax.set_yticks(y, tokens, fontsize=11.5)
    ax.set_xlim(0, 0.78)
    ax.set_xticks([])
    ax.tick_params(axis="y", length=0)
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.set_title(title, loc="left", fontsize=12)


@figure(G)
def temperature_fig() -> None:
    """The same next-word counts at T = 0.5, 1 and 2 (llm-10)."""
    items = next_counts(("tôi", "học"))
    tokens = [t for t, _ in items]
    p = np.array([c for _, c in items], dtype=float)
    p /= p.sum()
    rows = [(0.5, "T = 0,5: lũy thừa 2, token mạnh càng mạnh"), (1.0, "T = 1: xác suất ban đầu"),
            (2.0, "T = 2: căn bậc hai, các token gần nhau hơn")]
    fig, axes = new(4.6, 6.0, nrows=3)
    meta = {}
    for ax, (t, title) in zip(axes, rows):
        q = with_temperature(p, t)
        colours = [BLUE if i == 0 else "#8db8ec" for i in range(len(q))]
        bars(ax, tokens, q, colours, title)
        meta[f"T={t}"] = [round(float(v), 4) for v in q]
    fig.subplots_adjust(hspace=0.55)
    save(fig, G, "temperature", tokens=tokens, counts=[c for _, c in items], **meta)


@figure(G)
def top_p_fig() -> None:
    """Top-p = 0.5 on the same counts: keep the head until it reaches 50 %, then renormalise (llm-10)."""
    items = next_counts(("tôi", "học"))
    tokens = [t for t, _ in items]
    p = np.array([c for _, c in items], dtype=float)
    p /= p.sum()
    cum = np.cumsum(p)
    keep_n = int(np.argmax(cum >= 0.5 - 1e-12)) + 1
    kept = np.where(np.arange(len(p)) < keep_n, p, 0.0)
    renorm = kept / kept.sum()
    fig, axes = new(4.6, 4.2, nrows=2)
    colours = [BLUE if i < keep_n else GREY for i in range(len(p))]
    bars(axes[0], tokens, p, colours, f"Trước: cộng dồn {pct(cum[keep_n - 1])} sau {keep_n} token, đủ 50%")
    bars(axes[1], tokens, renorm, colours, "Sau: bỏ phần đuôi, chia lại cho tổng bằng 1")
    fig.subplots_adjust(hspace=0.6)
    save(fig, G, "top-p", top_p=0.5, kept=tokens[:keep_n], before=[round(float(v), 4) for v in p],
         after=[round(float(v), 4) for v in renorm])
