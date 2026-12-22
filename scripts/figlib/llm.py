"""Figures for the LLM courses (llm, llm-apps). Data comes from src/sims/data/llmData.ts, as in the sims."""

from __future__ import annotations

import re
from collections import Counter

import numpy as np

from . import BLUE, INK, MUTED, ROOT, comma_ticks, figure, new, pct, save

G = "llm"
GREY = "#c9c4ba"


def ngram_sentences() -> list[str]:
    """NGRAM_SENTENCES from llmData.ts, the toy next-word model of the next-token sim."""
    src = (ROOT / "src" / "sims" / "data" / "llmData.ts").read_text(encoding="utf-8")
    block = re.search(r"export const NGRAM_SENTENCES = \[(.*?)\];", src, re.S).group(1)
    return re.findall(r"'([^']*)'", block)


def lm_tokens(text: str) -> list[str]:
    """lmTokens of src/sims/math/llm.ts: NFC, lower case, . , ? split off as their own tokens."""
    import unicodedata

    text = unicodedata.normalize("NFC", text).lower()
    return re.sub(r"([.,?])", r" \1 ", text).split()


def next_counts(context: tuple[str, str]) -> list[tuple[str, int]]:
    """Tokens that follow a two-token context in the sim's toy model, most frequent first, ties alphabetical."""
    counts: Counter[str] = Counter()
    for sentence in ngram_sentences():
        words = lm_tokens(sentence)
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


@figure(G)
def scale_fig() -> None:
    """Parameters and training text of the small Transformer of nlp-10 against GPT-3 (llm-01)."""
    import csv
    import json

    from . import ORANGE

    stdout = json.loads((ROOT / "src" / "generated" / "examples" / "nlp-10.json").read_text(encoding="utf-8"))["stdout"]
    small_params = int(re.search(r"Tham số: ([\d.]+),", stdout).group(1).replace(".", ""))
    with (ROOT / "datasets" / "product_reviews_vi.csv").open(encoding="utf-8") as f:
        texts = sorted({row["text"] for row in csv.DictReader(f)})
    small_words = sum(len(t.split()) for t in texts)
    gpt3_params, gpt3_tokens = 175e9, 300e9  # Brown et al. 2020: 175B parameters, trained on 300B tokens
    fig, axes = new(3.6, 3.1, nrows=2)
    panels = [
        (axes[0], "Số tham số", [("Transformer nhỏ", small_params, "tham số"), ("GPT-3", gpt3_params, "tham số")]),
        (axes[1], "Văn bản huấn luyện", [(f"{len(texts)} câu đánh giá", small_words, "từ"), ("GPT-3", gpt3_tokens, "token")]),
    ]
    for ax, title, rows in panels:
        y = [1, 0]
        vals = [v for _, v, _ in rows]
        ax.barh(y, vals, height=0.56, color=[BLUE, ORANGE])
        ax.set_xscale("log")
        ax.set_xlim(1, 1e14)
        ax.set_yticks(y, [name for name, _, _ in rows], fontsize=9.6)
        ax.tick_params(axis="y", length=0)
        ax.set_xticks([1e3, 1e7, 1e11], ["1 nghìn", "10 triệu", "100 tỉ"])
        ax.tick_params(axis="x", labelsize=8.4)
        ax.minorticks_off()
        ax.set_title(title, loc="left", fontsize=10.2)
        for yi, (_, v, unit) in zip(y, rows):
            label = f"{int(v):,}".replace(",", ".") if v < 1e6 else f"{v / 1e9:.0f} tỉ"
            ax.text(v * 1.6, yi, f"{label} {unit}", va="center", ha="left", fontsize=9, color=INK)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
    fig.subplots_adjust(hspace=0.8, left=0.3, right=0.98, top=0.91, bottom=0.09)
    save(fig, G, "scale", small_params=small_params, small_words=small_words, sentences=len(texts),
         gpt3_params=gpt3_params, gpt3_tokens=gpt3_tokens, ratio_params=round(gpt3_params / small_params))


@figure(G)
def greedy_steps_fig() -> None:
    """Three rounds of the toy next-word model after "hôm nay tôi học", always taking the top token (llm-02).

    Ties are broken alphabetically, as the next-token sim sorts them (src/sims/math/llm.ts)."""
    context = ("tôi", "học")
    rows = []
    for _ in range(3):
        items = next_counts(context)
        total = sum(c for _, c in items)
        chosen = items[0][0]
        rows.append((context, items, total, chosen))
        context = (context[1], chosen)
    fig, axes = new(3.3, 4.6, nrows=3)
    meta = []
    for k, (ax, (ctx, items, total, chosen)) in enumerate(zip(axes, rows), start=1):
        tokens = ["dấu chấm" if t == "." else t for t, _ in items]
        probs = np.array([c / total for _, c in items])
        colours = [BLUE if t == chosen else "#8db8ec" for t, _ in items]
        bars(ax, tokens, probs, colours, f"Vòng {k}: sau «{ctx[0]} {ctx[1]}»")
        ax.set_ylim(len(tokens) - 5.5, len(tokens) - 0.5)
        meta.append({"context": list(ctx), "counts": [[t, c] for t, c in items], "chosen": chosen})
    fig.subplots_adjust(hspace=0.62)
    save(fig, G, "greedy-steps", start="hôm nay tôi học", rounds=meta)


WORD_START = "▁"


def bpe_corpora() -> dict[str, str]:
    """BPE_CORPORA from llmData.ts: each sentence block repeated three times, joined by spaces."""
    src = (ROOT / "src" / "sims" / "data" / "llmData.ts").read_text(encoding="utf-8")
    out = {}
    for key in ("vi", "en"):
        m = re.search(rf"\b{key}: repeat\(\s*'([^']*)',\s*(\d+),\s*\)", src)
        out[key] = " ".join([m.group(1)] * int(m.group(2)))
    return out


def bpe_words(text: str) -> list[str]:
    import unicodedata

    return unicodedata.normalize("NFC", text).lower().split()


def bpe_split(word: str) -> list[str]:
    return [WORD_START + word[0], *word[1:]]


def bpe_apply(symbols: list[str], left: str, right: str) -> list[str]:
    out, i = [], 0
    while i < len(symbols):
        if i < len(symbols) - 1 and symbols[i] == left and symbols[i + 1] == right:
            out.append(left + right)
            i += 2
        else:
            out.append(symbols[i])
            i += 1
    return out


def train_bpe(corpus: str, n: int) -> list[tuple[str, str, int]]:
    """trainBpe of src/sims/math/llm.ts: most frequent adjacent pair, ties by the smaller pair key."""
    freq = Counter(bpe_words(corpus))
    vocab = [(bpe_split(w), c) for w, c in freq.items()]
    merges = []
    for _ in range(n):
        pairs: Counter[str] = Counter()
        for symbols, c in vocab:
            for a, b in zip(symbols, symbols[1:]):
                pairs[f"{a}\0{b}"] += c
        best, best_count = "", 0
        for key, c in pairs.items():
            if c > best_count or (c == best_count and key < best):
                best, best_count = key, c
        if best_count < 2:
            break
        left, right = best.split("\0")
        merges.append((left, right, best_count))
        vocab = [(bpe_apply(s, left, right), c) for s, c in vocab]
    return merges


def bpe_encode(text: str, merges: list[tuple[str, str, int]], use: int) -> list[str]:
    out = []
    for w in bpe_words(text):
        symbols = bpe_split(w)
        for left, right, _ in merges[:use]:
            symbols = bpe_apply(symbols, left, right)
        out.extend(symbols)
    return out


@figure(G)
def bpe_curve_fig() -> None:
    """Tokens of the two sample sentences as the toy tokenizer learns 0 to 60 merges (llm-03, sim tokenizer)."""
    from . import ORANGE

    corpora = bpe_corpora()
    merges = {k: train_bpe(v, 60) for k, v in corpora.items()}
    sentences = [("mô hình ngôn ngữ học từ dữ liệu", "Câu tiếng Việt"), ("the model learns from data", "Câu tiếng Anh")]
    steps = list(range(0, 61, 5))
    fig, axes = new(3.4, 4.4, nrows=2, sharex=True)
    meta = {}
    for ax, (text, title) in zip(axes, sentences):
        vi = [len(bpe_encode(text, merges["vi"], k)) for k in steps]
        en = [len(bpe_encode(text, merges["en"], k)) for k in steps]
        ax.plot(steps, vi, color=BLUE, marker="o", ms=4, lw=1.6, label="học từ văn bản Việt")
        ax.plot(steps, en, color=ORANGE, marker="s", ms=4, lw=1.6, label="học từ văn bản Anh")
        ax.set_ylim(0, 27)
        ax.set_yticks([0, 10, 20])
        ax.set_title(title, loc="left")
        ax.set_ylabel("số token")
        meta[text] = {"merges": steps, "vi": vi, "en": en}
    axes[0].legend(loc="center right", bbox_to_anchor=(1.0, 0.62), frameon=False)
    axes[1].set_xlabel("số phép ghép đã học")
    axes[1].set_xticks([0, 20, 40, 60])
    fig.subplots_adjust(hspace=0.42)
    assert meta[sentences[0][0]]["vi"][-1] == 9 and meta[sentences[0][0]]["en"][-1] == 24
    save(fig, G, "bpe-curve", first_merges={k: [f"{a}+{b}:{c}" for a, b, c in m[:4]] for k, m in merges.items()}, counts=meta)


@figure(G)
def cosine_arrows_fig() -> None:
    """The hand-worked vectors of llm-04: cosine looks at the angle, straight-line distance also at length."""
    from . import ORANGE

    vecs = {"a": (3, 4), "b": (4, 3), "c": (-4, 3), "2a": (6, 8)}
    style_of = {"a": (BLUE, "-"), "2a": (BLUE, "--"), "b": (ORANGE, "-"), "c": (MUTED, "-")}
    fig, ax = new(3.3, 3.0)
    for name, (x, y) in vecs.items():
        colour, ls = style_of[name]
        ax.annotate("", xy=(x, y), xytext=(0, 0),
                    arrowprops=dict(arrowstyle="-|>", color=colour, lw=1.8, ls=ls, shrinkA=0, shrinkB=0))
    labels = {"a": ((3, 4), (-1.9, 0.0)), "2a": ((6, 8), (-2.3, 0.0)), "b": ((4, 3), (1.3, -0.9)), "c": ((-4, 3), (0.0, 0.55))}
    for name, ((x, y), (dx, dy)) in labels.items():
        ax.text(x + dx, y + dy, f"{name} ({x}, {y})", color=style_of[name][0], ha="center", va="center", fontsize=10)
    ax.set_xlim(-5.5, 7.5)
    ax.set_ylim(-0.5, 9)
    ax.set_aspect("equal")
    ax.axhline(0, color=MUTED, lw=0.6)
    ax.axvline(0, color=MUTED, lw=0.6)
    ax.set_xticks([-4, 0, 4])
    ax.set_yticks([0, 4, 8])

    def cos(u, v):
        u, v = np.array(u, float), np.array(v, float)
        return float(u @ v / np.linalg.norm(u) / np.linalg.norm(v))

    a = np.array(vecs["a"], float)
    meta = {
        "cos_ab": round(cos(vecs["a"], vecs["b"]), 4),
        "cos_ac": round(cos(vecs["a"], vecs["c"]), 4),
        "cos_a2a": round(cos(vecs["a"], vecs["2a"]), 4),
        "dist_ab": round(float(np.linalg.norm(a - vecs["b"])), 4),
        "dist_a2a": round(float(np.linalg.norm(a - vecs["2a"])), 4),
    }
    assert meta["cos_ab"] == 0.96 and meta["cos_ac"] == 0 and meta["cos_a2a"] == 1 and meta["dist_a2a"] == 5
    save(fig, G, "cosine-arrows", vectors=vecs, **meta)


def attention_data() -> tuple[list[str], dict[str, str], dict[str, list[float]], dict[str, list[float]]]:
    """ATTENTION_TOKENS, ATTENTION_LAST, ATTENTION_KEYS and ATTENTION_QUERIES from llmData.ts."""
    src = (ROOT / "src" / "sims" / "data" / "llmData.ts").read_text(encoding="utf-8")
    tokens = re.findall(r"'([^']*)'", re.search(r"ATTENTION_TOKENS = \[(.*?)\]", src).group(1))
    last = dict(re.findall(r"(\w+): '([^']*)'", re.search(r"ATTENTION_LAST = \{(.*?)\}", src).group(1)))

    def table(name: str) -> dict[str, list[float]]:
        block = re.search(rf"{name}: Record<string, number\[\]> = \{{(.*?)\}};", src, re.S).group(1)
        return {k: [float(x) for x in v.split(",")] for k, v in re.findall(r"(\S+): \[([^\]]*)\]", block)}

    return tokens, last, table("ATTENTION_KEYS"), table("ATTENTION_QUERIES")


def causal_attention(tokens: list[str], keys: dict, queries: dict, i: int) -> np.ndarray:
    """causalAttention of src/sims/math/llm.ts: softmax(q_i . k_j / sqrt(d)) over j <= i, zero after i."""
    q = np.array(queries[tokens[i]])
    scores = np.array([q @ np.array(keys[t]) for t in tokens[: i + 1]]) / np.sqrt(len(q))
    w = np.exp(scores - scores.max())
    return np.concatenate([w / w.sum(), np.zeros(len(tokens) - i - 1)])


@figure(G)
def attention_last_fig() -> None:
    """Where the last word looks in the two sentences of the attention sim (llm-05)."""
    from . import ORANGE

    base, last, keys, queries = attention_data()
    fig, axes = new(3.4, 4.6, nrows=2, sharex=True)
    meta = {}
    for ax, end in zip(axes, ("no", "uon")):
        tokens = [*base, last[end]]
        w = causal_attention(tokens, keys, queries, len(tokens) - 1)
        colours = [BLUE if t == "mèo" else ORANGE if t == "cá" else GREY for t in tokens]
        y = np.arange(len(tokens))
        ax.barh(y, w * 100, color=colours, height=0.66)
        ax.set_yticks(y, tokens)
        ax.invert_yaxis()
        for yy, v in zip(y, w):
            ax.text(v * 100 + 1.2, yy, f"{v * 100:.0f}%", va="center", fontsize=9, color=INK)
        ax.set_title(f"Chữ cuối «{last[end]}» nhìn vào đâu", loc="left")
        ax.set_xlim(0, 60)
        ax.set_xticks([])
        ax.spines["bottom"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        meta[last[end]] = {t: round(float(v), 4) for t, v in zip(tokens, w)}
    fig.subplots_adjust(hspace=0.35)
    nó = causal_attention([*base, last["no"]], keys, queries, len(base) - 1)
    meta["nó"] = {t: round(float(v), 4) for t, v in zip(base, nó)}
    assert round(meta["no"]["mèo"] * 100) == 48 and round(meta["no"]["cá"] * 100) == 11
    assert round(meta["ươn"]["mèo"] * 100) == 8 and round(meta["ươn"]["cá"] * 100) == 36
    assert round(meta["nó"]["mèo"] * 100) == 30 and round(meta["nó"]["cá"] * 100) == 32
    save(fig, G, "attention-last", weights=meta)


@figure(G)
def kv_cache_fig() -> None:
    """KV cache of many full-context requests against the weights, for a LLaMA-7B-shaped model in 16 bit (llm-08).

    Shape from Touvron et al. 2023, LLaMA Table 2 (dimension 4096, 32 layers, 32 heads, no shared key/value heads);
    the 4,096-token window from the Llama 2 paper, Table 1 (7B, no grouped-query attention)."""
    from . import ORANGE

    layers, dim, bytes_per = 32, 4096, 2
    per_token = 2 * layers * dim * bytes_per  # key and value at every layer
    window = 4096
    per_request = per_token * window
    weights = 7e9 * bytes_per
    n = np.arange(1, 11)
    kv_gb = n * per_request / 1e9
    fig, ax = new(3.6, 2.8)
    ax.bar(n, kv_gb, color=BLUE, width=0.62, label="KV cache, mỗi yêu cầu 4.096 token")
    ax.axhline(weights / 1e9, color=ORANGE, lw=1.6, ls="--", label="trọng số 16 bit, 14 GB")
    ax.set_xlabel("số yêu cầu chạy cùng lúc")
    ax.set_ylabel("GB")
    ax.set_xticks([1, 4, 7, 10])
    ax.set_ylim(0, 31)
    ax.legend(loc="upper left", frameon=False)
    first_over = int(n[np.argmax(kv_gb > weights / 1e9)])
    assert per_token == 524_288 and round(per_request / 1e9, 2) == 2.15 and first_over == 7
    save(fig, G, "kv-cache", per_token_bytes=per_token, per_request_gb=round(per_request / 1e9, 3),
         weights_gb=weights / 1e9, first_request_count_over_weights=first_over,
         shape="LLaMA 7B, Touvron et al. 2023 Table 2; window 4096, Llama 2 Table 1")


def fit_context(window: int, turns: list[tuple[str, int, str]], strategy: str, fixed: int = 900 + 600 + 1000):
    """fitContext of src/sims/math/agent.ts (system 900, tools 600, 1,000 kept for the answer)."""
    import math

    kept = list(turns)
    total = lambda ts: sum(t for _, t, _ in ts)  # noqa: E731
    if fixed + total(kept) > window:
        if strategy == "drop_oldest":
            while len(kept) > 1 and fixed + total(kept) > window:
                kept.pop(0)
        elif strategy == "compact":
            keep_tail, k = 2, 0
            while k < len(kept) - keep_tail:
                k += 1
                folded = kept[:k]
                summary = (f"Tóm tắt {k} mục cũ", max(150, math.floor(total(folded) / 5 + 0.5)), "summary")
                candidate = [summary, *kept[k:]]
                if fixed + total(candidate) <= window or k == len(kept) - keep_tail:
                    kept = candidate
                    break
    return kept, fixed + total(kept)


@figure(G)
def context_fit_fig() -> None:
    """The llm-09 budget, two questions and two whole CSV files in an 8,000-token window, under the sim's three strategies."""
    from . import GREEN, ORANGE

    turns = [("Lượt 1: đề bài", 600, "turn"), ("Lượt 2: dữ liệu", 600, "turn"), ("CSV 1", 2500, "tool"), ("CSV 2", 2500, "tool")]
    rows = [("Không xử lý", "none"), ("Bỏ mục cũ", "drop_oldest"), ("Tóm tắt", "compact")]
    colour = {"turn": BLUE, "summary": ORANGE, "tool": GREEN}
    fig, ax = new(3.6, 2.5)
    meta = {}
    for y, (label, strategy) in enumerate(rows):
        kept, used = fit_context(8000, turns, strategy)
        ax.barh(y, 2500, color=GREY, height=0.55)
        x = 2500
        for _, tokens, kind in kept:
            ax.barh(y, tokens, left=x, color=colour[kind], height=0.55, edgecolor="white", lw=0.8)
            x += tokens
        ax.text(max(x, 8000) + 150, y, f"{used:,}".replace(",", "."), va="center", fontsize=9, color=INK)
        meta[strategy] = {"used": used, "kept": [[n, t] for n, t, _ in kept]}
    ax.axvline(8000, color=INK, lw=1.2, ls="--")
    ax.text(7900, -0.62, "cửa sổ 8.000", ha="right", fontsize=9, color=INK)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, 10200)
    ax.set_ylim(2.5, -0.95)
    ax.set_xticks([0, 2500, 5000, 7500, 10000], ["0", "2.500", "5.000", "7.500", "10.000"])
    ax.set_xlabel("token")
    ax.tick_params(axis="y", length=0)
    from matplotlib.patches import Patch

    ax.legend(handles=[Patch(color=GREY, label="phần cố định"), Patch(color=BLUE, label="lượt hỏi đáp"),
                       Patch(color=ORANGE, label="tóm tắt"), Patch(color=GREEN, label="file CSV")],
              loc="upper center", bbox_to_anchor=(0.45, -0.32), ncol=2, frameon=False, fontsize=9)
    assert meta["none"]["used"] == 8700 and meta["drop_oldest"]["used"] == 7500 and meta["compact"]["used"] == 7740
    save(fig, G, "context-fit", window=8000, fixed={"system": 900, "tools": 600, "reserve_output": 1000}, strategies=meta)


@figure(G)
def aime_compute_fig() -> None:
    """AIME 2024 results as OpenAI reported them on 12/9/2024 ("Learning to reason with LLMs"), for llm-11.

    Reported numbers, not measured here: GPT-4o 1.8/15; o1 11.1/15 with one sample, 12.5/15 with consensus of 64,
    13.9/15 re-ranking 1000 samples with a learned scoring function."""
    from . import ORANGE

    rows = [("GPT-4o", 1.8), ("o1, 1 lần thử", 11.1), ("o1, đồng thuận\n64 lần thử", 12.5), ("o1, chấm và chọn\ntrong 1.000 lần", 13.9)]
    fig, ax = new(3.1, 2.6)
    y = np.arange(len(rows))
    ax.barh(y, [v for _, v in rows], color=[ORANGE, BLUE, BLUE, BLUE], height=0.6)
    for yy, (_, v) in zip(y, rows):
        ax.text(v + 0.25, yy, f"{v:.1f}/15".replace(".", ","), va="center", fontsize=9, color=INK)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, 17.5)
    ax.set_xticks([0, 5, 10, 15])
    ax.set_xlabel("số bài đúng, trung bình trên 15")
    ax.tick_params(axis="y", length=0)
    save(fig, G, "aime-compute", reported={r[0].replace("\n", " "): r[1] for r in rows},
         source="OpenAI, Learning to reason with LLMs, 12/9/2024; not measured here")


def score_sheet(size: int = 672) -> "Image.Image":
    """A self-made score table (made-up student codes and scores), drawn as a grayscale picture."""
    from matplotlib import font_manager
    from PIL import Image, ImageDraw, ImageFont

    font_path = font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans"))
    head = ImageFont.truetype(font_path, 22)
    body = ImageFont.truetype(font_path, 16)
    im = Image.new("L", (size, size), 255)
    d = ImageDraw.Draw(im)
    d.text((40, 36), "Bảng điểm lớp mẫu", font=head, fill=0)
    rows = [("Mã SV", "Giữa kỳ", "Cuối kỳ"), ("SV01", "7,5", "8,0"), ("SV02", "6,0", "5,5"), ("SV03", "9,0", "8,5"),
            ("SV04", "4,5", "6,0"), ("SV05", "8,0", "7,5"), ("SV06", "5,5", "3,5"), ("SV07", "7,0", "9,0")]
    for r, row in enumerate(rows):
        y = 100 + r * 40
        for c, cell in enumerate(row):
            d.text((40 + c * 120, y), cell, font=body, fill=0)
        d.line((36, y + 30, size - 36, y + 30), fill=170, width=1)
    return im


@figure(G)
def patches_fig() -> None:
    """A score table at 672 x 672, then shrunk to 224 x 224 and cut into 16 x 16 patches, as ViT does (llm-12)."""
    from PIL import Image

    big = score_sheet(672)
    small = big.resize((224, 224), Image.BICUBIC)
    # The same corner of both pictures, aligned to the patch grid: 384 x 240 of the original is 128 x 80 after shrinking.
    x0, y0, w, h = 0, 96, 384, 240
    crop_big = np.asarray(big)[y0 : y0 + h, x0 : x0 + w]
    crop_small = np.asarray(small)[y0 // 3 : (y0 + h) // 3, x0 // 3 : (x0 + w) // 3]
    fig, axes = new(3.2, 4.3, nrows=2)
    axes[0].imshow(crop_big, cmap="gray", vmin=0, vmax=255, interpolation="antialiased")
    axes[0].set_title("Gốc 672 × 672", loc="left", fontsize=10)
    axes[1].imshow(crop_small, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    for k in range(0, crop_small.shape[1] + 1, 16):
        axes[1].axvline(k - 0.5, color=BLUE, lw=0.6)
    for k in range(0, crop_small.shape[0] + 1, 16):
        axes[1].axhline(k - 0.5, color=BLUE, lw=0.6)
    axes[1].set_title("Thu về 224 × 224, lưới ô 16 × 16", loc="left", fontsize=10)
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.subplots_adjust(hspace=0.18)
    n = (224 // 16) ** 2
    assert n == 196
    save(fig, G, "patches", source="self-made table drawn with PIL, DejaVu Sans; made-up codes and scores",
         original=[672, 672], resized=[224, 224], resample="bicubic", patch=16, patches=n,
         crop_original=[x0, y0, w, h], crop_patches=[w // 48, h // 48])


@figure(G)
def guess_score_fig() -> None:
    """Expected score of answering against leaving blank, by the chance p of being right (llm-13)."""
    from . import ORANGE

    p = np.linspace(0, 1, 101)
    a = p  # right 1, wrong 0
    b = 2 * p - 1  # right 1, wrong -1
    fig, ax = new(3.5, 2.6)
    ax.axhline(0, color=MUTED, lw=1.0, ls="--", label="bỏ trống: 0 điểm")
    ax.plot(p, a, color=BLUE, lw=1.8, label="cách A: sai 0 điểm")
    ax.plot(p, b, color=ORANGE, lw=1.8, ls="-", label="cách B: sai trừ 1 điểm")
    ax.plot([0.25], [0.25], "o", color=BLUE, ms=5)
    ax.plot([0.25], [-0.5], "s", color=ORANGE, ms=5)
    ax.plot([0.5], [0], "s", color=ORANGE, ms=5, mfc="white")
    ax.annotate("đoán bừa", xy=(0.25, -0.5), xytext=(0.06, -0.3), fontsize=9, color=INK,
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    ax.annotate("hòa vốn ở p = 0,5", xy=(0.5, 0), xytext=(0.56, -0.3), fontsize=9, color=INK,
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    ax.set_xlim(0, 1)
    ax.set_ylim(-1.05, 1.05)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_yticks([-1, -0.5, 0, 0.5, 1])
    ax.set_xlabel("xác suất trả lời đúng p")
    ax.set_ylabel("điểm kỳ vọng")
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    comma_ticks(fig)
    save(fig, G, "guess-score", rule_a="p", rule_b="2p - 1", blank=0, guess_p=0.25, breakeven_b=0.5)
