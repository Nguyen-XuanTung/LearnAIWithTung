"""Figures for the NLP lessons.

Every number comes from the lesson's own example functions; run_checked asserts that each line the
function prints is in the stdout recorded by verify_examples.py.
"""

from __future__ import annotations

import contextlib
import io
import json
import unicodedata

import numpy as np

from matplotlib.patches import FancyBboxPatch

from . import BLUE, BLUE_TINT, INK, MUTED, ORANGE, ORANGE_TINT, ROOT, example, figure, new, pct, save, vn

G = "nlp"


def recorded_stdout(lesson: str) -> str:
    """stdout of a lesson's example as verify_examples.py recorded it."""
    path = ROOT / "src" / "generated" / "examples" / f"{lesson}.json"
    return json.loads(path.read_text(encoding="utf-8"))["stdout"]


def run_checked(lesson: str, fn_name: str, *args: object) -> object:
    """Call one function of the lesson's example and check that every line it prints was recorded."""
    ns = example("nlp", lesson)
    out = recorded_stdout(lesson)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        res = ns[fn_name](*args)
    for line in buf.getvalue().splitlines():
        if line.strip():
            assert line in out, line
    return res


def assert_recorded(lesson: str, *lines: str) -> None:
    out = recorded_stdout(lesson).splitlines()
    for line in lines:
        assert line in out, line


# ---------------------------------------------------------------- nlp-01


def _glyph(ch: str) -> str:
    """A combining mark drawn on a dotted circle, as Unicode charts show it."""
    return "\u25cc" + ch if unicodedata.combining(ch) else ch


@figure(G)
def nlp01_unicode_fig() -> None:
    """'tiếng' stored as NFC (5 code points) and as NFD (7): same text on screen, different boxes."""
    ns = example("nlp", "nlp-01")
    rep = ns["inspect_unicode_forms"]("tiếng")
    assert_recorded("nlp-01", f"'tiếng': NFC {rep['nfc_len']}, NFD {rep['nfd_len']} code point")
    nfc = unicodedata.normalize("NFC", "tiếng")
    nfd = unicodedata.normalize("NFD", "tiếng")
    assert [f"U+{ord(c):04X}" for c in nfd] == rep["nfd_codepoints"]

    fig, ax = new(5.0, 2.6)
    ax.set_xlim(-1.45, 7.05)
    ax.set_ylim(-0.05, 2.72)
    ax.axis("off")
    rows = [(1.45, "NFC", nfc, BLUE, BLUE_TINT), (0.0, "NFD", nfd, ORANGE, ORANGE_TINT)]
    for y, label, text, edge, fill in rows:
        ax.text(-1.4, y + 0.86, label, ha="left", va="center", fontsize=14, fontweight="bold", color=edge)
        ax.text(-1.4, y + 0.45, f"{len(text)} ô", ha="left", va="center", fontsize=12.5, color=MUTED)
        for i, ch in enumerate(text):
            accent = unicodedata.combining(ch) or ord(ch) > 0x7F
            box = FancyBboxPatch((i + 0.06, y + 0.3), 0.88, 0.82, boxstyle="round,pad=0,rounding_size=0.08",
                                 linewidth=1.3 if accent else 0.9, edgecolor=edge if accent else "#b8b2a7",
                                 facecolor=fill if accent else "white")
            ax.add_patch(box)
            ax.text(i + 0.5, y + 0.73, _glyph(ch), ha="center", va="center", fontsize=19, color=INK)
            ax.text(i + 0.5, y + 0.12, f"{ord(ch):04X}", ha="center", va="center", fontsize=10.5, color=MUTED,
                    family="DejaVu Sans Mono")
    fig.tight_layout(pad=0.2)
    save(fig, G, "nlp-unicode-forms", source="examples/nlp/nlp-01.py inspect_unicode_forms('tiếng')",
         nfc=rep["nfc_codepoints"], nfd=rep["nfd_codepoints"])


@figure(G)
def nlp01_vocab_steps_fig() -> None:
    """Distinct tokens over 12 self-written reviews after each normalisation step."""
    ns = example("nlp", "nlp-01")
    rows = ns["vocab_after_steps"](ns["sample_reviews"]())
    assert_recorded("nlp-01", *[f"{n:<20}{a:>5}{b:>6}" for n, a, b in rows])
    names = [n for n, _, _ in rows]
    types = [a for _, a, _ in rows]

    fig, ax = new(4.8, 2.7)
    y = list(range(len(rows)))[::-1]
    ax.barh(y, types, height=0.62, color=BLUE)
    for yi, v in zip(y, types):
        ax.text(v + 1.2, yi, str(v), va="center", ha="left", fontsize=11, color=INK)
    ax.set_yticks(y, names)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, max(types) * 1.15)
    ax.set_xlabel("số từ khác nhau trên 12 câu")
    ax.spines["left"].set_visible(False)
    fig.tight_layout(pad=0.3)
    save(fig, G, "nlp-vocab-steps", source="examples/nlp/nlp-01.py vocab_after_steps(sample_reviews())",
         rows=[list(r) for r in rows])


# ---------------------------------------------------------------- nlp-02


def _table(ax, data, rows, cols, fmt, cmap, vmax) -> None:
    ax.imshow(data, cmap=cmap, vmin=0, vmax=vmax, aspect="auto")
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            v = data[i, j]
            ax.text(j, i, fmt(v), ha="center", va="center", fontsize=11,
                    color="white" if v > 0.62 * vmax else INK)
    ax.set_xticks(range(len(cols)), cols, fontsize=10.5)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(rows)), rows, fontsize=10.5)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)


@figure(G)
def nlp02_toy_tables_fig() -> None:
    """Count table and TF-IDF table of the three short reviews."""
    ns = example("nlp", "nlp-02")
    t = run_checked("nlp-02", "toy_tables")
    assert t["match"]
    docs = ns["TOY_DOCS"]

    fig, (a1, a2) = new(4.6, 3.9, nrows=2)
    _table(a1, t["bow"], docs, t["vocab"], lambda v: str(int(v)), "Blues", 2.2)
    a1.set_title("đếm từ", fontsize=11.5, loc="left", pad=24)
    _table(a2, t["tfidf"], docs, t["vocab"], lambda v: "0" if v == 0 else vn(v, 2), "Blues", 1.25)
    a2.set_title("TF-IDF, mỗi hàng dài 1", fontsize=11.5, loc="left", pad=24)
    fig.tight_layout(h_pad=1.2)
    save(fig, G, "nlp-bow-tfidf-toy", source="examples/nlp/nlp-02.py toy_tables()",
         vocab=t["vocab"], idf=[round(float(v), 4) for v in t["idf"]])


@figure(G)
def nlp02_review_weights_fig() -> None:
    """TF-IDF weight of each word in one real review, against the equal weight that counting gives."""
    ns = example("nlp", "nlp-02")
    texts = ns["load_unique_reviews"]()["text"].tolist()
    rows = ns["review_weights"](texts, 0)
    assert_recorded("nlp-02", *[f"{w:<7}{n:>7}{v:>8.3f}" for w, v, n in rows])

    words = [w for w, _, _ in rows][::-1]
    vals = [v for _, v, _ in rows][::-1]
    flat = 1 / len(rows) ** 0.5
    fig, ax = new(4.6, 3.9)
    colors = [ORANGE if w == "va" else BLUE for w in words]
    ax.barh(range(len(words)), vals, height=0.66, color=colors)
    ax.axvline(flat, color=INK, lw=1.2, ls=(0, (4, 3)))
    ax.text(flat + 0.004, len(words) - 0.35, f"chỉ đếm: {vn(flat, 3)}", fontsize=10, color=INK, va="bottom")
    ax.set_yticks(range(len(words)), words, fontsize=10.5)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 0.4)
    ax.set_xticks([0, 0.1, 0.2, 0.3, 0.4])
    ax.set_ylim(-0.6, len(words) + 0.5)
    ax.set_xlabel("trọng số TF-IDF trong câu")
    ax.spines["left"].set_visible(False)
    fig.tight_layout(pad=0.3)
    save(fig, G, "nlp-tfidf-review", source="examples/nlp/nlp-02.py review_weights(texts, 0), datasets/product_reviews_vi.csv",
         rows=[[w, round(v, 4), n] for w, v, n in rows])


# ---------------------------------------------------------------- nlp-03


@figure(G)
def nlp03_eval_fig() -> None:
    """Accuracy of the same classifier under a leaky split and under 200 splits by distinct sentence."""
    ns = example("nlp", "nlp-03")
    df = ns["load_reviews"]()
    unique_df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)
    naive = ns["naive_split_scores"](df)
    accs = ns["grouped_split_scores"](unique_df)
    q = np.percentile(accs, [0, 50, 100])
    assert_recorded("nlp-03", f"50 lần chia: độ chính xác thấp nhất {min(naive['accs']):.3f}",
                    f"  thấp nhất {q[0]:.3f}, giữa {q[1]:.3f}, cao nhất {q[2]:.3f}")
    from collections import Counter


    cnt = Counter(round(a * 7) for a in accs)
    xs = [k / 7 for k in range(8)]
    share = [cnt.get(k, 0) / len(accs) for k in range(8)]
    naive_share = sum(a == 1.0 for a in naive["accs"]) / len(naive["accs"])
    fig, ax = new(4.6, 3.2)
    ax.bar(xs, share, width=0.1, color=BLUE, label="chia theo câu, 7 câu kiểm tra (200 lần)")
    ax.bar([1.0], [naive_share], width=0.1, color=ORANGE, hatch="//", edgecolor="white",
           label="chia ngẫu nhiên 300 dòng (50 lần)")
    ax.set_xticks(xs, [f"{k}/7" for k in range(8)])
    ax.set_xlabel("số câu kiểm tra đoán đúng")
    ax.set_ylabel("tỷ lệ số lần chia")
    ax.set_ylim(0, 1.18)
    ax.legend(loc="upper left", fontsize=9.5)
    fig.tight_layout(pad=0.3)
    save(fig, G, "nlp-eval-splits", source="examples/nlp/nlp-03.py naive_split_scores, grouped_split_scores",
         grouped_counts={f"{k}/7": cnt.get(k, 0) for k in range(8)}, naive_all_correct=naive_share,
         median=vn(float(q[1]), 3))


@figure(G)
def nlp03_weights_fig() -> None:
    """The six features that pull hardest toward each label, from LogisticRegression on 28 reviews."""
    ns = example("nlp", "nlp-03")
    df = ns["load_reviews"]()
    unique_df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)
    pipe = ns["build_sentiment_pipelines"]()["LogisticRegression"].fit(unique_df["text"], unique_df["sentiment"])
    neg, pos = ns["top_weights"](pipe)
    assert_recorded("nlp-03", "kéo về chê: " + ", ".join(f"{w} {c:.3f}" for w, c in neg[:3]),
                    "kéo về khen: " + ", ".join(f"{w} {c:.3f}" for w, c in pos[:3]))

    rows = list(neg) + list(reversed(pos))  # bottom: most negative; top: most positive
    fig, ax = new(4.6, 3.9)
    y = range(len(rows))
    vals = [c for _, c in rows]
    ax.barh(y, vals, height=0.66, color=[BLUE if c > 0 else ORANGE for c in vals])
    for yi, (w, c) in zip(y, rows):
        label = f"{c:.3f}".replace("-", "\u2212").replace(".", ",")
        ax.text(c + (0.012 if c > 0 else -0.012), yi, label, va="center", ha="left" if c > 0 else "right",
                fontsize=9.5, color=INK)
    ax.set_yticks(list(y), [w for w, _ in rows], fontsize=10.5)
    ax.tick_params(axis="y", length=0)
    ax.axvline(0, color="#b8b2a7", lw=0.9)
    ax.set_xlim(-0.62, 0.52)
    ax.set_xlabel("hệ số: âm kéo về chê, dương kéo về khen")
    ax.spines["left"].set_visible(False)
    fig.tight_layout(pad=0.3)
    save(fig, G, "nlp-lr-weights", source="examples/nlp/nlp-03.py top_weights, LogisticRegression trên 28 câu",
         neg=[[w, round(c, 4)] for w, c in neg], pos=[[w, round(c, 4)] for w, c in pos])


# ---------------------------------------------------------------- nlp-04


@figure(G)
def nlp04_bigram_table_fig() -> None:
    """Bigram counts of the three training sentences, with the context totals C(h)."""
    ns = example("nlp", "nlp-04")
    model = ns["AddKNGramLanguageModel"](n=2, k=0.0).fit(ns["TRAIN_MINI"])
    rows, cols, counts = ns["bigram_table"](model)
    assert_recorded("nlp-04", "V (7): " + " ".join(model.vocab_list))
    order_r = ["<s>", "tôi", "bạn", "thích", "học", "học_máy", "toán"]
    order_c = ["tôi", "bạn", "thích", "học", "học_máy", "toán", "</s>"]
    m = np.array([[counts[rows.index(r)][cols.index(c)] for c in order_c] for r in order_r])
    tot = m.sum(axis=1)
    assert all(tot[i] == model.context_counts[(r,)] for i, r in enumerate(order_r))

    fig, ax = new(4.6, 3.6)
    ax.imshow(m, cmap="Blues", vmin=0, vmax=3.2, aspect="auto", extent=(-0.5, 6.5, 6.5, -0.5))
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            v = int(m[i, j])
            ax.text(j, i, str(v), ha="center", va="center", fontsize=11, color=INK if v else "#c9c3b8")
        ax.text(7.05, i, str(int(tot[i])), ha="center", va="center", fontsize=11, fontweight="bold", color=INK)
    ax.text(6.85, -0.62, "C(h)", ha="left", va="bottom", fontsize=10, rotation=40, rotation_mode="anchor",
            color=MUTED, fontweight="bold")
    ax.set_xlim(-0.5, 7.5)
    ax.set_xticks(range(7), order_c, fontsize=10, rotation=40, ha="left", rotation_mode="anchor")
    ax.xaxis.tick_top()
    ax.set_yticks(range(7), order_r, fontsize=10.5)
    ax.tick_params(length=0)
    ax.set_ylabel("từ đứng trước h", fontsize=10.5)
    for sp in ax.spines.values():
        sp.set_visible(False)
    fig.tight_layout(pad=0.3)
    save(fig, G, "nlp-bigram-counts", source="examples/nlp/nlp-04.py bigram_table, TRAIN_MINI",
         rows=order_r, cols=order_c, counts=m.tolist())


@figure(G)
def nlp04_k_grid_fig() -> None:
    """Validation perplexity against the smoothing constant k for unigram, bigram and trigram."""
    from . import GREEN

    ns = example("nlp", "nlp-04")
    grid = ns["corpus_val_grid"]()
    ks = ns["K_GRID"]
    for i, k in enumerate(ks):
        assert_recorded("nlp-04", f"{k:<7g}" + "".join(f"{grid[n][i]:>7.2f}" for n in (1, 2, 3)))
    fig, ax = new(4.6, 3.2)
    styles = {1: (BLUE, "o", "unigram"), 2: (ORANGE, "s", "bigram"), 3: (GREEN, "^", "trigram")}
    for n, (color, marker, label) in styles.items():
        ax.plot(ks, grid[n], color=color, marker=marker, ms=6, label=label)
    ax.set_xscale("log")
    ax.set_xticks(ks, [vn(k, 3) for k in ks], fontsize=9.5)
    ax.minorticks_off()
    ax.set_xlabel("hằng số làm mịn k (thang log)")
    ax.set_ylabel("perplexity, tập xác thực")
    ax.set_ylim(0, 38)
    ax.legend(loc="upper left", ncols=3, fontsize=9.5)
    fig.tight_layout(pad=0.3)
    save(fig, G, "nlp-ngram-k", source="examples/nlp/nlp-04.py corpus_val_grid",
         grid={str(n): [round(v, 2) for v in grid[n]] for n in (1, 2, 3)}, k=ks)


# ---------------------------------------------------------------- nlp-05


def _nlp05_trained():
    ns = example("nlp", "nlp-05")
    emb, w2i, i2w, losses = ns["train_word_embeddings"](embed_dim=16, epochs=200)
    assert_recorded("nlp-05", f"loss: lượt 1 {losses[0]:.2f}, lượt 200 {losses[-1]:.2f}")
    return ns, emb, w2i, i2w


@figure(G)
def nlp05_cosine_tables_fig() -> None:
    """Cosine between three queries and five sentences: TF-IDF against mean word embeddings."""
    ns, emb, w2i, _ = _nlp05_trained()
    t = ns["similarity_tables"](emb, w2i)
    queries = ns["SYNONYM_QUERIES"]
    assert_recorded("nlp-05", *[f"  TF-IDF với câu đúng: {t['tfidf'][i, g]:.2f}" for i, (_, g) in enumerate(queries)])
    cols = ["pin", "giao", "bọc", "chăm", "vải"]
    rows = [q for q, _ in queries]
    fig, axes = new(4.6, 4.0, nrows=2)
    for ax, key, title in zip(axes, ("tfidf", "dense"), ("TF-IDF", "trung bình embedding")):
        m = t[key]
        ax.imshow(m, cmap="Blues", vmin=0, vmax=1.15, aspect="auto")
        for i in range(m.shape[0]):
            for j in range(m.shape[1]):
                v = float(m[i, j])
                ax.text(j, i, f"{v:.2f}".replace(".", ",") if abs(v) >= 0.005 else "0", ha="center", va="center",
                        fontsize=10,
                        color="white" if v > 0.7 else INK)
        for i, (_, g) in enumerate(queries):
            ax.add_patch(FancyBboxPatch((g - 0.46, i - 0.44), 0.92, 0.88, boxstyle="square,pad=0",
                                        fill=False, edgecolor=ORANGE, linewidth=2.2))
        ax.set_xticks(range(5), cols, fontsize=9.5)
        ax.xaxis.tick_top()
        ax.set_yticks(range(3), rows, fontsize=9.5)
        ax.tick_params(length=0)
        ax.set_title(title, fontsize=11, loc="left", pad=22)
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.tight_layout(h_pad=1.0)
    save(fig, G, "nlp-cosine-tables", source="examples/nlp/nlp-05.py similarity_tables",
         tfidf=np.round(t["tfidf"], 4).tolist(), dense=np.round(t["dense"], 4).tolist())


@figure(G)
def nlp05_projection_fig() -> None:
    """Word vectors projected to 2-D with PCA, coloured by the pair of sentences each word comes from."""
    from sklearn.decomposition import PCA

    from . import GREEN

    ns, emb, w2i, i2w = _nlp05_trained()
    sents = ns["CORPUS_SENTENCES"]
    topics = ["pin", "giao hàng", "đóng gói", "chăm sóc", "vải"]
    topic_of: dict[str, set[int]] = {}
    for si, sent in enumerate(sents):
        for w in sent.split():
            topic_of.setdefault(w, set()).add(si // 2)
    words = i2w[2:]
    vecs = emb.weight.detach().numpy()[2:].astype(np.float64)
    pca = PCA(n_components=2, random_state=0).fit(vecs)
    xy = pca.transform(vecs)
    xy[:, 0] *= np.sign(xy[words.index("pin"), 0]) or 1.0  # fix the sign so a rerun draws the same picture
    styles = [(BLUE, "o"), (ORANGE, "s"), (GREEN, "^"), (INK, "D"), ("#8a63d2", "v")]
    fig, ax = new(4.6, 4.4)
    for ti, (name, (color, marker)) in enumerate(zip(topics, styles)):
        idx = [i for i, w in enumerate(words) if topic_of[w] == {ti}]
        ax.scatter(xy[idx, 0], xy[idx, 1], s=34, color=color, marker=marker, label=name, zorder=3)
    shared = [i for i, w in enumerate(words) if len(topic_of[w]) > 1]
    ax.scatter(xy[shared, 0], xy[shared, 1], s=30, facecolor="white", edgecolor=MUTED, marker="o",
               label="có ở nhiều nhóm", zorder=2)
    for w in ["pin", "giao", "đóng_gói", "nhân_viên", "vải"]:
        i = words.index(w)
        ax.annotate(w, xy[i], xytext=(4, 4), textcoords="offset points", fontsize=9.5, color=INK)
    ev = pca.explained_variance_ratio_
    ax.set_xlabel(f"thành phần chính 1 ({pct(float(ev[0]), 0)} phương sai)", fontsize=10.5)
    ax.set_ylabel(f"thành phần chính 2 ({pct(float(ev[1]), 0)})", fontsize=10.5)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncols=3, fontsize=9.5, handletextpad=0.3,
              columnspacing=1.0)
    fig.tight_layout(pad=0.3)
    save(fig, G, "nlp-embedding-2d", source="examples/nlp/nlp-05.py train_word_embeddings, PCA 2 thành phần",
         explained=[round(float(v), 4) for v in ev], shared=[words[i] for i in shared])


# ---------------------------------------------------------------- nlp-06

@figure(G)
def nlp06_bio_sentences_fig() -> None:
    """Three sentences in which the label of "Nam" depends on the words after it, with BIO tags."""
    from . import GREEN, GREEN_TINT

    colors = {"PER": (BLUE, BLUE_TINT), "LOC": (GREEN, GREEN_TINT), "ORG": (ORANGE, ORANGE_TINT)}
    ns = example("nlp", "nlp-06")
    cases = [
        (["Minh", "nhắc", "đến", "Nam", "trong_lớp"], [(0, 0, "PER"), (3, 3, "PER")]),
        (["Minh", "nhắc", "đến", "Nam", "Bộ", "trên_bản_đồ"], [(0, 0, "PER"), (3, 4, "LOC")]),
        (["Minh", "nhắc", "đến", "Nam", "Á", "Bank", "tuyển_dụng"], [(0, 0, "PER"), (3, 5, "ORG")]),
    ]
    sents, tag_seqs = ns["build_ner_bio_dataset"]()
    pairs = list(zip(map(tuple, sents), map(tuple, tag_seqs)))
    assert_recorded("nlp-06", "  Bank       I-ORG")
    from matplotlib.font_manager import FontProperties
    from matplotlib.textpath import TextPath

    def inches(text: str, size: float) -> float:
        return TextPath((0, 0), text, size=size, prop=FontProperties(size=size)).get_extents().width / 72

    fw, fh = 4.3, 2.75  # axes span the figure, so one data unit is one inch
    fig, ax = new(fw, fh)
    ax.set_position([0, 0, 1, 1])
    ax.axis("off")
    ax.set_xlim(0, fw)
    ax.set_ylim(0, fh)
    tok_pt, tag_pt, bh, gap = 11.5, 9.5, 0.32, 0.05
    y = fh - 0.95
    for toks, spans in cases:
        tags = ns["spans_to_bio"](len(toks), spans)
        assert (tuple(toks), tuple(tags)) in pairs  # the sentence is in the lesson's data set
        x = 0.02
        for tok, tag in zip(toks, tags):
            label = tok.replace("_", " ")
            w = max(inches(label, tok_pt), inches(tag, tag_pt)) + 0.12
            ent = tag[2:] if tag != "O" else None
            edge, fill = colors[ent] if ent else ("#cfc9bf", "white")
            ax.add_patch(FancyBboxPatch((x, y), w, bh, boxstyle="round,pad=0,rounding_size=0.05",
                                        facecolor=fill, edgecolor=edge, linewidth=1.3 if ent else 0.8))
            ax.text(x + w / 2, y + bh / 2, label, ha="center", va="center", fontsize=tok_pt, color=INK)
            ax.text(x + w / 2, y - 0.12, tag, ha="center", va="center", fontsize=tag_pt,
                    color=edge if ent else MUTED)
            x += w + gap
        assert x < fw, x
        y -= 0.78
    lx = 0.02
    for ent, (edge, fill) in colors.items():
        name = {"PER": "người", "LOC": "nơi chốn", "ORG": "tổ chức"}[ent]
        ax.add_patch(FancyBboxPatch((lx, fh - 0.36), 0.24, 0.2, boxstyle="round,pad=0,rounding_size=0.04",
                                    facecolor=fill, edgecolor=edge, linewidth=1.3))
        ax.text(lx + 0.31, fh - 0.26, name, va="center", fontsize=10.5, color=INK)
        lx += 0.31 + inches(name, 10.5) + 0.3
    save(fig, G, "nlp-bio-sentences", source="examples/nlp/nlp-06.py spans_to_bio, build_ner_bio_dataset")


@figure(G)
def nlp06_nam_confusion_fig() -> None:
    """Tag predicted for "Nam" after "đến", by its true entity type, for one-way and two-way LSTMs."""
    ns = example("nlp", "nlp-06")
    import contextlib as _c

    with _c.redirect_stdout(io.StringIO()):
        r = ns["train_and_predict"]()
    ents = ["PER", "LOC", "ORG"]
    preds = ["B-PER", "B-LOC", "B-ORG"]
    fig, axes = new(4.6, 2.5, ncols=2)
    meta = {}
    for ax, name in zip(axes, ("LSTM một chiều", "LSTM hai chiều")):
        table = ns["nam_confusion"](r["va_s"], r["va_t"], r["preds"][name])
        for ent, row in table.items():
            assert_recorded("nlp-06", f"  {ent}: " + ", ".join(f"{tag} {n}" for tag, n in sorted(row.items())))
        m = np.array([[table.get(e, {}).get(p, 0) for p in preds] for e in ents])
        meta[name] = m.tolist()
        ax.imshow(m, cmap="Blues", vmin=0, vmax=40)
        for i in range(3):
            for j in range(3):
                v = int(m[i, j])
                ax.text(j, i, str(v), ha="center", va="center", fontsize=11,
                        color="white" if v > 25 else (INK if v else "#c9c3b8"))
        ax.set_xticks(range(3), preds, fontsize=8.8)
        ax.set_yticks(range(3), ents, fontsize=9.5)
        ax.tick_params(length=0)
        ax.set_title(name, fontsize=10.5, pad=6)
        for sp in ax.spines.values():
            sp.set_visible(False)
    axes[0].set_ylabel("loại đúng", fontsize=10)
    fig.supxlabel("nhãn đoán cho Nam", fontsize=10, y=0.02)
    fig.tight_layout(pad=0.3, w_pad=1.2)
    save(fig, G, "nlp-nam-confusion", source="examples/nlp/nlp-06.py train_and_predict, nam_confusion", tables=meta)


# ---------------------------------------------------------------- nlp-07


@figure(G)
def nlp07_exact_fig() -> None:
    """Whole-sentence exact match by context vector size: new short, seen long and new long sentences."""
    from . import GREEN

    r = run_checked("nlp-07", "run_seq2seq_experiments")
    sizes = r["sizes"]
    groups = [f"câu ngắn mới\n({sizes[0]} câu)", f"câu dài đã học\n({sizes[1]} câu)", f"câu dài mới\n({sizes[2]} câu)"]
    series = [(16, ORANGE, "//"), (64, BLUE, ""), (256, GREEN, "..")]
    fig, ax = new(3.9, 3.1)
    w = 0.26
    x = np.arange(3)
    for k, (h, color, hatch) in enumerate(series):
        counts = r["exact"][h]
        vals = [100 * c / n for c, n in zip(counts, sizes)]
        pos = x + (k - 1) * w
        ax.bar(pos, vals, w, color=color if not hatch else "white", edgecolor=color, hatch=hatch, lw=1.2,
               label=f"{h} số")
        for xp, v, c, n in zip(pos, vals, counts, sizes):
            ax.text(xp, v + 2, f"{c}/{n}", ha="center", va="bottom", fontsize=8.6, color=INK, rotation=90)
    ax.set_xticks(x, groups, fontsize=9.4)
    ax.set_ylim(0, 132)
    ax.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"], fontsize=9)
    ax.set_ylabel("dịch đúng cả câu", fontsize=9.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="x", length=0)
    ax.legend(fontsize=9, frameon=False, ncols=3, loc="upper center", bbox_to_anchor=(0.45, 1.15),
              handlelength=1.2, columnspacing=0.8, handletextpad=0.4)
    fig.tight_layout(pad=0.3)
    save(fig, G, "nlp-seq2seq-exact", source="examples/nlp/nlp-07.py run_seq2seq_experiments",
         exact={str(h): list(v) for h, v in r["exact"].items()}, sizes=list(sizes))


# ---------------------------------------------------------------- nlp-08


@figure(G)
def nlp08_alignment_fig() -> None:
    """Attention weights of the trained AttnSeq2Seq on one validation sentence, <pad> columns included."""
    r = run_checked("nlp-08", "train_and_evaluate")
    mat = r.sample_weights
    src, tgt = r.sample_src, r.sample_tgt
    for i, t in enumerate(tgt):  # the two leading source words per row, as the example printed them
        top = np.argsort(-mat[i], kind="stable")[:2]
        assert_recorded("nlp-08", f"{t}: " + ", ".join(f"{src[c]} {mat[i, c]:.2f}" for c in top))
    fig, ax = new(4.4, 3.9)
    ax.imshow(mat, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = float(mat[i, j])
            label = f"{v:.2f}".replace(".", ",") if v >= 0.005 else "0"
            ax.text(j, i, label, ha="center", va="center", fontsize=10,
                    color="white" if v > 0.6 else (INK if v >= 0.005 else "#c9c3b8"))
    ax.set_xticks(range(len(src)), src, fontsize=11, rotation=35, ha="right", rotation_mode="anchor")
    ax.set_yticks(range(len(tgt)), tgt, fontsize=11)
    ax.xaxis.tick_top()
    plt_labels = ax.get_xticklabels()
    for lab in plt_labels:
        lab.set_ha("left")
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xlabel("từ nguồn, kể cả <pad>", fontsize=11)
    ax.set_ylabel("từ đích đang viết", fontsize=11)
    fig.tight_layout(pad=0.3)
    save(fig, G, "nlp-attn-alignment", source="examples/nlp/nlp-08.py train_and_evaluate",
         src=src, tgt=tgt, weights=[[round(float(v), 4) for v in row] for row in mat])


# ---------------------------------------------------------------- nlp-09


@figure(G)
def nlp09_pieces_fig() -> None:
    """BPE pieces of the same phrase typed four ways, from the merges learned on the 40 reviews."""
    from matplotlib.font_manager import FontProperties
    from matplotlib.textpath import TextPath

    def inches(text: str, size: float) -> float:
        return TextPath((0, 0), text, size=size, prop=FontProperties(size=size)).get_extents().width / 72

    ns = example("nlp", "nlp-09")
    merges, vocab = ns["learn_bpe"](ns["build_word_freqs"](ns["TRAIN_REVIEWS"]), num_merges=1000)
    words = set(ns["build_word_freqs"](ns["TRAIN_REVIEWS"]))
    rows = []
    for label, text in ns["SPELLINGS"]:
        toks = ns["encode_text"](text, merges, vocab)
        assert_recorded("nlp-09", f"{text}: " + " ".join(toks))
        rows.append((label, toks))
    fw, row_h = 2.75, 0.66
    fh = row_h * len(rows) + 0.05
    fig, ax = new(fw, fh)
    ax.set_position([0, 0, 1, 1])
    ax.axis("off")
    ax.set_xlim(0, fw)
    ax.set_ylim(0, fh)
    tok_pt, bh, gap = 11, 0.3, 0.045
    for r, (label, toks) in enumerate(rows):
        y = fh - (r + 1) * row_h + 0.06
        ax.text(0.02, y + bh + 0.1, f"{label}: {len(toks)} mảnh", fontsize=9.4, color=MUTED, va="center")
        x = 0.02
        for tok in toks:
            shown = tok.replace("</w>", "_")
            whole = tok.endswith("</w>") and tok[:-4] in words
            edge, fill = (BLUE, BLUE_TINT) if whole else ("#bdb6aa", "white")
            w = inches(shown, tok_pt) + 0.12
            ax.add_patch(FancyBboxPatch((x, y), w, bh, boxstyle="round,pad=0,rounding_size=0.05",
                                        facecolor=fill, edgecolor=edge, linewidth=1.3 if whole else 0.8))
            ax.text(x + w / 2, y + bh / 2, shown, ha="center", va="center", fontsize=tok_pt, color=INK)
            x += w + gap
        assert x < fw, x
    save(fig, G, "nlp-bpe-pieces", source="examples/nlp/nlp-09.py learn_bpe, encode_text, SPELLINGS",
         rows=[[label, toks] for label, toks in rows], merges=len(merges))


# ---------------------------------------------------------------- nlp-10


@figure(G)
def nlp10_masks_fig() -> None:
    """Attention weights of three real positions under a two-way mask (BERT) and a causal mask (GPT)."""
    ns = example("nlp", "nlp-10")
    w_bert, w_gpt, _ = ns["mask_demo"]()
    assert_recorded("nlp-10", "BERT: " + " ".join(f"{v:.3f}" for v in w_bert[1]),
                    "GPT:  " + " ".join(f"{v:.3f}" for v in w_gpt[1]))
    rows = ["1", "2", "3"]
    cols = ["1", "2", "3", "[PAD]"]
    fig, axes = new(4.6, 2.35, ncols=2)
    for ax, w, title in zip(axes, (w_bert, w_gpt), ("BERT: nhìn hai chiều", "GPT: chỉ nhìn về trước")):
        m = w[:3]
        ax.imshow(m, cmap="Blues", vmin=0, vmax=1.1)
        for i in range(3):
            for j in range(4):
                v = float(m[i, j])
                if v == 0.0:
                    ax.add_patch(plt_rect(j, i))
                    ax.text(j, i, "che", ha="center", va="center", fontsize=8.6, color=MUTED)
                else:
                    ax.text(j, i, f"{v:.2f}".replace(".", ","), ha="center", va="center", fontsize=9.4,
                            color="white" if v > 0.6 else INK)
        ax.set_xticks(range(4), cols, fontsize=9)
        ax.set_yticks(range(3), rows, fontsize=9.4)
        ax.xaxis.tick_top()
        ax.tick_params(length=0)
        ax.set_title(title, fontsize=10.2, pad=22)
        for sp in ax.spines.values():
            sp.set_visible(False)
    axes[0].set_ylabel("vị trí đang đọc", fontsize=9.4)
    fig.supxlabel("vị trí được nhìn tới", fontsize=9.4, y=0.03)
    fig.tight_layout(pad=0.3, w_pad=1.0)
    save(fig, G, "nlp-attn-masks", source="examples/nlp/nlp-10.py mask_demo, build_attention_mask",
         bert=[[round(float(v), 4) for v in r] for r in w_bert[:3]],
         gpt=[[round(float(v), 4) for v in r] for r in w_gpt[:3]])


def plt_rect(j: int, i: int):
    from matplotlib.patches import Rectangle

    return Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor="#f1eee8", edgecolor="white", hatch="///", lw=0)


# ---------------------------------------------------------------- nlp-11


@figure(G)
def nlp11_faq_fig() -> None:
    """Scores of one test question against the 8 FAQ documents: TF-IDF and the bi-encoder after InfoNCE."""
    ns = example("nlp", "nlp-11")
    r = ns["run_faq_experiment"]()
    qi = 0
    gold = r["gold"][qi]
    names = r["names"]
    panels = (("TF-IDF với tài liệu", "TF-IDF"), ("Học InfoNCE", "InfoNCE"))
    for name, label in panels:
        sim = r["scores"][name]
        top = int(np.argmax(sim[qi]))
        rank = ns["gold_ranks"](sim, r["gold"])[qi]
        assert_recorded("nlp-11", f"{label}: hạng {rank}, đứng đầu: {names[top]} {sim[qi, top]:.2f}")
    assert_recorded("nlp-11", f"Hỏi: {r['queries'][qi]}")
    fig, axes = new(4.8, 2.9, ncols=2)
    y = np.arange(len(names))[::-1]
    for ax, (name, label) in zip(axes, (("TF-IDF với tài liệu", "TF-IDF"), ("Học InfoNCE", "Bi-encoder sau InfoNCE"))):
        vals = r["scores"][name][qi]
        colors = [ORANGE if i == gold else BLUE for i in range(len(names))]
        ax.barh(y, vals, color=colors, height=0.66)
        ax.axvline(0, color=MUTED, lw=0.8)
        span = 0.36 if name.startswith("TF") else 0.95
        for yi, v in zip(y, vals):
            txt = f"{v:.2f}".replace(".", ",").replace("-", "\u2212")
            ax.text(v + (0.025 if v >= 0 else -0.025) * span, yi, txt, va="center",
                    ha="left" if v >= 0 else "right", fontsize=8.2, color=INK)
        ax.set_title(label, fontsize=9.8)
        ax.tick_params(axis="x", labelsize=8)
        ax.tick_params(axis="y", length=0)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
    tf = r["scores"]["TF-IDF với tài liệu"][qi]
    bi = r["scores"]["Học InfoNCE"][qi]
    axes[0].set_xlim(0, max(tf) * 1.45)
    lo, hi = float(min(bi)), float(max(bi))
    axes[1].set_xlim(min(lo, 0) * 1.5, hi * 1.45)
    axes[0].set_xticks([0, 0.1, 0.2, 0.3], ["0", "0,1", "0,2", "0,3"])
    axes[1].set_xticks([-0.25, 0, 0.25], ["\u22120,25", "0", "0,25"])
    axes[0].set_yticks(y, names, fontsize=8.8)
    axes[1].set_yticks(y, [""] * len(names))
    from matplotlib.patches import Patch

    fig.legend(handles=[Patch(color=ORANGE, label="tài liệu đúng"), Patch(color=BLUE, label="tài liệu khác")],
               loc="lower center", ncol=2, fontsize=8.4, frameon=False, bbox_to_anchor=(0.55, -0.02))
    fig.tight_layout(pad=0.3, w_pad=0.8, rect=(0, 0.07, 1, 1))
    save(fig, G, "nlp-faq-scores", source="examples/nlp/nlp-11.py run_faq_experiment, câu thử đầu tiên",
         query=r["queries"][qi], tfidf=[round(float(v), 4) for v in tf], infonce=[round(float(v), 4) for v in bi])


# ---------------------------------------------------------------- nlp-12


@figure(G)
def nlp12_probs_fig() -> None:
    """P(praise) of every distinct review with its whole near-duplicate group held out, and of 14 new reviews."""
    ns = example("nlp", "nlp-12")
    r = ns["run_project"]()
    hold, labels = r["holdout"], r["labels"]
    ch, ch_labels = r["ch_probs"], r["ch_labels"]
    n = len(labels)
    assert_recorded("nlp-12", f"TF-IDF + LogReg: {int(((hold >= 0.5).astype(int) == labels).sum())}/{n}",
                    f"P(khen) từ {hold.min():.2f} đến {hold.max():.2f}",
                    f"P(khen) từ {ch.min():.2f} đến {ch.max():.2f}")
    fig, ax = new(4.6, 2.8)
    rows = [
        (3.5, hold[labels == 1], "khen"), (2.9, hold[labels == 0], "chê"),
        (1.05, ch[ch_labels == 1], "khen"), (0.45, ch[ch_labels == 0], "chê"),
    ]
    for yv, vals, lab in rows:
        if lab == "khen":
            ax.scatter(vals, np.full(len(vals), yv), s=34, marker="o", color=BLUE, edgecolor="white", lw=0.6,
                       zorder=3)
        else:
            ax.scatter(vals, np.full(len(vals), yv), s=30, marker="s", color=ORANGE, edgecolor="white", lw=0.6,
                       zorder=3)
        ax.text(0.205, yv, lab, va="center", ha="left", fontsize=8.6, color=MUTED)
    ax.axvline(0.5, color=INK, lw=0.9, ls="--", zorder=1)
    ax.text(0.51, 2.25, "đoán khen \u2192", fontsize=8.4, color=INK, va="center")
    ax.text(0.49, 2.25, "\u2190 đoán chê", fontsize=8.4, color=INK, va="center", ha="right")
    ax.text(0.205, 4.1, f"{n} câu, để riêng cả nhóm", fontsize=8.8, color=INK, va="center", weight="bold")
    ax.text(0.205, 1.65, f"{len(ch)} câu thử mới", fontsize=8.8, color=INK, va="center", weight="bold")
    ax.set_xlim(0.2, 0.8)
    ax.set_ylim(0.05, 4.4)
    ax.set_yticks([])
    ax.set_xticks([0.3, 0.4, 0.5, 0.6, 0.7], ["0,3", "0,4", "0,5", "0,6", "0,7"])
    ax.tick_params(axis="x", labelsize=8.4)
    ax.set_xlabel("P(khen) mô hình đưa ra", fontsize=9)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout(pad=0.3)
    save(fig, G, "nlp-review-probs", source="examples/nlp/nlp-12.py run_project",
         holdout=[round(float(v), 4) for v in hold], challenge=[round(float(v), 4) for v in ch])
