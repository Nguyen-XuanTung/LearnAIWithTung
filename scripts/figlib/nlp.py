"""Figures for the NLP lessons.

Every number comes from the lesson's own example functions; run_checked asserts that each line the
function prints is in the stdout recorded by verify_examples.py.
"""

from __future__ import annotations

import contextlib
import io
import json
import unicodedata

from matplotlib.patches import FancyBboxPatch

from . import BLUE, BLUE_TINT, INK, MUTED, ORANGE, ORANGE_TINT, ROOT, example, figure, new, save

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
