"""Shared style and registry for lesson figures outside the Xử lý ảnh course.

Each group module (ml.py, dl.py, ...) registers functions with @figure(group). A function draws one or
more PNG files with matplotlib from real computation (NumPy, scikit-learn, PyTorch) on seeded or
hand-written data, and records what it computed with save(). gen_figures.py runs the groups.

Design for phones: one image is about 4.6 x 3.2 inches, saved at 200 dpi (920 x 640 px). Shown at
340 px wide on a phone, 12 pt text is still about 12 px. Use few words in the image; the caption in
the lesson says what to look at.
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import ScalarFormatter  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "public" / "images" / "fig"
MANIFEST = OUT / "figures.json"

# Site tokens (src/styles/index.css): --data-1 blue circles, --data-2 orange squares, --data-3 green.
BLUE = "#257de0"
ORANGE = "#f47230"
GREEN = "#2f9e6e"
INK = "#1c1b19"
MUTED = "#7d7870"
GRID = "#ebe8e1"
BLUE_TINT = "#dbe9fa"
ORANGE_TINT = "#fde4d6"
GREEN_TINT = "#dcefe6"
RED = "#b42318"

W, H = 4.6, 3.2  # inches, one image

GROUPS: dict[str, list[Callable[[], None]]] = {}
META: dict[str, dict[str, object]] = {}


def figure(group: str) -> Callable[[Callable[[], None]], Callable[[], None]]:
    """Register a figure function. The site style is reset before each one runs, so a figure looks the
    same whether its group runs alone or after other groups, even when it calls plt.subplots itself."""

    def deco(fn: Callable[[], None]) -> Callable[[], None]:
        def run() -> None:
            plt.rcdefaults()
            style()
            fn()

        run.__name__ = fn.__name__
        GROUPS.setdefault(group, []).append(run)
        return fn

    return deco


def style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 12,
            "axes.titlesize": 12.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 11.5,
            "axes.labelcolor": INK,
            "axes.edgecolor": "#b8b2a7",
            "axes.linewidth": 0.9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "grid.color": GRID,
            "xtick.labelsize": 10.5,
            "ytick.labelsize": 10.5,
            "xtick.color": "#4b4741",
            "ytick.color": "#4b4741",
            "text.color": INK,
            "legend.fontsize": 10.5,
            "legend.frameon": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "lines.linewidth": 2.0,
            "svg.hashsalt": "learnaiwithtung",
        }
    )


def new(w: float = W, h: float = H, **kw: object):
    style()
    return plt.subplots(figsize=(w, h), **kw)


class _CommaScalarFormatter(ScalarFormatter):
    """Matplotlib's default tick labels with a comma decimal, as Vietnamese text writes 0,5."""

    def __call__(self, x, pos=None):  # noqa: D401
        return super().__call__(x, pos).replace(".", ",")

    def get_offset(self):
        return super().get_offset().replace(".", ",")


def comma_ticks(fig) -> None:
    """Give every axis that still uses the default number formatter comma decimals."""
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            old = axis.get_major_formatter()
            if type(old) is ScalarFormatter:
                new_fmt = _CommaScalarFormatter(useOffset=old.get_useOffset(), useMathText=old.get_useMathText())
                new_fmt.set_scientific(old._scientific)
                new_fmt.set_powerlimits(old._powerlimits)
                axis.set_major_formatter(new_fmt)


def save(fig, group: str, name: str, **meta: object) -> str:
    """Write public/images/fig/<group>/<name>.png and remember what it shows."""
    path = OUT / group / f"{name}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    comma_ticks(fig)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=200, bbox_inches="tight", pad_inches=0.06, metadata={"Software": None})
    plt.close(fig)
    img = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
    # Charts use few colours: a 128-colour palette keeps edges smooth and files small.
    img = img.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    out = io.BytesIO()
    img.save(out, format="PNG", optimize=True)
    path.write_bytes(out.getvalue())
    rel = f"/images/fig/{group}/{name}.png"
    META[rel] = {"size": list(img.size), **meta}
    return rel


def example(course: str, lesson: str) -> dict:
    """Load a lesson's verified example without running main(), so a figure computes what the lesson prints."""
    import contextlib
    import runpy

    with contextlib.redirect_stdout(io.StringIO()):
        return runpy.run_path(str(ROOT / "examples" / course / f"{lesson}.py"))


def pct(v: float, digits: int = 1) -> str:
    """Comma decimal for labels inside figures: 0.9333 -> 93,3%, 1.0 -> 100%."""
    text = f"{v * 100:.{digits}f}"
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text.replace(".", ",") + "%"


def write_manifest(groups: list[str]) -> None:
    old = json.loads(MANIFEST.read_text(encoding="utf-8")) if MANIFEST.exists() else {}
    keep = {k: v for k, v in old.items() if k.split("/")[3] not in groups}
    keep.update(META)
    MANIFEST.write_text(json.dumps(dict(sorted(keep.items())), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def vn(v: float, digits: int = 2) -> str:
    """Comma decimal, minus sign, trailing zeros dropped: -1.0 -> −1, 1.87 -> 1,87."""
    s = f"{v:.{digits}f}"
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    if s in ("-0", ""):
        s = "0"
    return s.replace("-", "−").replace(".", ",")
