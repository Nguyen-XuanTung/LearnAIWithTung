"""Figures for Computer Vision lessons.

Pictures come from public/images/xla/samples/ (scikit-image data, licences in LICENSES.md there) or are
drawn by code. Every processed panel is the output of the lesson's own example functions.
"""

from __future__ import annotations

import contextlib
import io
import json

import numpy as np
from PIL import Image

from . import ROOT, example, figure, new, save

G = "cv"
SAMPLES = ROOT / "public" / "images" / "xla" / "samples"


def recorded_stdout(lesson: str) -> str:
    """stdout of a lesson's example as verify_examples.py recorded it."""
    path = ROOT / "src" / "generated" / "examples" / f"{lesson}.json"
    return json.loads(path.read_text(encoding="utf-8"))["stdout"]


def run_checked(lesson: str, fn_name: str, *args: object) -> object:
    """Call one function of the lesson's example and check that every line it prints was recorded."""
    ns = example("computer-vision", lesson)
    out = recorded_stdout(lesson)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        res = ns[fn_name](*args)
    for line in buf.getvalue().splitlines():
        if line.strip():
            assert line in out, line
    return res


def sample(name: str) -> np.ndarray:
    """A licensed sample picture as an (H, W, 3) uint8 RGB array."""
    return np.array(Image.open(SAMPLES / name).convert("RGB"))


# ---------------------------------------------------------------- cv-01


@figure(G)
def cv01_channels_fig() -> None:
    """A photo, the same bytes shown as BGR, channel 0 after permute and after a wrong reshape."""
    run_checked("cv-01", "main")
    ns = example("computer-vision", "cv-01")
    img = sample("coffee.png")
    bgr = img[:, :, ::-1]  # what cv2.imread hands back for the same file
    right = ns["to_nchw"](img)[0, 0].numpy()
    wrong = ns["wrong_reshape_nchw"](img)[0, 0].numpy()
    assert right.shape == wrong.shape == img.shape[:2]

    panels = [
        (img, "ảnh RGB (H, W, 3)", None),
        (bgr, "BGR hiện như RGB", None),
        (right, "kênh 0 sau permute", "gray"),
        (wrong, "kênh 0 sau reshape sai", "gray"),
    ]
    fig, axes = new(3.9, 3.2, nrows=2, ncols=2)
    for ax, (data, title, cmap) in zip(axes.ravel(), panels):
        if cmap:
            ax.imshow(data, cmap=cmap, vmin=0, vmax=1, interpolation="nearest")
        else:
            ax.imshow(data, interpolation="nearest")
        ax.set_title(title, fontsize=9.5, fontweight="normal")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.tight_layout()
    save(fig, G, "cv-image-channels", source="public/images/xla/samples/coffee.png (Rachel Michetti, CC0)",
         shape=list(img.shape))
