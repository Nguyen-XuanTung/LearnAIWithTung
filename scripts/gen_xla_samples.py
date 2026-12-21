"""Export the sample photos used by the Image Processing figures and lab.

Run once (needs scikit-image, which is not a runtime dependency):
    .venv/Scripts/python.exe -m pip install scikit-image
    .venv/Scripts/python.exe scripts/gen_xla_samples.py

Every image comes from the scikit-image data set with a licence that allows reuse.
The licence of each file is written to public/images/xla/samples/LICENSES.md.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "public" / "images" / "xla" / "samples"

# name -> (skimage function, max side, licence line)
SAMPLES: dict[str, tuple[str, int, str]] = {
    "astronaut": ("astronaut", 320, "NASA, Eileen Collins. No known copyright restrictions, public domain."),
    "coffee": ("coffee", 360, "Rachel Michetti, courtesy of Pikolo Espresso Bar. CC0."),
    "chelsea": ("chelsea", 360, "Stefan van der Walt. CC0."),
    "retina": ("retina", 320, "Mikael Häggström, Wikimedia Commons. CC0 1.0."),
    "ihc": ("immunohistochemistry", 320, "Immunohistochemistry (IHC) staining. No known copyright restrictions."),
    "rocket": ("rocket", 360, "SpaceX. Released into the public domain."),
    "horse": ("horse", 320, "Andreas Preuss (marauder), openclipart. CC0."),
    "clock": ("clock", 360, "Stefan van der Walt (motion-blurred clock). Public domain."),
    "brick": ("brick", 256, "CC0Textures, Bricks25. CC0."),
}


def resize(arr: np.ndarray, max_side: int) -> Image.Image:
    img = Image.fromarray(arr)
    w, h = img.size
    scale = max_side / max(w, h)
    if scale < 1:
        img = img.resize((round(w * scale), round(h * scale)), Image.Resampling.LANCZOS)
    return img


def main() -> None:
    import skimage.data as data  # imported here so the rest of the repo never needs it

    OUT.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Ảnh mẫu cho môn Xử lý ảnh",
        "",
        "Các ảnh dưới đây lấy từ bộ dữ liệu của scikit-image, thu nhỏ bằng `scripts/gen_xla_samples.py`.",
        "",
        "| Tệp | Nguồn và giấy phép |",
        "|---|---|",
    ]
    for name, (func, max_side, licence) in SAMPLES.items():
        arr = getattr(data, func)()
        if arr.dtype == bool:
            arr = (arr == 0).astype(np.uint8) * 255  # horse: white shape on black, as the book draws objects
        img = resize(arr, max_side)
        if name == "horse":
            img = img.point(lambda v: 255 if v >= 128 else 0)
        img.save(OUT / f"{name}.png", optimize=True)
        lines.append(f"| {name}.png | {licence} |")
        print(name, img.size, img.mode)
    lines += [
        "| ../camera.png | Lav Varshney. CC0. |",
        "| ../coins.png | Brooklyn Museum Collection. No known copyright restrictions. |",
        "",
    ]
    (OUT / "LICENSES.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
