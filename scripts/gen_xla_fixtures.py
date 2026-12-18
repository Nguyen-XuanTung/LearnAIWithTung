"""Reference numbers for the Xử lý ảnh simulations (src/sims/math/xla.ts).

tests/unit/xla-sims.test.ts compares the TypeScript math with this file.

Run:  .venv\\Scripts\\python.exe scripts/gen_xla_fixtures.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "tests" / "fixtures" / "xla_reference.json"
CAMERA = np.asarray(Image.open(ROOT / "public/images/xla/camera.png").convert("L"), dtype=float)


def quantize(x: np.ndarray, levels: int, m: float = 255.0) -> np.ndarray:
    k = np.minimum(np.floor(np.asarray(x, dtype=float) * levels / m).astype(int) + 1, levels)
    return m * k / levels - m / (2 * levels)


def sampling_section() -> dict:
    xs = list(range(0, 256, 5)) + [255]
    q8 = np.floor(quantize(CAMERA, 8) + 0.5)
    step = 4
    sampled = CAMERA[::step, ::step].repeat(step, 0).repeat(step, 1)
    freqs = [0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0, 1.2, 1.45]
    return {
        "xs": xs,
        "q8": quantize(xs, 8).tolist(),
        "q3": quantize(xs, 3).tolist(),
        "cameraQ8Sum": float(q8.sum()),
        "cameraQ8Levels": int(len(np.unique(q8))),
        "cameraSample4Sum": float(sampled.sum()),
        "cameraSample4Row37": sampled[37, :40].tolist(),
        "aliasFreqs": freqs,
        "alias": [abs(f - round(f)) if abs(f - round(f) - 0.5) > 1e-9 else 0.5 for f in freqs],
    }


def to_byte(x):
    return np.clip(np.floor(np.asarray(x, dtype=float) + 0.5), 0, 255).astype(int)


def point_section() -> dict:
    """Point operations with L = 256: (3.12), (3.13) with c = 255^(1-gamma), (4.13), (4.14), (4.15)."""
    f = np.arange(256, dtype=float)
    L = 256

    def stretch(r1, s1, r2, s2):
        low = s1 * f / r1 if r1 > 0 else np.zeros_like(f)
        mid = (f - r1) / (r2 - r1) * (s2 - s1) + s1 if r2 > r1 else np.full_like(f, s2)
        high = (f - r2) / (L - r2) * (L - s2) + s2
        return np.where(f <= r1, low, np.where(f <= r2, mid, high))

    inside = (f > 100) & (f < 210)
    return {
        "negative": to_byte(255 - f).tolist(),
        "gamma04": to_byte(255 ** 0.6 * f ** 0.4).tolist(),
        "gamma25": to_byte(255 ** -1.5 * f ** 2.5).tolist(),
        "stretchA": to_byte(stretch(100, 30, 150, 220)).tolist(),
        "stretchB": to_byte(stretch(80, 0, 160, 255)).tolist(),
        "threshold128": np.where(f > 128, 255, 0).tolist(),
        "sliceKeep": np.where(inside, 255, f).astype(int).tolist(),
        "sliceZero": np.where(inside, 255, 0).tolist(),
    }


def count_regions(b: np.ndarray) -> dict:
    """4-connected white regions, and black regions that do not touch the border."""
    from scipy import ndimage

    objects = ndimage.label(b)[1]
    lab, n = ndimage.label(~b)
    border = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))) - {0}
    return {"objects": int(objects), "holes": int(n - len(border))}


def morph_section() -> dict:
    from scipy import ndimage

    ses = {
        "square3": np.ones((3, 3), bool),
        "cross3": np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], bool),
        "diamond5": np.array([[0, 0, 1, 0, 0], [0, 1, 1, 1, 0], [1, 1, 1, 1, 1], [0, 1, 1, 1, 0], [0, 0, 1, 0, 0]], bool),
    }
    e = lambda a, b: ndimage.binary_erosion(a, structure=b, border_value=0)
    d = lambda a, b: ndimage.binary_dilation(a, structure=b, border_value=0)
    ops = {
        "erode": e,
        "dilate": d,
        "open": lambda a, b: d(e(a, b), b),
        "close": lambda a, b: e(d(a, b), b),
        "open-close": lambda a, b: e(d(d(e(a, b), b), b), b),
    }
    rng = np.random.default_rng(5)
    grid = rng.random((12, 12)) < 0.45
    coins = np.asarray(Image.open(ROOT / "public/images/xla/coins.png").convert("L"), dtype=float) > 106
    out = {"grid": grid.astype(int).tolist(), "gridResults": {}, "coins": {"threshold": 106, "base": count_regions(coins)}}
    for sn, se in ses.items():
        for on, fn in ops.items():
            out["gridResults"][f"{sn}/{on}"] = fn(grid, se).astype(int).tolist()
            r = fn(coins, se)
            out["coins"][f"{sn}/{on}"] = {"sum": int(r.sum()), **count_regions(r)}
    return out


def fourier_section() -> dict:
    f = [1.0, 3, 5, 3, 0, 2, 7, 1, 4, 4, 2, 6, 0, 1, 3, 2]
    big = np.fft.fft(f)
    keep = np.array([u <= 3 or u >= 13 for u in range(16)])
    recon = np.fft.ifft(np.where(keep, big, 0)).real
    spec = np.fft.fft2(CAMERA)
    m, n = CAMERA.shape
    uu = np.minimum(np.arange(m), m - np.arange(m))[:, None]
    vv = np.minimum(np.arange(n), n - np.arange(n))[None, :]
    lowpass = np.fft.ifft2(spec * (np.hypot(uu, vv) <= 30)).real
    return {
        "f": f,
        "re": big.real.tolist(),
        "im": big.imag.tolist(),
        "recon3": recon.tolist(),
        "cameraF00": float(spec[0, 0].real),
        "cameraF": {f"{u},{v}": [float(spec[u, v].real), float(spec[u, v].imag)] for u, v in [(1, 0), (0, 1), (3, 5), (17, 200), (128, 128)]},
        "cameraIdealLp30Sum": float(lowpass.sum()),
        "cameraIdealLp30Row100": lowpass[100, :32].tolist(),
    }


def main() -> None:
    data = {"sampling": sampling_section(), "point": point_section(), "morph": morph_section(), "fourier": fourier_section()}
    OUT.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
