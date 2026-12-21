"""Reference numbers for the Xử lý ảnh simulations (src/sims/math/xla.ts).

tests/unit/xla-sims.test.ts compares the TypeScript math with this file.

Run:  .venv\\Scripts\\python.exe scripts/gen_xla_fixtures.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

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


def freq_filter_section() -> dict:
    m, n = CAMERA.shape
    uu = np.minimum(np.arange(m), m - np.arange(m))[:, None]
    vv = np.minimum(np.arange(n), n - np.arange(n))[None, :]
    d = np.hypot(uu, vv)
    spec = np.fft.fft2(CAMERA)
    with np.errstate(divide="ignore", invalid="ignore"):
        filters = {
            "lowpass/ideal/30": (d <= 30).astype(float),
            "lowpass/butterworth/30/2": 1 / (1 + (d / 30) ** 4),
            "lowpass/gaussian/30": np.exp(-(d**2) / 1800),
            "highpass/ideal/30": 1 - (d <= 30).astype(float),
            "highpass/butterworth/30/2": 1 - 1 / (1 + (d / 30) ** 4),
            "highpass/gaussian/30": 1 - np.exp(-(d**2) / 1800),
            "bandreject/ideal/60/6": np.where((d >= 57) & (d <= 63), 0.0, 1.0),
            "bandreject/butterworth/60/6/2": np.where(d == 60, 0.0, 1 / (1 + ((d * 6) / (d**2 - 3600)) ** 4)),
            "bandreject/gaussian/60/6": np.where(d == 0, 1.0, 1 - np.exp(-0.5 * ((d**2 - 3600) / (d * 6)) ** 2)),
        }
    x = np.arange(m)[:, None]
    y = np.arange(n)[None, :]
    noisy = CAMERA + 40 * np.cos(2 * np.pi * (36 * x + 48 * y) / 256)
    noisy_spec = np.fft.fft2(noisy)
    power = np.abs(spec) ** 2
    out = {}
    for key, h in filters.items():
        src = noisy_spec if key.startswith("bandreject") else spec
        res = np.fft.ifft2(src * h).real
        out[key] = {
            "row77": res[77, 100:120].tolist(),
            "rmse": float(np.sqrt(np.mean((res - CAMERA) ** 2))),
            "energy": float(100 * (power * h**2).sum() / power.sum()),
        }
    return out


def gaussian_noise(shape, sigma, seed=23):
    """Same generator as src/sims/math/image.ts mulberry32 + Box-Muller."""
    import math

    state = seed & 0xFFFFFFFF
    imul = lambda a, b: (a * b) & 0xFFFFFFFF
    out = np.empty(shape[0] * shape[1])
    vals = []
    for i in range(out.size * 2):
        state = (state + 0x6D2B79F5) & 0xFFFFFFFF
        t = state
        t = imul(t ^ (t >> 15), t | 1)
        t ^= (t + imul(t ^ (t >> 7), t | 61)) & 0xFFFFFFFF
        vals.append(((t ^ (t >> 14)) & 0xFFFFFFFF) / 4294967296)
    for i in range(out.size):
        u1 = max(vals[2 * i], 1e-12)
        out[i] = sigma * math.sqrt(-2 * math.log(u1)) * math.cos(2 * math.pi * vals[2 * i + 1])
    return out.reshape(shape)


def wiener_section() -> dict:
    m, n = CAMERA.shape
    uu = np.minimum(np.arange(m), m - np.arange(m))[:, None]
    vv = np.minimum(np.arange(n), n - np.arange(n))[None, :]
    d = np.hypot(uu, vv)
    h = np.exp(-0.0025 * (d**2) ** (5 / 6))
    noise = gaussian_noise((m, n), 2.0)
    g = np.fft.ifft2(np.fft.fft2(CAMERA) * h).real + noise
    G = np.fft.fft2(g)
    rm = lambda a: float(np.sqrt(np.mean((a - CAMERA) ** 2)))
    out = {"noise5": noise.ravel()[:5].tolist(), "degradedRmse": rm(g), "degradedRow50": g[50, 60:80].tolist()}
    for k in (1e-4, 1e-3, 1e-2, 1e-1):
        r = np.fft.ifft2(G * h / (h * h + k)).real
        out[f"wiener{k:g}"] = {"rmse": rm(r), "row50": r[50, 60:80].tolist()}
    g0 = np.fft.ifft2(np.fft.fft2(CAMERA) * h).real
    out["inverseNoiseFree"] = rm(np.fft.ifft2(np.fft.fft2(g0) / h).real)
    return out


def color_section() -> dict:
    """RGB to HSI with (5.2)-(5.4) and YCbCr with (5.15)-(5.16), computed with numpy only."""
    rng = np.random.default_rng(3)
    cols = np.vstack([np.eye(3), 1 - np.eye(3), [[0.8, 0.4, 0.2], [0.2, 0.7, 0.4], [0.3, 0.2, 0.9], [0.9, 0.1, 0.6]], rng.random((12, 3))])
    r, g, b = cols.T
    i = cols.mean(1)
    s = 1 - 3 * cols.min(1) / cols.sum(1)
    theta = np.degrees(np.arccos(np.clip(0.5 * ((r - g) + (r - b)) / np.sqrt((r - g) ** 2 + (r - b) * (g - b)), -1, 1)))
    h = np.where(b <= g, theta, 360 - theta)
    kr, kb = 0.299, 0.114
    y = kr * r + (1 - kr - kb) * g + kb * b
    return {
        "rgb": cols.tolist(),
        "hsi": np.stack([h, s, i], 1).tolist(),
        "ycbcr": np.stack([y, 0.5 / (1 - kb) * (b - y), 0.5 / (1 - kr) * (r - y)], 1).tolist(),
    }


EDGE_K = {
    "roberts": ([[0, 0, 0], [0, -1, 0], [0, 0, 1]], [[0, 0, 0], [0, 0, -1], [0, 1, 0]]),
    "prewitt": ([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], [[-1, -1, -1], [0, 0, 0], [1, 1, 1]]),
    "sobel": ([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], [[-1, -2, -1], [0, 0, 0], [1, 2, 1]]),
    "laplace4": ([[0, -1, 0], [-1, 4, -1], [0, -1, 0]],),
    "laplace8": ([[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]],),
}


def edge_strength(img, op):
    ks = [np.array(k, dtype=float) for k in EDGE_K[op]]
    g = [ndimage.correlate(img, k, mode="nearest") for k in ks]
    return np.abs(g[0]) if len(g) == 1 else np.hypot(g[0], g[1])


def canny_ref(img, low, high, sigma=1.4):
    ax = np.arange(-2, 3)
    gk = np.exp(-(ax[:, None] ** 2 + ax[None, :] ** 2) / (2 * sigma**2))
    smooth = ndimage.correlate(img, gk / gk.sum(), mode="nearest")
    gx = ndimage.correlate(smooth, np.array(EDGE_K["sobel"][0], float), mode="nearest")
    gy = ndimage.correlate(smooth, np.array(EDGE_K["sobel"][1], float), mode="nearest")
    mag = np.hypot(gx, gy)
    sector = np.floor(np.degrees(np.arctan2(gy, gx)) % 180 / 45 + 0.5).astype(int) % 4
    steps = [(0, 1), (1, 1), (1, 0), (1, -1)]
    h, w = img.shape
    thin = np.zeros_like(mag)
    for r in range(1, h - 1):
        for c in range(1, w - 1):
            dr, dc = steps[sector[r, c]]
            m = mag[r, c]
            if m >= mag[r + dr, c + dc] and m >= mag[r - dr, c - dc]:
                thin[r, c] = m
    labels, n = ndimage.label(thin >= low, structure=np.ones((3, 3)))
    keep = np.zeros(n + 1, bool)
    keep[np.unique(labels[thin >= high])] = True
    keep[0] = False
    return mag, thin, int((thin >= high).sum()), keep[labels]


def edge_section() -> dict:
    noisy = CAMERA + gaussian_noise(CAMERA.shape, 10.0)
    out = {}
    for name, img in (("clean", CAMERA), ("noisy10", noisy)):
        sec = {}
        for op in EDGE_K:
            s = edge_strength(img, op)
            sec[op] = {"sum": float(s.sum()), "row90": s[90, 100:116].tolist(), "frac20": float((s >= 0.2 * s.max()).mean())}
        mag, thin, strong, edges = canny_ref(img, 60, 150)
        sec["canny"] = {"magSum": float(mag.sum()), "thinCount": int((thin > 0).sum()), "strong": strong, "edges": int(edges.sum())}
        out[name] = sec
    return out


def within_variance(hist):
    levels = np.arange(len(hist))
    p = hist / hist.sum()
    out = np.full(len(hist), np.nan)
    for a in range(len(hist) - 1):
        po, pb = p[: a + 1].sum(), p[a + 1 :].sum()
        if po == 0 or pb == 0:
            continue
        mo = (levels[: a + 1] * p[: a + 1]).sum() / po
        mb = (levels[a + 1 :] * p[a + 1 :]).sum() / pb
        out[a] = (((levels[: a + 1] - mo) ** 2) * p[: a + 1]).sum() + (((levels[a + 1 :] - mb) ** 2) * p[a + 1 :]).sum()
    return out


def segment_section() -> dict:
    hand = np.array([3, 7, 5, 1, 2, 6, 8, 4])
    r, c = np.mgrid[0:256, 0:256]
    truth = (r - 128) ** 2 + (c - 128) ** 2 <= 70**2
    clean = np.where(truth, 160.0, 90.0)
    disks = {}
    for sigma in (10, 25, 40):
        noisy = np.clip(np.floor(clean + gaussian_noise(clean.shape, sigma) + 0.5), 0, 255)
        smooth = np.clip(np.floor(ndimage.correlate(noisy, np.ones((5, 5)) / 25, mode="nearest") + 0.5), 0, 255)
        for key, img in ((f"{sigma}", noisy), (f"{sigma}s", smooth)):
            h = np.bincount(img.astype(int).ravel(), minlength=256)
            a = int(np.nanargmin(within_variance(h)))
            disks[key] = {"sum": float(img.sum()), "best": a, "error": float(((img > a) != truth).mean())}
    coins = np.asarray(Image.open(ROOT / "public/images/xla/coins.png").convert("L"))
    w = within_variance(np.bincount(coins.ravel(), minlength=256))
    return {
        "hand": {"hist": hand.tolist(), "w": [None if np.isnan(v) else float(v) for v in within_variance(hand)]},
        "disk": disks,
        "coins": {
            "best": int(np.nanargmin(w)),
            "w": {str(a): float(w[a]) for a in (50, 106, 200)},
            "regions": {str(t): int(ndimage.label(coins > t)[1]) for t in (80, 106, 140)},
        },
    }


def coding_section() -> dict:
    """Huffman and arithmetic coding, using the functions of examples/image-processing/xla-45.py
    (entropy, huffman) and xla-46.py (arithmetic, binary_code)."""
    import contextlib
    import importlib.util
    import io
    from collections import Counter
    from fractions import Fraction
    from types import SimpleNamespace

    def load(lesson: str):
        spec = importlib.util.spec_from_file_location(lesson.replace("-", ""), ROOT / f"examples/image-processing/{lesson}.py")
        module = importlib.util.module_from_spec(spec)
        with contextlib.redirect_stdout(io.StringIO()):
            spec.loader.exec_module(module)
        return module

    huff, arith = load("xla-45"), load("xla-46")
    mod = SimpleNamespace(entropy=huff.entropy, huffman=huff.huffman,
                          arithmetic=arith.arithmetic, binary_code=arith.binary_code)
    out = {}
    for text in ("aaabbab", "bca", "abracadabra", "xu ly anh so", "mississippi river", "a", "aaaaaaab", "aaaaaaaaaaaaaaab", "aaaaaaaa"):
        counts = Counter(text)
        n = len(text)
        steps = mod.arithmetic(text, {k: Fraction(v, n) for k, v in counts.items()})
        lo, hi = steps[-1][1], steps[-1][2]
        out[text] = {
            "codes": mod.huffman(dict(counts)),
            "entropy": mod.entropy([v / n for v in counts.values()]),
            "low": [str(lo.numerator), str(lo.denominator)],
            "high": [str(hi.numerator), str(hi.denominator)],
            "bits": mod.binary_code(lo, hi),
        }
    return out


def jpeg_section() -> dict:
    """DCT, quantization and reconstruction, using the functions of examples/image-processing/xla-14.py."""
    import contextlib
    import importlib.util
    import io

    spec = importlib.util.spec_from_file_location("xla14", ROOT / "examples/image-processing/xla-14.py")
    mod = importlib.util.module_from_spec(spec)
    with contextlib.redirect_stdout(io.StringIO()):
        spec.loader.exec_module(mod)
    blocks = {}
    for r, c in ((4, 28), (29, 24), (10, 10), (19, 2)):
        b = CAMERA[8 * r : 8 * r + 8, 8 * c : 8 * c + 8]
        for qs in (1, 4):
            out = mod.jpeg_block(b, qs)
            blocks[f"{r},{c},{qs}"] = {"F": out["F"].tolist(), "Fq": out["Fq"].astype(int).tolist(), "rec": out["rec"].astype(int).tolist()}
    whole = {}
    for qs in (0.5, 1, 2, 4, 8):
        rec = np.zeros_like(CAMERA)
        zeros = 0
        for r in range(0, 256, 8):
            for c in range(0, 256, 8):
                out = mod.jpeg_block(CAMERA[r : r + 8, c : c + 8], qs)
                rec[r : r + 8, c : c + 8] = out["rec"]
                zeros += int((out["Fq"] == 0).sum())
        whole[str(qs)] = {"sum": float(rec.sum()), "zeros": zeros, "rmse": float(np.sqrt(((rec - CAMERA) ** 2).mean()))}
    return {"A4": mod.dct_matrix(4).tolist(), "zigzag4": [list(t) for t in mod.zigzag(4)], "zigzag8": [list(t) for t in mod.zigzag(8)], "blocks": blocks, "whole": whole}


def main() -> None:
    data = {
        "jpeg": jpeg_section(),
        "coding": coding_section(),
        "segment": segment_section(),
        "edge": edge_section(),
        "color": color_section(),
        "wiener": wiener_section(),
        "sampling": sampling_section(),
        "point": point_section(),
        "morph": morph_section(),
        "fourier": fourier_section(),
        "freqFilter": freq_filter_section(),
    }
    OUT.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
