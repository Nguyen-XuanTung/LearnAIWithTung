"""Reference numbers for the pilot lessons, computed with numpy / scipy / torch.

The TypeScript simulations in src/sims/math/ are tested against this file
(tests/unit/pilot-sims.test.ts), and every number quoted in the lesson prose
for xla-03, xla-04, xla-07, ml-07 and dl-07 comes from here.

Run:  .venv\\Scripts\\python.exe scripts/gen_pilot_fixtures.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import ndimage

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "tests" / "fixtures" / "pilot_reference.json"

# BT 3.2, tr.85 (checked against the rendered page).
BT32 = np.array(
    [
        [1, 2, 1, 2, 1, 1],
        [1, 3, 3, 2, 3, 1],
        [1, 5, 6, 5, 5, 1],
        [2, 5, 7, 7, 4, 2],
        [1, 3, 3, 2, 3, 1],
        [1, 2, 1, 1, 1, 2],
    ],
    dtype=float,
)


def round_half_up(x: np.ndarray) -> np.ndarray:
    return np.floor(np.asarray(x) + 0.5 + 1e-12)


def window_section() -> dict:
    box = np.ones((3, 3))
    sum_replicate = ndimage.correlate(BT32, box, mode="nearest")
    sum_zero = ndimage.correlate(BT32, box, mode="constant", cval=0.0)

    # Asymmetric window: -1 at the centre, +1 on the right (a horizontal difference).
    diff = np.array([[0, 0, 0], [0, -1, 1], [0, 0, 0]], dtype=float)
    corr = ndimage.correlate(BT32, diff, mode="nearest")
    conv = ndimage.convolve(BT32, diff, mode="nearest")

    gauss = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], dtype=float) / 16.0
    return {
        "image": BT32.tolist(),
        "meanSumReplicate": sum_replicate.tolist(),
        "meanSumZero": sum_zero.tolist(),
        "diffKernel": diff.tolist(),
        "diffCorrelate": corr.tolist(),
        "diffConvolve": conv.tolist(),
        "gaussKernel": gauss.tolist(),
        "gaussReplicate": ndimage.correlate(BT32, gauss, mode="nearest").tolist(),
    }


def histogram_section() -> dict:
    img = np.array([[2, 3, 3, 2], [3, 4, 4, 3], [3, 4, 5, 3], [2, 4, 5, 2]])
    levels = 8
    counts = np.bincount(img.ravel(), minlength=levels)
    cdf = np.cumsum(counts) / img.size
    map_lm1 = round_half_up(cdf * (levels - 1)).astype(int)
    map_l = round_half_up(cdf * levels).astype(int)
    eq = map_lm1[img]
    counts2 = np.bincount(eq.ravel(), minlength=levels)
    cdf2 = np.cumsum(counts2) / img.size
    map2 = round_half_up(cdf2 * (levels - 1)).astype(int)
    eq2 = map2[eq]
    # Exercise: a dark 3-bit image (no .5 ties, two levels merge).
    ex = np.array([[0, 1, 1, 0], [1, 2, 2, 1], [1, 2, 3, 1], [0, 1, 1, 4]])
    ex_counts = np.bincount(ex.ravel(), minlength=levels)
    ex_cdf = np.cumsum(ex_counts) / ex.size
    ex_map = round_half_up(ex_cdf * (levels - 1)).astype(int)
    ex_eq = ex_map[ex]
    ex_counts2 = np.bincount(ex_eq.ravel(), minlength=levels)
    ex_map2 = round_half_up(np.cumsum(ex_counts2) / ex.size * (levels - 1)).astype(int)
    exercise = {
        "image": ex.tolist(),
        "counts": ex_counts.tolist(),
        "scaledLm1": (ex_cdf * (levels - 1)).tolist(),
        "mapLm1": ex_map.tolist(),
        "equalized": ex_eq.tolist(),
        "equalizedCounts": ex_counts2.tolist(),
        "equalizedTwice": ex_map2[ex_eq].tolist(),
    }
    return {
        "exercise": exercise,
        "image": img.tolist(),
        "levels": levels,
        "counts": counts.tolist(),
        "cdf": cdf.tolist(),
        "scaledLm1": (cdf * (levels - 1)).tolist(),
        "mapLm1": map_lm1.tolist(),
        "mapL": map_l.tolist(),
        "equalized": eq.tolist(),
        "equalizedCounts": counts2.tolist(),
        "equalizedTwice": eq2.tolist(),
    }


def noise_section() -> dict:
    window = [20, 22, 19, 21, 255, 20, 18, 23, 21]
    w = np.array(window, dtype=float)
    s = np.sort(w)
    q = 1.5
    pepper_window = [120, 118, 0, 121, 119, 122, 0, 120, 117]
    pw = np.array(pepper_window, dtype=float)
    pw_pos = pw[pw > 0]

    def contra(v: np.ndarray, order: float) -> float:
        return float(np.sum(v ** (order + 1)) / np.sum(v**order))

    # BT 4.1 stripes, a single row through the bars (bars 7 wide, gaps 15).
    size, bar, gap, bars = 256, 7, 15, 8
    total = bars * bar + (bars - 1) * gap
    x0 = (size - total) // 2
    row = np.zeros(size)
    for b in range(bars):
        row[x0 + b * (bar + gap) : x0 + b * (bar + gap) + bar] = 255
    stripes = {}
    for k in (3, 7, 9):
        filtered = ndimage.uniform_filter1d(row, size=k, mode="nearest")
        centre = x0 + bar // 2
        gap_centre = x0 + bar + gap // 2
        black = int(np.sum(filtered[x0 + bar : x0 + bar + gap] < 1e-9))
        stripes[str(k)] = {
            "barCentre": float(filtered[centre]),
            "gapCentre": float(filtered[gap_centre]),
            "pureBlackInGap": black,
        }
    # BT 4.2 / 4.3 on the same stripes, 3x3: how many columns of each bar end up white.
    img = np.zeros((size, size))
    y0 = (size - 160) // 2
    for b in range(bars):
        img[y0 : y0 + 160, x0 + b * (bar + gap) : x0 + b * (bar + gap) + bar] = 255

    def window_stack(a: np.ndarray, k: int) -> np.ndarray:
        pad = np.pad(a, k // 2, mode="edge")
        win = np.lib.stride_tricks.sliding_window_view(pad, (k, k))
        return win.reshape(a.shape[0], a.shape[1], k * k)

    w3 = window_stack(img, 3)
    geo = np.where(np.any(w3 <= 0, axis=2), 0.0, np.exp(np.mean(np.log(np.maximum(w3, 1e-12)), axis=2)))
    with np.errstate(divide="ignore", invalid="ignore"):
        q1 = np.sum(w3**2, axis=2) / np.sum(w3, axis=2)
    q1 = np.nan_to_num(q1, nan=0.0)
    mid = size // 2

    def white_run(row: np.ndarray) -> int:
        seg = row[x0 - 3 : x0 + bar + 3]
        return int(np.sum(seg > 254.999))

    stripes["geometric3"] = white_run(geo[mid])
    stripes["contraQ1_3"] = white_run(q1[mid])
    return {
        "window": window,
        "sorted": s.tolist(),
        "mean": float(w.mean()),
        "median": float(np.median(w)),
        "geometric": float(np.exp(np.log(w).mean())),
        "harmonic": float(len(w) / np.sum(1.0 / w)),
        "contraharmonicQ15": contra(w, q),
        "contraharmonicQm15": contra(w, -q),
        "midpoint": float((w.max() + w.min()) / 2),
        "alphaD2": float(s[1:-1].mean()),
        "alphaD4": float(s[2:-2].mean()),
        "alphaD8": float(s[4:-4].mean()),
        "pepperWindow": pepper_window,
        "pepperMean": float(pw.mean()),
        "pepperMedian": float(np.median(pw)),
        "pepperMax": float(pw.max()),
        "pepperContraQ15": contra(pw, q),
        "pepperContraQ1": contra(pw, 1.0),
        "pepperSum": float(pw.sum()),
        "pepperSumSq": float((pw**2).sum()),
        "pepperGeometricNonzero": float(np.exp(np.log(pw_pos).mean())),
        "stripes": {"x0": int(x0), **stripes},
    }


def knn_section() -> dict:
    pts = [
        ("A", 2, 5, "Trượt"),
        ("B", 3, 4, "Trượt"),
        ("C", 6, 1, "Đỗ"),
        ("D", 7, 2, "Đỗ"),
        ("E", 4, 2, "Đỗ"),
        ("F", 5, 5, "Trượt"),
    ]
    q = np.array([4.0, 4.0])
    rows = []
    for name, x, y, label in pts:
        d = float(np.hypot(x - q[0], y - q[1]))
        d90 = float(np.hypot(x - q[0], (y - q[1]) * 90))
        rows.append({"name": name, "x": x, "y": y, "label": label, "d": d, "dMinutes": d90})
    order = [r["name"] for r in sorted(rows, key=lambda r: r["d"])]
    order90 = [r["name"] for r in sorted(rows, key=lambda r: r["dMinutes"])]
    q2 = np.array([8.0, 5.0])
    ex = sorted(((float(np.hypot(x - q2[0], y - q2[1])), name, label) for name, x, y, label in pts))
    exercise = {"query": q2.tolist(), "sorted": [{"name": n, "d": d, "label": l} for d, n, l in ex]}
    return {"query": q.tolist(), "rows": rows, "order": order, "orderMinutes": order90, "exercise": exercise}


def backprop_section() -> dict:
    import torch

    x, y = torch.tensor(2.0), torch.tensor(7.0)
    w = torch.tensor(1.0, requires_grad=True)
    b = torch.tensor(0.0, requires_grad=True)
    loss = (w * x + b - y) ** 2
    loss.backward()
    linear = {"loss": loss.item(), "dw": w.grad.item(), "db": b.grad.item()}
    with torch.no_grad():
        w2_, b2_ = w - 0.01 * w.grad, b - 0.01 * b.grad
        linear["after"] = {"w": w2_.item(), "b": b2_.item(), "loss": ((w2_ * x + b2_ - y) ** 2).item()}

    two = {}
    for w1v in (0.5, -0.5):
        w1 = torch.tensor(w1v, requires_grad=True)
        w2 = torch.tensor(3.0, requires_grad=True)
        h = torch.relu(w1 * x)
        l2 = (w2 * h - y) ** 2
        l2.backward()
        two[str(w1v)] = {"h": h.item(), "loss": l2.item(), "dw1": w1.grad.item(), "dw2": w2.grad.item()}

    # Ten plain gradient-descent steps on the two-layer net, lr = 0.01.
    w1 = torch.tensor(0.5, requires_grad=True)
    w2 = torch.tensor(3.0, requires_grad=True)
    losses = []
    for _ in range(10):
        l2 = (w2 * torch.relu(w1 * x) - y) ** 2
        losses.append(l2.item())
        w1.grad = None
        w2.grad = None
        l2.backward()
        with torch.no_grad():
            w1 -= 0.01 * w1.grad
            w2 -= 0.01 * w2.grad
    # Exercises.
    xe, ye = torch.tensor(3.0), torch.tensor(5.0)
    we = torch.tensor(2.0, requires_grad=True)
    be = torch.tensor(1.0, requires_grad=True)
    le = (we * xe + be - ye) ** 2
    le.backward()
    with torch.no_grad():
        we2, be2 = we - 0.01 * we.grad, be - 0.01 * be.grad
        le2 = (we2 * xe + be2 - ye) ** 2
        central = (((2.1 * xe + 1.0 - ye) ** 2) - ((1.9 * xe + 1.0 - ye) ** 2)) / 0.2
    ex_linear = {
        "loss": le.item(), "dw": we.grad.item(), "db": be.grad.item(),
        "after": {"w": we2.item(), "b": be2.item(), "loss": le2.item()},
        "centralDiffEps01": central.item(),
    }
    ex_two = {}
    for w1v in (2.0, -2.0):
        a1 = torch.tensor(w1v, requires_grad=True)
        a2 = torch.tensor(1.0, requires_grad=True)
        h = torch.relu(a1 * torch.tensor(1.0))
        l2 = (a2 * h - torch.tensor(4.0)) ** 2
        l2.backward()
        ex_two[str(w1v)] = {"h": h.item(), "loss": l2.item(), "dw1": a1.grad.item(), "dw2": a2.grad.item()}
    return {
        "exercise": {"linear": ex_linear, "twoLayer": ex_two},
        "linear": linear,
        "twoLayer": two,
        "train": {"lr": 0.01, "losses": losses, "w1": w1.item(), "w2": w2.item()},
    }


def main() -> None:
    data = {
        "window": window_section(),
        "histogram": histogram_section(),
        "noise": noise_section(),
        "knn": knn_section(),
        "backprop": backprop_section(),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
